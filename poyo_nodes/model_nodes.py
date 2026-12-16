from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from comfy_api.v0_0_2 import ComfyAPI, io, ui

from .client import (
    PoYoClient,
    PoYoError,
    format_recovery_message,
    record_recent_task,
    sanitize_payload,
    sanitize_text,
)
from .media import (
    bytes_to_image_and_mask_and_rgba,
    collect_reference_images,
    extract_file_urls,
    image_frame_to_png,
    mask_tensor_to_binary_png,
    upload_media_sequence,
)
from .model_specs import (
    BRIA_RMBG_3_MODEL,
    BRIA_RMBG_3_PROMPT_MAX,
    GPT_IMAGE_26_COMPLEXITIES,
    GPT_IMAGE_26_FORMATS,
    GPT_IMAGE_26_MAX_CUSTOM_EDGE,
    GPT_IMAGE_26_MAX_CUSTOM_PIXELS,
    GPT_IMAGE_26_MAX_CUSTOM_RATIO,
    GPT_IMAGE_26_MAX_IMAGES,
    GPT_IMAGE_26_MIN_CUSTOM_PIXELS,
    GPT_IMAGE_26_MODERATIONS,
    GPT_IMAGE_26_PROMPT_MAX,
    GPT_IMAGE_26_PROMPT_MIN,
    GPT_IMAGE_26_QUALITIES,
    GPT_IMAGE_26_RESOLUTIONS,
    GPT_IMAGE_26_SIZES,
    GPT_IMAGE_26_VARIANTS,
    IMAGE_BACKGROUNDS,
    NANO_BANANA_3_FORMATS,
    NANO_BANANA_3_MAX_IMAGES,
    NANO_BANANA_3_MODEL,
    NANO_BANANA_3_PROMPT_MAX,
    NANO_BANANA_3_PROMPT_MIN,
    NANO_BANANA_3_RESOLUTIONS,
    NANO_BANANA_3_SIZES,
)

logger = logging.getLogger("poyo_nodes")
api = ComfyAPI()

CATEGORY = "PoYo AI"


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unwrap_scalar(name: str, value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) > 1:
            raise ValueError(
                f"Input '{name}' received {len(value)} values, but this PoYo node accepts a "
                "single scalar value per paid call to prevent accidental multi-charge loops."
            )
        item = value[0]
        return default if item is None else item
    return default if value is None else value


def _unwrap_optional_mask(value: Any) -> Any | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        present = [item for item in value if item is not None]
        if not present:
            return None
        if len(present) > 1:
            raise ValueError(
                f"Input 'mask' received {len(present)} masks, but at most 1 mask is supported."
            )
        return present[0]
    return value


def _node_unique_id(cls: type[Any]) -> str | None:
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return None
    uid = getattr(hidden, "unique_id", None)
    if isinstance(uid, (list, tuple)):
        uid = uid[0] if uid else None
    return str(uid) if uid is not None and str(uid) else None


def _check_interrupted() -> None:
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


async def _emit_stage(
    node_id: str | None,
    text: str,
    *,
    progress: tuple[float, float] | None = None,
) -> None:
    if node_id:
        try:
            from server import PromptServer

            instance = getattr(PromptServer, "instance", None)
            if instance is not None and hasattr(instance, "send_progress_text"):
                instance.send_progress_text(text, node_id)
        except Exception:
            pass
    if progress is not None:
        try:
            await api.execution.set_progress(value=progress[0], max_value=progress[1])
        except Exception:
            pass


def _standard_image_outputs() -> list[Any]:
    return [
        io.Image.Output(
            display_name="image",
            tooltip="RGB image tensor [1,H,W,3] compatible with standard ComfyUI nodes.",
        ),
        io.Mask.Output(
            display_name="mask",
            tooltip=(
                "Transparency mask [1,H,W] using ComfyUI M = 1 - alpha (1=transparent, 0=opaque). "
                "Connect directly to JoinImageWithAlpha without inverting."
            ),
        ),
        io.Image.Output(
            display_name="rgba_image",
            tooltip=(
                "4-channel RGBA tensor [1,H,W,4] preserving transparency for direct SaveImage or "
                "PreviewImage."
            ),
        ),
        io.String.Output(
            display_name="task_id",
            tooltip="PoYo task ID for status lookup or recovery via PoYo Get Job Status.",
        ),
        io.String.Output(
            display_name="image_url",
            tooltip=(
                "Original PoYo result URL. Connect to PoYo Save Result File to save the untouched "
                "server file under ComfyUI/output/poyo."
            ),
        ),
        io.String.Output(
            display_name="response_json",
            tooltip="Sanitized PoYo status response JSON (credentials and email redacted).",
        ),
    ]


def validate_nano_banana_3_params(
    *,
    prompt: str,
    size: str,
    resolution: str,
    background: str,
    output_format: str,
    enable_web_search: bool,
    image_count: int,
    has_mask: bool,
) -> dict[str, Any]:
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < NANO_BANANA_3_PROMPT_MIN or len(prompt_clean) > NANO_BANANA_3_PROMPT_MAX:
        raise ValueError(
            f"Nano Banana 3 prompt must be {NANO_BANANA_3_PROMPT_MIN}-"
            f"{NANO_BANANA_3_PROMPT_MAX} characters after trimming (got {len(prompt_clean)})."
        )
    if size not in NANO_BANANA_3_SIZES:
        raise ValueError(f"Unsupported Nano Banana 3 size '{size}'.")
    if resolution not in NANO_BANANA_3_RESOLUTIONS:
        raise ValueError(f"Unsupported Nano Banana 3 resolution '{resolution}'.")
    if background not in IMAGE_BACKGROUNDS:
        raise ValueError(f"Unsupported Nano Banana 3 background '{background}'.")
    if output_format not in NANO_BANANA_3_FORMATS:
        raise ValueError(f"Unsupported Nano Banana 3 output_format '{output_format}'.")

    if resolution == "8K" and background == "transparent":
        raise ValueError(
            "Nano Banana 3 8K does not support transparent background. "
            "Use 1K/2K/4K with png, or set background to auto/opaque with jpeg."
        )
    if resolution == "8K" and output_format != "jpeg":
        raise ValueError("Nano Banana 3 8K requires output_format='jpeg'.")
    if background == "transparent" and output_format != "png":
        raise ValueError("Nano Banana 3 transparent background requires output_format='png'.")
    if image_count > NANO_BANANA_3_MAX_IMAGES:
        raise ValueError(
            f"Nano Banana 3 supports at most {NANO_BANANA_3_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )
    if has_mask and image_count == 0:
        raise ValueError(
            "Nano Banana 3 mask editing requires at least one reference image connected to image_1."
        )

    return {
        "prompt": prompt_clean,
        "size": size,
        "resolution": resolution,
        "background": background,
        "output_format": output_format,
        "enable_web_search": bool(enable_web_search),
    }


def validate_gpt_image_26_params(
    *,
    variant: str,
    prompt: str,
    quality: str,
    size: str,
    resolution: str,
    background: str,
    output_format: str,
    image_count: int,
    custom_width: int = 1024,
    custom_height: int = 1024,
    moderation: str = "default",
    complexity: str = "default",
    output_compression: int = -1,
) -> tuple[str, dict[str, Any]]:
    if variant not in GPT_IMAGE_26_VARIANTS:
        raise ValueError(
            f"Unsupported GPT Image 2.6 variant '{variant}'. "
            f"Expected one of {GPT_IMAGE_26_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < GPT_IMAGE_26_PROMPT_MIN or len(prompt_clean) > GPT_IMAGE_26_PROMPT_MAX:
        raise ValueError(
            f"GPT Image 2.6 prompt must be {GPT_IMAGE_26_PROMPT_MIN}-"
            f"{GPT_IMAGE_26_PROMPT_MAX} characters after trimming (got {len(prompt_clean)})."
        )
    if quality not in GPT_IMAGE_26_QUALITIES:
        raise ValueError(f"Unsupported GPT Image 2.6 quality '{quality}'.")
    if size not in GPT_IMAGE_26_SIZES:
        raise ValueError(f"Unsupported GPT Image 2.6 size '{size}'.")
    if resolution not in GPT_IMAGE_26_RESOLUTIONS:
        raise ValueError(f"Unsupported GPT Image 2.6 resolution '{resolution}'.")
    if background not in IMAGE_BACKGROUNDS:
        raise ValueError(f"Unsupported GPT Image 2.6 background '{background}'.")
    if output_format not in GPT_IMAGE_26_FORMATS:
        raise ValueError(f"Unsupported GPT Image 2.6 output_format '{output_format}'.")
    if moderation not in GPT_IMAGE_26_MODERATIONS:
        raise ValueError(f"Unsupported GPT Image 2.6 moderation '{moderation}'.")
    if complexity not in GPT_IMAGE_26_COMPLEXITIES:
        raise ValueError(f"Unsupported GPT Image 2.6 complexity '{complexity}'.")
    if isinstance(output_compression, bool) or not isinstance(output_compression, int):
        raise ValueError("output_compression must be an integer between -1 and 100.")
    if output_compression < -1 or output_compression > 100:
        raise ValueError("output_compression must be between -1 (omit) and 100.")

    if image_count > GPT_IMAGE_26_MAX_IMAGES:
        raise ValueError(
            f"GPT Image 2.6 supports at most {GPT_IMAGE_26_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )
    if background == "transparent" and output_format == "jpeg":
        raise ValueError("Transparent background requires output_format='png' or 'webp'.")
    if output_compression >= 0 and output_format == "png":
        raise ValueError(
            "output_compression only applies to 'jpeg' or 'webp' (set to -1 for png)."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "quality": quality,
        "resolution": resolution,
        "background": background,
        "output_format": output_format,
    }

    if size == "custom":
        w, h = int(custom_width), int(custom_height)
        pixels = w * h
        if (
            w <= 0
            or h <= 0
            or w % 16 != 0
            or h % 16 != 0
            or max(w, h) > GPT_IMAGE_26_MAX_CUSTOM_EDGE
            or max(w, h) > min(w, h) * GPT_IMAGE_26_MAX_CUSTOM_RATIO
            or pixels < GPT_IMAGE_26_MIN_CUSTOM_PIXELS
            or pixels > GPT_IMAGE_26_MAX_CUSTOM_PIXELS
        ):
            raise ValueError(
                f"Invalid custom size {w}x{h}. Both width and height must be multiples of 16, "
                f"max edge {GPT_IMAGE_26_MAX_CUSTOM_EDGE}, aspect ratio <= 3:1, and total pixels "
                f"between {GPT_IMAGE_26_MIN_CUSTOM_PIXELS} and {GPT_IMAGE_26_MAX_CUSTOM_PIXELS}."
            )
        payload["size"] = f"{w}x{h}"
    elif size == "match_reference":
        # Omit size when editing so PoYo matches the first reference image's closest preset.
        if image_count == 0:
            payload["size"] = "1:1"
    else:
        payload["size"] = size

    if moderation != "default":
        payload["moderation"] = moderation
    if complexity != "default":
        payload["complexity"] = complexity
    if output_compression >= 0:
        payload["output_compression"] = output_compression

    model_id = f"gpt-image-2.6-{variant}"
    return model_id, payload


def validate_bria_rmbg_3_params(*, prompt: str, image_count: int) -> dict[str, Any]:
    if image_count != 1:
        raise ValueError(
            "PoYo Bria RMBG 3.0 accepts exactly 1 image per call to prevent accidental "
            f"multi-charge loops (received {image_count})."
        )
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) > BRIA_RMBG_3_PROMPT_MAX:
        raise ValueError(
            f"Bria RMBG 3.0 prompt must be at most {BRIA_RMBG_3_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )
    payload: dict[str, Any] = {}
    if prompt_clean:
        payload["prompt"] = prompt_clean
    return payload


async def _run_image_job(
    cls: type[Any],
    *,
    model_id: str,
    input_data: dict[str, Any],
    upload_items: list[tuple[bytes, str, str]],
    image_count: int,
    has_mask: bool,
    poll_interval: float,
    timeout: float,
) -> io.NodeOutput:
    node_id = _node_unique_id(cls)
    _check_interrupted()

    client = PoYoClient()
    payload = dict(input_data)

    if upload_items:
        async def _on_upload_progress(index: int, total: int, file_name: str) -> None:
            await _emit_stage(
                node_id,
                f"Uploading {index}/{total} ({file_name})...",
                progress=(float(index - 1), float(total)),
            )

        uploaded_urls = await upload_media_sequence(
            client,
            upload_items,
            on_progress=_on_upload_progress,
            check_interrupted=_check_interrupted,
        )
        await _emit_stage(
            node_id,
            f"Uploaded {len(uploaded_urls)}/{len(uploaded_urls)} files.",
            progress=(float(len(uploaded_urls)), float(len(uploaded_urls))),
        )
        if image_count > 0:
            payload["image_urls"] = uploaded_urls[:image_count]
        if has_mask:
            payload["mask_url"] = uploaded_urls[-1]

    _check_interrupted()
    await _emit_stage(node_id, f"Submitting {model_id}...")
    submitted = await asyncio.to_thread(client.submit, model_id, payload)
    task_id = str(submitted.get("task_id") or "")
    if not task_id:
        raise PoYoError("PoYo submit response did not contain a task_id.")

    last_status = str(submitted.get("status") or "not_started")
    result_url = ""
    await _emit_stage(node_id, f"Submitted {model_id} · task_id={task_id}")

    async def _on_status(task: dict[str, Any], elapsed: float) -> None:
        nonlocal last_status
        last_status = str(task.get("status") or last_status)
        server_progress = task.get("progress")
        progress_pair: tuple[float, float] | None = None
        if isinstance(server_progress, (int, float)) and not isinstance(server_progress, bool):
            clamped = max(0.0, min(100.0, float(server_progress)))
            progress_pair = (clamped, 100.0)
        await _emit_stage(
            node_id,
            f"Waiting ({last_status}, {int(elapsed)}s) · task_id={task_id}",
            progress=progress_pair,
        )

    try:
        result = await client.wait(
            task_id,
            poll_interval=poll_interval,
            timeout=timeout,
            on_status=_on_status,
            check_interrupted=_check_interrupted,
        )
        last_status = str(result.get("status") or "finished")
        urls = extract_file_urls(result, file_type="image")
        result_url = urls[0] if urls else ""
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=urls,
            base_url=client.config.base_url,
        )
        if not result_url:
            raise PoYoError(
                format_recovery_message(
                    "PoYo task finished without an image file URL",
                    task_id=task_id,
                    status=last_status,
                ),
                task_id=task_id,
            )

        await _emit_stage(node_id, f"Downloading result · task_id={task_id}")
        content = await asyncio.to_thread(client.download, result_url)
        await _emit_stage(node_id, f"Decoding image · task_id={task_id}")
        rgb, mask_out, rgba = await asyncio.to_thread(bytes_to_image_and_mask_and_rgba, content)
    except Exception as exc:
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=[result_url] if result_url else None,
            base_url=client.config.base_url,
        )
        await _emit_stage(
            node_id,
            f"Stopped/Failed · task_id={task_id} (recover via PoYo Get Job Status)",
        )
        if isinstance(exc, PoYoError) and exc.task_id == task_id:
            raise
        reason = sanitize_text(
            str(exc) or exc.__class__.__name__,
            api_key=client.config.api_key,
        )
        raise PoYoError(
            format_recovery_message(
                reason,
                task_id=task_id,
                status=last_status,
                file_url=result_url,
            ),
            task_id=task_id,
        ) from exc

    sanitized = sanitize_payload(result, api_key=client.config.api_key)
    await _emit_stage(node_id, f"Done · task_id={task_id}", progress=(1.0, 1.0))
    return io.NodeOutput(
        rgb,
        mask_out,
        rgba,
        task_id,
        result_url,
        _json(sanitized),
        ui=ui.PreviewImage(rgba, cls=cls),
    )


class PoYoNanoBanana3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_NanoBanana3",
            display_name="PoYo Nano Banana 3",
            category=f"{CATEGORY}/Image",
            description=(
                "Generate or edit images with PoYo Nano Banana 3 (1K-8K, up to 14 references, "
                "native transparent PNG, binary mask editing). Ref pricing (2026-12-16): "
                "1K=4 / 2K=6 / 4K=10 / 8K=30 PoYo credits. Connected media is uploaded to PoYo "
                "temporary storage (72h TTL)."
            ),
            search_aliases=[
                "nano banana",
                "nano-banana-3",
                "gemini image",
                "transparent",
                "cutout",
                "inpaint",
                "mask edit",
                "4k",
                "8k",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (3-20000 chars). Ref pricing (2026-12-16): "
                        "1K=4 / 2K=6 / 4K=10 / 8K=30 PoYo credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(NANO_BANANA_3_SIZES),
                    default="auto",
                    tooltip="Output aspect ratio (auto lets Nano Banana 3 decide).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(NANO_BANANA_3_RESOLUTIONS),
                    default="1K",
                    tooltip=(
                        "Output resolution tier: 1K=4, 2K=6, 4K=10, 8K=30 PoYo credits "
                        "(snapshot 2026-12-16). 8K requires jpeg and cannot use transparent."
                    ),
                ),
                io.Combo.Input(
                    "background",
                    options=list(IMAGE_BACKGROUNDS),
                    default="auto",
                    tooltip=(
                        "Background mode. 'transparent' requires output_format='png' and "
                        "1K/2K/4K resolution."
                    ),
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(NANO_BANANA_3_FORMATS),
                    default="png",
                    tooltip="png (required for transparent) or jpeg (required for 8K).",
                ),
                io.Boolean.Input(
                    "enable_web_search",
                    default=False,
                    tooltip="Enable real-time web search grounding during generation.",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference/base image (supports batch or image list; max 14 total "
                        "across image_1..image_4). Uploaded to PoYo temporary storage (72h TTL)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (72h temporary upload).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (72h temporary upload).",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Optional additional reference image (72h temporary upload).",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Optional inpaint/edit mask (M >= 0.5 encoded as white=edit, black=keep). "
                        "Requires image_1 and must match image_1's exact pixel dimensions."
                    ),
                ),
                io.Boolean.Input(
                    "invert_mask",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Invert editable and preserved regions of the connected mask.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_image_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: Any,
        size: Any = "auto",
        resolution: Any = "1K",
        background: Any = "auto",
        output_format: Any = "png",
        enable_web_search: Any = False,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        mask: Any = None,
        invert_mask: Any = False,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "auto"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1K"))
        background_val = str(_unwrap_scalar("background", background, "auto"))
        output_format_val = str(_unwrap_scalar("output_format", output_format, "png"))
        enable_web_search_val = bool(_unwrap_scalar("enable_web_search", enable_web_search, False))
        invert_mask_val = bool(_unwrap_scalar("invert_mask", invert_mask, False))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(
            image_1, image_2, image_3, image_4, max_count=NANO_BANANA_3_MAX_IMAGES
        )
        mask_tensor = _unwrap_optional_mask(mask)

        input_data = validate_nano_banana_3_params(
            prompt=prompt_val,
            size=size_val,
            resolution=resolution_val,
            background=background_val,
            output_format=output_format_val,
            enable_web_search=enable_web_search_val,
            image_count=len(ref_frames),
            has_mask=mask_tensor is not None,
        )

        # Encode all reference images and validate/encode mask BEFORE uploading anything.
        upload_items: list[tuple[bytes, str, str]] = []
        first_hw: tuple[int, int] | None = None
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, hw = await asyncio.to_thread(image_frame_to_png, frame)
            if first_hw is None:
                first_hw = hw
            upload_items.append((png_bytes, f"nano-banana-ref-{idx}.png", "image/png"))

        if mask_tensor is not None:
            assert first_hw is not None
            mask_png = await asyncio.to_thread(
                mask_tensor_to_binary_png,
                mask_tensor,
                expected_hw=first_hw,
                invert=invert_mask_val,
            )
            upload_items.append((mask_png, "nano-banana-mask.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=NANO_BANANA_3_MODEL,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=mask_tensor is not None,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoGptImage26(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GptImage26",
            display_name="PoYo GPT Image 2.6",
            category=f"{CATEGORY}/Image",
            description=(
                "Generate or edit static images with PoYo GPT Image 2.6 (Sunburst / Flare, "
                "1K-4K, up to 16 references, transparent PNG/WebP). Token-settled; ref cap "
                "(2026-12-16) at 1K/high: 10.58 PoYo credits + 2.5 per reference image. "
                "Connected media is uploaded to PoYo temporary storage (72h TTL). "
                "Mask input deferred pending multi-channel verification."
            ),
            search_aliases=[
                "gpt image",
                "gpt-image-2.6",
                "sunburst",
                "flare",
                "openai image",
                "transparent",
                "cutout",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(GPT_IMAGE_26_VARIANTS),
                    default="sunburst",
                    tooltip="Maps to gpt-image-2.6-sunburst or gpt-image-2.6-flare.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (1-32000 chars). Token-settled; 1K/high ref cap "
                        "(2026-12-16): 10.58 PoYo credits + 2.5 per reference image."
                    ),
                ),
                io.Combo.Input(
                    "quality",
                    options=list(GPT_IMAGE_26_QUALITIES),
                    default="high",
                    tooltip=(
                        "Quality tier (affects reserved credit cap and final token settlement)."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(GPT_IMAGE_26_SIZES),
                    default="1:1",
                    tooltip=(
                        "'match_reference' omits size on edit to follow image_1 aspect ratio "
                        "(falls back to 1:1 for text-to-image). 'auto' bills at 1K (~1.5MP). "
                        "'custom' uses custom_width x custom_height."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(GPT_IMAGE_26_RESOLUTIONS),
                    default="1K",
                    tooltip="Resolution tier (1K / 2K / 4K).",
                ),
                io.Combo.Input(
                    "background",
                    options=list(IMAGE_BACKGROUNDS),
                    default="auto",
                    tooltip="Background mode. 'transparent' requires png or webp.",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(GPT_IMAGE_26_FORMATS),
                    default="png",
                    tooltip="Static image format (png / webp / jpeg).",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (supports batch or image list; max 16 total "
                        "across image_1..image_4, +2.5 reserved credits per image, 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (+2.5 reserved credits).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (+2.5 reserved credits).",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Optional additional reference image (+2.5 reserved credits).",
                ),
                io.Int.Input(
                    "custom_width",
                    default=1024,
                    min=256,
                    max=3840,
                    step=16,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. Must be a multiple of 16.",
                ),
                io.Int.Input(
                    "custom_height",
                    default=1024,
                    min=256,
                    max=3840,
                    step=16,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. Must be a multiple of 16.",
                ),
                io.Combo.Input(
                    "moderation",
                    options=list(GPT_IMAGE_26_MODERATIONS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip="Moderation level ('default' omits the field).",
                ),
                io.Combo.Input(
                    "complexity",
                    options=list(GPT_IMAGE_26_COMPLEXITIES),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip="Scene complexity hint ('default' omits the field).",
                ),
                io.Int.Input(
                    "output_compression",
                    default=-1,
                    min=-1,
                    max=100,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Compression quality 0-100 for jpeg/webp only (-1 omits the field).",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_image_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "sunburst",
        prompt: Any = "",
        quality: Any = "high",
        size: Any = "1:1",
        resolution: Any = "1K",
        background: Any = "auto",
        output_format: Any = "png",
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        custom_width: Any = 1024,
        custom_height: Any = 1024,
        moderation: Any = "default",
        complexity: Any = "default",
        output_compression: Any = -1,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "sunburst"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        quality_val = str(_unwrap_scalar("quality", quality, "high"))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1K"))
        background_val = str(_unwrap_scalar("background", background, "auto"))
        output_format_val = str(_unwrap_scalar("output_format", output_format, "png"))
        custom_width_val = int(_unwrap_scalar("custom_width", custom_width, 1024))
        custom_height_val = int(_unwrap_scalar("custom_height", custom_height, 1024))
        moderation_val = str(_unwrap_scalar("moderation", moderation, "default"))
        complexity_val = str(_unwrap_scalar("complexity", complexity, "default"))
        output_compression_val = int(_unwrap_scalar("output_compression", output_compression, -1))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(
            image_1, image_2, image_3, image_4, max_count=GPT_IMAGE_26_MAX_IMAGES
        )

        model_id, input_data = validate_gpt_image_26_params(
            variant=variant_val,
            prompt=prompt_val,
            quality=quality_val,
            size=size_val,
            resolution=resolution_val,
            background=background_val,
            output_format=output_format_val,
            image_count=len(ref_frames),
            custom_width=custom_width_val,
            custom_height=custom_height_val,
            moderation=moderation_val,
            complexity=complexity_val,
            output_compression=output_compression_val,
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"gpt-image-26-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoBriaRmbg3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_BriaRmbg3",
            display_name="PoYo Remove Background (Bria 3.0)",
            category=f"{CATEGORY}/Image Tools",
            description=(
                "Remove image background into a transparent PNG with PoYo Bria RMBG 3.0. "
                "Fixed price (2026-12-16): 3.6 PoYo credits per image. Processes exactly 1 image "
                "per paid call. Input image is uploaded to PoYo temporary storage (72h TTL)."
            ),
            search_aliases=[
                "rmbg",
                "remove background",
                "background removal",
                "cutout",
                "transparent",
                "alpha",
                "matte",
                "bria",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip=(
                        "Single input image (exactly 1 frame per paid call; batches > 1 are "
                        "rejected to prevent accidental multi-charge loops). Fixed price: "
                        "3.6 PoYo credits (2026-12-16). Uploaded to temporary storage (72h TTL)."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip=(
                        "Optional subject description (<=2000 chars) to specify what to keep. "
                        "Leave blank for automatic foreground segmentation."
                    ),
                ),
                io.Float.Input(
                    "poll_interval",
                    default=2.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=300,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_image_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        image: Any,
        prompt: Any = "",
        poll_interval: Any = 2.0,
        timeout: Any = 300,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 2.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 300))

        # Flatten without capping at 1 first so we always return the clear Bria-specific error.
        frames = collect_reference_images(image, max_count=1000)
        input_data = validate_bria_rmbg_3_params(prompt=prompt_val, image_count=len(frames))

        png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frames[0])
        upload_items = [(png_bytes, "bria-rmbg-input.png", "image/png")]

        return await _run_image_job(
            cls,
            model_id=BRIA_RMBG_3_MODEL,
            input_data=input_data,
            upload_items=upload_items,
            image_count=1,
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


MODEL_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoNanoBanana3,
    PoYoGptImage26,
    PoYoBriaRmbg3,
]
