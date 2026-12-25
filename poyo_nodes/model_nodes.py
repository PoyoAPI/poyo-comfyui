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
    bytes_list_to_image_batch,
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
    KLING_4_IMAGE_MAX_IMAGES,
    KLING_4_IMAGE_MODEL,
    KLING_4_IMAGE_PROMPT_MAX,
    KLING_4_IMAGE_PROMPT_MIN,
    KLING_4_IMAGE_RESOLUTIONS,
    KLING_4_IMAGE_SERIES_N_RANGE,
    KLING_4_IMAGE_SINGLE_N_RANGE,
    KLING_4_IMAGE_SIZES,
    NANO_BANANA_3_FORMATS,
    NANO_BANANA_3_MAX_IMAGES,
    NANO_BANANA_3_MODEL,
    NANO_BANANA_3_PROMPT_MAX,
    NANO_BANANA_3_PROMPT_MIN,
    NANO_BANANA_3_RESOLUTIONS,
    NANO_BANANA_3_SIZES,
    QWEN_IMAGE_3_FORMATS,
    QWEN_IMAGE_3_MAX_IMAGES,
    QWEN_IMAGE_3_PROMPT_MAX,
    QWEN_IMAGE_3_RESOLUTIONS,
    QWEN_IMAGE_3_SEED_MAX,
    QWEN_IMAGE_3_SIZES,
    QWEN_IMAGE_3_VARIANT_TO_MODEL,
    QWEN_IMAGE_3_VARIANTS,
    SEEDREAM_55_FORMATS,
    SEEDREAM_55_MAX_IMAGES,
    SEEDREAM_55_MODEL,
    SEEDREAM_55_PROMPT_MAX,
    SEEDREAM_55_PROMPT_MIN,
    SEEDREAM_55_RESOLUTIONS,
    SEEDREAM_55_SIZES,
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


def validate_kling_4_image_params(
    *,
    prompt: str,
    size: str,
    resolution: str,
    n: int,
    enable_sequential: bool,
    image_count: int,
) -> dict[str, Any]:
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < KLING_4_IMAGE_PROMPT_MIN or len(prompt_clean) > KLING_4_IMAGE_PROMPT_MAX:
        raise ValueError(
            f"Kling 4.0 Image prompt must be {KLING_4_IMAGE_PROMPT_MIN}-"
            f"{KLING_4_IMAGE_PROMPT_MAX} characters after trimming (got {len(prompt_clean)})."
        )
    if size not in KLING_4_IMAGE_SIZES:
        raise ValueError(f"Unsupported Kling 4.0 Image size '{size}'.")
    if resolution not in KLING_4_IMAGE_RESOLUTIONS:
        raise ValueError(f"Unsupported Kling 4.0 Image resolution '{resolution}'.")
    if image_count > KLING_4_IMAGE_MAX_IMAGES:
        raise ValueError(
            f"Kling 4.0 Image supports at most {KLING_4_IMAGE_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )
    min_n, max_n = (
        KLING_4_IMAGE_SERIES_N_RANGE if enable_sequential else KLING_4_IMAGE_SINGLE_N_RANGE
    )
    if isinstance(n, bool) or not isinstance(n, int) or not min_n <= n <= max_n:
        mode = (
            "when enable_sequential=True" if enable_sequential else "when enable_sequential=False"
        )
        raise ValueError(f"Kling 4.0 Image n must be {min_n}-{max_n} {mode} (got {n}).")

    return {
        "prompt": prompt_clean,
        "size": size,
        "resolution": resolution,
        "enable_sequential": bool(enable_sequential),
        "n": n,
    }


def validate_seedream_55_params(
    *,
    prompt: str,
    size: str,
    resolution: str,
    background: str,
    output_format: str,
    enable_safety_checker: bool,
    image_count: int,
) -> dict[str, Any]:
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < SEEDREAM_55_PROMPT_MIN or len(prompt_clean) > SEEDREAM_55_PROMPT_MAX:
        raise ValueError(
            f"Seedream 5.5 prompt must be {SEEDREAM_55_PROMPT_MIN}-"
            f"{SEEDREAM_55_PROMPT_MAX} characters after trimming (got {len(prompt_clean)})."
        )
    if size not in SEEDREAM_55_SIZES:
        raise ValueError(f"Unsupported Seedream 5.5 size '{size}'.")
    if size == "auto" and image_count == 0:
        raise ValueError(
            "Seedream 5.5 size='auto' is only supported for image editing "
            "(connect at least one reference image to image_1, or select an explicit ratio)."
        )
    if resolution not in SEEDREAM_55_RESOLUTIONS:
        raise ValueError(f"Unsupported Seedream 5.5 resolution '{resolution}'.")
    if background not in IMAGE_BACKGROUNDS:
        raise ValueError(f"Unsupported Seedream 5.5 background '{background}'.")
    if output_format not in SEEDREAM_55_FORMATS:
        raise ValueError(f"Unsupported Seedream 5.5 output_format '{output_format}'.")
    if background == "transparent" and output_format != "png":
        raise ValueError("Seedream 5.5 transparent background requires output_format='png'.")
    if image_count > SEEDREAM_55_MAX_IMAGES:
        raise ValueError(
            f"Seedream 5.5 supports at most {SEEDREAM_55_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )

    return {
        "prompt": prompt_clean,
        "size": size,
        "resolution": resolution,
        "background": background,
        "output_format": output_format,
        "enable_safety_checker": bool(enable_safety_checker),
    }


def validate_qwen_image_3_params(
    *,
    variant: str,
    prompt: str,
    negative_prompt: str,
    size: str,
    resolution: str,
    output_format: str,
    prompt_extend: bool,
    enable_safety_checker: bool,
    seed: int,
    image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in QWEN_IMAGE_3_VARIANTS:
        raise ValueError(
            f"Unsupported Qwen Image 3 variant '{variant}'. "
            f"Expected one of {QWEN_IMAGE_3_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if not prompt_clean or len(prompt_clean) > QWEN_IMAGE_3_PROMPT_MAX:
        raise ValueError(
            f"Qwen Image 3 prompt must be 1-{QWEN_IMAGE_3_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )
    neg_clean = str(negative_prompt).strip()
    if len(neg_clean) > QWEN_IMAGE_3_PROMPT_MAX:
        raise ValueError(
            f"Qwen Image 3 negative_prompt must be at most {QWEN_IMAGE_3_PROMPT_MAX} characters "
            f"(got {len(neg_clean)})."
        )
    if size not in QWEN_IMAGE_3_SIZES:
        raise ValueError(f"Unsupported Qwen Image 3 size '{size}'.")
    if resolution not in QWEN_IMAGE_3_RESOLUTIONS:
        raise ValueError(f"Unsupported Qwen Image 3 resolution '{resolution}'.")
    if output_format not in QWEN_IMAGE_3_FORMATS:
        raise ValueError(f"Unsupported Qwen Image 3 output_format '{output_format}'.")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < -1
        or seed > QWEN_IMAGE_3_SEED_MAX
    ):
        raise ValueError(f"seed must be an integer between -1 (omit) and {QWEN_IMAGE_3_SEED_MAX}.")
    if image_count > QWEN_IMAGE_3_MAX_IMAGES:
        raise ValueError(
            f"Qwen Image 3 supports at most {QWEN_IMAGE_3_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "size": size,
        "resolution": resolution,
        "output_format": output_format,
        "prompt_extend": bool(prompt_extend),
        "enable_safety_checker": bool(enable_safety_checker),
    }
    if neg_clean:
        payload["negative_prompt"] = neg_clean
    if seed >= 0:
        payload["seed"] = seed

    return QWEN_IMAGE_3_VARIANT_TO_MODEL[variant], payload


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
    allow_multi_output: bool = False,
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

        if allow_multi_output and len(urls) > 1:
            contents: list[bytes] = []
            for idx, item_url in enumerate(urls, start=1):
                _check_interrupted()
                await _emit_stage(
                    node_id,
                    f"Downloading {idx}/{len(urls)} · task_id={task_id}",
                    progress=(float(idx - 1), float(len(urls))),
                )
                contents.append(await asyncio.to_thread(client.download, item_url))
            await _emit_stage(node_id, f"Decoding {len(contents)} images · task_id={task_id}")
            rgb, mask_out, rgba = await asyncio.to_thread(bytes_list_to_image_batch, contents)
        else:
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


class PoYoKling4Image(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Kling4Image",
            display_name="PoYo Kling 4.0 Image",
            category=f"{CATEGORY}/Image",
            description=(
                "Generate single or multi-image batches with PoYo Kling 4.0 Image (2K-8K, "
                "n=1-9 single or 2-10 sequential series, up to 10 reference images). "
                "Ref pricing (2026-12-16): n x (2K=13 / 4K=19 / 8K=32) + 1 credit per reference "
                "image. Connected media is uploaded to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "kling image",
                "kling 4.0 image",
                "kling-4.0-image",
                "multi image",
                "sequential",
                "storyboard",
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
                        "Required prompt (1-50000 chars). Ref pricing (2026-12-16): "
                        "n x (2K=13 / 4K=19 / 8K=32) + 1/ref PoYo credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(KLING_4_IMAGE_SIZES),
                    default="auto",
                    tooltip="Output aspect ratio (auto lets Kling 4.0 decide).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(KLING_4_IMAGE_RESOLUTIONS),
                    default="2K",
                    tooltip="2K=13, 4K=19, 8K=32 PoYo credits per output image (2026-12-16).",
                ),
                io.Int.Input(
                    "n",
                    default=1,
                    min=1,
                    max=10,
                    step=1,
                    tooltip=(
                        "Number of output images: 1-9 when enable_sequential=False; "
                        "2-10 when enable_sequential=True. Multiplies base image cost."
                    ),
                ),
                io.Boolean.Input(
                    "enable_sequential",
                    default=False,
                    tooltip="Generate a coherent storyboard/series of 2-10 sequential images.",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (supports batch/list; max 10 total across "
                        "image_1..image_4, +1 credit per image, 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (+1 credit).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (+1 credit).",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Optional additional reference image (+1 credit).",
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
        prompt: Any = "",
        size: Any = "auto",
        resolution: Any = "2K",
        n: Any = 1,
        enable_sequential: Any = False,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "auto"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "2K"))
        raw_n = _unwrap_scalar("n", n, 1)
        n_val = raw_n if isinstance(raw_n, bool) else int(raw_n)
        seq_val = bool(_unwrap_scalar("enable_sequential", enable_sequential, False))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(
            image_1, image_2, image_3, image_4, max_count=KLING_4_IMAGE_MAX_IMAGES
        )
        input_data = validate_kling_4_image_params(
            prompt=prompt_val,
            size=size_val,
            resolution=resolution_val,
            n=n_val,
            enable_sequential=seq_val,
            image_count=len(ref_frames),
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"kling4-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=KLING_4_IMAGE_MODEL,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=True,
        )


class PoYoSeedream55(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Seedream55",
            display_name="PoYo Seedream 5.5",
            category=f"{CATEGORY}/Image",
            description=(
                "Generate or edit images with PoYo Seedream 5.5 (1K/1.5K/2K, up to 10 references, "
                "native transparent PNG). Ref pricing (2026-12-16): 1K=4 / 1.5K=4 / 2K=7 + "
                "1.6 PoYo credits per reference image. Connected media uploads to temporary "
                "storage (72h TTL)."
            ),
            search_aliases=[
                "seedream",
                "seedream 5.5",
                "seedream-5.5",
                "bytedance image",
                "transparent",
                "cutout",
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
                        "Required prompt (5-5000 chars). Ref pricing (2026-12-16): "
                        "1K=4 / 1.5K=4 / 2K=7 + 1.6/ref PoYo credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(SEEDREAM_55_SIZES),
                    default="1:1",
                    tooltip="Aspect ratio ('auto' is supported for image editing only).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(SEEDREAM_55_RESOLUTIONS),
                    default="2K",
                    tooltip="1K=4, 1.5K=4, 2K=7 PoYo credits (snapshot 2026-12-16).",
                ),
                io.Combo.Input(
                    "background",
                    options=list(IMAGE_BACKGROUNDS),
                    default="auto",
                    tooltip="Background mode ('transparent' requires output_format='png').",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(SEEDREAM_55_FORMATS),
                    default="png",
                    tooltip="png (required for transparent) or jpeg.",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (batch/list supported; max 10 total across "
                        "image_1..image_4, +1.6 credits/image, 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (+1.6 credits).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (+1.6 credits).",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Optional additional reference image (+1.6 credits).",
                ),
                io.Boolean.Input(
                    "enable_safety_checker",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Enable content safety filter (default True).",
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
        prompt: Any = "",
        size: Any = "1:1",
        resolution: Any = "2K",
        background: Any = "auto",
        output_format: Any = "png",
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        enable_safety_checker: Any = True,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "2K"))
        background_val = str(_unwrap_scalar("background", background, "auto"))
        output_format_val = str(_unwrap_scalar("output_format", output_format, "png"))
        safety_val = bool(_unwrap_scalar("enable_safety_checker", enable_safety_checker, True))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(
            image_1, image_2, image_3, image_4, max_count=SEEDREAM_55_MAX_IMAGES
        )
        input_data = validate_seedream_55_params(
            prompt=prompt_val,
            size=size_val,
            resolution=resolution_val,
            background=background_val,
            output_format=output_format_val,
            enable_safety_checker=safety_val,
            image_count=len(ref_frames),
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"seedream55-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=SEEDREAM_55_MODEL,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoQwenImage3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_QwenImage3",
            display_name="PoYo Qwen Image 3",
            category=f"{CATEGORY}/Image",
            description=(
                "Generate or edit images with PoYo Qwen Image 3 / 3 Pro (1K-2K, negative prompt, "
                "seed, prompt_extend, up to 3 references). Ref pricing (2026-12-16): "
                "Standard 1K/2K=4.8; Pro 1K=6.4 / 2K=12 + 0.5 PoYo credits per reference image. "
                "Connected media uploads to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "qwen",
                "qwen image",
                "qwen-image-3",
                "qwen-image-3-pro",
                "text rendering",
                "typography",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(QWEN_IMAGE_3_VARIANTS),
                    default="standard",
                    tooltip="Maps to qwen-image-3 (standard) or qwen-image-3-pro (pro).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (1-5000 chars). Ref pricing (2026-12-16): "
                        "Standard=4.8; Pro 1K=6.4 / 2K=12 + 0.5/ref PoYo credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(QWEN_IMAGE_3_SIZES),
                    default="1:1",
                    tooltip="Output aspect ratio.",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(QWEN_IMAGE_3_RESOLUTIONS),
                    default="1K",
                    tooltip="1K or 2K output resolution.",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(QWEN_IMAGE_3_FORMATS),
                    default="png",
                    tooltip="Output image format (png or jpeg).",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (batch/list supported; max 3 total across "
                        "image_1..image_3, +0.5 credits/image, 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (+0.5 credits).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (+0.5 credits).",
                ),
                io.String.Input(
                    "negative_prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip="Optional negative prompt (<=5000 chars; omitted when blank).",
                ),
                io.Boolean.Input(
                    "prompt_extend",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Let Qwen expand and refine the prompt automatically.",
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=QWEN_IMAGE_3_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Random seed 0..2147483647 (-1 omits seed for random output).",
                ),
                io.Boolean.Input(
                    "enable_safety_checker",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Enable content safety filter (default True).",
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
        variant: Any = "standard",
        prompt: Any = "",
        size: Any = "1:1",
        resolution: Any = "1K",
        output_format: Any = "png",
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        negative_prompt: Any = "",
        prompt_extend: Any = True,
        seed: Any = -1,
        enable_safety_checker: Any = True,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "standard"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1K"))
        output_format_val = str(_unwrap_scalar("output_format", output_format, "png"))
        neg_val = str(_unwrap_scalar("negative_prompt", negative_prompt, ""))
        prompt_extend_val = bool(_unwrap_scalar("prompt_extend", prompt_extend, True))
        raw_seed = _unwrap_scalar("seed", seed, -1)
        seed_val = raw_seed if isinstance(raw_seed, bool) else int(raw_seed)
        safety_val = bool(_unwrap_scalar("enable_safety_checker", enable_safety_checker, True))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(
            image_1, image_2, image_3, max_count=QWEN_IMAGE_3_MAX_IMAGES
        )
        model_id, input_data = validate_qwen_image_3_params(
            variant=variant_val,
            prompt=prompt_val,
            negative_prompt=neg_val,
            size=size_val,
            resolution=resolution_val,
            output_format=output_format_val,
            prompt_extend=prompt_extend_val,
            enable_safety_checker=safety_val,
            seed=seed_val,
            image_count=len(ref_frames),
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"qwen3-ref-{idx}.png", "image/png"))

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


def _get_image_extra_classes() -> list[type[io.ComfyNode]]:
    from .image_nodes_extra import IMAGE_EXTRA_NODE_CLASSES

    return list(IMAGE_EXTRA_NODE_CLASSES)


def _get_video_and_utility_classes() -> list[type[io.ComfyNode]]:
    from .video_nodes import VIDEO_AND_UTILITY_NODE_CLASSES

    return list(VIDEO_AND_UTILITY_NODE_CLASSES)


def _get_video_extra_classes() -> list[type[io.ComfyNode]]:
    from .video_nodes_extra import VIDEO_EXTRA_NODE_CLASSES

    return list(VIDEO_EXTRA_NODE_CLASSES)


def _get_audio_classes() -> list[type[io.ComfyNode]]:
    from .audio_nodes import AUDIO_NODE_CLASSES

    return list(AUDIO_NODE_CLASSES)


def _get_threed_classes() -> list[type[io.ComfyNode]]:
    from .threed_nodes import THREED_NODE_CLASSES

    return list(THREED_NODE_CLASSES)


MODEL_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoNanoBanana3,
    PoYoGptImage26,
    PoYoBriaRmbg3,
    PoYoKling4Image,
    PoYoSeedream55,
    PoYoQwenImage3,
]


def get_all_dedicated_node_classes() -> list[type[io.ComfyNode]]:
    """Return all dedicated V3 node classes without creating module-load cycles."""
    from .catalog_nodes import CATALOG_NODE_CLASSES

    return [
        *MODEL_NODE_CLASSES,
        *_get_image_extra_classes(),
        *_get_video_and_utility_classes(),
        *_get_video_extra_classes(),
        *_get_audio_classes(),
        *_get_threed_classes(),
        *CATALOG_NODE_CLASSES,
    ]
