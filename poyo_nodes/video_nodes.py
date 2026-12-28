from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from comfy_api.v0_0_2 import io, ui

from .client import (
    DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES,
    PoYoClient,
    PoYoError,
    format_recovery_message,
    record_recent_task,
    sanitize_payload,
    sanitize_text,
)
from .media import (
    collect_reference_images,
    create_comfy_video_output,
    extract_file_urls,
    image_frame_to_png,
    save_to_comfy_output,
    upload_media_sequence,
)
from .model_specs import (
    KLING_VIDEO_ASPECT_RATIOS,
    KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT,
    KLING_VIDEO_DURATION_BY_VARIANT,
    KLING_VIDEO_DYNAMIC_RANGES,
    KLING_VIDEO_MAX_REFS_BY_VARIANT,
    KLING_VIDEO_RESOLUTIONS,
    KLING_VIDEO_RESOLUTIONS_BY_VARIANT,
    KLING_VIDEO_VARIANT_TO_MODEL,
    KLING_VIDEO_VARIANTS,
    VEO_31_ASPECT_RATIOS,
    VEO_31_DURATIONS,
    VEO_31_GENERATION_TYPES,
    VEO_31_LITE_RESOLUTIONS,
    VEO_31_RESOLUTIONS,
    VEO_31_VARIANT_TO_MODEL,
    VEO_31_VARIANTS,
)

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


def _unwrap_single_frame(name: str, value: Any) -> Any | None:
    if value is None:
        return None
    frames = collect_reference_images(value, max_count=1000)
    if not frames:
        return None
    if len(frames) > 1:
        raise ValueError(
            f"Input '{name}' received {len(frames)} frames, but accepts at most 1 image frame."
        )
    return frames[0]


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
            from .model_nodes import api

            await api.execution.set_progress(value=progress[0], max_value=progress[1])
        except Exception:
            pass


def _standard_video_outputs() -> list[Any]:
    return [
        io.Video.Output(
            display_name="video",
            tooltip="Native ComfyUI VIDEO output (connect directly to SaveVideo).",
        ),
        io.String.Output(
            display_name="video_url",
            tooltip="Original PoYo result video URL.",
        ),
        io.String.Output(
            display_name="local_path",
            tooltip="Local MP4 file path saved under ComfyUI/output/poyo/.",
        ),
        io.String.Output(
            display_name="task_id",
            tooltip="PoYo task ID for status lookup, recovery, or Kling 4.5 draft upgrade.",
        ),
        io.String.Output(
            display_name="response_json",
            tooltip="Sanitized PoYo status response JSON (credentials and email redacted).",
        ),
    ]


def validate_veo_31_params(
    *,
    variant: str,
    prompt: str,
    duration: str,
    resolution: str,
    aspect_ratio: str,
    sound: bool,
    generation_type: str,
    has_first: bool,
    has_last: bool,
    has_ref3: bool,
) -> tuple[str, dict[str, Any]]:
    if variant not in VEO_31_VARIANTS:
        raise ValueError(
            f"Unsupported Veo 3.1 variant '{variant}'. Expected one of {VEO_31_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError("Veo 3.1 prompt is required and cannot be empty.")
    duration_str = str(duration).strip()
    if duration_str not in VEO_31_DURATIONS:
        raise ValueError(f"Unsupported Veo 3.1 duration '{duration}'. Expected 4, 6, or 8.")
    duration_int = int(duration_str)
    if resolution not in VEO_31_RESOLUTIONS:
        raise ValueError(f"Unsupported Veo 3.1 resolution '{resolution}'.")
    if aspect_ratio not in VEO_31_ASPECT_RATIOS:
        raise ValueError(f"Unsupported Veo 3.1 aspect_ratio '{aspect_ratio}'.")
    if generation_type not in VEO_31_GENERATION_TYPES:
        raise ValueError(f"Unsupported Veo 3.1 generation_type '{generation_type}'.")

    if has_last and not has_first:
        raise ValueError("Connect first_frame before connecting last_frame.")
    if has_ref3 and not (has_first and has_last):
        raise ValueError("Connect first_frame and last_frame before connecting reference_image_3.")

    image_count = int(has_first) + int(has_last) + int(has_ref3)
    is_lite = variant == "lite"

    if is_lite and resolution not in VEO_31_LITE_RESOLUTIONS:
        raise ValueError(
            "Veo 3.1 Lite does not support 4k resolution (use 720p or 1080p, or switch variant)."
        )
    if is_lite and resolution == "1080p" and duration_int != 8:
        raise ValueError("Veo 3.1 Lite at 1080p only supports duration=8.")
    if is_lite and image_count > 2:
        raise ValueError("Veo 3.1 Lite supports at most 2 images (first_frame and last_frame).")
    if is_lite and generation_type == "reference":
        raise ValueError("Veo 3.1 Lite does not support generation_type='reference'.")
    if generation_type == "frame" and image_count != 2:
        raise ValueError(
            "Veo 3.1 generation_type='frame' requires exactly 2 images (first_frame + last_frame)."
        )
    if generation_type == "reference" and image_count != 3:
        raise ValueError(
            "Veo 3.1 generation_type='reference' requires exactly 3 images "
            "(first_frame + last_frame + reference_image_3)."
        )
    if is_lite and image_count == 2 and duration_int != 8:
        raise ValueError("Veo 3.1 Lite first-and-last-frame mode only supports duration=8.")
    if image_count == 3 and duration_int != 8:
        raise ValueError("Veo 3.1 3-image reference mode only supports duration=8.")

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration_int,
        "resolution": resolution,
        "sound": bool(sound),
    }
    if aspect_ratio != "auto":
        payload["aspect_ratio"] = aspect_ratio
    if generation_type != "auto":
        payload["generation_type"] = generation_type
    elif image_count == 3:
        payload["generation_type"] = "reference"

    return VEO_31_VARIANT_TO_MODEL[variant], payload


def validate_kling_video_params(
    *,
    variant: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    dynamic_range: str,
    draft_task_id: str,
    has_first: bool,
    has_last: bool,
    ref_image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in KLING_VIDEO_VARIANTS:
        raise ValueError(
            f"Unsupported Kling Video variant '{variant}'. Expected one of {KLING_VIDEO_VARIANTS}."
        )
    model_id = KLING_VIDEO_VARIANT_TO_MODEL[variant]

    if has_last and not has_first:
        raise ValueError("Connect first_frame before connecting last_frame.")
    frame_count = int(has_first) + int(has_last)

    draft_clean = str(draft_task_id).strip()
    if draft_clean:
        if variant != "4.5-preview":
            raise ValueError(
                "draft_task_id 480p->1080p upgrade is only supported on variant='4.5-preview'."
            )
        if frame_count > 0 or ref_image_count > 0:
            raise ValueError("draft_task_id cannot be combined with connected image inputs.")
        return model_id, {"draft_task_id": draft_clean}

    allowed_res = KLING_VIDEO_RESOLUTIONS_BY_VARIANT[variant]
    if resolution not in allowed_res:
        raise ValueError(
            f"Kling {variant} does not support resolution='{resolution}'. "
            f"Supported: {', '.join(allowed_res)}."
        )

    min_dur, max_dur = KLING_VIDEO_DURATION_BY_VARIANT[variant]
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not min_dur <= duration <= max_dur
    ):
        raise ValueError(
            f"Kling {variant} duration must be an integer between {min_dur} and {max_dur}s "
            f"(got {duration})."
        )

    if dynamic_range not in KLING_VIDEO_DYNAMIC_RANGES:
        raise ValueError(f"Unsupported dynamic_range '{dynamic_range}'.")
    if dynamic_range == "hdr":
        if variant != "4.0" or resolution not in ("1080p", "4k"):
            raise ValueError(
                "dynamic_range='hdr' is only supported on variant='4.0' at 1080p or 4k."
            )

    if variant == "4.0-flash" and has_last:
        raise ValueError("Kling 4.0 Flash supports first_frame only (disconnect last_frame).")
    if variant == "4.5-preview" and frame_count > 0 and ref_image_count > 0:
        raise ValueError(
            "Kling 4.5 Preview cannot combine first_frame/last_frame with reference_images."
        )
    max_refs = KLING_VIDEO_MAX_REFS_BY_VARIANT[variant]
    if ref_image_count > max_refs:
        raise ValueError(
            f"Kling {variant} supports at most {max_refs} reference_images (got {ref_image_count})."
        )

    prompt_clean = str(prompt).strip()
    max_prompt = 52000 if variant == "4.5-preview" else 26000
    if len(prompt_clean) > max_prompt:
        raise ValueError(
            f"Kling {variant} prompt must be at most {max_prompt} characters "
            f"(got {len(prompt_clean)})."
        )
    if not prompt_clean and not (variant == "4.5-preview" and frame_count > 0):
        raise ValueError(f"Kling {variant} requires a non-empty prompt.")

    payload: dict[str, Any] = {
        "duration": duration,
        "resolution": resolution,
    }
    if prompt_clean:
        payload["prompt"] = prompt_clean
    if variant == "4.0":
        payload["dynamic_range"] = dynamic_range

    # Pure image-to-video mode forbids aspect_ratio on all 3 Kling video variants.
    is_pure_i2v = frame_count > 0 and ref_image_count == 0
    if not is_pure_i2v:
        allowed_ar = KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT[variant]
        if aspect_ratio not in allowed_ar:
            raise ValueError(
                f"Kling {variant} does not support aspect_ratio='{aspect_ratio}'. "
                f"Supported: {', '.join(allowed_ar)}."
            )
        payload["aspect_ratio"] = aspect_ratio

    return model_id, payload


async def _run_video_job(
    cls: type[Any],
    *,
    model_id: str,
    input_data: dict[str, Any],
    frame_items: list[tuple[bytes, str, str]],
    ref_items: list[tuple[bytes, str, str]],
    filename: str,
    poll_interval: float,
    timeout: float,
) -> io.NodeOutput:
    node_id = _node_unique_id(cls)
    _check_interrupted()

    client = PoYoClient()
    payload = dict(input_data)
    all_uploads = [*frame_items, *ref_items]

    if all_uploads:
        async def _on_upload_progress(index: int, total: int, file_name: str) -> None:
            await _emit_stage(
                node_id,
                f"Uploading {index}/{total} ({file_name})...",
                progress=(float(index - 1), float(total)),
            )

        urls = await upload_media_sequence(
            client,
            all_uploads,
            on_progress=_on_upload_progress,
            check_interrupted=_check_interrupted,
        )
        await _emit_stage(
            node_id,
            f"Uploaded {len(urls)}/{len(urls)} files.",
            progress=(float(len(urls)), float(len(urls))),
        )
        n_frames = len(frame_items)
        if n_frames > 0:
            payload["image_urls"] = urls[:n_frames]
        if ref_items:
            payload["reference_image_urls"] = urls[n_frames:]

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
        urls = extract_file_urls(result, file_type="video")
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
                    "PoYo task finished without a video file URL",
                    task_id=task_id,
                    status=last_status,
                ),
                task_id=task_id,
            )

        await _emit_stage(node_id, f"Downloading video · task_id={task_id}")
        content = await asyncio.to_thread(
            client.download, result_url, max_bytes=DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES
        )
        await _emit_stage(node_id, f"Saving video · task_id={task_id}")
        local_path = await asyncio.to_thread(save_to_comfy_output, content, result_url, filename)
        video_obj = create_comfy_video_output(local_path)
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

    preview_ui = None
    if hasattr(ui, "PreviewVideo"):
        preview_ui = ui.PreviewVideo(
            [{"filename": Path(local_path).name, "subfolder": "poyo", "type": "output"}]
        )
    if preview_ui is not None:
        return io.NodeOutput(
            video_obj,
            result_url,
            local_path,
            task_id,
            _json(sanitized),
            ui=preview_ui,
        )
    return io.NodeOutput(video_obj, result_url, local_path, task_id, _json(sanitized))


class PoYoVeo31(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Veo31",
            display_name="PoYo Veo 3.1 Video",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate video with Google Veo 3.1 official models on PoYo (Fast / Quality / "
                "Lite; text-to-video, first/last frame, or 3-image reference; native audio). "
                "Ref pricing (2026-12-16) per second with sound: Lite 720p=6 / 1080p=9.6; "
                "Fast 720p/1080p=15 / 4k=35; Quality 720p/1080p=48 / 4k=72 PoYo credits/s. "
                "Connected images are uploaded to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "veo",
                "veo3.1",
                "veo 3.1",
                "google video",
                "image to video",
                "first last frame",
                "i2v",
                "t2v",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(VEO_31_VARIANTS),
                    default="fast",
                    tooltip="Maps to veo3.1-fast-official / quality-official / lite-official.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip="Required video prompt (describe subject, motion, camera, and audio).",
                ),
                io.Combo.Input(
                    "duration",
                    options=list(VEO_31_DURATIONS),
                    default="8",
                    tooltip=(
                        "Duration in seconds (4, 6, or 8; 3-ref and Lite 1080p/2-frame need 8)."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(VEO_31_RESOLUTIONS),
                    default="720p",
                    tooltip="720p, 1080p, or 4k (Lite supports 720p and 1080p only).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(VEO_31_ASPECT_RATIOS),
                    default="auto",
                    tooltip="16:9, 9:16, or auto (auto omits aspect_ratio to use default).",
                ),
                io.Boolean.Input(
                    "sound",
                    default=True,
                    tooltip="Generate synchronized audio track (affects per-second credits).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional start frame (or reference image 1). 72h TTL temporary upload."
                    ),
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional end frame (or reference image 2). Requires first_frame.",
                ),
                io.Image.Input(
                    "reference_image_3",
                    optional=True,
                    tooltip=(
                        "Optional 3rd reference image (Fast/Quality only; requires duration=8)."
                    ),
                ),
                io.Combo.Input(
                    "generation_type",
                    options=list(VEO_31_GENERATION_TYPES),
                    default="auto",
                    optional=True,
                    advanced=True,
                    tooltip="auto (default), frame (2 images), or reference (3 images, non-Lite).",
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional filename under ComfyUI/output/poyo/ (blank uses server name)."
                    ),
                ),
                io.Float.Input(
                    "poll_interval",
                    default=5.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=1200,
                    min=60,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_video_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "fast",
        prompt: Any = "",
        duration: Any = "8",
        resolution: Any = "720p",
        aspect_ratio: Any = "auto",
        sound: Any = True,
        first_frame: Any = None,
        last_frame: Any = None,
        reference_image_3: Any = None,
        generation_type: Any = "auto",
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "fast"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = str(_unwrap_scalar("duration", duration, "8"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "720p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "auto"))
        sound_val = bool(_unwrap_scalar("sound", sound, True))
        gen_type_val = str(_unwrap_scalar("generation_type", generation_type, "auto"))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 1200))

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        frame2 = _unwrap_single_frame("last_frame", last_frame)
        frame3 = _unwrap_single_frame("reference_image_3", reference_image_3)

        model_id, input_data = validate_veo_31_params(
            variant=variant_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            sound=sound_val,
            generation_type=gen_type_val,
            has_first=frame1 is not None,
            has_last=frame2 is not None,
            has_ref3=frame3 is not None,
        )

        frame_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate((frame1, frame2, frame3), start=1):
            if frame is not None:
                png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
                frame_items.append((png_bytes, f"veo31-image-{idx}.png", "image/png"))

        return await _run_video_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            frame_items=frame_items,
            ref_items=[],
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoKlingVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_KlingVideo",
            display_name="PoYo Kling Video (4.5 / 4.0)",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate video with Kling 4.5 Preview, Kling 4.0, or Kling 4.0 Flash on PoYo "
                "(text-to-video, first/last frame, multi-reference, HDR, and 4.5 480p->1080p "
                "draft upgrade via draft_task_id). Ref pricing (2026-12-16): 4.5 Preview "
                "480p=8.8 / 1080p=35.4; 4.0 720p=28.5 / 1080p=42.5 / 4k=99; 4.0 Flash "
                "720p=18.8 PoYo credits/s. Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "kling",
                "kling 4.5",
                "kling 4.0",
                "kling video",
                "image to video",
                "draft upgrade",
                "hdr video",
                "i2v",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(KLING_VIDEO_VARIANTS),
                    default="4.5-preview",
                    tooltip="Maps to kling-4.5-preview, kling-4.0, or kling-4.0-flash.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Video prompt (required except Kling 4.5 image-to-video or draft_task_id; "
                        "use @Image1..@Image9 in 4.5 reference-to-video)."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=5,
                    min=3,
                    max=45,
                    step=1,
                    tooltip="Duration in seconds (4.5-preview: 3-45, 4.0: 3-30, 4.0-flash: 3-20).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(KLING_VIDEO_RESOLUTIONS),
                    default="1080p",
                    tooltip="4.5-preview: 480p/1080p; 4.0: 720p/1080p/4k; 4.0-flash: 720p.",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(KLING_VIDEO_ASPECT_RATIOS),
                    default="auto",
                    tooltip=(
                        "Used in text/reference-to-video (omitted automatically in pure "
                        "image-to-video). 4:3 and 3:4 are 4.5-preview only."
                    ),
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip="Optional start frame (72h TTL temporary upload).",
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip=(
                        "Optional end frame (4.5-preview and 4.0 only; requires first_frame)."
                    ),
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional reference images (batch or list; max 9 on 4.5-preview "
                        "separate from frames, max 10 on 4.0 & 4.0-flash)."
                    ),
                ),
                io.Combo.Input(
                    "dynamic_range",
                    options=list(KLING_VIDEO_DYNAMIC_RANGES),
                    default="sdr",
                    optional=True,
                    advanced=True,
                    tooltip="sdr or hdr (hdr is supported on variant='4.0' at 1080p/4k only).",
                ),
                io.String.Input(
                    "draft_task_id",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Kling 4.5 Preview only: paste a completed 480p draft task_id (within "
                        "7 days) to upgrade in-place to 1080p (leave images disconnected)."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=5.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=1200,
                    min=60,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_video_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "4.5-preview",
        prompt: Any = "",
        duration: Any = 5,
        resolution: Any = "1080p",
        aspect_ratio: Any = "auto",
        first_frame: Any = None,
        last_frame: Any = None,
        reference_images: Any = None,
        dynamic_range: Any = "sdr",
        draft_task_id: Any = "",
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "4.5-preview"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        raw_duration = _unwrap_scalar("duration", duration, 5)
        duration_val = raw_duration if isinstance(raw_duration, bool) else int(raw_duration)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1080p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "auto"))
        dynamic_range_val = str(_unwrap_scalar("dynamic_range", dynamic_range, "sdr"))
        draft_task_id_val = str(_unwrap_scalar("draft_task_id", draft_task_id, ""))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 1200))

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        frame2 = _unwrap_single_frame("last_frame", last_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_kling_video_params(
            variant=variant_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            dynamic_range=dynamic_range_val,
            draft_task_id=draft_task_id_val,
            has_first=frame1 is not None,
            has_last=frame2 is not None,
            ref_image_count=len(ref_frames),
        )

        frame_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate((frame1, frame2), start=1):
            if frame is not None:
                png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
                if model_id == "kling-4.5-preview" and len(png_bytes) > 30_000_000:
                    raise ValueError("Kling 4.5 Preview images must be at most 30 MB each.")
                frame_items.append((png_bytes, f"kling-frame-{idx}.png", "image/png"))

        ref_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            if model_id == "kling-4.5-preview" and len(png_bytes) > 30_000_000:
                raise ValueError("Kling 4.5 Preview images must be at most 30 MB each.")
            ref_items.append((png_bytes, f"kling-ref-{idx}.png", "image/png"))

        return await _run_video_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            frame_items=frame_items,
            ref_items=ref_items,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoAccountBalance(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_AccountBalance",
            display_name="PoYo Account Balance",
            category=f"{CATEGORY}/Account",
            description=(
                "Check remaining PoYo credits from GET /api/user/balance (free, read-only). "
                "Sensitive fields such as email and API keys are stripped from outputs."
            ),
            search_aliases=["balance", "credits", "account", "quota", "poyo balance"],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=False,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.String.Input(
                    "refresh_trigger",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional dummy wire to chain after a generation node; balance is always "
                        "fetched fresh on each run."
                    ),
                ),
            ],
            outputs=[
                io.Float.Output(
                    display_name="credits",
                    tooltip="Remaining PoYo credits as a float.",
                ),
                io.String.Output(
                    display_name="credits_text",
                    tooltip="Formatted remaining PoYo credits string.",
                ),
                io.String.Output(
                    display_name="response_json",
                    tooltip="Sanitized account response JSON (email and secrets stripped).",
                ),
            ],
        )

    @classmethod
    async def execute(cls, refresh_trigger: str = "") -> io.NodeOutput:
        del refresh_trigger
        node_id = _node_unique_id(cls)
        client = PoYoClient()
        raw = await asyncio.to_thread(client.account)
        sanitized = sanitize_payload(raw, api_key=client.config.api_key)

        credits_val: float = 0.0
        for key in ("credits_amount", "balance", "credits"):
            if key in raw and raw[key] is not None:
                credits_val = float(raw[key])
                break
        credits_text = f"{credits_val:.2f}"
        await _emit_stage(node_id, f"Balance: {credits_text} PoYo credits")
        return io.NodeOutput(credits_val, credits_text, _json(sanitized))


VIDEO_AND_UTILITY_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoVeo31,
    PoYoKlingVideo,
    PoYoAccountBalance,
]
