from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlsplit

from comfy_api.v0_0_2 import io

from . import video_nodes as _vn
from .media import (
    collect_reference_images,
    image_frame_to_png,
    upload_media_sequence,
)
from .video_nodes import (
    _check_interrupted,
    _emit_stage,
    _node_unique_id,
    _run_video_job,
    _standard_video_outputs,
    _unwrap_scalar,
    _unwrap_single_frame,
)
from .video_specs_extra import (
    FLUX_31_ASPECT_RATIOS,
    FLUX_31_DURATION_RANGE,
    FLUX_31_FAST_T2V_MODEL,
    FLUX_31_I2V_MODEL,
    FLUX_31_R2V_MAX_REFS,
    FLUX_31_R2V_MODEL,
    FLUX_31_RESOLUTIONS,
    FLUX_31_T2V_MODEL,
    FLUX_31_VARIANTS,
    GROK_VIDEO_15_ASPECT_RATIOS,
    GROK_VIDEO_15_DURATION_RANGE,
    GROK_VIDEO_15_MAX_REF_IMAGES,
    GROK_VIDEO_15_MODEL,
    GROK_VIDEO_15_PROMPT_MAX,
    GROK_VIDEO_15_REF_RESOLUTIONS,
    GROK_VIDEO_15_RESOLUTIONS,
    HAILUO_03_ASPECT_RATIOS,
    HAILUO_03_DURATION_RANGE,
    HAILUO_03_MAX_REF_AUDIOS,
    HAILUO_03_MAX_REF_IMAGES,
    HAILUO_03_MAX_REF_VIDEOS,
    HAILUO_03_PROMPT_MAX,
    HAILUO_03_RESOLUTIONS,
    HAILUO_23_DURATIONS,
    HAILUO_23_PROMPT_MAX,
    HAILUO_23_RESOLUTIONS,
    HAILUO_VIDEO_RESOLUTIONS,
    HAILUO_VIDEO_VARIANT_TO_MODEL,
    HAILUO_VIDEO_VARIANTS,
    RUNWAY_GEN45_ASPECT_RATIOS,
    RUNWAY_GEN45_DURATIONS,
    RUNWAY_GEN45_MODEL,
    RUNWAY_GEN45_PROMPT_MAX,
    RUNWAY_GEN45_SEED_MAX,
    SEEDANCE_25_ASPECT_RATIOS,
    SEEDANCE_25_DURATION_RANGE,
    SEEDANCE_25_MAX_REF_AUDIOS_BY_VARIANT,
    SEEDANCE_25_MAX_REF_IMAGES_BY_VARIANT,
    SEEDANCE_25_MAX_REF_VIDEOS_BY_VARIANT,
    SEEDANCE_25_RESOLUTIONS,
    SEEDANCE_25_RESOLUTIONS_BY_VARIANT,
    SEEDANCE_25_STANDARD_MAX_TOTAL_REFS,
    SEEDANCE_25_VARIANT_TO_MODEL,
    SEEDANCE_25_VARIANTS,
    WAN_30_ASPECT_RATIOS,
    WAN_30_DURATION_RANGE,
    WAN_30_MAX_REF_AUDIOS,
    WAN_30_MAX_REF_IMAGES,
    WAN_30_MAX_REF_VIDEOS,
    WAN_30_MODELS_BY_TIER_AND_MODE,
    WAN_30_PROMPT_MAX,
    WAN_30_RESOLUTIONS,
    WAN_30_SEED_MAX,
    WAN_30_TIERS,
)

CATEGORY = "PoYo AI"


def _unwrap_int(name: str, value: Any, default: int) -> int:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        raise ValueError(f"Input '{name}' must be an integer, not a boolean.")
    if isinstance(raw, float):
        raise ValueError(f"Input '{name}' must be an integer (got float {raw!r}).")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError as exc:
            raise ValueError(f"Input '{name}' must be an integer (got {raw!r}).") from exc
    raise ValueError(f"Input '{name}' must be an integer (got {raw!r}).")


def _unwrap_bool(name: str, value: Any, default: bool) -> bool:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Input '{name}' must be a boolean (got {raw!r}).")


def _parse_url_lines(value: str, *, field_name: str, max_count: int) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    urls: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(ch.isspace() for ch in line):
            raise ValueError(
                f"{field_name} entries must be valid HTTP(S) URLs (one per line, no spaces)."
            )
        try:
            parsed = urlsplit(line)
            valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"{field_name} contains an invalid HTTP(S) URL: {line!r}.")
        urls.append(line)
    if len(urls) > max_count:
        raise ValueError(f"{field_name} supports at most {max_count} URLs (got {len(urls)}).")
    return urls


async def _encode_frames(frames: list[Any], prefix: str) -> list[tuple[bytes, str, str]]:
    items: list[tuple[bytes, str, str]] = []
    for idx, frame in enumerate(frames, start=1):
        png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
        items.append((png_bytes, f"{prefix}-{idx}.png", "image/png"))
    return items


async def _upload_single_field_image(
    cls: type[Any],
    *,
    frame_bytes: bytes,
    file_name: str,
) -> str:
    """Upload a single frame via PoYoClient for models using a custom string URL key."""
    node_id = _node_unique_id(cls)
    _check_interrupted()
    client = _vn.PoYoClient()

    async def _on_upload_progress(index: int, total: int, name: str) -> None:
        await _emit_stage(
            node_id,
            f"Uploading {index}/{total} ({name})...",
            progress=(float(index - 1), float(total)),
        )

    urls = await upload_media_sequence(
        client,
        [(frame_bytes, file_name, "image/png")],
        on_progress=_on_upload_progress,
        check_interrupted=_check_interrupted,
    )
    await _emit_stage(
        node_id,
        f"Uploaded {len(urls)}/{len(urls)} files.",
        progress=(float(len(urls)), float(len(urls))),
    )
    return urls[0]


def validate_seedance_25_params(
    *,
    variant: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    generate_audio: bool,
    has_first: bool,
    has_last: bool,
    ref_image_count: int,
    reference_video_url: str = "",
    reference_audio_url: str = "",
) -> tuple[str, dict[str, Any]]:
    if variant not in SEEDANCE_25_VARIANTS:
        raise ValueError(
            f"Unsupported Seedance 2.5 variant '{variant}'. Expected one of {SEEDANCE_25_VARIANTS}."
        )
    model_id = SEEDANCE_25_VARIANT_TO_MODEL[variant]

    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError("Seedance 2.5 prompt is required and cannot be empty.")

    min_dur, max_dur = SEEDANCE_25_DURATION_RANGE
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not min_dur <= duration <= max_dur
    ):
        raise ValueError(
            f"Seedance 2.5 duration must be an integer between {min_dur} and {max_dur}s "
            f"(got {duration})."
        )

    allowed_res = SEEDANCE_25_RESOLUTIONS_BY_VARIANT[variant]
    if resolution not in allowed_res:
        raise ValueError(
            f"Seedance 2.5 {variant} does not support resolution='{resolution}'. "
            f"Supported: {', '.join(allowed_res)}."
        )

    if aspect_ratio not in SEEDANCE_25_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported Seedance 2.5 aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(SEEDANCE_25_ASPECT_RATIOS)}."
        )

    if has_last and not has_first:
        raise ValueError("Connect first_frame before connecting last_frame.")

    max_ref_images = SEEDANCE_25_MAX_REF_IMAGES_BY_VARIANT[variant]
    if ref_image_count > max_ref_images:
        raise ValueError(
            f"Seedance 2.5 {variant} supports at most {max_ref_images} reference_images "
            f"(got {ref_image_count})."
        )

    ref_video_urls = _parse_url_lines(
        reference_video_url,
        field_name="reference_video_url",
        max_count=SEEDANCE_25_MAX_REF_VIDEOS_BY_VARIANT[variant],
    )
    ref_audio_urls = _parse_url_lines(
        reference_audio_url,
        field_name="reference_audio_url",
        max_count=SEEDANCE_25_MAX_REF_AUDIOS_BY_VARIANT[variant],
    )

    has_frames = has_first or has_last
    has_refs = ref_image_count > 0 or bool(ref_video_urls) or bool(ref_audio_urls)
    if has_frames and has_refs:
        raise ValueError(
            "Seedance 2.5 cannot combine first_frame/last_frame with reference_images, "
            "reference_video_url, or reference_audio_url."
        )
    if ref_audio_urls and not (ref_image_count > 0 or ref_video_urls):
        raise ValueError(
            "Seedance 2.5 reference_audio_url requires at least one reference_images input "
            "or reference_video_url."
        )
    if variant == "standard":
        total_refs = ref_image_count + len(ref_video_urls) + len(ref_audio_urls)
        if total_refs > SEEDANCE_25_STANDARD_MAX_TOTAL_REFS:
            raise ValueError(
                f"Seedance 2.5 standard supports at most {SEEDANCE_25_STANDARD_MAX_TOTAL_REFS} "
                f"total reference files (got {total_refs})."
            )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration,
        "resolution": resolution,
        "generate_audio": bool(generate_audio),
    }
    # Backend rejects non-auto aspect_ratio when image_urls is present; omit in I2V so
    # output follows first_frame automatically without breaking existing widget settings.
    if not has_frames:
        payload["aspect_ratio"] = aspect_ratio
    if ref_video_urls:
        payload["reference_video_urls"] = ref_video_urls
    if ref_audio_urls:
        payload["reference_audio_urls"] = ref_audio_urls

    return model_id, payload


def validate_flux_31_video_params(
    *,
    variant: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    has_first: bool,
    ref_image_count: int,
    reference_video_url: str = "",
    reference_audio_url: str = "",
) -> tuple[str, dict[str, Any]]:
    if variant not in FLUX_31_VARIANTS:
        raise ValueError(
            f"Unsupported FLUX 3.1 Video variant '{variant}'. Expected one of {FLUX_31_VARIANTS}."
        )

    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError("FLUX 3.1 Video prompt is required and cannot be empty.")

    min_dur, max_dur = FLUX_31_DURATION_RANGE
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not min_dur <= duration <= max_dur
    ):
        raise ValueError(
            f"FLUX 3.1 Video duration must be an integer between {min_dur} and {max_dur}s "
            f"(got {duration})."
        )

    if resolution not in FLUX_31_RESOLUTIONS:
        raise ValueError(
            f"Unsupported FLUX 3.1 Video resolution '{resolution}'. "
            f"Supported: {', '.join(FLUX_31_RESOLUTIONS)}."
        )

    if aspect_ratio not in FLUX_31_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported FLUX 3.1 Video aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(FLUX_31_ASPECT_RATIOS)}."
        )

    has_raw_ref_urls = bool(str(reference_video_url or "").strip()) or bool(
        str(reference_audio_url or "").strip()
    )
    if variant == "3.1-fast":
        if has_first or ref_image_count > 0 or has_raw_ref_urls:
            raise ValueError(
                "FLUX 3.1 Fast (flux-3.1-fast/text-to-video) is text-to-video only; "
                "disconnect image/reference inputs or switch variant to '3.1'."
            )
        model_id = FLUX_31_FAST_T2V_MODEL
        ref_video_urls: list[str] = []
        ref_audio_urls: list[str] = []
    else:
        ref_video_urls = _parse_url_lines(
            reference_video_url,
            field_name="reference_video_url",
            max_count=FLUX_31_R2V_MAX_REFS,
        )
        ref_audio_urls = _parse_url_lines(
            reference_audio_url,
            field_name="reference_audio_url",
            max_count=FLUX_31_R2V_MAX_REFS,
        )
        has_refs = ref_image_count > 0 or bool(ref_video_urls) or bool(ref_audio_urls)
        if has_first and has_refs:
            raise ValueError(
                "FLUX 3.1 cannot combine first_frame (image-to-video) with reference inputs "
                "(reference-to-video). Connect one mode at a time."
            )
        if has_refs:
            total_refs = ref_image_count + len(ref_video_urls) + len(ref_audio_urls)
            if total_refs > FLUX_31_R2V_MAX_REFS:
                raise ValueError(
                    f"FLUX 3.1 reference-to-video supports at most {FLUX_31_R2V_MAX_REFS} "
                    "combined references across reference_images, reference_video_url, and "
                    f"reference_audio_url (got {total_refs})."
                )
            model_id = FLUX_31_R2V_MODEL
        elif has_first:
            model_id = FLUX_31_I2V_MODEL
        else:
            model_id = FLUX_31_T2V_MODEL

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
    }
    if ref_video_urls:
        payload["reference_video_urls"] = ref_video_urls
    if ref_audio_urls:
        payload["reference_audio_urls"] = ref_audio_urls

    return model_id, payload


def validate_wan_30_video_params(
    *,
    tier: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    audio: bool,
    seed: int,
    enable_safety_checker: bool,
    has_first: bool,
    has_last: bool,
    ref_image_count: int,
    reference_video_url: str = "",
    reference_audio_url: str = "",
) -> tuple[str, dict[str, Any]]:
    if tier not in WAN_30_TIERS:
        raise ValueError(f"Unsupported Wan 3.0 tier '{tier}'. Expected one of {WAN_30_TIERS}.")

    min_dur, max_dur = WAN_30_DURATION_RANGE
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not min_dur <= duration <= max_dur
    ):
        raise ValueError(
            f"Wan 3.0 duration must be an integer between {min_dur} and {max_dur}s "
            f"(got {duration})."
        )

    if resolution not in WAN_30_RESOLUTIONS:
        raise ValueError(
            f"Unsupported Wan 3.0 resolution '{resolution}'. "
            f"Supported: {', '.join(WAN_30_RESOLUTIONS)}."
        )

    if aspect_ratio not in WAN_30_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported Wan 3.0 aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(WAN_30_ASPECT_RATIOS)}."
        )

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < -1 or seed > WAN_30_SEED_MAX:
        raise ValueError(f"Wan 3.0 seed must be -1 (random) or 0..{WAN_30_SEED_MAX} (got {seed}).")

    if has_last and not has_first:
        raise ValueError("Connect first_frame before connecting last_frame.")

    if ref_image_count > WAN_30_MAX_REF_IMAGES:
        raise ValueError(
            f"Wan 3.0 supports at most {WAN_30_MAX_REF_IMAGES} reference_images "
            f"(got {ref_image_count})."
        )

    ref_video_urls = _parse_url_lines(
        reference_video_url,
        field_name="reference_video_url",
        max_count=WAN_30_MAX_REF_VIDEOS,
    )
    ref_audio_urls = _parse_url_lines(
        reference_audio_url,
        field_name="reference_audio_url",
        max_count=WAN_30_MAX_REF_AUDIOS,
    )

    has_frames = has_first or has_last
    has_refs = ref_image_count > 0 or bool(ref_video_urls) or bool(ref_audio_urls)
    if has_frames and has_refs:
        raise ValueError(
            "Wan 3.0 cannot combine first_frame/last_frame with reference_images, "
            "reference_video_url, or reference_audio_url."
        )

    if has_refs:
        mode = "reference-to-video"
    elif has_frames:
        mode = "image-to-video"
    else:
        mode = "text-to-video"

    prompt_clean = str(prompt).strip()
    if len(prompt_clean) > WAN_30_PROMPT_MAX:
        raise ValueError(
            f"Wan 3.0 prompt must be at most {WAN_30_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )
    if mode != "image-to-video" and not prompt_clean:
        raise ValueError(f"Wan 3.0 {mode} requires a non-empty prompt.")

    model_id = WAN_30_MODELS_BY_TIER_AND_MODE[(tier, mode)]
    payload: dict[str, Any] = {
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "audio": bool(audio),
        "enable_safety_checker": bool(enable_safety_checker),
    }
    if prompt_clean:
        payload["prompt"] = prompt_clean
    if seed >= 0:
        payload["seed"] = seed
    if ref_video_urls:
        payload["reference_video_urls"] = ref_video_urls
    if ref_audio_urls:
        payload["reference_audio_urls"] = ref_audio_urls

    return model_id, payload


def validate_hailuo_video_params(
    *,
    variant: str,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    prompt_optimizer: bool,
    has_first: bool,
    has_last: bool,
    ref_image_count: int,
    reference_video_url: str = "",
    reference_audio_url: str = "",
) -> tuple[str, dict[str, Any]]:
    if variant not in HAILUO_VIDEO_VARIANTS:
        raise ValueError(
            f"Unsupported Hailuo variant '{variant}'. Expected one of {HAILUO_VIDEO_VARIANTS}."
        )
    model_id = HAILUO_VIDEO_VARIANT_TO_MODEL[variant]
    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError(f"Hailuo {variant} prompt is required and cannot be empty.")

    if isinstance(duration, bool) or not isinstance(duration, int):
        raise ValueError(f"Hailuo {variant} duration must be an integer (got {duration}).")

    if variant == "2.3":
        if len(prompt_clean) > HAILUO_23_PROMPT_MAX:
            raise ValueError(
                f"Hailuo 2.3 prompt must be at most {HAILUO_23_PROMPT_MAX} characters "
                f"(got {len(prompt_clean)})."
            )
        if resolution not in HAILUO_23_RESOLUTIONS:
            raise ValueError(
                f"Hailuo 2.3 does not support resolution='{resolution}'. "
                f"Supported: {', '.join(HAILUO_23_RESOLUTIONS)}."
            )
        if duration not in HAILUO_23_DURATIONS:
            raise ValueError(
                f"Hailuo 2.3 duration must be 6 or 10 seconds (got {duration})."
            )
        if resolution == "1080p" and duration != 6:
            raise ValueError(
                "Hailuo 2.3 at 1080p only supports duration=6 (use 768p for duration=10)."
            )
        if has_last:
            raise ValueError(
                "Hailuo 2.3 supports first_frame only (disconnect last_frame or switch variant "
                "to '03')."
            )
        if (
            ref_image_count > 0
            or str(reference_video_url or "").strip()
            or str(reference_audio_url or "").strip()
        ):
            raise ValueError(
                "Hailuo 2.3 does not support reference inputs (disconnect references or switch "
                "variant to '03')."
            )
        return model_id, {
            "prompt": prompt_clean,
            "duration": duration,
            "resolution": resolution,
            "prompt_optimizer": bool(prompt_optimizer),
        }

    # variant == "03"
    if len(prompt_clean) > HAILUO_03_PROMPT_MAX:
        raise ValueError(
            f"Hailuo 03 prompt must be at most {HAILUO_03_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )
    min_dur, max_dur = HAILUO_03_DURATION_RANGE
    if not min_dur <= duration <= max_dur:
        raise ValueError(
            f"Hailuo 03 duration must be between {min_dur} and {max_dur}s (got {duration})."
        )
    if resolution not in HAILUO_03_RESOLUTIONS:
        raise ValueError(
            f"Hailuo 03 does not support resolution='{resolution}'. "
            f"Supported: {', '.join(HAILUO_03_RESOLUTIONS)}."
        )
    if aspect_ratio not in HAILUO_03_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported Hailuo 03 aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(HAILUO_03_ASPECT_RATIOS)}."
        )
    if has_last and not has_first:
        raise ValueError("Connect first_frame before connecting last_frame.")
    if ref_image_count > HAILUO_03_MAX_REF_IMAGES:
        raise ValueError(
            f"Hailuo 03 supports at most {HAILUO_03_MAX_REF_IMAGES} reference_images "
            f"(got {ref_image_count})."
        )

    ref_video_urls = _parse_url_lines(
        reference_video_url,
        field_name="reference_video_url",
        max_count=HAILUO_03_MAX_REF_VIDEOS,
    )
    ref_audio_urls = _parse_url_lines(
        reference_audio_url,
        field_name="reference_audio_url",
        max_count=HAILUO_03_MAX_REF_AUDIOS,
    )

    has_frames = has_first or has_last
    has_refs = ref_image_count > 0 or bool(ref_video_urls) or bool(ref_audio_urls)
    if has_frames and has_refs:
        raise ValueError(
            "Hailuo 03 cannot combine first_frame/last_frame with reference_images, "
            "reference_video_url, or reference_audio_url."
        )
    if ref_audio_urls and not (ref_image_count > 0 or ref_video_urls):
        raise ValueError(
            "Hailuo 03 reference_audio_url requires at least one reference_images input "
            "or reference_video_url."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration,
        "resolution": resolution,
    }
    # Backend forbids aspect_ratio in Hailuo 03 image-to-video mode.
    if not has_frames:
        payload["aspect_ratio"] = aspect_ratio
    if ref_video_urls:
        payload["reference_video_urls"] = ref_video_urls
    if ref_audio_urls:
        payload["reference_audio_urls"] = ref_audio_urls

    return model_id, payload


def validate_grok_video_params(
    *,
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    has_first: bool,
    ref_image_count: int,
) -> tuple[str, dict[str, Any]]:
    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError("Grok Imagine Video 1.5 prompt is required and cannot be empty.")
    if len(prompt_clean) > GROK_VIDEO_15_PROMPT_MAX:
        raise ValueError(
            f"Grok Imagine Video 1.5 prompt must be at most {GROK_VIDEO_15_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )

    min_dur, max_dur = GROK_VIDEO_15_DURATION_RANGE
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or not min_dur <= duration <= max_dur
    ):
        raise ValueError(
            f"Grok Imagine Video 1.5 duration must be an integer between {min_dur} and {max_dur}s "
            f"(got {duration})."
        )

    if resolution not in GROK_VIDEO_15_RESOLUTIONS:
        raise ValueError(
            f"Unsupported Grok Imagine Video 1.5 resolution '{resolution}'. "
            f"Supported: {', '.join(GROK_VIDEO_15_RESOLUTIONS)}."
        )

    if aspect_ratio not in GROK_VIDEO_15_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported Grok Imagine Video 1.5 aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(GROK_VIDEO_15_ASPECT_RATIOS)}."
        )

    if has_first and ref_image_count > 0:
        raise ValueError(
            "Grok Imagine Video 1.5 cannot combine first_frame and reference_images. "
            "Connect one mode at a time."
        )
    if ref_image_count > GROK_VIDEO_15_MAX_REF_IMAGES:
        raise ValueError(
            f"Grok Imagine Video 1.5 supports at most {GROK_VIDEO_15_MAX_REF_IMAGES} "
            f"reference_images (got {ref_image_count})."
        )
    if ref_image_count > 0 and resolution not in GROK_VIDEO_15_REF_RESOLUTIONS:
        raise ValueError(
            "Grok Imagine Video 1.5 reference-to-video supports 480p and 720p only "
            f"(got resolution='{resolution}')."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration,
        "resolution": resolution,
    }
    # Backend forbids aspect_ratio in Grok Imagine Video 1.5 image-to-video mode.
    if not has_first:
        payload["aspect_ratio"] = aspect_ratio

    return GROK_VIDEO_15_MODEL, payload


def validate_runway_gen45_params(
    *,
    prompt: str,
    duration: str | int,
    aspect_ratio: str,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError("Runway Gen-4.5 prompt is required and cannot be empty.")
    if len(prompt_clean) > RUNWAY_GEN45_PROMPT_MAX:
        raise ValueError(
            f"Runway Gen-4.5 prompt must be at most {RUNWAY_GEN45_PROMPT_MAX} characters "
            f"(got {len(prompt_clean)})."
        )

    if isinstance(duration, bool):
        raise ValueError("Runway Gen-4.5 duration must be 5 or 10 seconds.")
    duration_str = str(duration).strip()
    if duration_str not in RUNWAY_GEN45_DURATIONS:
        raise ValueError(
            f"Unsupported Runway Gen-4.5 duration '{duration}'. Expected 5 or 10 seconds."
        )
    duration_int = int(duration_str)

    if aspect_ratio not in RUNWAY_GEN45_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported Runway Gen-4.5 aspect_ratio '{aspect_ratio}'. "
            f"Supported: {', '.join(RUNWAY_GEN45_ASPECT_RATIOS)}."
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < -1
        or seed > RUNWAY_GEN45_SEED_MAX
    ):
        raise ValueError(
            f"Runway Gen-4.5 seed must be -1 (random) or 0..{RUNWAY_GEN45_SEED_MAX} (got {seed})."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "duration": duration_int,
        "aspect_ratio": aspect_ratio,
    }
    if seed >= 0:
        payload["seed"] = seed

    return RUNWAY_GEN45_MODEL, payload


class PoYoSeedance25(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Seedance25",
            display_name="PoYo Seedance 2.5",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate 4-30s video with ByteDance Seedance 2.5 (standard or flash) on PoYo "
                "from text, first/last frames, or multimodal references with synchronized audio. "
                "Ref pricing (2026-12-16) credits/s without ref video (with ref video): "
                "standard 480p=28 (17) / 720p=63 (38) / 1080p=114 (68.5) / 4k=251 (155); "
                "flash 480p=18.5 (11.5) / 720p=41 (25.5). "
                "Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "seedance",
                "seedance 2.5",
                "seedance-2.5",
                "seedance flash",
                "bytedance video",
                "image to video",
                "reference to video",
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
                    options=list(SEEDANCE_25_VARIANTS),
                    default="standard",
                    tooltip="Maps to seedance-2.5 (standard) or seedance-2.5-flash (flash).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required video prompt (reference media in order as @Image1, @Video1, "
                        "@Audio1)."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=5,
                    min=SEEDANCE_25_DURATION_RANGE[0],
                    max=SEEDANCE_25_DURATION_RANGE[1],
                    step=1,
                    tooltip="Output duration in seconds (4-30).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(SEEDANCE_25_RESOLUTIONS),
                    default="720p",
                    tooltip="standard: 480p/720p/1080p/4k; flash: 480p/720p only.",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(SEEDANCE_25_ASPECT_RATIOS),
                    default="auto",
                    tooltip=(
                        "Used in text/reference mode (omitted automatically in first/last-frame "
                        "image-to-video mode so output follows first_frame)."
                    ),
                ),
                io.Boolean.Input(
                    "generate_audio",
                    default=True,
                    tooltip="Generate synchronized audio with the video (default True).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional start frame (cannot combine with references; 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional end frame (requires first_frame; cannot combine with refs).",
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional reference images (batch/list; standard max 30, flash max 10; "
                        "cannot combine with first_frame/last_frame)."
                    ),
                ),
                io.String.Input(
                    "reference_video_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional HTTP(S) reference video URL(s), one per line (standard max 10, "
                        "flash max 5; adds ref video seconds to billing)."
                    ),
                ),
                io.String.Input(
                    "reference_audio_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional HTTP(S) reference audio URL(s), one per line (standard max 10, "
                        "flash max 5; requires reference_images or reference_video_url)."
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
        variant: Any = "standard",
        prompt: Any = "",
        duration: Any = 5,
        resolution: Any = "720p",
        aspect_ratio: Any = "auto",
        generate_audio: Any = True,
        first_frame: Any = None,
        last_frame: Any = None,
        reference_images: Any = None,
        reference_video_url: Any = "",
        reference_audio_url: Any = "",
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "standard"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_int("duration", duration, 5)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "720p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "auto"))
        gen_audio_val = _unwrap_bool("generate_audio", generate_audio, True)
        ref_video_val = str(_unwrap_scalar("reference_video_url", reference_video_url, ""))
        ref_audio_val = str(_unwrap_scalar("reference_audio_url", reference_audio_url, ""))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        frame2 = _unwrap_single_frame("last_frame", last_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_seedance_25_params(
            variant=variant_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            generate_audio=gen_audio_val,
            has_first=frame1 is not None,
            has_last=frame2 is not None,
            ref_image_count=len(ref_frames),
            reference_video_url=ref_video_val,
            reference_audio_url=ref_audio_val,
        )

        frames_to_upload = [f for f in (frame1, frame2) if f is not None]
        frame_items = await _encode_frames(frames_to_upload, "seedance25-frame")
        ref_items = await _encode_frames(ref_frames, "seedance25-ref")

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


class PoYoFlux3Video(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Flux3Video",
            display_name="PoYo FLUX 3.1 Video",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate 5-20s video with synchronized audio using FLUX 3.1 on PoYo. "
                "Variant '3.1' auto-routes text-to-video, image-to-video (first_frame), or "
                "reference-to-video (up to 8 combined image/video/audio refs); '3.1-fast' is "
                "text-to-video only. Ref pricing (2026-12-16) credits/s: 3.1 T2V/I2V 720p=24 / "
                "1080p=44; 3.1 R2V 720p=26 / 1080p=46; 3.1 Fast 720p=20 / 1080p=40. "
                "Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "flux",
                "flux 3.1",
                "flux video",
                "flux-3.1",
                "bfl video",
                "image to video",
                "reference to video",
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
                    options=list(FLUX_31_VARIANTS),
                    default="3.1",
                    tooltip="3.1 (auto T2V/I2V/R2V) or 3.1-fast (text-to-video only).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt describing motion, camera, dialogue, and ambient audio."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=5,
                    min=FLUX_31_DURATION_RANGE[0],
                    max=FLUX_31_DURATION_RANGE[1],
                    step=1,
                    tooltip="Output video duration in seconds (5-20).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(FLUX_31_RESOLUTIONS),
                    default="720p",
                    tooltip="Output resolution tier (720p or 1080p).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(FLUX_31_ASPECT_RATIOS),
                    default="auto",
                    tooltip="Output aspect ratio (auto lets FLUX 3.1 choose).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional starting frame for flux-3.1/image-to-video (variant='3.1' only; "
                        "cannot combine with references; 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional reference images (batch/list, max 8 combined with ref video/"
                        "audio) for flux-3.1/reference-to-video (variant='3.1' only)."
                    ),
                ),
                io.String.Input(
                    "reference_video_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional HTTP(S) reference MP4 URL(s), one per line (variant='3.1' only; "
                        "counts toward 8 total references)."
                    ),
                ),
                io.String.Input(
                    "reference_audio_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional HTTP(S) reference audio URL(s), one per line (variant='3.1' "
                        "only; counts toward 8 total references)."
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
        variant: Any = "3.1",
        prompt: Any = "",
        duration: Any = 5,
        resolution: Any = "720p",
        aspect_ratio: Any = "auto",
        first_frame: Any = None,
        reference_images: Any = None,
        reference_video_url: Any = "",
        reference_audio_url: Any = "",
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "3.1"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_int("duration", duration, 5)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "720p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "auto"))
        ref_video_val = str(_unwrap_scalar("reference_video_url", reference_video_url, ""))
        ref_audio_val = str(_unwrap_scalar("reference_audio_url", reference_audio_url, ""))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_flux_31_video_params(
            variant=variant_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            has_first=frame1 is not None,
            ref_image_count=len(ref_frames),
            reference_video_url=ref_video_val,
            reference_audio_url=ref_audio_val,
        )

        # Both flux-3.1/image-to-video and flux-3.1/reference-to-video expect images under
        # `image_urls` (never `reference_image_urls`), so route uploads via `frame_items`.
        if model_id == FLUX_31_R2V_MODEL:
            image_items = await _encode_frames(ref_frames, "flux31-ref")
        elif model_id == FLUX_31_I2V_MODEL and frame1 is not None:
            image_items = await _encode_frames([frame1], "flux31-frame")
        else:
            image_items = []

        return await _run_video_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            frame_items=image_items,
            ref_items=[],
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoWanVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_WanVideo",
            display_name="PoYo Wan 3.0 Video",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate 2-30s video with Alibaba Wan 3.0 (standard or prime) on PoYo, "
                "auto-routing text-to-video, image-to-video (first/last frame), or "
                "reference-to-video (up to 10 ref images + ref video/audio). "
                "Ref pricing (2026-12-16) credits/s: standard 480p=10 / 720p=20 / 1080p=40; "
                "prime 480p=13.6 / 720p=28 / 1080p=56. "
                "Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "wan",
                "wan 3.0",
                "wan3.0",
                "wan prime",
                "alibaba video",
                "image to video",
                "reference to video",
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
                    "tier",
                    options=list(WAN_30_TIERS),
                    default="standard",
                    tooltip="standard (wan3.0-*) or prime (wan3.0-prime-*).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Video prompt (<=20000 chars; required for text/reference mode, optional "
                        "for image-to-video)."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=5,
                    min=WAN_30_DURATION_RANGE[0],
                    max=WAN_30_DURATION_RANGE[1],
                    step=1,
                    tooltip="Generated video duration in seconds (2-30).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(WAN_30_RESOLUTIONS),
                    default="720p",
                    tooltip="Output resolution (480p, 720p, or 1080p).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(WAN_30_ASPECT_RATIOS),
                    default="adaptive",
                    tooltip="Output aspect ratio (adaptive, 16:9, 4:3, 1:1, 3:4, or 9:16).",
                ),
                io.Boolean.Input(
                    "audio",
                    default=True,
                    tooltip="Generate synchronized output audio track (default True).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional start frame for image-to-video (cannot combine with refs; "
                        "72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional end frame for image-to-video (requires first_frame).",
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional reference images (batch/list, max 10) for reference-to-video "
                        "(cannot combine with first_frame/last_frame)."
                    ),
                ),
                io.String.Input(
                    "reference_video_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional HTTP(S) reference video URL(s), one per line (max 5; adds "
                        "reference video duration to billing)."
                    ),
                ),
                io.String.Input(
                    "reference_audio_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip="Optional HTTP(S) reference audio URL(s), one per line (max 5).",
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=WAN_30_SEED_MAX,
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
                    tooltip="Enable content safety checker (default True).",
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
        tier: Any = "standard",
        prompt: Any = "",
        duration: Any = 5,
        resolution: Any = "720p",
        aspect_ratio: Any = "adaptive",
        audio: Any = True,
        first_frame: Any = None,
        last_frame: Any = None,
        reference_images: Any = None,
        reference_video_url: Any = "",
        reference_audio_url: Any = "",
        seed: Any = -1,
        enable_safety_checker: Any = True,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        tier_val = str(_unwrap_scalar("tier", tier, "standard"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_int("duration", duration, 5)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "720p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "adaptive"))
        audio_val = _unwrap_bool("audio", audio, True)
        ref_video_val = str(_unwrap_scalar("reference_video_url", reference_video_url, ""))
        ref_audio_val = str(_unwrap_scalar("reference_audio_url", reference_audio_url, ""))
        seed_val = _unwrap_int("seed", seed, -1)
        safety_val = _unwrap_bool("enable_safety_checker", enable_safety_checker, True)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        frame2 = _unwrap_single_frame("last_frame", last_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_wan_30_video_params(
            tier=tier_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            audio=audio_val,
            seed=seed_val,
            enable_safety_checker=safety_val,
            has_first=frame1 is not None,
            has_last=frame2 is not None,
            ref_image_count=len(ref_frames),
            reference_video_url=ref_video_val,
            reference_audio_url=ref_audio_val,
        )

        frames_to_upload = [f for f in (frame1, frame2) if f is not None]
        frame_items = await _encode_frames(frames_to_upload, "wan30-frame")
        ref_items = await _encode_frames(ref_frames, "wan30-ref")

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


class PoYoHailuoVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_HailuoVideo",
            display_name="PoYo Hailuo Video",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate video with MiniMax Hailuo 03 (2K, 5-15s, first/last frame or up to 9 "
                "reference images + ref video/audio) or Hailuo 2.3 (768p 6s/10s or 1080p 6s, "
                "optional first_frame + prompt_optimizer) on PoYo. "
                "Ref pricing (2026-12-16): Hailuo 03=21 credits/s (5 free ref images, +6.4/extra); "
                "Hailuo 2.3 fixed 768p 6s=35 / 10s=70, 1080p 6s=60 credits. "
                "Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "hailuo",
                "hailuo 03",
                "hailuo-03",
                "hailuo 2.3",
                "hailuo-2.3",
                "minimax video",
                "image to video",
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
                    options=list(HAILUO_VIDEO_VARIANTS),
                    default="03",
                    tooltip="Maps to hailuo-03 (03) or hailuo-2.3 (2.3).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip="Required prompt (03: <=2000 chars; 2.3: <=5000 chars).",
                ),
                io.Int.Input(
                    "duration",
                    default=5,
                    min=HAILUO_03_DURATION_RANGE[0],
                    max=HAILUO_03_DURATION_RANGE[1],
                    step=1,
                    tooltip="03: 5-15s; 2.3: 6s or 10s (1080p supports 6s only).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(HAILUO_VIDEO_RESOLUTIONS),
                    default="2K",
                    tooltip="03: 2K only; 2.3: 768p (6/10s) or 1080p (6s only).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(HAILUO_03_ASPECT_RATIOS),
                    default="adaptive",
                    tooltip=(
                        "Hailuo 03 text/reference mode only (omitted automatically in Hailuo 03 "
                        "image-to-video and on Hailuo 2.3)."
                    ),
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional start frame (03: image_urls[0]; 2.3: start_image_url; "
                        "72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional end frame (Hailuo 03 only; requires first_frame).",
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional reference images (Hailuo 03 only; batch/list, max 9, first 5 "
                        "free; cannot combine with first_frame/last_frame)."
                    ),
                ),
                io.Boolean.Input(
                    "prompt_optimizer",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Hailuo 2.3 only: enable prompt optimizer (omitted on Hailuo 03).",
                ),
                io.String.Input(
                    "reference_video_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Hailuo 03 only: optional HTTP(S) reference video URL(s), one per line "
                        "(max 3; each 2-15s, <=15s combined)."
                    ),
                ),
                io.String.Input(
                    "reference_audio_url",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Hailuo 03 only: optional HTTP(S) reference audio URL(s), one per line "
                        "(max 3; requires reference_images or reference_video_url)."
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
        variant: Any = "03",
        prompt: Any = "",
        duration: Any = 5,
        resolution: Any = "2K",
        aspect_ratio: Any = "adaptive",
        first_frame: Any = None,
        last_frame: Any = None,
        reference_images: Any = None,
        prompt_optimizer: Any = True,
        reference_video_url: Any = "",
        reference_audio_url: Any = "",
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "03"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_int("duration", duration, 5)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "2K"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "adaptive"))
        optimizer_val = _unwrap_bool("prompt_optimizer", prompt_optimizer, True)
        ref_video_val = str(_unwrap_scalar("reference_video_url", reference_video_url, ""))
        ref_audio_val = str(_unwrap_scalar("reference_audio_url", reference_audio_url, ""))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        frame2 = _unwrap_single_frame("last_frame", last_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_hailuo_video_params(
            variant=variant_val,
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            prompt_optimizer=optimizer_val,
            has_first=frame1 is not None,
            has_last=frame2 is not None,
            ref_image_count=len(ref_frames),
            reference_video_url=ref_video_val,
            reference_audio_url=ref_audio_val,
        )

        if variant_val == "2.3":
            if frame1 is not None:
                png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame1)
                start_url = await _upload_single_field_image(
                    cls,
                    frame_bytes=png_bytes,
                    file_name="hailuo23-start.png",
                )
                input_data["start_image_url"] = start_url
            return await _run_video_job(
                cls,
                model_id=model_id,
                input_data=input_data,
                frame_items=[],
                ref_items=[],
                filename=filename_val,
                poll_interval=poll_interval_val,
                timeout=timeout_val,
            )

        frames_to_upload = [f for f in (frame1, frame2) if f is not None]
        frame_items = await _encode_frames(frames_to_upload, "hailuo03-frame")
        ref_items = await _encode_frames(ref_frames, "hailuo03-ref")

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


class PoYoGrokVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GrokVideo",
            display_name="PoYo Grok Imagine Video 1.5",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate 1-15s video with xAI Grok Imagine Video 1.5 on PoYo from text, a "
                "single first_frame (image-to-video), or 1-7 reference_images (480p/720p only). "
                "Ref pricing (2026-12-16): 480p=14.5 / 720p=25 / 1080p=45 PoYo credits/s + "
                "2 credits per input/reference image. "
                "Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "grok",
                "grok video",
                "grok imagine",
                "grok-imagine-video-1.5",
                "xai video",
                "image to video",
                "reference to video",
                "i2v",
                "t2v",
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
                        "Required prompt (<=4096 chars). In reference mode, refer to images as "
                        "<IMAGE_0>, <IMAGE_1>, etc."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=6,
                    min=GROK_VIDEO_15_DURATION_RANGE[0],
                    max=GROK_VIDEO_15_DURATION_RANGE[1],
                    step=1,
                    tooltip="Output duration in seconds (1-15; 6s default, 8s typical for refs).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(GROK_VIDEO_15_RESOLUTIONS),
                    default="720p",
                    tooltip="480p, 720p, or 1080p (reference_images supports 480p/720p only).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(GROK_VIDEO_15_ASPECT_RATIOS),
                    default="16:9",
                    tooltip=(
                        "Used in text and reference modes (omitted automatically when first_frame "
                        "is connected)."
                    ),
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional single starting frame for image-to-video (mutually exclusive "
                        "with reference_images; +2 credits; 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip=(
                        "Optional 1-7 reference images (batch/list; 480p/720p only; mutually "
                        "exclusive with first_frame; +2 credits/image)."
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
        prompt: Any = "",
        duration: Any = 6,
        resolution: Any = "720p",
        aspect_ratio: Any = "16:9",
        first_frame: Any = None,
        reference_images: Any = None,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_int("duration", duration, 6)
        resolution_val = str(_unwrap_scalar("resolution", resolution, "720p"))
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "16:9"))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)
        ref_frames = collect_reference_images(reference_images, max_count=1000)

        model_id, input_data = validate_grok_video_params(
            prompt=prompt_val,
            duration=duration_val,
            resolution=resolution_val,
            aspect_ratio=aspect_ratio_val,
            has_first=frame1 is not None,
            ref_image_count=len(ref_frames),
        )

        frame_items = await _encode_frames([frame1], "grok15-frame") if frame1 is not None else []
        ref_items = await _encode_frames(ref_frames, "grok15-ref")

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


class PoYoRunwayGen45(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_RunwayGen45",
            display_name="PoYo Runway Gen-4.5",
            category=f"{CATEGORY}/Video",
            description=(
                "Generate 5s or 10s video with Runway Gen-4.5 on PoYo from text and an optional "
                "single reference/first frame. Ref pricing (2026-12-16): 5s=75 / 10s=150 PoYo "
                "credits per video. Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "runway",
                "runway gen-4.5",
                "gen-4.5",
                "gen4.5",
                "runway video",
                "image to video",
                "i2v",
                "t2v",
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
                    tooltip="Required prompt describing the scene and motion (<=1800 chars).",
                ),
                io.Combo.Input(
                    "duration",
                    options=list(RUNWAY_GEN45_DURATIONS),
                    default="5",
                    tooltip="Output duration in seconds (5 or 10).",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(RUNWAY_GEN45_ASPECT_RATIOS),
                    default="16:9",
                    tooltip="Output aspect ratio (16:9, 9:16, 4:3, 3:4, 1:1, or 21:9).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip=(
                        "Optional single starting/reference frame (max 1 image; 72h TTL upload)."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=RUNWAY_GEN45_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Random seed 0..2147483647 (-1 omits seed for random output).",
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
        prompt: Any = "",
        duration: Any = "5",
        aspect_ratio: Any = "16:9",
        first_frame: Any = None,
        seed: Any = -1,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        raw_duration = _unwrap_scalar("duration", duration, "5")
        duration_val: str | int = (
            raw_duration if isinstance(raw_duration, (bool, int)) else str(raw_duration)
        )
        aspect_ratio_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "16:9"))
        seed_val = _unwrap_int("seed", seed, -1)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 5.0))
        timeout_val = _unwrap_int("timeout", timeout, 1200)

        frame1 = _unwrap_single_frame("first_frame", first_frame)

        model_id, input_data = validate_runway_gen45_params(
            prompt=prompt_val,
            duration=duration_val,
            aspect_ratio=aspect_ratio_val,
            seed=seed_val,
        )

        frame_items = (
            await _encode_frames([frame1], "runway-gen45-frame") if frame1 is not None else []
        )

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


VIDEO_EXTRA_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoSeedance25,
    PoYoFlux3Video,
    PoYoWanVideo,
    PoYoHailuoVideo,
    PoYoGrokVideo,
    PoYoRunwayGen45,
]
