"""Extra dedicated ComfyUI V3 image nodes for PoYo AI.

Implements 6 dedicated nodes covering 24 PoYo image model IDs:
- PoYoGptImage25 (gpt-image-2.5-sunburst / gpt-image-2.5-flare)
- PoYoNanoBanana2 (nano-banana-2.1, 2-official[-edit], 2-lite[-edit], pro[-edit])
- PoYoFluxImage (flux-3.1-image[-fast], flux-3-klein[-edit], flux-2-pro[-edit], flux-2-flex[-edit])
- PoYoGrokImage (grok-imagine-image-2.0, grok-imagine-image-quality)
- PoYoRecraft4 (recraft-v4.1, recraft-v4.1-pro, recraft-v4.1-flash)
- PoYoIdeogram (ideogram-v4.6, ideogram-v4.6-edit)
"""

from __future__ import annotations

import asyncio
import io as stdlib_io
import re
from typing import Any

from comfy_api.v0_0_2 import io

from . import model_nodes as _model_nodes
from .catalog_specs import FLUX_31_IMAGES, validate_inputs
from .image_specs_extra import (
    FLUX_2_MAX_IMAGES,
    FLUX_2_PROMPT_MAX,
    FLUX_2_PROMPT_MIN,
    FLUX_2_RESOLUTIONS,
    FLUX_2_SIZES,
    FLUX_3_KLEIN_CUSTOM_MAX,
    FLUX_3_KLEIN_CUSTOM_MIN,
    FLUX_3_KLEIN_CUSTOM_STEP,
    FLUX_3_KLEIN_FORMATS,
    FLUX_3_KLEIN_MAX_IMAGES,
    FLUX_3_KLEIN_N_RANGE,
    FLUX_3_KLEIN_PRESET_SIZES,
    FLUX_3_KLEIN_RESOLUTIONS,
    FLUX_IMAGE_FORMATS,
    FLUX_IMAGE_RESOLUTIONS,
    FLUX_IMAGE_SIZES,
    FLUX_IMAGE_VARIANT_TO_MODELS,
    FLUX_IMAGE_VARIANTS,
    GPT_IMAGE_25_FORMATS,
    GPT_IMAGE_25_MAX_CUSTOM_EDGE,
    GPT_IMAGE_25_MAX_CUSTOM_PIXELS,
    GPT_IMAGE_25_MAX_CUSTOM_RATIO,
    GPT_IMAGE_25_MAX_IMAGES,
    GPT_IMAGE_25_MIN_CUSTOM_PIXELS,
    GPT_IMAGE_25_PROMPT_MAX,
    GPT_IMAGE_25_PROMPT_MIN,
    GPT_IMAGE_25_QUALITIES,
    GPT_IMAGE_25_RESOLUTIONS,
    GPT_IMAGE_25_SIZES,
    GPT_IMAGE_25_VARIANTS,
    GROK_IMAGE_20_PROMPT_MAX,
    GROK_IMAGE_20_QUALITIES,
    GROK_IMAGE_ASPECT_RATIOS,
    GROK_IMAGE_MAX_IMAGES,
    GROK_IMAGE_N_RANGE,
    GROK_IMAGE_QUALITIES,
    GROK_IMAGE_RESOLUTIONS,
    GROK_IMAGE_VARIANT_TO_MODEL,
    GROK_IMAGE_VARIANTS,
    IDEOGRAM_46_BACKGROUNDS,
    IDEOGRAM_46_CONTEXT_WINDOWS,
    IDEOGRAM_46_CUSTOM_MAX,
    IDEOGRAM_46_CUSTOM_MIN,
    IDEOGRAM_46_CUSTOM_STEP,
    IDEOGRAM_46_EDIT_MODEL,
    IDEOGRAM_46_EDIT_PRECISIONS,
    IDEOGRAM_46_MAX_2K_PIXELS,
    IDEOGRAM_46_MAX_ASPECT_RATIO,
    IDEOGRAM_46_MAX_REF_IMAGES,
    IDEOGRAM_46_MAX_REF_IMAGES_WITH_MASK,
    IDEOGRAM_46_N_RANGE,
    IDEOGRAM_46_PROMPT_MAX,
    IDEOGRAM_46_PROMPT_MIN,
    IDEOGRAM_46_QUALITIES,
    IDEOGRAM_46_SEED_MAX,
    IDEOGRAM_46_SIZES,
    IDEOGRAM_46_T2I_MODEL,
    IMAGE_BACKGROUNDS,
    NANO_BANANA_2_ALL_SIZES,
    NANO_BANANA_2_EXTREME_SIZES,
    NANO_BANANA_2_FORMATS,
    NANO_BANANA_2_MAX_IMAGES_BY_VARIANT,
    NANO_BANANA_2_OFFICIAL_FORMATS,
    NANO_BANANA_2_OFFICIAL_RESOLUTIONS,
    NANO_BANANA_2_PROMPT_MAX_BY_VARIANT,
    NANO_BANANA_2_RESOLUTIONS,
    NANO_BANANA_2_SEED_MAX,
    NANO_BANANA_2_VARIANT_TO_MODELS,
    NANO_BANANA_2_VARIANTS,
    NANO_BANANA_21_RESOLUTIONS,
    NANO_BANANA_PRO_FORMATS,
    NANO_BANANA_PRO_RESOLUTIONS,
    RECRAFT_41_MAX_COLORS,
    RECRAFT_41_PROMPT_MAX,
    RECRAFT_41_PROMPT_MIN,
    RECRAFT_41_SIZES,
    RECRAFT_41_VARIANT_TO_MODEL,
    RECRAFT_41_VARIANTS,
)
from .media import (
    _to_numpy,
    collect_reference_images,
    image_frame_to_png,
    upload_media_sequence,
)
from .model_nodes import (
    _check_interrupted,
    _emit_stage,
    _node_unique_id,
    _run_image_job,
    _standard_image_outputs,
    _unwrap_optional_mask,
    _unwrap_scalar,
)

CATEGORY = "PoYo AI/Image"
_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")


def _unwrap_int_preserving_bool(name: str, value: Any, default: int) -> int | bool:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        return raw
    return int(raw)


def _parse_hex_rgb(value: str, field_name: str) -> dict[str, int]:
    cleaned = str(value).strip()
    match = _HEX_COLOR_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"Invalid hex color '{cleaned}' for {field_name}. "
            "Use 6-digit hex format such as '#FF5733'."
        )
    hex_digits = match.group(1)
    return {
        "r": int(hex_digits[0:2], 16),
        "g": int(hex_digits[2:4], 16),
        "b": int(hex_digits[4:6], 16),
    }


def _parse_hex_palette(value: str) -> list[dict[str, int]]:
    cleaned = str(value).strip()
    if not cleaned:
        return []
    parts = cleaned.split(",")
    colors: list[dict[str, int]] = []
    for idx, part in enumerate(parts, start=1):
        token = part.strip()
        if not token:
            raise ValueError(
                f"Empty color entry #{idx} in 'colors'. "
                "Provide comma-separated hex colors such as '#FF5733, #282C5C'."
            )
        colors.append(_parse_hex_rgb(token, f"colors[{idx}]"))
    if len(colors) > RECRAFT_41_MAX_COLORS:
        raise ValueError(
            f"Recraft v4.1 supports at most {RECRAFT_41_MAX_COLORS} palette colors "
            f"(got {len(colors)})."
        )
    return colors


def _mask_tensor_to_ideogram_png(
    mask: Any,
    *,
    expected_hw: tuple[int, int],
    invert: bool = False,
) -> bytes:
    """Encode a ComfyUI MASK tensor for Ideogram v4.6 Edit.

    Ideogram v4.6 Edit convention (confirmed in catalog schema & backend):
    black (0) = editable region, white (255) = preserved region; mask must
    match source_image exact dimensions and contain BOTH black and white pixels.
    """
    import numpy as np
    from PIL import Image

    arr = _to_numpy(mask)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(
                f"Mask input must contain exactly 1 mask, got batch of {arr.shape[0]}."
            )
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected MASK tensor with 2 or 3 dimensions, got shape {arr.shape}.")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    if (height, width) == (64, 64) and expected_hw != (64, 64) and not np.any(arr > 0):
        raise ValueError(
            "Connected mask appears to be an empty 64x64 placeholder (typical from LoadImage on "
            "an image without alpha). Paint a mask in MaskEditor or disconnect the mask input."
        )
    if (height, width) != expected_hw:
        exp_h, exp_w = expected_hw
        raise ValueError(
            f"Mask dimensions ({width}x{height}) must match source_image ({exp_w}x{exp_h}). "
            "Resize the mask before connecting."
        )

    selected = arr >= 0.5
    if invert:
        selected = ~selected
    if not bool(np.any(selected)):
        raise ValueError(
            "Ideogram v4.6 Edit mask has no editable pixels (black region is empty). "
            "Paint an edit area or toggle invert_mask."
        )
    if not bool(np.any(~selected)):
        raise ValueError(
            "Ideogram v4.6 Edit mask must contain both editable (black) and preserved (white) "
            "pixels; an all-editable mask is rejected by the backend."
        )

    # Ideogram convention: black (0) = edit, white (255) = keep.
    uint8 = np.where(selected, np.uint8(0), np.uint8(255))
    output = stdlib_io.BytesIO()
    Image.fromarray(uint8, mode="L").save(output, format="PNG")
    return output.getvalue()


def validate_gpt_image_25_params(
    *,
    variant: str,
    prompt: str,
    quality: str,
    size: str,
    resolution: str,
    background: str,
    output_format: str,
    image_count: int,
    custom_width: int | bool = 1024,
    custom_height: int | bool = 1024,
) -> tuple[str, dict[str, Any]]:
    if variant not in GPT_IMAGE_25_VARIANTS:
        raise ValueError(
            f"Unsupported GPT Image 2.5 variant '{variant}'. "
            f"Expected one of {GPT_IMAGE_25_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < GPT_IMAGE_25_PROMPT_MIN or len(prompt_clean) > GPT_IMAGE_25_PROMPT_MAX:
        raise ValueError(
            f"GPT Image 2.5 prompt must be {GPT_IMAGE_25_PROMPT_MIN}-"
            f"{GPT_IMAGE_25_PROMPT_MAX} characters after trimming (got {len(prompt_clean)})."
        )
    if quality not in GPT_IMAGE_25_QUALITIES:
        raise ValueError(f"Unsupported GPT Image 2.5 quality '{quality}'.")
    if size not in GPT_IMAGE_25_SIZES:
        raise ValueError(f"Unsupported GPT Image 2.5 size '{size}'.")
    if resolution not in GPT_IMAGE_25_RESOLUTIONS:
        raise ValueError(f"Unsupported GPT Image 2.5 resolution '{resolution}'.")
    if background not in IMAGE_BACKGROUNDS:
        raise ValueError(f"Unsupported GPT Image 2.5 background '{background}'.")
    if output_format not in GPT_IMAGE_25_FORMATS:
        raise ValueError(f"Unsupported GPT Image 2.5 output_format '{output_format}'.")

    if image_count > GPT_IMAGE_25_MAX_IMAGES:
        raise ValueError(
            f"GPT Image 2.5 supports at most {GPT_IMAGE_25_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )
    if background == "transparent" and output_format == "jpeg":
        raise ValueError("Transparent background requires output_format='png' or 'webp'.")

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "quality": quality,
        "resolution": resolution,
        "background": background,
        "output_format": output_format,
    }

    if size == "custom":
        if (
            isinstance(custom_width, bool)
            or isinstance(custom_height, bool)
            or not isinstance(custom_width, int)
            or not isinstance(custom_height, int)
        ):
            raise ValueError("custom_width and custom_height must be integers.")
        w, h = custom_width, custom_height
        pixels = w * h
        if (
            w <= 0
            or h <= 0
            or w % 16 != 0
            or h % 16 != 0
            or max(w, h) > GPT_IMAGE_25_MAX_CUSTOM_EDGE
            or max(w, h) > min(w, h) * GPT_IMAGE_25_MAX_CUSTOM_RATIO
            or pixels < GPT_IMAGE_25_MIN_CUSTOM_PIXELS
            or pixels > GPT_IMAGE_25_MAX_CUSTOM_PIXELS
        ):
            raise ValueError(
                f"Invalid custom size {w}x{h}. Both width and height must be multiples of 16, "
                f"max edge {GPT_IMAGE_25_MAX_CUSTOM_EDGE}, aspect ratio <= 3:1, and total pixels "
                f"between {GPT_IMAGE_25_MIN_CUSTOM_PIXELS} and {GPT_IMAGE_25_MAX_CUSTOM_PIXELS}."
            )
        payload["size"] = f"{w}x{h}"
    elif size == "match_reference":
        # Omit size when editing so PoYo matches the first reference image's closest ratio.
        if image_count == 0:
            payload["size"] = "1:1"
    else:
        payload["size"] = size

    return f"gpt-image-2.5-{variant}", payload


def validate_nano_banana_2_params(
    *,
    variant: str,
    prompt: str,
    size: str,
    resolution: str,
    output_format: str,
    enable_web_search: bool,
    seed: int | bool,
    image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in NANO_BANANA_2_VARIANTS:
        raise ValueError(
            f"Unsupported Nano Banana 2 variant '{variant}'. "
            f"Expected one of {NANO_BANANA_2_VARIANTS}."
        )
    max_prompt = NANO_BANANA_2_PROMPT_MAX_BY_VARIANT[variant]
    prompt_clean = str(prompt).strip()
    if not prompt_clean or len(prompt_clean) > max_prompt:
        raise ValueError(
            f"Nano Banana {variant} prompt must be 1-{max_prompt} characters after trimming "
            f"(got {len(prompt_clean)})."
        )
    if size not in NANO_BANANA_2_ALL_SIZES:
        raise ValueError(f"Unsupported Nano Banana 2 size '{size}'.")
    if resolution not in NANO_BANANA_2_RESOLUTIONS:
        raise ValueError(f"Unsupported Nano Banana 2 resolution '{resolution}'.")
    if output_format not in NANO_BANANA_2_FORMATS:
        raise ValueError(f"Unsupported Nano Banana 2 output_format '{output_format}'.")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < -1
        or seed > NANO_BANANA_2_SEED_MAX
    ):
        raise ValueError(
            f"seed must be an integer between -1 (omit) and {NANO_BANANA_2_SEED_MAX}."
        )

    max_images = NANO_BANANA_2_MAX_IMAGES_BY_VARIANT[variant]
    if image_count > max_images:
        raise ValueError(
            f"Nano Banana {variant} supports at most {max_images} reference images "
            f"(got {image_count})."
        )

    if size in NANO_BANANA_2_EXTREME_SIZES and variant != "2-official":
        raise ValueError(
            f"Extreme aspect ratio '{size}' is only supported by variant='2-official' "
            f"(not '{variant}')."
        )
    if variant == "2.1" and size == "auto" and image_count == 0:
        raise ValueError(
            "Nano Banana 2.1 size='auto' is only supported for image editing "
            "(connect at least one reference image to image_1, or select an explicit ratio)."
        )

    if variant == "2-lite" and resolution != "default":
        raise ValueError(
            "Nano Banana 2 Lite uses a fixed resolution and does not accept 'resolution'; "
            "set resolution='default' for variant='2-lite'."
        )
    if variant == "2.1" and resolution not in ("default", *NANO_BANANA_21_RESOLUTIONS):
        raise ValueError(
            f"Nano Banana 2.1 does not support resolution='{resolution}'. "
            "Supported: default, 1K, 2K, 4K."
        )
    if variant == "pro" and resolution not in ("default", *NANO_BANANA_PRO_RESOLUTIONS):
        raise ValueError(
            f"Nano Banana Pro does not support resolution='{resolution}'. "
            "Supported: default, 1K, 2K, 4K."
        )
    if variant == "2-official" and resolution not in (
        "default",
        *NANO_BANANA_2_OFFICIAL_RESOLUTIONS,
    ):
        raise ValueError(f"Unsupported resolution '{resolution}' for Nano Banana 2 Official.")

    if output_format != "default":
        if variant in ("2.1", "2-lite"):
            raise ValueError(
                f"Nano Banana {variant} does not support 'output_format'; "
                "set output_format='default'."
            )
        if variant == "pro" and output_format not in NANO_BANANA_PRO_FORMATS:
            raise ValueError(
                f"Nano Banana Pro only supports output_format='png' or 'jpg' "
                f"(got '{output_format}')."
            )
        if variant == "2-official" and output_format not in NANO_BANANA_2_OFFICIAL_FORMATS:
            raise ValueError(
                f"Unsupported Nano Banana 2 Official output_format '{output_format}'."
            )

    if enable_web_search and variant in ("2.1", "2-lite"):
        raise ValueError(
            f"Web search grounding is not supported by variant='{variant}' "
            "(use variant='2-official' or 'pro', or disable enable_web_search)."
        )

    if seed >= 0 and variant != "2-official":
        raise ValueError(
            f"seed is only supported by variant='2-official' (got variant='{variant}', "
            f"seed={seed}; set seed=-1 to omit)."
        )

    t2i_model, edit_model = NANO_BANANA_2_VARIANT_TO_MODELS[variant]
    model_id = edit_model if image_count > 0 else t2i_model

    payload: dict[str, Any] = {"prompt": prompt_clean}
    if variant == "2-lite":
        # Omit size when 'auto' since 2-lite schema treats omitted size as model default.
        if size != "auto":
            payload["size"] = size
    else:
        payload["size"] = size

    if resolution != "default":
        payload["resolution"] = resolution
    if output_format != "default":
        payload["output_format"] = output_format
    if enable_web_search:
        if variant == "2-official":
            payload["google_search"] = True
        elif variant == "pro":
            payload["enable_web_search"] = True
    if seed >= 0:
        payload["seed"] = seed

    return model_id, payload


def validate_flux_image_params(
    *,
    variant: str,
    prompt: str,
    size: str,
    resolution: str,
    n: int | bool,
    output_format: str,
    enable_safety_checker: bool,
    image_count: int,
    custom_width: int | bool = 1024,
    custom_height: int | bool = 1024,
) -> tuple[str, dict[str, Any]]:
    if variant not in FLUX_IMAGE_VARIANTS:
        raise ValueError(
            f"Unsupported FLUX variant '{variant}'. Expected one of {FLUX_IMAGE_VARIANTS}."
        )
    if variant in FLUX_31_IMAGES:
        model = FLUX_31_IMAGES[variant]
        if type(n) is not int or n != 1:
            raise ValueError("FLUX 3.1 Image only supports n=1.")
        data = {
            "prompt": prompt.strip(),
            "size": size,
            "resolution": resolution,
            "enable_safety_checker": enable_safety_checker,
        }
        if output_format != "default":
            data["output_format"] = output_format
        validate_inputs(model, data, image_urls=image_count)
        return model, data
    if size not in FLUX_IMAGE_SIZES:
        raise ValueError(f"Unsupported FLUX size '{size}'.")
    if resolution not in FLUX_IMAGE_RESOLUTIONS:
        raise ValueError(f"Unsupported FLUX resolution '{resolution}'.")
    if output_format not in FLUX_IMAGE_FORMATS:
        raise ValueError(f"Unsupported FLUX output_format '{output_format}'.")

    prompt_clean = str(prompt).strip()
    is_klein = variant == "3-klein"
    if is_klein:
        if not prompt_clean:
            raise ValueError("FLUX 3 Klein requires a non-empty prompt.")
    else:
        if len(prompt_clean) < FLUX_2_PROMPT_MIN or len(prompt_clean) > FLUX_2_PROMPT_MAX:
            raise ValueError(
                f"FLUX {variant} prompt must be {FLUX_2_PROMPT_MIN}-{FLUX_2_PROMPT_MAX} "
                f"characters after trimming (got {len(prompt_clean)})."
            )

    max_images = FLUX_3_KLEIN_MAX_IMAGES if is_klein else FLUX_2_MAX_IMAGES
    if image_count > max_images:
        raise ValueError(
            f"FLUX {variant} supports at most {max_images} reference images (got {image_count})."
        )

    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("n must be an integer.")
    if is_klein:
        min_n, max_n = FLUX_3_KLEIN_N_RANGE
        if not min_n <= n <= max_n:
            raise ValueError(f"FLUX 3 Klein n must be {min_n}-{max_n} (got {n}).")
    else:
        if n != 1:
            raise ValueError(
                f"FLUX {variant} only supports n=1 (multi-image n=1..4 is supported on "
                "variant='3-klein')."
            )

    t2i_model, edit_model = FLUX_IMAGE_VARIANT_TO_MODELS[variant]
    model_id = edit_model if image_count > 0 else t2i_model

    if is_klein:
        if resolution not in FLUX_3_KLEIN_RESOLUTIONS:
            raise ValueError(f"Unsupported FLUX 3 Klein resolution '{resolution}'.")
        if size == "auto":
            raise ValueError(
                "FLUX 3 Klein does not support size='auto'; select an aspect ratio or 'custom'."
            )
        resolved_size = size
        if size == "custom":
            if (
                isinstance(custom_width, bool)
                or isinstance(custom_height, bool)
                or not isinstance(custom_width, int)
                or not isinstance(custom_height, int)
            ):
                raise ValueError("custom_width and custom_height must be integers.")
            w, h = custom_width, custom_height
            if (
                not FLUX_3_KLEIN_CUSTOM_MIN <= w <= FLUX_3_KLEIN_CUSTOM_MAX
                or not FLUX_3_KLEIN_CUSTOM_MIN <= h <= FLUX_3_KLEIN_CUSTOM_MAX
                or w % FLUX_3_KLEIN_CUSTOM_STEP != 0
                or h % FLUX_3_KLEIN_CUSTOM_STEP != 0
            ):
                raise ValueError(
                    f"Invalid FLUX 3 Klein custom size {w}x{h}. Width and height must each be "
                    f"{FLUX_3_KLEIN_CUSTOM_MIN}-{FLUX_3_KLEIN_CUSTOM_MAX} and multiples of "
                    f"{FLUX_3_KLEIN_CUSTOM_STEP}."
                )
            longest = max(w, h)
            required_res = "1K" if longest <= 1024 else "2K" if longest <= 2048 else "4K"
            if resolution != required_res:
                raise ValueError(
                    f"FLUX 3 Klein custom size {w}x{h} (longest edge {longest}) requires "
                    f"resolution='{required_res}' (got '{resolution}')."
                )
            resolved_size = f"{w}x{h}"
        elif size not in FLUX_3_KLEIN_PRESET_SIZES:
            raise ValueError(f"Unsupported FLUX 3 Klein size '{size}'.")

        if output_format != "default" and output_format not in FLUX_3_KLEIN_FORMATS:
            raise ValueError(f"Unsupported FLUX 3 Klein output_format '{output_format}'.")

        payload: dict[str, Any] = {
            "prompt": prompt_clean,
            "size": resolved_size,
            "resolution": resolution,
            "n": n,
            "enable_safety_checker": bool(enable_safety_checker),
        }
        if output_format != "default":
            payload["output_format"] = output_format
        return model_id, payload

    # FLUX 2 Pro / FLUX 2 Flex
    if resolution not in FLUX_2_RESOLUTIONS:
        raise ValueError(
            f"FLUX {variant} only supports 1K and 2K resolution (got '{resolution}')."
        )
    if size == "custom":
        raise ValueError(
            f"Custom pixel size is only supported by variant='3-klein' (not '{variant}')."
        )
    if size not in FLUX_2_SIZES:
        raise ValueError(f"Unsupported FLUX {variant} size '{size}'.")
    if output_format != "default":
        raise ValueError(
            f"output_format is only supported by variant='3-klein' "
            f"(set output_format='default' for '{variant}')."
        )
    if not enable_safety_checker:
        raise ValueError(
            f"enable_safety_checker cannot be disabled on variant='{variant}' "
            "(only supported by variant='3-klein')."
        )

    payload = {
        "prompt": prompt_clean,
        "size": size,
        "resolution": resolution,
    }
    return model_id, payload


def validate_grok_image_params(
    *,
    variant: str,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    quality: str,
    n: int | bool,
    image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in GROK_IMAGE_VARIANTS:
        raise ValueError(
            f"Unsupported Grok Imagine Image variant '{variant}'. "
            f"Expected one of {GROK_IMAGE_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if not prompt_clean:
        raise ValueError(f"Grok Imagine Image ({variant}) requires a non-empty prompt.")
    if variant == "2.0" and len(prompt_clean) > GROK_IMAGE_20_PROMPT_MAX:
        raise ValueError(
            f"Grok Imagine Image 2.0 prompt must be at most {GROK_IMAGE_20_PROMPT_MAX} "
            f"characters (got {len(prompt_clean)})."
        )
    if aspect_ratio not in GROK_IMAGE_ASPECT_RATIOS:
        raise ValueError(f"Unsupported Grok Imagine Image aspect_ratio '{aspect_ratio}'.")
    if resolution not in GROK_IMAGE_RESOLUTIONS:
        raise ValueError(f"Unsupported Grok Imagine Image resolution '{resolution}'.")
    if quality not in GROK_IMAGE_QUALITIES:
        raise ValueError(f"Unsupported Grok Imagine Image quality '{quality}'.")
    if variant == "quality" and quality != "default":
        raise ValueError(
            "Grok Imagine Image Quality does not accept a separate 'quality' tier; "
            "set quality='default' for variant='quality'."
        )
    if variant == "2.0" and quality != "default" and quality not in GROK_IMAGE_20_QUALITIES:
        raise ValueError(f"Unsupported Grok Imagine Image 2.0 quality '{quality}'.")

    min_n, max_n = GROK_IMAGE_N_RANGE
    if isinstance(n, bool) or not isinstance(n, int) or not min_n <= n <= max_n:
        raise ValueError(f"Grok Imagine Image n must be {min_n}-{max_n} (got {n}).")
    if image_count > GROK_IMAGE_MAX_IMAGES:
        raise ValueError(
            f"Grok Imagine Image supports at most {GROK_IMAGE_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "n": n,
    }
    if variant == "2.0" and quality != "default":
        payload["quality"] = quality

    return GROK_IMAGE_VARIANT_TO_MODEL[variant], payload


def validate_recraft_4_params(
    *,
    variant: str,
    prompt: str,
    size: str,
    background_color: str = "",
    colors: str = "",
) -> tuple[str, dict[str, Any]]:
    if variant not in RECRAFT_41_VARIANTS:
        raise ValueError(
            f"Unsupported Recraft v4.1 variant '{variant}'. "
            f"Expected one of {RECRAFT_41_VARIANTS}."
        )
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < RECRAFT_41_PROMPT_MIN or len(prompt_clean) > RECRAFT_41_PROMPT_MAX:
        raise ValueError(
            f"Recraft v4.1 prompt must be {RECRAFT_41_PROMPT_MIN}-{RECRAFT_41_PROMPT_MAX} "
            f"characters after trimming (got {len(prompt_clean)})."
        )
    if size not in RECRAFT_41_SIZES:
        raise ValueError(f"Unsupported Recraft v4.1 size '{size}'.")

    bg_clean = str(background_color).strip()
    parsed_bg = _parse_hex_rgb(bg_clean, "background_color") if bg_clean else None
    parsed_colors = _parse_hex_palette(colors)

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "size": size,
    }
    if parsed_colors:
        payload["colors"] = parsed_colors
    if parsed_bg is not None:
        payload["background_color"] = parsed_bg

    return RECRAFT_41_VARIANT_TO_MODEL[variant], payload


def validate_ideogram_46_params(
    *,
    prompt: str,
    size: str,
    quality: str,
    n: int | bool,
    background: str,
    edit_precision: str,
    context_window: str,
    seed: int | bool,
    source_count: int,
    ref_count: int,
    has_mask: bool,
    custom_width: int | bool = 1024,
    custom_height: int | bool = 1024,
) -> tuple[str, dict[str, Any]]:
    prompt_clean = str(prompt).strip()
    if len(prompt_clean) < IDEOGRAM_46_PROMPT_MIN or len(prompt_clean) > IDEOGRAM_46_PROMPT_MAX:
        raise ValueError(
            f"Ideogram v4.6 prompt must be {IDEOGRAM_46_PROMPT_MIN}-{IDEOGRAM_46_PROMPT_MAX} "
            f"characters after trimming (got {len(prompt_clean)})."
        )
    if size not in IDEOGRAM_46_SIZES:
        raise ValueError(f"Unsupported Ideogram v4.6 size '{size}'.")
    if quality not in IDEOGRAM_46_QUALITIES:
        raise ValueError(f"Unsupported Ideogram v4.6 quality '{quality}'.")
    if background not in IDEOGRAM_46_BACKGROUNDS:
        raise ValueError(f"Unsupported Ideogram v4.6 background '{background}'.")
    if edit_precision not in IDEOGRAM_46_EDIT_PRECISIONS:
        raise ValueError(f"Unsupported Ideogram v4.6 edit_precision '{edit_precision}'.")
    if context_window not in IDEOGRAM_46_CONTEXT_WINDOWS:
        raise ValueError(f"Unsupported Ideogram v4.6 context_window '{context_window}'.")

    min_n, max_n = IDEOGRAM_46_N_RANGE
    if isinstance(n, bool) or not isinstance(n, int) or not min_n <= n <= max_n:
        raise ValueError(f"Ideogram v4.6 n must be {min_n}-{max_n} (got {n}).")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < -1
        or seed > IDEOGRAM_46_SEED_MAX
    ):
        raise ValueError(
            f"seed must be an integer between -1 (omit) and {IDEOGRAM_46_SEED_MAX}."
        )

    if source_count > 1:
        raise ValueError(
            f"Ideogram v4.6 Edit accepts exactly 1 source image in 'source_image' "
            f"(got {source_count}; connect style references to reference_1..reference_4)."
        )
    is_edit = source_count == 1
    if not is_edit and (ref_count > 0 or has_mask):
        raise ValueError(
            "Ideogram v4.6 Edit requires 'source_image' when connecting reference images or mask."
        )
    if not is_edit:
        if edit_precision != "regular":
            raise ValueError(
                "edit_precision='high' only applies to image editing (connect source_image, "
                "or set edit_precision='regular')."
            )
        if context_window != "none":
            raise ValueError(
                "context_window='auto' only applies to image editing with edit_precision='high' "
                "and a connected mask."
            )
    else:
        max_refs = (
            IDEOGRAM_46_MAX_REF_IMAGES_WITH_MASK if has_mask else IDEOGRAM_46_MAX_REF_IMAGES
        )
        if ref_count > max_refs:
            qualifier = " when mask is connected" if has_mask else ""
            raise ValueError(
                f"Ideogram v4.6 Edit supports at most {max_refs} reference images{qualifier} "
                f"(got {ref_count})."
            )
        if context_window == "auto" and not (edit_precision == "high" and has_mask):
            raise ValueError(
                "Ideogram v4.6 Edit context_window='auto' requires both edit_precision='high' "
                "and a connected mask."
            )
        if edit_precision == "high" and background != "default":
            raise ValueError(
                "Ideogram v4.6 Edit 'background' is only supported when edit_precision='regular'; "
                "set background='default' for high precision."
            )
        if size != "auto" and (has_mask or edit_precision == "high"):
            raise ValueError(
                "Ideogram v4.6 Edit requires size='auto' when mask is connected or "
                "edit_precision='high'."
            )

    resolved_size = size
    if size == "custom":
        if (
            isinstance(custom_width, bool)
            or isinstance(custom_height, bool)
            or not isinstance(custom_width, int)
            or not isinstance(custom_height, int)
        ):
            raise ValueError("custom_width and custom_height must be integers.")
        w, h = custom_width, custom_height
        if (
            not IDEOGRAM_46_CUSTOM_MIN <= w <= IDEOGRAM_46_CUSTOM_MAX
            or not IDEOGRAM_46_CUSTOM_MIN <= h <= IDEOGRAM_46_CUSTOM_MAX
            or w % IDEOGRAM_46_CUSTOM_STEP != 0
            or h % IDEOGRAM_46_CUSTOM_STEP != 0
            or max(w, h) > IDEOGRAM_46_MAX_ASPECT_RATIO * min(w, h)
        ):
            raise ValueError(
                f"Invalid Ideogram v4.6 custom size {w}x{h}. Width and height must each be "
                f"{IDEOGRAM_46_CUSTOM_MIN}-{IDEOGRAM_46_CUSTOM_MAX}, multiples of "
                f"{IDEOGRAM_46_CUSTOM_STEP}, with aspect ratio within 1:6 and 6:1."
            )
        if w * h > IDEOGRAM_46_MAX_2K_PIXELS and quality == "very_low":
            raise ValueError(
                "Ideogram v4.6 quality='very_low' only supports sizes up to 2048x2048 pixels "
                f"({IDEOGRAM_46_MAX_2K_PIXELS} px; got {w}x{h} = {w * h} px)."
            )
        resolved_size = f"{w}x{h}"

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "size": resolved_size,
        "quality": quality,
        "n": n,
    }
    if background != "default":
        payload["background"] = background
    if seed >= 0:
        payload["seed"] = seed
    if is_edit:
        payload["edit_precision"] = edit_precision
        payload["context_window"] = context_window
        return IDEOGRAM_46_EDIT_MODEL, payload

    return IDEOGRAM_46_T2I_MODEL, payload


class PoYoGptImage25(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GptImage25",
            display_name="PoYo GPT Image 2.5",
            category=CATEGORY,
            description=(
                "Generate or edit images with PoYo GPT Image 2.5 (Sunburst / Flare, 1K-4K, "
                "up to 16 references, transparent PNG/WebP, custom WxH). Token-settled; ref cap "
                "(2026-12-16) at 1K/high: 10.58 PoYo credits + 2.5 per reference image. "
                "Connected media is uploaded to PoYo temporary storage (72h TTL). "
                "Mask input deferred pending multi-channel convention verification."
            ),
            search_aliases=[
                "gpt image 2.5",
                "gpt-image-2.5",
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
                    options=list(GPT_IMAGE_25_VARIANTS),
                    default="sunburst",
                    tooltip="Maps to gpt-image-2.5-sunburst or gpt-image-2.5-flare.",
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
                    options=list(GPT_IMAGE_25_QUALITIES),
                    default="high",
                    tooltip=(
                        "Quality tier (low/medium/high/xhigh/max; affects reserved credit cap "
                        "and token settlement)."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(GPT_IMAGE_25_SIZES),
                    default="1:1",
                    tooltip=(
                        "'match_reference' omits size on edit to follow image_1 aspect ratio "
                        "(falls back to 1:1 for text-to-image). 'auto' bills at 1K. "
                        "'custom' uses custom_width x custom_height."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(GPT_IMAGE_25_RESOLUTIONS),
                    default="1K",
                    tooltip="Resolution tier (1K / 2K / 4K).",
                ),
                io.Combo.Input(
                    "background",
                    options=list(IMAGE_BACKGROUNDS),
                    default="auto",
                    tooltip="Background mode. 'transparent' requires output_format='png'/'webp'.",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(GPT_IMAGE_25_FORMATS),
                    default="png",
                    tooltip="Output image format (png / webp / jpeg).",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (batch/list supported; max 16 total across "
                        "image_1..image_4, +2.5 reserved credits/image, 72h TTL upload)."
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
                    max=GPT_IMAGE_25_MAX_CUSTOM_EDGE,
                    step=16,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. Must be a multiple of 16.",
                ),
                io.Int.Input(
                    "custom_height",
                    default=1024,
                    min=256,
                    max=GPT_IMAGE_25_MAX_CUSTOM_EDGE,
                    step=16,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. Must be a multiple of 16.",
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
        custom_width_val = _unwrap_int_preserving_bool("custom_width", custom_width, 1024)
        custom_height_val = _unwrap_int_preserving_bool("custom_height", custom_height, 1024)
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(image_1, image_2, image_3, image_4, max_count=1000)
        model_id, input_data = validate_gpt_image_25_params(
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
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"gpt-image-25-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=False,
        )


class PoYoNanoBanana2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_NanoBanana2",
            display_name="PoYo Nano Banana 2 / Pro",
            category=CATEGORY,
            description=(
                "Generate or edit images with PoYo Nano Banana 2.1, 2 Official, 2 Lite, or Pro "
                "use -edit when images are connected. Ref pricing "
                "(2026-12-16): 2.1 1K=4/2K=6/4K=10; 2-official 0.5K=7/1K=10/2K=15/4K=20; "
                "2-lite fixed=5; pro 1K/2K=18/4K=35 PoYo credits. Connected media uploads to "
                "temporary storage (72h TTL)."
            ),
            search_aliases=[
                "nano banana 2",
                "nano-banana-2.1",
                "nano-banana-2-official",
                "nano-banana-2-lite",
                "nano-banana-pro",
                "gemini flash image",
                "image edit",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(NANO_BANANA_2_VARIANTS),
                    default="2.1",
                    tooltip=(
                        "2.1 (nano-banana-2.1), 2-official (auto -edit), 2-lite (fixed 5 cr, "
                        "auto -edit), or pro (auto -edit)."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (max 20000 chars; 10000 for pro). Ref pricing "
                        "(2026-12-16): 2.1=4-10, 2-official=7-20, 2-lite=5, pro=18-35 credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(NANO_BANANA_2_ALL_SIZES),
                    default="1:1",
                    tooltip=(
                        "Aspect ratio. 4:1/1:4/8:1/1:8 are 2-official only; 'auto' on 2.1 "
                        "requires reference images; 'auto' on 2-lite omits explicit ratio."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(NANO_BANANA_2_RESOLUTIONS),
                    default="default",
                    tooltip=(
                        "'default' omits field (1K default; required for 2-lite). 0.5K is "
                        "2-official only; 1K/2K/4K for 2.1, 2-official, and pro."
                    ),
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image (batch/list supported; max 10 for 2.1, max 14 "
                        "for 2-official/2-lite/pro; auto-routes to -edit, 72h TTL upload)."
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
                io.Combo.Input(
                    "output_format",
                    options=list(NANO_BANANA_2_FORMATS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "2-official supports png/jpg/jpeg/webp; pro supports png/jpg; "
                        "keep 'default' for 2.1 and 2-lite."
                    ),
                ),
                io.Boolean.Input(
                    "enable_web_search",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Enable web search grounding (2-official -> google_search; "
                        "pro -> enable_web_search; unsupported on 2.1 and 2-lite)."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=NANO_BANANA_2_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Random seed 0..2147483647 for 2-official only (-1 omits seed)."
                    ),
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
        variant: Any = "2.1",
        prompt: Any = "",
        size: Any = "1:1",
        resolution: Any = "default",
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        output_format: Any = "default",
        enable_web_search: Any = False,
        seed: Any = -1,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "2.1"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "default"))
        output_format_val = str(_unwrap_scalar("output_format", output_format, "default"))
        web_search_val = bool(_unwrap_scalar("enable_web_search", enable_web_search, False))
        seed_val = _unwrap_int_preserving_bool("seed", seed, -1)
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(image_1, image_2, image_3, image_4, max_count=1000)
        model_id, input_data = validate_nano_banana_2_params(
            variant=variant_val,
            prompt=prompt_val,
            size=size_val,
            resolution=resolution_val,
            output_format=output_format_val,
            enable_web_search=web_search_val,
            seed=seed_val,
            image_count=len(ref_frames),
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"nano-banana2-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=False,
        )


class PoYoFluxImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_FluxImage",
            display_name="PoYo FLUX Image",
            category=CATEGORY,
            description=(
                "FLUX 3.1 and 3.1 Fast use one ID each for generation and editing. Older variants "
                "use -edit when images are connected. Ref pricing "
                "(2026-12-16): 3-klein n x (1K=1.8/2K=2.8/4K=7.2); 2-pro 1K=6/2K=9; "
                "2-flex 1K=18/2K=27 PoYo credits. Connected media uploads to temporary "
                "storage (72h TTL)."
            ),
            search_aliases=[
                "flux",
                "flux 3 klein",
                "flux 3.1 image",
                "flux 3.1 image fast",
                "flux-3.1-image",
                "flux-3.1-image-fast",
                "flux-3-klein",
                "flux-2-pro",
                "flux-2-flex",
                "black forest labs",
                "bfl",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(FLUX_IMAGE_VARIANTS),
                    default="3-klein",
                    tooltip="3.1 and 3.1-fast support up to 10 refs, JPEG or PNG.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "3.1: 3-20000 chars. 2-pro/2-flex: 3-5000. 3-klein: non-empty. "
                        "Ref pricing (2026-12-16): 3-klein=1.8-7.2/img, 2-pro=6-9, 2-flex=18-27."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(FLUX_IMAGE_SIZES),
                    default="1:1",
                    tooltip=(
                        "Aspect ratio. 'custom' is 3-klein only (256-4096, step 16, matching "
                        "resolution); 'auto' works on 2-pro, 2-flex and 3.1."
                    ),
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(FLUX_IMAGE_RESOLUTIONS),
                    default="1K",
                    tooltip="1K / 2K / 4K (4K on 3-klein and 3.1).",
                ),
                io.Int.Input(
                    "n",
                    default=1,
                    min=1,
                    max=4,
                    step=1,
                    tooltip=(
                        "Number of output images (1-4 for 3-klein, otherwise 1)."
                    ),
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary image (3.1: 256px minimum, max 10 refs like 3-klein, "
                        "max 8 for 2-pro/2-flex, 72h TTL upload)."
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
                io.Int.Input(
                    "custom_width",
                    default=1024,
                    min=FLUX_3_KLEIN_CUSTOM_MIN,
                    max=FLUX_3_KLEIN_CUSTOM_MAX,
                    step=FLUX_3_KLEIN_CUSTOM_STEP,
                    optional=True,
                    advanced=True,
                    tooltip="3-klein only when size='custom'. 256-4096, multiple of 16.",
                ),
                io.Int.Input(
                    "custom_height",
                    default=1024,
                    min=FLUX_3_KLEIN_CUSTOM_MIN,
                    max=FLUX_3_KLEIN_CUSTOM_MAX,
                    step=FLUX_3_KLEIN_CUSTOM_STEP,
                    optional=True,
                    advanced=True,
                    tooltip="3-klein only when size='custom'. 256-4096, multiple of 16.",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(FLUX_IMAGE_FORMATS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip="3.1: jpeg/png. 3-klein: png/jpeg/webp. FLUX 2: default.",
                ),
                io.Boolean.Input(
                    "enable_safety_checker",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Enable safety checker (configurable on 3-klein and 3.1).",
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
        variant: Any = "3-klein",
        prompt: Any = "",
        size: Any = "1:1",
        resolution: Any = "1K",
        n: Any = 1,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        custom_width: Any = 1024,
        custom_height: Any = 1024,
        output_format: Any = "default",
        enable_safety_checker: Any = True,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "3-klein"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1K"))
        n_val = _unwrap_int_preserving_bool("n", n, 1)
        custom_width_val = _unwrap_int_preserving_bool("custom_width", custom_width, 1024)
        custom_height_val = _unwrap_int_preserving_bool("custom_height", custom_height, 1024)
        output_format_val = str(_unwrap_scalar("output_format", output_format, "default"))
        safety_val = _unwrap_scalar("enable_safety_checker", enable_safety_checker, True)
        if variant_val not in FLUX_31_IMAGES:
            safety_val = bool(safety_val)
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(image_1, image_2, image_3, image_4, max_count=1000)
        model_id, input_data = validate_flux_image_params(
            variant=variant_val,
            prompt=prompt_val,
            size=size_val,
            resolution=resolution_val,
            n=n_val,
            output_format=output_format_val,
            enable_safety_checker=safety_val,
            image_count=len(ref_frames),
            custom_width=custom_width_val,
            custom_height=custom_height_val,
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            if variant_val in FLUX_31_IMAGES and (min(_hw) < 256 or len(png_bytes) > 20_000_000):
                raise ValueError("FLUX 3.1 requires at least 256px per side and at most 20 MB.")
            upload_items.append((png_bytes, f"flux-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=(variant_val == "3-klein"),
        )


class PoYoGrokImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GrokImage",
            display_name="PoYo Grok Imagine Image",
            category=CATEGORY,
            description=(
                "Generate or edit 1-4 images with PoYo Grok Imagine Image 2.0 or Quality "
                "(1K/2K, up to 3 reference images). Ref pricing (2026-12-16): "
                "2.0 n x (1K: low=8/med=12, 2K: low=12/med=16) + 2/ref; "
                "quality n x (1K=8/2K=11) + 2/ref PoYo credits. Connected media uploads to "
                "temporary storage (72h TTL)."
            ),
            search_aliases=[
                "grok",
                "grok imagine",
                "grok-imagine-image-2.0",
                "grok-imagine-image-quality",
                "xai image",
                "multi image",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(GROK_IMAGE_VARIANTS),
                    default="2.0",
                    tooltip="Maps to grok-imagine-image-2.0 or grok-imagine-image-quality.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (<=8000 chars for 2.0). Ref pricing (2026-12-16): "
                        "2.0=8-16/img, quality=8-11/img + 2 credits per reference image."
                    ),
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(GROK_IMAGE_ASPECT_RATIOS),
                    default="1:1",
                    tooltip="Output aspect ratio (1:1, 2:3, 3:2, 9:16, 16:9).",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(GROK_IMAGE_RESOLUTIONS),
                    default="1K",
                    tooltip="Output resolution tier (1K or 2K).",
                ),
                io.Combo.Input(
                    "quality",
                    options=list(GROK_IMAGE_QUALITIES),
                    default="default",
                    tooltip=(
                        "Quality level for variant='2.0' ('default' uses medium; low/medium). "
                        "Keep 'default' for variant='quality'."
                    ),
                ),
                io.Int.Input(
                    "n",
                    default=1,
                    min=GROK_IMAGE_N_RANGE[0],
                    max=GROK_IMAGE_N_RANGE[1],
                    step=1,
                    tooltip="Number of output images (1-4). Multiplies per-image credits.",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Primary reference image for editing (batch/list supported; max 3 total "
                        "across image_1..image_3, +2 credits/image, 72h TTL upload)."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional additional reference image (+2 credits).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional additional reference image (+2 credits).",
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
        variant: Any = "2.0",
        prompt: Any = "",
        aspect_ratio: Any = "1:1",
        resolution: Any = "1K",
        quality: Any = "default",
        n: Any = 1,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "2.0"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        aspect_val = str(_unwrap_scalar("aspect_ratio", aspect_ratio, "1:1"))
        resolution_val = str(_unwrap_scalar("resolution", resolution, "1K"))
        quality_val = str(_unwrap_scalar("quality", quality, "default"))
        n_val = _unwrap_int_preserving_bool("n", n, 1)
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        ref_frames = collect_reference_images(image_1, image_2, image_3, max_count=1000)
        model_id, input_data = validate_grok_image_params(
            variant=variant_val,
            prompt=prompt_val,
            aspect_ratio=aspect_val,
            resolution=resolution_val,
            quality=quality_val,
            n=n_val,
            image_count=len(ref_frames),
        )

        upload_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((png_bytes, f"grok-ref-{idx}.png", "image/png"))

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(ref_frames),
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=True,
        )


class PoYoRecraft4(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Recraft4",
            display_name="PoYo Recraft v4.1",
            category=CATEGORY,
            description=(
                "Generate brand, editorial, and marketing raster images with PoYo Recraft v4.1 "
                "(Standard / Pro / Flash) with optional hex background and palette color control. "
                "Fixed pricing (2026-12-16): flash=1.4 / standard=7 / pro=42 PoYo credits per "
                "image."
            ),
            search_aliases=[
                "recraft",
                "recraft v4",
                "recraft-v4.1",
                "recraft-v4.1-pro",
                "recraft-v4.1-flash",
                "brand design",
                "color palette",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(RECRAFT_41_VARIANTS),
                    default="standard",
                    tooltip="standard (recraft-v4.1, 7 cr), pro (42 cr), or flash (1.4 cr).",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required prompt (1-10000 chars). Fixed pricing (2026-12-16): "
                        "flash=1.4, standard=7, pro=42 PoYo credits."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(RECRAFT_41_SIZES),
                    default="1:1",
                    tooltip="Output aspect ratio (1:1, 4:3, 3:4, 16:9, 9:16).",
                ),
                io.String.Input(
                    "background_color",
                    default="",
                    optional=True,
                    tooltip=(
                        "Optional preferred background color in 6-digit hex (e.g. '#F5E6DC'). "
                        "Converted to {r, g, b}. Leave blank to omit."
                    ),
                ),
                io.String.Input(
                    "colors",
                    default="",
                    optional=True,
                    tooltip=(
                        "Optional preferred palette as comma-separated 6-digit hex colors, "
                        "up to 10 (e.g. '#FF5733, #282C5C'). Leave blank to omit."
                    ),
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
        background_color: Any = "",
        colors: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "standard"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "1:1"))
        bg_val = str(_unwrap_scalar("background_color", background_color, ""))
        colors_val = str(_unwrap_scalar("colors", colors, ""))
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        model_id, input_data = validate_recraft_4_params(
            variant=variant_val,
            prompt=prompt_val,
            size=size_val,
            background_color=bg_val,
            colors=colors_val,
        )

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=[],
            image_count=0,
            has_mask=False,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=False,
        )


class PoYoIdeogram(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Ideogram",
            display_name="PoYo Ideogram v4.6",
            category=CATEGORY,
            description=(
                "Generate or edit 1-8 images with PoYo Ideogram v4.6 (accurate text rendering, "
                "transparent background, custom WxH up to 4K, auto-routes to ideogram-v4.6-edit "
                "when source_image is connected with optional mask & up to 4 references). "
                "Ref pricing (2026-12-16): T2I 2K 1.6-20 / 4K 12-40; Edit 2K 1.6-44 / 4K 12-120 "
                "PoYo credits per image. Connected media uploads to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "ideogram",
                "ideogram v4.6",
                "ideogram-v4.6",
                "ideogram-v4.6-edit",
                "typography",
                "text rendering",
                "transparent",
                "inpaint",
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
                        "Required prompt (1-10000 chars). Ref pricing (2026-12-16): "
                        "T2I 2K=1.6/6/12/20, 4K=12/24/40; Edit 2K=1.6/6/12/44, 4K=12/40/120."
                    ),
                ),
                io.Combo.Input(
                    "size",
                    options=list(IDEOGRAM_46_SIZES),
                    default="auto",
                    tooltip=(
                        "auto (~2K T2I or source geometry on edit), ratio preset, or 'custom' "
                        "(256-4096 step 32). Must be 'auto' with mask or edit_precision='high'."
                    ),
                ),
                io.Combo.Input(
                    "quality",
                    options=list(IDEOGRAM_46_QUALITIES),
                    default="medium",
                    tooltip=(
                        "very_low (2K <=4.19MP only), low, medium (default), or high."
                    ),
                ),
                io.Int.Input(
                    "n",
                    default=1,
                    min=IDEOGRAM_46_N_RANGE[0],
                    max=IDEOGRAM_46_N_RANGE[1],
                    step=1,
                    tooltip="Number of output images (1-8). Multiplies per-image credits.",
                ),
                io.Combo.Input(
                    "background",
                    options=list(IDEOGRAM_46_BACKGROUNDS),
                    default="default",
                    tooltip=(
                        "'default' omits background, 'transparent' returns alpha PNG, 'opaque' "
                        "forces solid fill. Not supported with edit_precision='high'."
                    ),
                ),
                io.Image.Input(
                    "source_image",
                    optional=True,
                    tooltip=(
                        "Single source image to edit (activates ideogram-v4.6-edit; must be "
                        "exactly 1 frame, 72h TTL temporary upload)."
                    ),
                ),
                io.Image.Input(
                    "reference_1",
                    optional=True,
                    tooltip=(
                        "Optional style/subject reference image for edit mode (batch/list "
                        "supported; max 4 total across reference_1..4, or max 3 with mask)."
                    ),
                ),
                io.Image.Input(
                    "reference_2",
                    optional=True,
                    tooltip="Optional additional style/subject reference image (edit mode).",
                ),
                io.Image.Input(
                    "reference_3",
                    optional=True,
                    tooltip="Optional additional style/subject reference image (edit mode).",
                ),
                io.Image.Input(
                    "reference_4",
                    optional=True,
                    tooltip="Optional additional style/subject reference image (edit mode).",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Optional edit mask for ideogram-v4.6-edit (M >= 0.5 encoded as "
                        "black=edit, white=keep per Ideogram spec). Must match source_image "
                        "dimensions and contain both editable and kept pixels."
                    ),
                ),
                io.Boolean.Input(
                    "invert_mask",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Swap editable (black) and preserved (white) mask regions.",
                ),
                io.Combo.Input(
                    "edit_precision",
                    options=list(IDEOGRAM_46_EDIT_PRECISIONS),
                    default="regular",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Edit mode only: 'regular' regenerates the image; 'high' restores "
                        "unchanged pixels (requires size='auto' and background='default')."
                    ),
                ),
                io.Combo.Input(
                    "context_window",
                    options=list(IDEOGRAM_46_CONTEXT_WINDOWS),
                    default="none",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Edit mode only: 'none' edits whole image; 'auto' edits only around the "
                        "mask (requires edit_precision='high' AND mask connected)."
                    ),
                ),
                io.Int.Input(
                    "custom_width",
                    default=1024,
                    min=IDEOGRAM_46_CUSTOM_MIN,
                    max=IDEOGRAM_46_CUSTOM_MAX,
                    step=IDEOGRAM_46_CUSTOM_STEP,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. 256-4096, multiple of 32.",
                ),
                io.Int.Input(
                    "custom_height",
                    default=1024,
                    min=IDEOGRAM_46_CUSTOM_MIN,
                    max=IDEOGRAM_46_CUSTOM_MAX,
                    step=IDEOGRAM_46_CUSTOM_STEP,
                    optional=True,
                    advanced=True,
                    tooltip="Used only when size='custom'. 256-4096, multiple of 32.",
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=IDEOGRAM_46_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Random seed 0..2147483647 (-1 omits seed for random output).",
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
        quality: Any = "medium",
        n: Any = 1,
        background: Any = "default",
        source_image: Any = None,
        reference_1: Any = None,
        reference_2: Any = None,
        reference_3: Any = None,
        reference_4: Any = None,
        mask: Any = None,
        invert_mask: Any = False,
        edit_precision: Any = "regular",
        context_window: Any = "none",
        custom_width: Any = 1024,
        custom_height: Any = 1024,
        seed: Any = -1,
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        size_val = str(_unwrap_scalar("size", size, "auto"))
        quality_val = str(_unwrap_scalar("quality", quality, "medium"))
        n_val = _unwrap_int_preserving_bool("n", n, 1)
        background_val = str(_unwrap_scalar("background", background, "default"))
        invert_mask_val = bool(_unwrap_scalar("invert_mask", invert_mask, False))
        edit_precision_val = str(_unwrap_scalar("edit_precision", edit_precision, "regular"))
        context_window_val = str(_unwrap_scalar("context_window", context_window, "none"))
        custom_width_val = _unwrap_int_preserving_bool("custom_width", custom_width, 1024)
        custom_height_val = _unwrap_int_preserving_bool("custom_height", custom_height, 1024)
        seed_val = _unwrap_int_preserving_bool("seed", seed, -1)
        poll_interval_val = float(_unwrap_scalar("poll_interval", poll_interval, 3.0))
        timeout_val = int(_unwrap_scalar("timeout", timeout, 600))

        source_frames = collect_reference_images(source_image, max_count=1000)
        ref_frames = collect_reference_images(
            reference_1, reference_2, reference_3, reference_4, max_count=1000
        )
        mask_tensor = _unwrap_optional_mask(mask)

        model_id, input_data = validate_ideogram_46_params(
            prompt=prompt_val,
            size=size_val,
            quality=quality_val,
            n=n_val,
            background=background_val,
            edit_precision=edit_precision_val,
            context_window=context_window_val,
            seed=seed_val,
            source_count=len(source_frames),
            ref_count=len(ref_frames),
            has_mask=mask_tensor is not None,
            custom_width=custom_width_val,
            custom_height=custom_height_val,
        )

        # Encode all images & validate/encode mask BEFORE uploading anything.
        upload_items: list[tuple[bytes, str, str]] = []
        source_hw: tuple[int, int] | None = None
        if source_frames:
            src_png, source_hw = await asyncio.to_thread(image_frame_to_png, source_frames[0])
            upload_items.append((src_png, "ideogram-source.png", "image/png"))

        for idx, frame in enumerate(ref_frames, start=1):
            ref_png, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            upload_items.append((ref_png, f"ideogram-ref-{idx}.png", "image/png"))

        if mask_tensor is not None:
            assert source_hw is not None
            mask_png = await asyncio.to_thread(
                _mask_tensor_to_ideogram_png,
                mask_tensor,
                expected_hw=source_hw,
                invert=invert_mask_val,
            )
            upload_items.append((mask_png, "ideogram-mask.png", "image/png"))

        if ref_frames:
            node_id = _node_unique_id(cls)
            _check_interrupted()
            client = _model_nodes.PoYoClient()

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
            input_data["image_urls"] = [uploaded_urls[0]]
            input_data["reference_image_urls"] = uploaded_urls[1 : 1 + len(ref_frames)]
            if mask_tensor is not None:
                input_data["mask_url"] = uploaded_urls[-1]

            return await _run_image_job(
                cls,
                model_id=model_id,
                input_data=input_data,
                upload_items=[],
                image_count=0,
                has_mask=False,
                poll_interval=poll_interval_val,
                timeout=timeout_val,
                allow_multi_output=True,
            )

        return await _run_image_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            upload_items=upload_items,
            image_count=len(source_frames),
            has_mask=mask_tensor is not None,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
            allow_multi_output=True,
        )


IMAGE_EXTRA_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoGptImage25,
    PoYoNanoBanana2,
    PoYoFluxImage,
    PoYoGrokImage,
    PoYoRecraft4,
    PoYoIdeogram,
]
