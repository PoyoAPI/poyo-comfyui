"""Single source of truth for additional dedicated PoYo V3 video node contracts.

Imported by both runtime node modules and catalog drift checks without
requiring ``comfy_api`` to be installed.
"""

from __future__ import annotations

from typing import Any

from .catalog_specs import VIDEO_IDS, check_contract

PRICING_SNAPSHOT_DATE = "2026-12-16"

# --- Seedance 2.5 (Standard / Flash) ---

SEEDANCE_25_VARIANTS = ("standard", "flash")
SEEDANCE_25_VARIANT_TO_MODEL = {
    "standard": "seedance-2.5",
    "flash": "seedance-2.5-flash",
}
SEEDANCE_25_MODELS = tuple(SEEDANCE_25_VARIANT_TO_MODEL.values())
SEEDANCE_25_DURATION_RANGE = (4, 30)
SEEDANCE_25_RESOLUTIONS = ("480p", "720p", "1080p", "4k")
SEEDANCE_25_RESOLUTIONS_BY_VARIANT = {
    "standard": ("480p", "720p", "1080p", "4k"),
    "flash": ("480p", "720p"),
}
SEEDANCE_25_ASPECT_RATIOS = ("auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
SEEDANCE_25_MAX_FRAMES = 2
SEEDANCE_25_MAX_REF_IMAGES_BY_VARIANT = {"standard": 30, "flash": 10}
SEEDANCE_25_MAX_REF_VIDEOS_BY_VARIANT = {"standard": 10, "flash": 5}
SEEDANCE_25_MAX_REF_AUDIOS_BY_VARIANT = {"standard": 10, "flash": 5}
SEEDANCE_25_STANDARD_MAX_TOTAL_REFS = 50
SEEDANCE_25_STANDARD_CREDIT_RULES = {
    "480p": {"with_video": 17, "without_video": 28},
    "720p": {"with_video": 38, "without_video": 63},
    "1080p": {"with_video": 68.5, "without_video": 114},
    "4k": {"with_video": 155, "without_video": 251},
}
SEEDANCE_25_FLASH_CREDIT_RULES = {
    "480p": {"with_video": 11.5, "without_video": 18.5},
    "720p": {"with_video": 25.5, "without_video": 41},
}

# --- FLUX 3.1 Video (Standard T2V / I2V / R2V + Fast T2V) ---

FLUX_31_VARIANTS = ("3.1", "3.1-fast")
FLUX_31_T2V_MODEL = "flux-3.1/text-to-video"
FLUX_31_I2V_MODEL = "flux-3.1/image-to-video"
FLUX_31_R2V_MODEL = "flux-3.1/reference-to-video"
FLUX_31_FAST_T2V_MODEL = "flux-3.1-fast/text-to-video"
FLUX_31_MODELS = (
    FLUX_31_T2V_MODEL,
    FLUX_31_I2V_MODEL,
    FLUX_31_R2V_MODEL,
    FLUX_31_FAST_T2V_MODEL,
)
FLUX_31_DURATION_RANGE = (5, 20)
FLUX_31_RESOLUTIONS = ("720p", "1080p")
FLUX_31_ASPECT_RATIOS = (
    "auto",
    "21:9",
    "2:1",
    "16:9",
    "4:3",
    "1:1",
    "3:4",
    "9:16",
    "9:21",
)
FLUX_31_I2V_MAX_IMAGES = 1
FLUX_31_R2V_MAX_REFS = 8
FLUX_31_T2V_I2V_CREDITS = {"720p": 24, "1080p": 44}
FLUX_31_R2V_CREDITS = {"720p": 26, "1080p": 46}
FLUX_31_FAST_CREDITS = {"720p": 20, "1080p": 40}

# --- Wan 3.0 Video (Standard / Prime x T2V / I2V / R2V) ---

WAN_30_TIERS = ("standard", "prime")
WAN_30_MODELS_BY_TIER_AND_MODE = {
    ("standard", "text-to-video"): "wan3.0-text-to-video",
    ("standard", "image-to-video"): "wan3.0-image-to-video",
    ("standard", "reference-to-video"): "wan3.0-reference-to-video",
    ("prime", "text-to-video"): "wan3.0-prime-text-to-video",
    ("prime", "image-to-video"): "wan3.0-prime-image-to-video",
    ("prime", "reference-to-video"): "wan3.0-prime-reference-to-video",
}
WAN_30_STANDARD_MODELS = (
    "wan3.0-text-to-video",
    "wan3.0-image-to-video",
    "wan3.0-reference-to-video",
)
WAN_30_PRIME_MODELS = (
    "wan3.0-prime-text-to-video",
    "wan3.0-prime-image-to-video",
    "wan3.0-prime-reference-to-video",
)
WAN_30_MODELS = (*WAN_30_STANDARD_MODELS, *WAN_30_PRIME_MODELS)
WAN_30_DURATION_RANGE = (2, 30)
WAN_30_RESOLUTIONS = ("480p", "720p", "1080p")
WAN_30_ASPECT_RATIOS = ("adaptive", "16:9", "4:3", "1:1", "3:4", "9:16")
WAN_30_PROMPT_MAX = 20000
WAN_30_SEED_MAX = 2147483647
WAN_30_MAX_FRAMES = 2
WAN_30_MAX_REF_IMAGES = 10
WAN_30_MAX_REF_VIDEOS = 5
WAN_30_MAX_REF_AUDIOS = 5
WAN_30_STANDARD_CREDITS = {"480p": 10, "720p": 20, "1080p": 40}
WAN_30_PRIME_CREDITS = {"480p": 13.6, "720p": 28, "1080p": 56}

# --- Hailuo Video (03 / 2.3) ---

HAILUO_VIDEO_VARIANTS = ("03", "2.3")
HAILUO_VIDEO_VARIANT_TO_MODEL = {
    "03": "hailuo-03",
    "2.3": "hailuo-2.3",
}
HAILUO_VIDEO_MODELS = tuple(HAILUO_VIDEO_VARIANT_TO_MODEL.values())
HAILUO_VIDEO_RESOLUTIONS = ("2K", "768p", "1080p")
HAILUO_03_DURATION_RANGE = (5, 15)
HAILUO_03_RESOLUTIONS = ("2K",)
HAILUO_03_ASPECT_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
HAILUO_03_PROMPT_MAX = 2000
HAILUO_03_MAX_FRAMES = 2
HAILUO_03_MAX_REF_IMAGES = 9
HAILUO_03_MAX_REF_VIDEOS = 3
HAILUO_03_MAX_REF_AUDIOS = 3
HAILUO_03_CREDITS_PER_SECOND = 21
HAILUO_03_FREE_REF_IMAGES = 5
HAILUO_03_EXTRA_REF_IMAGE_CREDITS = 6.4

HAILUO_23_DURATIONS = (6, 10)
HAILUO_23_RESOLUTIONS = ("768p", "1080p")
HAILUO_23_PROMPT_MAX = 5000
HAILUO_23_PRICE_TABLE = {
    "768p": {"6": 35, "10": 70},
    "1080p": {"6": 60},
}

# --- Grok Imagine Video 1.5 ---

GROK_VIDEO_15_MODEL = "grok-imagine-video-1.5"
GROK_VIDEO_15_DURATION_RANGE = (1, 15)
GROK_VIDEO_15_RESOLUTIONS = ("480p", "720p", "1080p")
GROK_VIDEO_15_REF_RESOLUTIONS = ("480p", "720p")
GROK_VIDEO_15_ASPECT_RATIOS = ("16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16")
GROK_VIDEO_15_PROMPT_MAX = 4096
GROK_VIDEO_15_MAX_FRAMES = 1
GROK_VIDEO_15_MAX_REF_IMAGES = 7
GROK_VIDEO_15_RESOLUTION_CREDITS = {"480p": 14.5, "720p": 25, "1080p": 45}
GROK_VIDEO_15_INPUT_IMAGE_CREDITS = 2

# --- Runway Gen-4.5 ---

RUNWAY_GEN45_MODEL = "runway-gen-4.5"
RUNWAY_GEN45_DURATIONS = ("5", "10")
RUNWAY_GEN45_DURATION_INTS = (5, 10)
RUNWAY_GEN45_ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
RUNWAY_GEN45_PROMPT_MAX = 1800
RUNWAY_GEN45_MAX_FRAMES = 1
RUNWAY_GEN45_SEED_MAX = 2147483647
RUNWAY_GEN45_DURATION_CREDITS = {"5": 75, "10": 150}

VIDEO_EXTRA_DEDICATED_MODEL_IDS: tuple[str, ...] = (
    *VIDEO_IDS,
    *SEEDANCE_25_MODELS,
    *FLUX_31_MODELS,
    *WAN_30_MODELS,
    *HAILUO_VIDEO_MODELS,
    GROK_VIDEO_15_MODEL,
    RUNWAY_GEN45_MODEL,
)


def _expect_equal(errors: list[str], label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def _expect_set_equal(
    errors: list[str], label: str, actual: Any, expected: tuple[Any, ...]
) -> None:
    actual_list = list(actual) if isinstance(actual, (list, tuple)) else actual
    if not isinstance(actual_list, list) or set(actual_list) != set(expected):
        errors.append(f"{label}: expected set {list(expected)!r}, got {actual!r}")


def check_video_extra_catalog_drift(schemas: dict[str, dict[str, Any]]) -> list[str]:
    """Compare all 20 extra dedicated video model contracts against catalog schemas."""
    errors: list[str] = []

    for model_id in VIDEO_EXTRA_DEDICATED_MODEL_IDS:
        live = schemas.get(model_id)
        if not isinstance(live, dict) or not live:
            errors.append(f"{model_id}: missing or empty catalog entry.")
            continue

        status = live.get("status")
        if status not in (None, "stable", "beta", "active"):
            errors.append(f"{model_id}: unexpected status={status!r}")

        schema = live.get("input_schema") or {}
        required = sorted(schema.get("required") or [])
        props = schema.get("properties") or {}
        billing = live.get("billing") or {}

        if model_id in VIDEO_IDS:
            errors.extend(check_contract(model_id, live))
        elif model_id == "seedance-2.5":
            _expect_equal(
                errors, f"{model_id}.required", required, ["duration", "prompt", "resolution"]
            )
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), SEEDANCE_25_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), SEEDANCE_25_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"),
                list(SEEDANCE_25_RESOLUTIONS_BY_VARIANT["standard"]),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), SEEDANCE_25_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), SEEDANCE_25_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_image_urls.maxItems",
                props.get("reference_image_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_IMAGES_BY_VARIANT["standard"],
            )
            _expect_equal(
                errors, f"{model_id}.reference_video_urls.maxItems",
                props.get("reference_video_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_VIDEOS_BY_VARIANT["standard"],
            )
            _expect_equal(
                errors, f"{model_id}.reference_audio_urls.maxItems",
                props.get("reference_audio_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_AUDIOS_BY_VARIANT["standard"],
            )
            _expect_equal(
                errors, f"{model_id}.generate_audio.type",
                props.get("generate_audio", {}).get("type"), "boolean",
            )
            _expect_equal(
                errors, f"{model_id}.billing.credit_rules",
                billing.get("credit_rules"), SEEDANCE_25_STANDARD_CREDIT_RULES,
            )

        elif model_id == "seedance-2.5-flash":
            _expect_equal(errors, f"{model_id}.required", required, ["duration", "prompt"])
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), SEEDANCE_25_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), SEEDANCE_25_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"),
                list(SEEDANCE_25_RESOLUTIONS_BY_VARIANT["flash"]),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), SEEDANCE_25_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), SEEDANCE_25_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_image_urls.maxItems",
                props.get("reference_image_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_IMAGES_BY_VARIANT["flash"],
            )
            _expect_equal(
                errors, f"{model_id}.reference_video_urls.maxItems",
                props.get("reference_video_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_VIDEOS_BY_VARIANT["flash"],
            )
            _expect_equal(
                errors, f"{model_id}.reference_audio_urls.maxItems",
                props.get("reference_audio_urls", {}).get("maxItems"),
                SEEDANCE_25_MAX_REF_AUDIOS_BY_VARIANT["flash"],
            )
            _expect_equal(
                errors, f"{model_id}.generate_audio.type",
                props.get("generate_audio", {}).get("type"), "boolean",
            )
            _expect_equal(
                errors, f"{model_id}.billing.credit_rules",
                billing.get("credit_rules"), SEEDANCE_25_FLASH_CREDIT_RULES,
            )

        elif model_id in FLUX_31_MODELS:
            expected_req = ["image_urls", "prompt"] if model_id == FLUX_31_I2V_MODEL else ["prompt"]
            _expect_equal(errors, f"{model_id}.required", required, expected_req)
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), FLUX_31_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), FLUX_31_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"), list(FLUX_31_RESOLUTIONS),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), FLUX_31_ASPECT_RATIOS,
            )
            if model_id == FLUX_31_I2V_MODEL:
                _expect_equal(
                    errors, f"{model_id}.image_urls.maxItems",
                    props.get("image_urls", {}).get("maxItems"), FLUX_31_I2V_MAX_IMAGES,
                )
            elif model_id == FLUX_31_R2V_MODEL:
                _expect_equal(
                    errors, f"{model_id}.image_urls.maxItems",
                    props.get("image_urls", {}).get("maxItems"), FLUX_31_R2V_MAX_REFS,
                )
                _expect_equal(
                    errors, f"{model_id}.reference_video_urls.maxItems",
                    props.get("reference_video_urls", {}).get("maxItems"), FLUX_31_R2V_MAX_REFS,
                )
                _expect_equal(
                    errors, f"{model_id}.reference_audio_urls.maxItems",
                    props.get("reference_audio_urls", {}).get("maxItems"), FLUX_31_R2V_MAX_REFS,
                )
                if "reference_image_urls" in props:
                    errors.append(
                        f"{model_id}: unexpected reference_image_urls property in schema."
                    )
            expected_rates = (
                FLUX_31_FAST_CREDITS
                if model_id == FLUX_31_FAST_T2V_MODEL
                else FLUX_31_R2V_CREDITS
                if model_id == FLUX_31_R2V_MODEL
                else FLUX_31_T2V_I2V_CREDITS
            )
            _expect_equal(
                errors, f"{model_id}.billing.resolution_credits_per_second",
                billing.get("resolution_credits_per_second"), expected_rates,
            )

        elif model_id in WAN_30_MODELS:
            _expect_equal(
                errors, f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"), WAN_30_PROMPT_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), WAN_30_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), WAN_30_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"), list(WAN_30_RESOLUTIONS),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), WAN_30_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.audio.type",
                props.get("audio", {}).get("type"), "boolean",
            )
            _expect_equal(
                errors, f"{model_id}.enable_safety_checker.type",
                props.get("enable_safety_checker", {}).get("type"), "boolean",
            )
            _expect_equal(
                errors, f"{model_id}.seed.maximum",
                props.get("seed", {}).get("maximum"), WAN_30_SEED_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), WAN_30_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_image_urls.maxItems",
                props.get("reference_image_urls", {}).get("maxItems"), WAN_30_MAX_REF_IMAGES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_video_urls.maxItems",
                props.get("reference_video_urls", {}).get("maxItems"), WAN_30_MAX_REF_VIDEOS,
            )
            _expect_equal(
                errors, f"{model_id}.reference_audio_urls.maxItems",
                props.get("reference_audio_urls", {}).get("maxItems"), WAN_30_MAX_REF_AUDIOS,
            )
            expected_wan_credits = (
                WAN_30_PRIME_CREDITS if model_id in WAN_30_PRIME_MODELS else WAN_30_STANDARD_CREDITS
            )
            _expect_equal(
                errors, f"{model_id}.billing.resolution_credits",
                billing.get("resolution_credits"), expected_wan_credits,
            )

        elif model_id == "hailuo-03":
            _expect_equal(errors, f"{model_id}.required", required, ["prompt"])
            _expect_equal(
                errors, f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"), HAILUO_03_PROMPT_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), HAILUO_03_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), HAILUO_03_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"), list(HAILUO_03_RESOLUTIONS),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), HAILUO_03_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), HAILUO_03_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_image_urls.maxItems",
                props.get("reference_image_urls", {}).get("maxItems"), HAILUO_03_MAX_REF_IMAGES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_video_urls.maxItems",
                props.get("reference_video_urls", {}).get("maxItems"), HAILUO_03_MAX_REF_VIDEOS,
            )
            _expect_equal(
                errors, f"{model_id}.reference_audio_urls.maxItems",
                props.get("reference_audio_urls", {}).get("maxItems"), HAILUO_03_MAX_REF_AUDIOS,
            )
            params = billing.get("parameters") or {}
            _expect_equal(
                errors, f"{model_id}.billing.parameters.credits_per_second",
                params.get("credits_per_second"), HAILUO_03_CREDITS_PER_SECOND,
            )
            _expect_equal(
                errors, f"{model_id}.billing.parameters.free_reference_images",
                params.get("free_reference_images"), HAILUO_03_FREE_REF_IMAGES,
            )
            _expect_equal(
                errors, f"{model_id}.billing.parameters.extra_reference_image_credits",
                params.get("extra_reference_image_credits"), HAILUO_03_EXTRA_REF_IMAGE_CREDITS,
            )

        elif model_id == "hailuo-2.3":
            _expect_equal(errors, f"{model_id}.required", required, ["prompt"])
            _expect_equal(
                errors, f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"), HAILUO_23_PROMPT_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.duration.enum",
                props.get("duration", {}).get("enum"), list(HAILUO_23_DURATIONS),
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"), list(HAILUO_23_RESOLUTIONS),
            )
            _expect_equal(
                errors, f"{model_id}.start_image_url.type",
                props.get("start_image_url", {}).get("type"), "string",
            )
            _expect_equal(
                errors, f"{model_id}.prompt_optimizer.type",
                props.get("prompt_optimizer", {}).get("type"), "boolean",
            )
            _expect_equal(
                errors, f"{model_id}.billing.price_table",
                billing.get("price_table"), HAILUO_23_PRICE_TABLE,
            )

        elif model_id == GROK_VIDEO_15_MODEL:
            _expect_equal(errors, f"{model_id}.required", required, ["prompt"])
            _expect_equal(
                errors, f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"), GROK_VIDEO_15_PROMPT_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"), GROK_VIDEO_15_DURATION_RANGE[0],
            )
            _expect_equal(
                errors, f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"), GROK_VIDEO_15_DURATION_RANGE[1],
            )
            _expect_equal(
                errors, f"{model_id}.resolution.enum",
                props.get("resolution", {}).get("enum"), list(GROK_VIDEO_15_RESOLUTIONS),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), GROK_VIDEO_15_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), GROK_VIDEO_15_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.reference_image_urls.maxItems",
                props.get("reference_image_urls", {}).get("maxItems"), GROK_VIDEO_15_MAX_REF_IMAGES,
            )
            _expect_equal(
                errors, f"{model_id}.billing.resolution_credits",
                billing.get("resolution_credits"), GROK_VIDEO_15_RESOLUTION_CREDITS,
            )
            _expect_equal(
                errors, f"{model_id}.billing.input_image_credits",
                billing.get("input_image_credits"), GROK_VIDEO_15_INPUT_IMAGE_CREDITS,
            )

        elif model_id == RUNWAY_GEN45_MODEL:
            _expect_equal(errors, f"{model_id}.required", required, ["prompt"])
            _expect_equal(
                errors, f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"), RUNWAY_GEN45_PROMPT_MAX,
            )
            _expect_equal(
                errors, f"{model_id}.duration.enum",
                props.get("duration", {}).get("enum"), list(RUNWAY_GEN45_DURATION_INTS),
            )
            _expect_set_equal(
                errors, f"{model_id}.aspect_ratio.enum",
                props.get("aspect_ratio", {}).get("enum"), RUNWAY_GEN45_ASPECT_RATIOS,
            )
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), RUNWAY_GEN45_MAX_FRAMES,
            )
            _expect_equal(
                errors, f"{model_id}.seed.type",
                props.get("seed", {}).get("type"), "integer",
            )
            _expect_equal(
                errors, f"{model_id}.billing.duration_credits",
                billing.get("duration_credits"), RUNWAY_GEN45_DURATION_CREDITS,
            )

    return errors
