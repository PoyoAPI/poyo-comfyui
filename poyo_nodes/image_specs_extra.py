"""Single source of truth for extra dedicated PoYo V3 image node contracts & billing snapshots.

Covers 25 PoYo image model IDs across 7 dedicated ComfyUI V3 nodes:
- GPT Image 2.5 (sunburst, flare)
- Nano Banana 2 / Pro (2.1, 2-official[-edit], 2-lite[-edit], pro[-edit])
- Muse Image 2
- FLUX Image (3.1, 3.1-fast, 3-klein[-edit], 2-pro[-edit], 2-flex[-edit])
- Grok Imagine Image (2.0, quality)
- Recraft v4.1 (standard, pro, flash)
- Ideogram v4.6 (ideogram-v4.6, ideogram-v4.6-edit)

Safe to import without `comfy_api` installed (used by runtime nodes and drift checks).
"""

from __future__ import annotations

from typing import Any

from .catalog_specs import FLUX_31_IMAGES, IMAGE_IDS, check_contract, fields
from .model_specs import IMAGE_BACKGROUNDS, PRICING_SNAPSHOT_DATE

__all__ = [
    "PRICING_SNAPSHOT_DATE",
    "IMAGE_BACKGROUNDS",
    "IMAGE_EXTRA_DEDICATED_MODEL_IDS",
    "check_image_extra_catalog_drift",
]

# --- GPT Image 2.5 ---

GPT_IMAGE_25_VARIANTS = ("sunburst", "flare")
GPT_IMAGE_25_MODELS = tuple(f"gpt-image-2.5-{v}" for v in GPT_IMAGE_25_VARIANTS)
GPT_IMAGE_25_QUALITIES = ("low", "medium", "high", "xhigh", "max")
GPT_IMAGE_25_PRESET_SIZES = (
    "auto",
    "1:1",
    "2:3",
    "3:2",
    "4:3",
    "3:4",
    "4:5",
    "5:4",
    "16:9",
    "9:16",
    "21:9",
)
GPT_IMAGE_25_SIZES = ("match_reference", *GPT_IMAGE_25_PRESET_SIZES, "custom")
GPT_IMAGE_25_RESOLUTIONS = ("1K", "2K", "4K")
GPT_IMAGE_25_FORMATS = ("png", "webp", "jpeg")
GPT_IMAGE_25_MAX_IMAGES = 16
GPT_IMAGE_25_PROMPT_MIN = 1
GPT_IMAGE_25_PROMPT_MAX = 32000
GPT_IMAGE_25_MIN_CUSTOM_PIXELS = 655_360
GPT_IMAGE_25_MAX_CUSTOM_PIXELS = 8_294_400
GPT_IMAGE_25_MAX_CUSTOM_EDGE = 3840
GPT_IMAGE_25_MAX_CUSTOM_RATIO = 3
GPT_IMAGE_25_PRICE_TABLE = {
    "1K": {"low": 1.31, "medium": 2.95, "high": 10.58, "xhigh": 18.76, "max": 42.18},
    "2K": {"low": 3.5, "medium": 6.5, "high": 21.48, "xhigh": 38.1, "max": 85.66},
    "4K": {"low": 5.5, "medium": 10.5, "high": 35.64, "xhigh": 63.28, "max": 142.34},
}
GPT_IMAGE_25_REF_1K_HIGH_CREDITS = 10.58
GPT_IMAGE_25_REF_INPUT_IMAGE_CREDITS = 2.5

# --- Nano Banana 2 / Pro ---

NANO_BANANA_2_VARIANTS = ("2.1", "2-official", "2-lite", "pro")
NANO_BANANA_2_VARIANT_TO_MODELS = {
    "2.1": ("nano-banana-2.1", "nano-banana-2.1"),
    "2-official": ("nano-banana-2-official", "nano-banana-2-official-edit"),
    "2-lite": ("nano-banana-2-lite", "nano-banana-2-lite-edit"),
    "pro": ("nano-banana-pro", "nano-banana-pro-edit"),
}
NANO_BANANA_2_MODELS = (
    "nano-banana-2.1",
    "nano-banana-2-official",
    "nano-banana-2-official-edit",
    "nano-banana-2-lite",
    "nano-banana-2-lite-edit",
    "nano-banana-pro",
    "nano-banana-pro-edit",
)
NANO_BANANA_2_STANDARD_SIZES = (
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
)
NANO_BANANA_2_EXTREME_SIZES = ("4:1", "1:4", "8:1", "1:8")
NANO_BANANA_2_ALL_SIZES = ("auto", *NANO_BANANA_2_STANDARD_SIZES, *NANO_BANANA_2_EXTREME_SIZES)
NANO_BANANA_21_SIZES = ("auto", *NANO_BANANA_2_STANDARD_SIZES)
NANO_BANANA_2_OFFICIAL_SIZES = NANO_BANANA_2_ALL_SIZES
NANO_BANANA_2_LITE_SIZES = NANO_BANANA_2_STANDARD_SIZES
NANO_BANANA_PRO_SIZES = ("auto", *NANO_BANANA_2_STANDARD_SIZES)

NANO_BANANA_2_RESOLUTIONS = ("default", "0.5K", "1K", "2K", "4K")
NANO_BANANA_21_RESOLUTIONS = ("1K", "2K", "4K")
NANO_BANANA_2_OFFICIAL_RESOLUTIONS = ("0.5K", "1K", "2K", "4K")
NANO_BANANA_PRO_RESOLUTIONS = ("1K", "2K", "4K")

NANO_BANANA_2_FORMATS = ("default", "png", "jpg", "jpeg", "webp")
NANO_BANANA_2_OFFICIAL_FORMATS = ("png", "jpg", "jpeg", "webp")
NANO_BANANA_PRO_FORMATS = ("png", "jpg")

NANO_BANANA_2_MAX_IMAGES_BY_VARIANT = {
    "2.1": 10,
    "2-official": 14,
    "2-lite": 14,
    "pro": 14,
}
NANO_BANANA_2_PROMPT_MAX_BY_VARIANT = {
    "2.1": 20000,
    "2-official": 20000,
    "2-lite": 20000,
    "pro": 10000,
}
NANO_BANANA_2_SEED_MAX = 2147483647
NANO_BANANA_21_RESOLUTION_CREDITS = {"1K": 4, "2K": 6, "4K": 10}
NANO_BANANA_2_OFFICIAL_RESOLUTION_CREDITS = {"0.5K": 7, "1K": 10, "2K": 15, "4K": 20}
NANO_BANANA_2_LITE_FIXED_CREDITS = 5
NANO_BANANA_PRO_RESOLUTION_CREDITS = {"1K": 18, "2K": 18, "4K": 35}

# --- FLUX Image ---

FLUX_IMAGE_VARIANTS = ("3-klein", "2-pro", "2-flex", *FLUX_31_IMAGES)
FLUX_IMAGE_VARIANT_TO_MODELS = {
    "3-klein": ("flux-3-klein", "flux-3-klein-edit"),
    "2-pro": ("flux-2-pro", "flux-2-pro-edit"),
    "2-flex": ("flux-2-flex", "flux-2-flex-edit"),
}
FLUX_IMAGE_MODELS = (
    "flux-3-klein",
    "flux-3-klein-edit",
    "flux-2-pro",
    "flux-2-pro-edit",
    "flux-2-flex",
    "flux-2-flex-edit",
)
FLUX_COMMON_RATIO_SIZES = ("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3")
FLUX_3_KLEIN_PRESET_SIZES = FLUX_COMMON_RATIO_SIZES
FLUX_2_SIZES = (*FLUX_COMMON_RATIO_SIZES, "auto")
FLUX_IMAGE_SIZES = tuple(
    dict.fromkeys((*FLUX_2_SIZES, "custom", *fields(FLUX_31_IMAGES["3.1"])["size"]["enum"]))
)

FLUX_IMAGE_RESOLUTIONS = ("1K", "2K", "4K")
FLUX_3_KLEIN_RESOLUTIONS = ("1K", "2K", "4K")
FLUX_2_RESOLUTIONS = ("1K", "2K")

FLUX_IMAGE_FORMATS = ("default", "png", "jpeg", "webp")
FLUX_3_KLEIN_FORMATS = ("jpeg", "png", "webp")

FLUX_3_KLEIN_MAX_IMAGES = 10
FLUX_2_MAX_IMAGES = 8
FLUX_3_KLEIN_N_RANGE = (1, 4)
FLUX_3_KLEIN_CUSTOM_MIN = 256
FLUX_3_KLEIN_CUSTOM_MAX = 4096
FLUX_3_KLEIN_CUSTOM_STEP = 16
FLUX_2_PROMPT_MIN = 3
FLUX_2_PROMPT_MAX = 5000

FLUX_3_KLEIN_RESOLUTION_CREDITS = {"1K": 1.8, "2K": 2.8, "4K": 7.2}
FLUX_2_PRO_RESOLUTION_CREDITS = {"1K": 6, "2K": 9}
FLUX_2_FLEX_RESOLUTION_CREDITS = {"1K": 18, "2K": 27}

# --- Grok Imagine Image ---

GROK_IMAGE_VARIANTS = ("2.0", "quality")
GROK_IMAGE_VARIANT_TO_MODEL = {
    "2.0": "grok-imagine-image-2.0",
    "quality": "grok-imagine-image-quality",
}
GROK_IMAGE_MODELS = tuple(GROK_IMAGE_VARIANT_TO_MODEL.values())
GROK_IMAGE_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "9:16", "16:9")
GROK_IMAGE_RESOLUTIONS = ("1K", "2K")
GROK_IMAGE_20_QUALITIES = ("low", "medium")
GROK_IMAGE_QUALITIES = ("default", "medium", "low")
GROK_IMAGE_MAX_IMAGES = 3
GROK_IMAGE_N_RANGE = (1, 4)
GROK_IMAGE_20_PROMPT_MAX = 8000
GROK_IMAGE_20_PRICE_TABLE = {
    "1K": {"low": 8, "medium": 12},
    "2K": {"low": 12, "medium": 16},
}
GROK_IMAGE_QUALITY_RESOLUTION_CREDITS = {"1K": 8, "2K": 11}
GROK_IMAGE_INPUT_IMAGE_CREDITS = 2

# --- Recraft v4.1 ---

RECRAFT_41_VARIANTS = ("standard", "pro", "flash")
RECRAFT_41_VARIANT_TO_MODEL = {
    "standard": "recraft-v4.1",
    "pro": "recraft-v4.1-pro",
    "flash": "recraft-v4.1-flash",
}
RECRAFT_41_MODELS = tuple(RECRAFT_41_VARIANT_TO_MODEL.values())
RECRAFT_41_SIZES = ("1:1", "4:3", "3:4", "16:9", "9:16")
RECRAFT_41_PROMPT_MIN = 1
RECRAFT_41_PROMPT_MAX = 10000
RECRAFT_41_MAX_COLORS = 10
RECRAFT_41_CREDITS_BY_MODEL = {
    "recraft-v4.1": 7,
    "recraft-v4.1-pro": 42,
    "recraft-v4.1-flash": 1.4,
}

# --- Ideogram v4.6 ---

IDEOGRAM_46_T2I_MODEL = "ideogram-v4.6"
IDEOGRAM_46_EDIT_MODEL = "ideogram-v4.6-edit"
IDEOGRAM_46_MODELS = (IDEOGRAM_46_T2I_MODEL, IDEOGRAM_46_EDIT_MODEL)
IDEOGRAM_46_PRESET_SIZES = ("auto", "1:1", "1:1 HD", "4:3", "3:4", "16:9", "9:16")
IDEOGRAM_46_SIZES = (*IDEOGRAM_46_PRESET_SIZES, "custom")
IDEOGRAM_46_QUALITIES = ("very_low", "low", "medium", "high")
IDEOGRAM_46_CATALOG_BACKGROUNDS = ("transparent", "opaque")
IDEOGRAM_46_BACKGROUNDS = ("default", *IDEOGRAM_46_CATALOG_BACKGROUNDS)
IDEOGRAM_46_EDIT_PRECISIONS = ("regular", "high")
IDEOGRAM_46_CONTEXT_WINDOWS = ("none", "auto")
IDEOGRAM_46_PROMPT_MIN = 1
IDEOGRAM_46_PROMPT_MAX = 10000
IDEOGRAM_46_N_RANGE = (1, 8)
IDEOGRAM_46_SEED_MAX = 2147483647
IDEOGRAM_46_CUSTOM_MIN = 256
IDEOGRAM_46_CUSTOM_MAX = 4096
IDEOGRAM_46_CUSTOM_STEP = 32
IDEOGRAM_46_MAX_ASPECT_RATIO = 6
IDEOGRAM_46_MAX_2K_PIXELS = 2048 * 2048
IDEOGRAM_46_MAX_REF_IMAGES = 4
IDEOGRAM_46_MAX_REF_IMAGES_WITH_MASK = 3
IDEOGRAM_46_T2I_CREDITS = {
    "2K": {"very_low": 1.6, "low": 6, "medium": 12, "high": 20},
    "4K": {"low": 12, "medium": 24, "high": 40},
}
IDEOGRAM_46_EDIT_CREDITS = {
    "2K": {"very_low": 1.6, "low": 6, "medium": 12, "high": 44},
    "4K": {"low": 12, "medium": 40, "high": 120},
}

IMAGE_EXTRA_DEDICATED_MODEL_IDS: tuple[str, ...] = (
    *IMAGE_IDS,
    *GPT_IMAGE_25_MODELS,
    *NANO_BANANA_2_MODELS,
    *FLUX_IMAGE_MODELS,
    *GROK_IMAGE_MODELS,
    *RECRAFT_41_MODELS,
    *IDEOGRAM_46_MODELS,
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


def _check_single_model_contract(model_id: str, live: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not live:
        return [f"{model_id}: empty catalog response."]

    status = live.get("status")
    if status not in (None, "stable", "beta", "active"):
        errors.append(f"{model_id}: unexpected status={status!r}")

    schema = live.get("input_schema") or {}
    required = schema.get("required") or []
    props = schema.get("properties") or {}
    billing = live.get("billing") or {}

    if model_id in IMAGE_IDS:
        errors.extend(check_contract(model_id, live))
    elif model_id in GPT_IMAGE_25_MODELS:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            GPT_IMAGE_25_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            GPT_IMAGE_25_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.quality.enum", props.get("quality", {}).get("enum"),
            list(GPT_IMAGE_25_QUALITIES),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(GPT_IMAGE_25_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IMAGE_BACKGROUNDS),
        )
        _expect_set_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            GPT_IMAGE_25_FORMATS,
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            GPT_IMAGE_25_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.price_table", billing.get("price_table"),
            GPT_IMAGE_25_PRICE_TABLE,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), GPT_IMAGE_25_REF_INPUT_IMAGE_CREDITS,
        )

    elif model_id == "nano-banana-2.1":
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"), 1
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["2.1"],
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            NANO_BANANA_21_SIZES,
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(NANO_BANANA_21_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            NANO_BANANA_2_MAX_IMAGES_BY_VARIANT["2.1"],
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), NANO_BANANA_21_RESOLUTION_CREDITS,
        )

    elif model_id in ("nano-banana-2-official", "nano-banana-2-official-edit"):
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["2-official"],
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            NANO_BANANA_2_OFFICIAL_SIZES,
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(NANO_BANANA_2_OFFICIAL_RESOLUTIONS),
        )
        _expect_set_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            NANO_BANANA_2_OFFICIAL_FORMATS,
        )
        _expect_equal(errors, f"{model_id}.seed.type", props.get("seed", {}).get("type"), "integer")
        _expect_equal(
            errors, f"{model_id}.google_search.type",
            props.get("google_search", {}).get("type"), "boolean",
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), NANO_BANANA_2_OFFICIAL_RESOLUTION_CREDITS,
        )

    elif model_id in ("nano-banana-2-lite", "nano-banana-2-lite-edit"):
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            NANO_BANANA_2_LITE_SIZES,
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            NANO_BANANA_2_MAX_IMAGES_BY_VARIANT["2-lite"],
        )
        for absent in ("resolution", "seed", "output_format"):
            if absent in props:
                errors.append(f"{model_id}: unexpected property '{absent}' now present in schema")
        _expect_equal(
            errors, f"{model_id}.billing.credits", billing.get("credits"),
            NANO_BANANA_2_LITE_FIXED_CREDITS,
        )

    elif model_id in ("nano-banana-pro", "nano-banana-pro-edit"):
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["pro"],
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            NANO_BANANA_PRO_SIZES,
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(NANO_BANANA_PRO_RESOLUTIONS),
        )
        _expect_set_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            NANO_BANANA_PRO_FORMATS,
        )
        _expect_equal(errors, f"{model_id}.n.enum", props.get("n", {}).get("enum"), [1])
        _expect_equal(
            errors, f"{model_id}.enable_web_search.type",
            props.get("enable_web_search", {}).get("type"), "boolean",
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), NANO_BANANA_PRO_RESOLUTION_CREDITS,
        )

    elif model_id in ("flux-3-klein", "flux-3-klein-edit"):
        expected_req = ["image_urls", "prompt"] if model_id.endswith("-edit") else ["prompt"]
        _expect_equal(errors, f"{model_id}.required", sorted(required), expected_req)
        _expect_equal(
            errors, f"{model_id}.n.minimum", props.get("n", {}).get("minimum"),
            FLUX_3_KLEIN_N_RANGE[0],
        )
        _expect_equal(
            errors, f"{model_id}.n.maximum", props.get("n", {}).get("maximum"),
            FLUX_3_KLEIN_N_RANGE[1],
        )
        size_prop = props.get("size", {})
        size_one_of = size_prop.get("oneOf") or []
        first_branch = size_one_of[0] if size_one_of and isinstance(size_one_of[0], dict) else {}
        size_enum = first_branch.get("enum")
        _expect_set_equal(
            errors, f"{model_id}.size.oneOf[0].enum", size_enum, FLUX_3_KLEIN_PRESET_SIZES
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(FLUX_3_KLEIN_RESOLUTIONS),
        )
        _expect_set_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            FLUX_3_KLEIN_FORMATS,
        )
        _expect_equal(
            errors, f"{model_id}.enable_safety_checker.type",
            props.get("enable_safety_checker", {}).get("type"), "boolean",
        )
        if model_id.endswith("-edit"):
            _expect_equal(
                errors, f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"), FLUX_3_KLEIN_MAX_IMAGES,
            )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), FLUX_3_KLEIN_RESOLUTION_CREDITS,
        )

    elif model_id in ("flux-2-pro", "flux-2-pro-edit", "flux-2-flex", "flux-2-flex-edit"):
        _expect_equal(
            errors, f"{model_id}.required", sorted(required), ["prompt", "resolution", "size"]
        )
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            FLUX_2_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            FLUX_2_PROMPT_MAX,
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"), FLUX_2_SIZES
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(FLUX_2_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            FLUX_2_MAX_IMAGES,
        )
        expected_credits = (
            FLUX_2_PRO_RESOLUTION_CREDITS
            if model_id.startswith("flux-2-pro")
            else FLUX_2_FLEX_RESOLUTION_CREDITS
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), expected_credits,
        )

    elif model_id == "grok-imagine-image-2.0":
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"), 1
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            GROK_IMAGE_20_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.n.minimum", props.get("n", {}).get("minimum"),
            GROK_IMAGE_N_RANGE[0],
        )
        _expect_equal(
            errors, f"{model_id}.n.maximum", props.get("n", {}).get("maximum"),
            GROK_IMAGE_N_RANGE[1],
        )
        _expect_set_equal(
            errors, f"{model_id}.aspect_ratio.enum", props.get("aspect_ratio", {}).get("enum"),
            GROK_IMAGE_ASPECT_RATIOS,
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(GROK_IMAGE_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.quality.enum", props.get("quality", {}).get("enum"),
            list(GROK_IMAGE_20_QUALITIES),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            GROK_IMAGE_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.price_table", billing.get("price_table"),
            GROK_IMAGE_20_PRICE_TABLE,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), GROK_IMAGE_INPUT_IMAGE_CREDITS,
        )

    elif model_id == "grok-imagine-image-quality":
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.n.minimum", props.get("n", {}).get("minimum"),
            GROK_IMAGE_N_RANGE[0],
        )
        _expect_set_equal(
            errors, f"{model_id}.aspect_ratio.enum", props.get("aspect_ratio", {}).get("enum"),
            GROK_IMAGE_ASPECT_RATIOS,
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(GROK_IMAGE_RESOLUTIONS),
        )
        if "quality" in props:
            errors.append(f"{model_id}: unexpected property 'quality' now present in schema")
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            GROK_IMAGE_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), GROK_IMAGE_QUALITY_RESOLUTION_CREDITS,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), GROK_IMAGE_INPUT_IMAGE_CREDITS,
        )

    elif model_id in RECRAFT_41_MODELS:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            RECRAFT_41_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            RECRAFT_41_PROMPT_MAX,
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"), RECRAFT_41_SIZES
        )
        _expect_equal(
            errors, f"{model_id}.colors.maxItems", props.get("colors", {}).get("maxItems"),
            RECRAFT_41_MAX_COLORS,
        )
        if "background_color" not in props:
            errors.append(f"{model_id}: missing expected 'background_color' property")
        _expect_equal(
            errors, f"{model_id}.billing.credits", billing.get("credits"),
            RECRAFT_41_CREDITS_BY_MODEL[model_id],
        )

    elif model_id == IDEOGRAM_46_T2I_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            IDEOGRAM_46_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            IDEOGRAM_46_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.n.minimum", props.get("n", {}).get("minimum"),
            IDEOGRAM_46_N_RANGE[0],
        )
        _expect_equal(
            errors, f"{model_id}.n.maximum", props.get("n", {}).get("maximum"),
            IDEOGRAM_46_N_RANGE[1],
        )
        _expect_equal(errors, f"{model_id}.seed.minimum", props.get("seed", {}).get("minimum"), 0)
        _expect_equal(
            errors, f"{model_id}.seed.maximum", props.get("seed", {}).get("maximum"),
            IDEOGRAM_46_SEED_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.quality.enum", props.get("quality", {}).get("enum"),
            list(IDEOGRAM_46_QUALITIES),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IDEOGRAM_46_CATALOG_BACKGROUNDS),
        )
        _expect_equal(
            errors, f"{model_id}.billing.size_quality_credits",
            billing.get("size_quality_credits"), IDEOGRAM_46_T2I_CREDITS,
        )

    elif model_id == IDEOGRAM_46_EDIT_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["image_urls", "prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            IDEOGRAM_46_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            IDEOGRAM_46_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.n.minimum", props.get("n", {}).get("minimum"),
            IDEOGRAM_46_N_RANGE[0],
        )
        _expect_equal(
            errors, f"{model_id}.n.maximum", props.get("n", {}).get("maximum"),
            IDEOGRAM_46_N_RANGE[1],
        )
        _expect_equal(errors, f"{model_id}.seed.minimum", props.get("seed", {}).get("minimum"), 0)
        _expect_equal(
            errors, f"{model_id}.seed.maximum", props.get("seed", {}).get("maximum"),
            IDEOGRAM_46_SEED_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.quality.enum", props.get("quality", {}).get("enum"),
            list(IDEOGRAM_46_QUALITIES),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IDEOGRAM_46_CATALOG_BACKGROUNDS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.minItems", props.get("image_urls", {}).get("minItems"),
            1,
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            1,
        )
        _expect_equal(
            errors, f"{model_id}.reference_image_urls.maxItems",
            props.get("reference_image_urls", {}).get("maxItems"), IDEOGRAM_46_MAX_REF_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.edit_precision.enum",
            props.get("edit_precision", {}).get("enum"), list(IDEOGRAM_46_EDIT_PRECISIONS),
        )
        _expect_equal(
            errors, f"{model_id}.context_window.enum",
            props.get("context_window", {}).get("enum"), list(IDEOGRAM_46_CONTEXT_WINDOWS),
        )
        _expect_equal(
            errors, f"{model_id}.billing.size_quality_credits",
            billing.get("size_quality_credits"), IDEOGRAM_46_EDIT_CREDITS,
        )

    return errors


def check_image_extra_catalog_drift(schemas: dict[str, dict[str, Any]]) -> list[str]:
    """Validate all 25 extra image model contracts against live or snapshot catalog schemas."""
    errors: list[str] = []
    for model_id in IMAGE_EXTRA_DEDICATED_MODEL_IDS:
        live = schemas.get(model_id)
        if not isinstance(live, dict) or not live:
            errors.append(f"{model_id}: missing from catalog schemas.")
            continue
        errors.extend(_check_single_model_contract(model_id, live))
    return errors
