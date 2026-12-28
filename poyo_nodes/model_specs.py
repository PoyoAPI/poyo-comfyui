"""Single source of truth for dedicated PoYo V3 node contracts & billing reference snapshots.

Imported by both runtime node modules and `scripts/check_catalog_drift.py`
(offline/online drift verification) without requiring `comfy_api` to be installed.
"""

from __future__ import annotations

PRICING_SNAPSHOT_DATE = "2026-12-16"

IMAGE_BACKGROUNDS = ("auto", "transparent", "opaque")

# --- v0.2.0 Dedicated Image Models ---

NANO_BANANA_3_MODEL = "nano-banana-3"
NANO_BANANA_3_SIZES = (
    "auto",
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
    "4:1",
    "1:4",
    "8:1",
    "1:8",
)
NANO_BANANA_3_RESOLUTIONS = ("1K", "2K", "4K", "8K")
NANO_BANANA_3_FORMATS = ("png", "jpeg")
NANO_BANANA_3_MAX_IMAGES = 14
NANO_BANANA_3_PROMPT_MIN = 3
NANO_BANANA_3_PROMPT_MAX = 20000
NANO_BANANA_3_RESOLUTION_CREDITS = {"1K": 4, "2K": 6, "4K": 9, "8K": 18}

GPT_IMAGE_26_VARIANTS = ("sunburst", "flare")
GPT_IMAGE_26_MODELS = tuple(f"gpt-image-2.6-{v}" for v in GPT_IMAGE_26_VARIANTS)
GPT_IMAGE_26_QUALITIES = ("low", "medium", "high", "xhigh", "max")
GPT_IMAGE_26_PRESET_SIZES = (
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
GPT_IMAGE_26_SIZES = ("match_reference", *GPT_IMAGE_26_PRESET_SIZES, "custom")
GPT_IMAGE_26_RESOLUTIONS = ("1K", "2K", "4K")
# v0.2.0+ deliberately exposes static formats only (gif deferred).
GPT_IMAGE_26_FORMATS = ("png", "webp", "jpeg")
GPT_IMAGE_26_CATALOG_FORMATS = ("png", "jpeg", "webp", "gif")
GPT_IMAGE_26_MODERATIONS = ("default", "auto", "low")
GPT_IMAGE_26_CATALOG_MODERATIONS = ("auto", "low")
GPT_IMAGE_26_COMPLEXITIES = ("default", "low", "medium", "high")
GPT_IMAGE_26_CATALOG_COMPLEXITIES = ("low", "medium", "high")
GPT_IMAGE_26_MAX_IMAGES = 16
GPT_IMAGE_26_PROMPT_MIN = 1
GPT_IMAGE_26_PROMPT_MAX = 32000
GPT_IMAGE_26_MIN_CUSTOM_PIXELS = 655_360
GPT_IMAGE_26_MAX_CUSTOM_PIXELS = 8_294_400
GPT_IMAGE_26_MAX_CUSTOM_EDGE = 3840
GPT_IMAGE_26_MAX_CUSTOM_RATIO = 3
GPT_IMAGE_26_REF_1K_HIGH_CREDITS = 10.58
GPT_IMAGE_26_REF_INPUT_IMAGE_CREDITS = 2.5

BRIA_RMBG_3_MODEL = "bria-rmbg-3.0"
BRIA_RMBG_3_PROMPT_MAX = 2000
BRIA_RMBG_3_FIXED_CREDITS = 3.6

# --- v0.2.1 Dedicated Image Models ---

KLING_4_IMAGE_MODEL = "kling-4.0-image"
KLING_4_IMAGE_SIZES = ("auto", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9")
KLING_4_IMAGE_RESOLUTIONS = ("2K", "4K", "8K")
KLING_4_IMAGE_MAX_IMAGES = 10
KLING_4_IMAGE_PROMPT_MIN = 1
KLING_4_IMAGE_PROMPT_MAX = 50000
KLING_4_IMAGE_SINGLE_N_RANGE = (1, 9)
KLING_4_IMAGE_SERIES_N_RANGE = (2, 10)
KLING_4_IMAGE_RESOLUTION_CREDITS = {"2K": 13, "4K": 19, "8K": 32}
KLING_4_IMAGE_REF_CREDITS = 1

SEEDREAM_55_MODEL = "seedream-5.5"
SEEDREAM_55_SIZES = ("auto", "1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9")
SEEDREAM_55_RESOLUTIONS = ("1K", "1.5K", "2K")
SEEDREAM_55_FORMATS = ("png", "jpeg")
SEEDREAM_55_MAX_IMAGES = 10
SEEDREAM_55_PROMPT_MIN = 5
SEEDREAM_55_PROMPT_MAX = 5000
SEEDREAM_55_RESOLUTION_CREDITS = {"1K": 4, "1.5K": 4, "2K": 7}
SEEDREAM_55_INPUT_IMAGE_CREDITS = 1.6

QWEN_IMAGE_3_VARIANTS = ("standard", "pro")
QWEN_IMAGE_3_VARIANT_TO_MODEL = {
    "standard": "qwen-image-3",
    "pro": "qwen-image-3-pro",
}
QWEN_IMAGE_3_MODELS = tuple(QWEN_IMAGE_3_VARIANT_TO_MODEL.values())
QWEN_IMAGE_3_SIZES = ("1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9")
QWEN_IMAGE_3_RESOLUTIONS = ("1K", "2K")
QWEN_IMAGE_3_FORMATS = ("png", "jpeg")
QWEN_IMAGE_3_MAX_IMAGES = 3
QWEN_IMAGE_3_PROMPT_MAX = 5000
QWEN_IMAGE_3_SEED_MAX = 2147483647
QWEN_IMAGE_3_STD_CREDITS = {"1K": 4.8, "2K": 4.8}
QWEN_IMAGE_3_PRO_CREDITS = {"1K": 6.4, "2K": 12}
QWEN_IMAGE_3_INPUT_IMAGE_CREDITS = 0.5

# --- v0.2.1 Dedicated Video Models ---

VEO_31_VARIANTS = ("fast", "quality", "lite")
VEO_31_VARIANT_TO_MODEL = {
    "fast": "veo3.1-fast-official",
    "quality": "veo3.1-quality-official",
    "lite": "veo3.1-lite-official",
}
VEO_31_MODELS = tuple(VEO_31_VARIANT_TO_MODEL.values())
VEO_31_DURATIONS = ("4", "6", "8")
VEO_31_RESOLUTIONS = ("720p", "1080p", "4k")
VEO_31_LITE_RESOLUTIONS = ("720p", "1080p")
VEO_31_ASPECT_RATIOS = ("auto", "16:9", "9:16")
VEO_31_GENERATION_TYPES = ("auto", "frame", "reference")
VEO_31_FAST_PRICE_TABLE = {"4k": {"true": 35, "false": 30}, "standard": {"true": 15, "false": 10}}
VEO_31_QUALITY_PRICE_TABLE = {
    "4k": {"true": 72, "false": 48},
    "standard": {"true": 48, "false": 24},
}
VEO_31_LITE_PRICE_TABLE = {"720p": {"true": 6, "false": 3.6}, "1080p": {"true": 9.6, "false": 6}}

KLING_VIDEO_VARIANTS = ("4.5-preview", "4.0", "4.0-flash")
KLING_VIDEO_VARIANT_TO_MODEL = {
    "4.5-preview": "kling-4.5-preview",
    "4.0": "kling-4.0",
    "4.0-flash": "kling-4.0-flash",
}
KLING_VIDEO_MODELS = tuple(KLING_VIDEO_VARIANT_TO_MODEL.values())
KLING_VIDEO_RESOLUTIONS = ("480p", "720p", "1080p", "4k")
KLING_VIDEO_RESOLUTIONS_BY_VARIANT = {
    "4.5-preview": ("480p", "1080p"),
    "4.0": ("720p", "1080p", "4k"),
    "4.0-flash": ("720p",),
}
KLING_VIDEO_DURATION_BY_VARIANT = {
    "4.5-preview": (3, 45),
    "4.0": (3, 30),
    "4.0-flash": (3, 20),
}
KLING_VIDEO_MAX_REFS_BY_VARIANT = {
    "4.5-preview": 9,
    "4.0": 10,
    "4.0-flash": 10,
}
KLING_VIDEO_ASPECT_RATIOS = ("auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT = {
    "4.5-preview": ("auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"),
    "4.0": ("auto", "16:9", "9:16", "1:1", "21:9"),
    "4.0-flash": ("auto", "16:9", "9:16", "1:1", "21:9"),
}
KLING_VIDEO_DYNAMIC_RANGES = ("sdr", "hdr")
KLING_VIDEO_45_CREDITS = {"480p": 8.8, "1080p": 35.4}
KLING_VIDEO_40_CREDIT_RULES = {
    "720p": {"without_video": 28.5, "with_video": 17},
    "1080p": {"without_video": 42.5, "with_video": 25.5},
    "4k": {"without_video": 99, "with_video": 59},
}
KLING_VIDEO_40_HDR_RULES = {"1080p": 8.5, "4k": 14}
KLING_VIDEO_40_FLASH_CREDIT_RULES = {"720p": {"without_video": 18.8, "with_video": 12.6}}

DEDICATED_MODEL_IDS = (
    NANO_BANANA_3_MODEL,
    *GPT_IMAGE_26_MODELS,
    BRIA_RMBG_3_MODEL,
    KLING_4_IMAGE_MODEL,
    SEEDREAM_55_MODEL,
    *QWEN_IMAGE_3_MODELS,
    *VEO_31_MODELS,
    *KLING_VIDEO_MODELS,
)
