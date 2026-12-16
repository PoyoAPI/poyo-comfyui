"""Single source of truth for dedicated PoYo V3 node contracts & billing reference snapshots.

Imported by both `poyo_nodes.model_nodes` (ComfyUI runtime) and `scripts/check_catalog_drift.py`
(offline/online drift verification) without requiring `comfy_api` to be installed.
"""

from __future__ import annotations

PRICING_SNAPSHOT_DATE = "2026-12-16"

IMAGE_BACKGROUNDS = ("auto", "transparent", "opaque")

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
NANO_BANANA_3_RESOLUTION_CREDITS = {"1K": 4, "2K": 6, "4K": 10, "8K": 30}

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
# v0.2.0 deliberately exposes static formats only (gif deferred).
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

DEDICATED_MODEL_IDS = (
    NANO_BANANA_3_MODEL,
    *GPT_IMAGE_26_MODELS,
    BRIA_RMBG_3_MODEL,
)
