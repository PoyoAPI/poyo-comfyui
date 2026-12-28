#!/usr/bin/env python3
"""Read-only PoYo catalog drift checker for dedicated ComfyUI V3 nodes.

Usage:
    python scripts/check_catalog_drift.py --offline
    python scripts/check_catalog_drift.py --online [--base-url https://api.poyo.ai]

Never submits paid generation requests and never mutates repository files.
Exits with code 0 when all checks pass, or non-zero if schema/billing drift is detected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from poyo_nodes.audio_specs import (  # noqa: E402
    AUDIO_DEDICATED_MODEL_IDS,
    check_audio_catalog_drift,
)
from poyo_nodes.catalog import CATALOG_SNAPSHOT_PATH  # noqa: E402
from poyo_nodes.catalog_specs import PINNED_IDS, check_contract  # noqa: E402
from poyo_nodes.client import PoYoClient  # noqa: E402
from poyo_nodes.config import DEFAULT_BASE_URL  # noqa: E402
from poyo_nodes.image_specs_extra import (  # noqa: E402
    IMAGE_EXTRA_DEDICATED_MODEL_IDS,
    check_image_extra_catalog_drift,
)
from poyo_nodes.model_specs import (  # noqa: E402
    BRIA_RMBG_3_FIXED_CREDITS,
    BRIA_RMBG_3_MODEL,
    BRIA_RMBG_3_PROMPT_MAX,
    GPT_IMAGE_26_CATALOG_COMPLEXITIES,
    GPT_IMAGE_26_CATALOG_FORMATS,
    GPT_IMAGE_26_CATALOG_MODERATIONS,
    GPT_IMAGE_26_MAX_IMAGES,
    GPT_IMAGE_26_MODELS,
    GPT_IMAGE_26_PROMPT_MAX,
    GPT_IMAGE_26_PROMPT_MIN,
    GPT_IMAGE_26_QUALITIES,
    GPT_IMAGE_26_REF_1K_HIGH_CREDITS,
    GPT_IMAGE_26_REF_INPUT_IMAGE_CREDITS,
    GPT_IMAGE_26_RESOLUTIONS,
    IMAGE_BACKGROUNDS,
    KLING_4_IMAGE_MAX_IMAGES,
    KLING_4_IMAGE_MODEL,
    KLING_4_IMAGE_PROMPT_MAX,
    KLING_4_IMAGE_REF_CREDITS,
    KLING_4_IMAGE_RESOLUTION_CREDITS,
    KLING_4_IMAGE_RESOLUTIONS,
    KLING_4_IMAGE_SIZES,
    KLING_VIDEO_40_CREDIT_RULES,
    KLING_VIDEO_40_FLASH_CREDIT_RULES,
    KLING_VIDEO_40_HDR_RULES,
    KLING_VIDEO_45_CREDITS,
    KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT,
    KLING_VIDEO_DURATION_BY_VARIANT,
    KLING_VIDEO_MAX_REFS_BY_VARIANT,
    KLING_VIDEO_RESOLUTIONS_BY_VARIANT,
    NANO_BANANA_3_FORMATS,
    NANO_BANANA_3_MAX_IMAGES,
    NANO_BANANA_3_MODEL,
    NANO_BANANA_3_PROMPT_MAX,
    NANO_BANANA_3_PROMPT_MIN,
    NANO_BANANA_3_RESOLUTION_CREDITS,
    NANO_BANANA_3_RESOLUTIONS,
    NANO_BANANA_3_SIZES,
    QWEN_IMAGE_3_FORMATS,
    QWEN_IMAGE_3_INPUT_IMAGE_CREDITS,
    QWEN_IMAGE_3_MAX_IMAGES,
    QWEN_IMAGE_3_MODELS,
    QWEN_IMAGE_3_PRO_CREDITS,
    QWEN_IMAGE_3_PROMPT_MAX,
    QWEN_IMAGE_3_RESOLUTIONS,
    QWEN_IMAGE_3_SIZES,
    QWEN_IMAGE_3_STD_CREDITS,
    SEEDREAM_55_FORMATS,
    SEEDREAM_55_INPUT_IMAGE_CREDITS,
    SEEDREAM_55_MAX_IMAGES,
    SEEDREAM_55_MODEL,
    SEEDREAM_55_PROMPT_MAX,
    SEEDREAM_55_PROMPT_MIN,
    SEEDREAM_55_RESOLUTION_CREDITS,
    SEEDREAM_55_RESOLUTIONS,
    SEEDREAM_55_SIZES,
    VEO_31_ASPECT_RATIOS,
    VEO_31_FAST_PRICE_TABLE,
    VEO_31_LITE_PRICE_TABLE,
    VEO_31_MODELS,
    VEO_31_QUALITY_PRICE_TABLE,
    VEO_31_RESOLUTIONS,
)
from poyo_nodes.model_specs import DEDICATED_MODEL_IDS as CORE_DEDICATED_MODEL_IDS  # noqa: E402
from poyo_nodes.threed_specs import (  # noqa: E402
    THREED_DEDICATED_MODEL_IDS,
    check_threed_catalog_drift,
)
from poyo_nodes.video_specs_extra import (  # noqa: E402
    VIDEO_EXTRA_DEDICATED_MODEL_IDS,
    check_video_extra_catalog_drift,
)

DEDICATED_MODEL_IDS: tuple[str, ...] = (
    *CORE_DEDICATED_MODEL_IDS,
    *IMAGE_EXTRA_DEDICATED_MODEL_IDS,
    *VIDEO_EXTRA_DEDICATED_MODEL_IDS,
    *AUDIO_DEDICATED_MODEL_IDS,
    *THREED_DEDICATED_MODEL_IDS,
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


def check_offline(snapshot_path: Path = CATALOG_SNAPSHOT_PATH) -> list[str]:
    errors: list[str] = []
    if not snapshot_path.exists():
        return [f"Missing bundled snapshot: {snapshot_path}"]
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Failed to parse bundled snapshot {snapshot_path}: {exc}"]

    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        return [f"Bundled snapshot {snapshot_path} has no 'items' list."]

    by_id = {
        str(item.get("model_id")): item
        for item in items
        if isinstance(item, dict) and item.get("model_id")
    }
    for model_id in DEDICATED_MODEL_IDS:
        if model_id not in by_id:
            errors.append(f"Bundled snapshot missing dedicated model_id '{model_id}'.")
            continue
        entry = by_id[model_id]
        if model_id in PINNED_IDS:
            errors.extend(check_contract(model_id, entry))
        if entry.get("service_type") != "generate":
            errors.append(
                f"Snapshot '{model_id}' service_type={entry.get('service_type')!r} != 'generate'."
            )
    return errors


def check_model_contract(model_id: str, live: dict[str, Any]) -> list[str]:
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

    if model_id == NANO_BANANA_3_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            NANO_BANANA_3_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            NANO_BANANA_3_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            list(NANO_BANANA_3_SIZES),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(NANO_BANANA_3_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IMAGE_BACKGROUNDS),
        )
        _expect_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            list(NANO_BANANA_3_FORMATS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            NANO_BANANA_3_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), NANO_BANANA_3_RESOLUTION_CREDITS,
        )

    elif model_id in GPT_IMAGE_26_MODELS:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            GPT_IMAGE_26_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            GPT_IMAGE_26_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.quality.enum", props.get("quality", {}).get("enum"),
            list(GPT_IMAGE_26_QUALITIES),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(GPT_IMAGE_26_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IMAGE_BACKGROUNDS),
        )
        _expect_set_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            GPT_IMAGE_26_CATALOG_FORMATS,
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            GPT_IMAGE_26_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.moderation.enum", props.get("moderation", {}).get("enum"),
            list(GPT_IMAGE_26_CATALOG_MODERATIONS),
        )
        _expect_equal(
            errors, f"{model_id}.complexity.enum", props.get("complexity", {}).get("enum"),
            list(GPT_IMAGE_26_CATALOG_COMPLEXITIES),
        )
        price_1k_high = ((billing.get("price_table") or {}).get("1K") or {}).get("high")
        _expect_equal(
            errors, f"{model_id}.billing.price_table.1K.high",
            price_1k_high, GPT_IMAGE_26_REF_1K_HIGH_CREDITS,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), GPT_IMAGE_26_REF_INPUT_IMAGE_CREDITS,
        )

    elif model_id == BRIA_RMBG_3_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["image_urls"])
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            1,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            BRIA_RMBG_3_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.billing.credits", billing.get("credits"),
            BRIA_RMBG_3_FIXED_CREDITS,
        )

    elif model_id == KLING_4_IMAGE_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            KLING_4_IMAGE_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            list(KLING_4_IMAGE_SIZES),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(KLING_4_IMAGE_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            KLING_4_IMAGE_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.n.maximum", props.get("n", {}).get("maximum"), 10
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), KLING_4_IMAGE_RESOLUTION_CREDITS,
        )
        _expect_equal(
            errors, f"{model_id}.billing.reference_credits",
            billing.get("reference_credits"), KLING_4_IMAGE_REF_CREDITS,
        )

    elif model_id == SEEDREAM_55_MODEL:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.minLength", props.get("prompt", {}).get("minLength"),
            SEEDREAM_55_PROMPT_MIN,
        )
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            SEEDREAM_55_PROMPT_MAX,
        )
        _expect_set_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"), SEEDREAM_55_SIZES
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(SEEDREAM_55_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.background.enum", props.get("background", {}).get("enum"),
            list(IMAGE_BACKGROUNDS),
        )
        _expect_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            list(SEEDREAM_55_FORMATS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            SEEDREAM_55_MAX_IMAGES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), SEEDREAM_55_RESOLUTION_CREDITS,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), SEEDREAM_55_INPUT_IMAGE_CREDITS,
        )

    elif model_id in QWEN_IMAGE_3_MODELS:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.prompt.maxLength", props.get("prompt", {}).get("maxLength"),
            QWEN_IMAGE_3_PROMPT_MAX,
        )
        _expect_equal(
            errors, f"{model_id}.size.enum", props.get("size", {}).get("enum"),
            list(QWEN_IMAGE_3_SIZES),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(QWEN_IMAGE_3_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.output_format.enum", props.get("output_format", {}).get("enum"),
            list(QWEN_IMAGE_3_FORMATS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            QWEN_IMAGE_3_MAX_IMAGES,
        )
        expected_credits = (
            QWEN_IMAGE_3_PRO_CREDITS if model_id.endswith("-pro") else QWEN_IMAGE_3_STD_CREDITS
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), expected_credits,
        )
        _expect_equal(
            errors, f"{model_id}.billing.input_image_credits",
            billing.get("input_image_credits"), QWEN_IMAGE_3_INPUT_IMAGE_CREDITS,
        )

    elif model_id in VEO_31_MODELS:
        _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(VEO_31_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.aspect_ratio.enum", props.get("aspect_ratio", {}).get("enum"),
            list(VEO_31_ASPECT_RATIOS),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            3,
        )
        expected_table = (
            VEO_31_FAST_PRICE_TABLE
            if "fast" in model_id
            else VEO_31_QUALITY_PRICE_TABLE
            if "quality" in model_id
            else VEO_31_LITE_PRICE_TABLE
        )
        _expect_equal(
            errors, f"{model_id}.billing.price_table", billing.get("price_table"), expected_table
        )

    elif model_id == "kling-4.5-preview":
        _expect_equal(
            errors,
            f"{model_id}.properties",
            sorted(props.keys()),
            [
                "aspect_ratio",
                "draft_task_id",
                "duration",
                "image_urls",
                "prompt",
                "reference_image_urls",
                "resolution",
            ],
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(KLING_VIDEO_RESOLUTIONS_BY_VARIANT["4.5-preview"]),
        )
        _expect_equal(
            errors, f"{model_id}.duration.minimum", props.get("duration", {}).get("minimum"),
            KLING_VIDEO_DURATION_BY_VARIANT["4.5-preview"][0],
        )
        _expect_equal(
            errors, f"{model_id}.duration.maximum", props.get("duration", {}).get("maximum"),
            KLING_VIDEO_DURATION_BY_VARIANT["4.5-preview"][1],
        )
        _expect_equal(
            errors, f"{model_id}.aspect_ratio.enum", props.get("aspect_ratio", {}).get("enum"),
            list(KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT["4.5-preview"]),
        )
        _expect_equal(
            errors, f"{model_id}.image_urls.maxItems", props.get("image_urls", {}).get("maxItems"),
            2,
        )
        _expect_equal(
            errors,
            f"{model_id}.reference_image_urls.maxItems",
            props.get("reference_image_urls", {}).get("maxItems"),
            KLING_VIDEO_MAX_REFS_BY_VARIANT["4.5-preview"],
        )
        _expect_equal(
            errors, f"{model_id}.billing.resolution_credits",
            billing.get("resolution_credits"), KLING_VIDEO_45_CREDITS,
        )

    elif model_id == "kling-4.0":
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(KLING_VIDEO_RESOLUTIONS_BY_VARIANT["4.0"]),
        )
        _expect_equal(
            errors, f"{model_id}.duration.maximum", props.get("duration", {}).get("maximum"),
            KLING_VIDEO_DURATION_BY_VARIANT["4.0"][1],
        )
        _expect_equal(
            errors, f"{model_id}.aspect_ratio.enum", props.get("aspect_ratio", {}).get("enum"),
            list(KLING_VIDEO_ASPECT_RATIOS_BY_VARIANT["4.0"]),
        )
        _expect_equal(
            errors,
            f"{model_id}.reference_image_urls.maxItems",
            props.get("reference_image_urls", {}).get("maxItems"),
            KLING_VIDEO_MAX_REFS_BY_VARIANT["4.0"],
        )
        _expect_equal(
            errors, f"{model_id}.billing.credit_rules",
            billing.get("credit_rules"), KLING_VIDEO_40_CREDIT_RULES,
        )
        _expect_equal(
            errors, f"{model_id}.billing.hdr_credit_rules",
            billing.get("hdr_credit_rules"), KLING_VIDEO_40_HDR_RULES,
        )

    elif model_id == "kling-4.0-flash":
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(KLING_VIDEO_RESOLUTIONS_BY_VARIANT["4.0-flash"]),
        )
        _expect_equal(
            errors, f"{model_id}.duration.maximum", props.get("duration", {}).get("maximum"),
            KLING_VIDEO_DURATION_BY_VARIANT["4.0-flash"][1],
        )
        _expect_equal(
            errors,
            f"{model_id}.reference_image_urls.maxItems",
            props.get("reference_image_urls", {}).get("maxItems"),
            KLING_VIDEO_MAX_REFS_BY_VARIANT["4.0-flash"],
        )
        _expect_equal(
            errors, f"{model_id}.billing.credit_rules",
            billing.get("credit_rules"), KLING_VIDEO_40_FLASH_CREDIT_RULES,
        )

    return errors


def check_online(base_url: str = DEFAULT_BASE_URL) -> list[str]:
    errors: list[str] = []
    # The public list contains the same schemas and billing as the detail endpoint.
    # Page once through the catalog instead of bursting one request per model.
    try:
        items = PoYoClient.list_public_models(base_url=base_url, timeout=15, retries=3)
    except Exception as exc:
        return [f"Failed to fetch public catalog: {exc}"]
    live_schemas = {item["model_id"]: item for item in items if item.get("model_id")}

    for model_id in CORE_DEDICATED_MODEL_IDS:
        errors.extend(check_model_contract(model_id, live_schemas.get(model_id, {})))

    errors.extend(check_image_extra_catalog_drift(live_schemas))
    errors.extend(check_video_extra_catalog_drift(live_schemas))
    errors.extend(check_audio_catalog_drift(live_schemas))
    errors.extend(check_threed_catalog_drift(live_schemas))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check PoYo catalog drift for ComfyUI nodes.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Check bundled snapshot only.")
    mode.add_argument("--online", action="store_true", help="Check live PoYo catalog API.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="PoYo API base URL.")
    args = parser.parse_args(argv)

    errors = check_offline() if args.offline else check_online(args.base_url)
    if errors:
        print("Catalog drift check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    label = "offline snapshot" if args.offline else f"live catalog ({args.base_url})"
    print(f"Catalog drift check PASSED ({label}): {len(DEDICATED_MODEL_IDS)} models verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
