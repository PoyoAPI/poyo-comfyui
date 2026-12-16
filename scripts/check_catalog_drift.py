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
from urllib.parse import quote
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from poyo_nodes.catalog import CATALOG_SNAPSHOT_PATH  # noqa: E402
from poyo_nodes.config import DEFAULT_BASE_URL  # noqa: E402
from poyo_nodes.model_specs import (  # noqa: E402
    BRIA_RMBG_3_FIXED_CREDITS,
    BRIA_RMBG_3_MODEL,
    BRIA_RMBG_3_PROMPT_MAX,
    DEDICATED_MODEL_IDS,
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
    NANO_BANANA_3_FORMATS,
    NANO_BANANA_3_MAX_IMAGES,
    NANO_BANANA_3_MODEL,
    NANO_BANANA_3_PROMPT_MAX,
    NANO_BANANA_3_PROMPT_MIN,
    NANO_BANANA_3_RESOLUTION_CREDITS,
    NANO_BANANA_3_RESOLUTIONS,
    NANO_BANANA_3_SIZES,
)


def _fetch_model_schema(base_url: str, model_id: str, timeout: float = 15.0) -> dict[str, Any]:
    encoded = "/".join(quote(part, safe="") for part in model_id.split("/"))
    url = f"{base_url.rstrip('/')}/v1/catalog/models/{encoded}"
    req = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "PoYo-ComfyUI/1.0",
            "X-PoYo-Source": "comfyui-drift-check",
        },
        method="GET",
    )
    with urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        return payload["data"]
    return payload if isinstance(payload, dict) else {}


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
            errors, f"{model_id}.size.default", props.get("size", {}).get("default"), "auto"
        )
        _expect_equal(
            errors, f"{model_id}.resolution.enum", props.get("resolution", {}).get("enum"),
            list(NANO_BANANA_3_RESOLUTIONS),
        )
        _expect_equal(
            errors, f"{model_id}.resolution.default", props.get("resolution", {}).get("default"),
            "1K",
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
            errors, f"{model_id}.enable_web_search.type",
            props.get("enable_web_search", {}).get("type"), "boolean",
        )
        _expect_equal(
            errors, f"{model_id}.mask_url.type", props.get("mask_url", {}).get("type"), "string"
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
            errors, f"{model_id}.quality.default", props.get("quality", {}).get("default"), "high"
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
        _expect_equal(
            errors, f"{model_id}.output_compression.minimum",
            props.get("output_compression", {}).get("minimum"), 0,
        )
        _expect_equal(
            errors, f"{model_id}.output_compression.maximum",
            props.get("output_compression", {}).get("maximum"), 100,
        )
        size_pattern = props.get("size", {}).get("pattern")
        if not isinstance(size_pattern, str) or "auto" not in size_pattern:
            errors.append(f"{model_id}.size.pattern unexpected: {size_pattern!r}")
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
            errors, f"{model_id}.image_urls.minItems", props.get("image_urls", {}).get("minItems"),
            1,
        )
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

    return errors


def check_online(base_url: str = DEFAULT_BASE_URL) -> list[str]:
    errors: list[str] = []
    for model_id in DEDICATED_MODEL_IDS:
        try:
            live = _fetch_model_schema(base_url, model_id)
        except Exception as exc:
            errors.append(f"{model_id}: failed to fetch {base_url}: {exc}")
            continue
        errors.extend(check_model_contract(model_id, live))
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
