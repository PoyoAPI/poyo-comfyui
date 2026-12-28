"""Single source of truth for PoYo V3 3D node contracts & billing reference snapshots.

Imported by both runtime 3D node modules and catalog drift checks without requiring
`comfy_api` to be installed.
"""

from __future__ import annotations

from typing import Any

from .catalog_specs import THREED_IDS, check_contract

PRICING_SNAPSHOT_DATE = "2026-12-27"

# --- Hunyuan 3D (v3.6 / v3.1 Pro / v3.1 Rapid) ---

HUNYUAN_3D_VARIANTS = ("v3.6", "v3.1-pro", "v3.1-rapid")
HUNYUAN_3D_TEXT_MODELS = {
    "v3.6": "hunyuan-3d/v3.6/text-to-3d",
    "v3.1-pro": "hunyuan-3d/v3.1/pro/text-to-3d",
    "v3.1-rapid": "hunyuan-3d/v3.1/rapid/text-to-3d",
}
HUNYUAN_3D_IMAGE_MODELS = {
    "v3.6": "hunyuan-3d/v3.6/image-to-3d",
    "v3.1-pro": "hunyuan-3d/v3.1/pro/image-to-3d",
    "v3.1-rapid": "hunyuan-3d/v3.1/rapid/image-to-3d",
}
HUNYUAN_3D_MODELS = (
    HUNYUAN_3D_TEXT_MODELS["v3.6"],
    HUNYUAN_3D_IMAGE_MODELS["v3.6"],
    HUNYUAN_3D_TEXT_MODELS["v3.1-pro"],
    HUNYUAN_3D_IMAGE_MODELS["v3.1-pro"],
    HUNYUAN_3D_TEXT_MODELS["v3.1-rapid"],
    HUNYUAN_3D_IMAGE_MODELS["v3.1-rapid"],
)

HUNYUAN_3D_GENERATE_TYPES = ("Normal", "Geometry")
HUNYUAN_3D_V36_STYLES = ("qinghuaci", "china_style", "sculpture", "cartoon", "cyberpunk")
HUNYUAN_3D_STYLE_OPTIONS = ("none", *HUNYUAN_3D_V36_STYLES)
HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS = ("2k", "4k", "8k")
HUNYUAN_3D_TEXTURE_RESOLUTION_OPTIONS = ("default", *HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS)
HUNYUAN_3D_V36_TEXTURE_FORMATS = ("png", "jpeg", "jpg", "webp")
HUNYUAN_3D_TEXTURE_FORMAT_OPTIONS = ("default", "jpeg", "png", "jpg", "webp")

HUNYUAN_3D_PROMPT_MAX_BY_VARIANT = {
    "v3.6": 1024,
    "v3.1-pro": 1024,
    "v3.1-rapid": 200,
}
HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT = {
    "v3.6": (1000, 2_000_000),
    "v3.1-pro": (40_000, 1_500_000),
}
HUNYUAN_3D_V36_DEFAULT_FACE_COUNT = 2_000_000
HUNYUAN_3D_V31_PRO_DEFAULT_FACE_COUNT = 500_000

HUNYUAN_3D_MULTIVIEW_FIELDS = (
    "back_image_url",
    "left_image_url",
    "right_image_url",
    "top_image_url",
    "bottom_image_url",
    "left_front_image_url",
    "right_front_image_url",
)
HUNYUAN_3D_PORT_TO_VIEW_FIELD = (
    ("back_image", "back_image_url"),
    ("left_image", "left_image_url"),
    ("right_image", "right_image_url"),
    ("top_image", "top_image_url"),
    ("bottom_image", "bottom_image_url"),
)

HUNYUAN_3D_V36_TEXT_CREDITS = {"text": {"Normal": 400, "Geometry": 160}}
HUNYUAN_3D_V36_IMAGE_CREDITS = {
    "single_view": {"Normal": 280, "Geometry": 120},
    "multi_view": {"Normal": 400, "Geometry": 160},
}
HUNYUAN_3D_V31_PRO_BASE_CREDITS = 60
HUNYUAN_3D_V31_RAPID_BASE_CREDITS = 36
HUNYUAN_3D_V31_ADDON_CREDITS = {
    "pbr": 24,
    "multiview": 24,
    "custom_face_count": 24,
}

# --- Meshy 3D (7.1 / 6) ---

MESHY_3D_VARIANTS = ("7.1", "6")
MESHY_3D_TEXT_MODELS = {
    "7.1": "meshy-7.1-text-to-3d",
    "6": "meshy-6-text-to-3d",
}
MESHY_3D_IMAGE_MODELS = {
    "7.1": "meshy-7.1-image-to-3d",
    "6": "meshy-6-image-to-3d",
}
MESHY_3D_MULTI_IMAGE_MODELS = {
    "7.1": "meshy-7.1-multi-image-to-3d",
    "6": "meshy-6-multi-image-to-3d",
}
MESHY_3D_MODELS = (
    MESHY_3D_TEXT_MODELS["7.1"],
    MESHY_3D_IMAGE_MODELS["7.1"],
    MESHY_3D_MULTI_IMAGE_MODELS["7.1"],
    MESHY_3D_TEXT_MODELS["6"],
    MESHY_3D_IMAGE_MODELS["6"],
    MESHY_3D_MULTI_IMAGE_MODELS["6"],
)

MESHY_3D_MODES = ("full", "preview")
MESHY_3D_CATALOG_MODES = ("preview", "full")
MESHY_3D_TOPOLOGIES = ("triangle", "quad")
MESHY_3D_SYMMETRY_MODES = ("auto", "off", "on")
MESHY_3D_CATALOG_SYMMETRY_MODES = ("off", "auto", "on")
MESHY_3D_POSE_MODES = ("none", "a-pose", "t-pose")
MESHY_3D_CATALOG_POSE_MODES = ("a-pose", "t-pose", "")
MESHY_3D_71_MODEL_TYPES = ("standard", "smart-topology")
MESHY_3D_71_GEOMETRY_RESOLUTIONS = ("standard", "2k", "4k")
MESHY_3D_71_MULTI_GEOMETRY_RESOLUTIONS = ("standard", "2k")
MESHY_3D_GEOMETRY_RESOLUTION_OPTIONS = ("default", *MESHY_3D_71_GEOMETRY_RESOLUTIONS)

MESHY_3D_MAX_IMAGES = 4
MESHY_3D_PROMPT_MAX = 600
MESHY_3D_TEXTURE_PROMPT_MAX = 600
MESHY_3D_MIN_POLYCOUNT = 100
MESHY_3D_MAX_POLYCOUNT = 300_000
MESHY_3D_SMART_TOPOLOGY_MAX_POLYCOUNT = 15_000
MESHY_3D_71_ACTION_ID_RANGE = (0, 696)
MESHY_3D_SEED_MAX = 2_147_483_647

MESHY_3D_71_BILLING = {
    "base_credits": 72,
    "texture_credits": 36,
    "rigging_credits": 18,
    "animation_credits": 10.8,
    "ultra_credits": 18,
}
MESHY_3D_6_FIXED_CREDITS = 60

# --- Tripo3D (H3.1 / P1) ---

TRIPO_3D_VARIANTS = ("h3.1", "p1", "h3.0", "h3.5", "p2")
TRIPO_3D_TEXT_MODELS = {
    "h3.1": "tripo3d-h3.1-text-to-3d",
    "p1": "tripo3d-p1-text-to-3d",
}
TRIPO_3D_IMAGE_MODELS = {
    "h3.1": "tripo3d-h3.1-image-to-3d",
    "p1": "tripo3d-p1-image-to-3d",
}
TRIPO_3D_MULTIVIEW_MODEL = "tripo3d-h3.1-multiview-to-3d"
TRIPO_3D_MODELS = (
    TRIPO_3D_TEXT_MODELS["h3.1"],
    TRIPO_3D_IMAGE_MODELS["h3.1"],
    TRIPO_3D_MULTIVIEW_MODEL,
    TRIPO_3D_TEXT_MODELS["p1"],
    TRIPO_3D_IMAGE_MODELS["p1"],
)

TRIPO_3D_QUALITIES = ("standard", "detailed")
TRIPO_3D_PROMPT_MAX = 1024
TRIPO_3D_H31_MAX_IMAGES = 4
TRIPO_3D_P1_MAX_IMAGES = 1
TRIPO_3D_FACE_LIMIT_RANGE_BY_VARIANT = {
    "h3.1": (1000, 2_000_000),
    "p1": (48, 20_000),
}
TRIPO_3D_SEED_MAX = 2_147_483_647

TRIPO_3D_H31_TEXT_TEXTURE_CREDITS = {"none": 15, "standard": 30, "detailed": 45}
TRIPO_3D_H31_IMAGE_TEXTURE_CREDITS = {"none": 30, "standard": 45, "detailed": 60}
TRIPO_3D_H31_ADDON_CREDITS = {"quad_mesh": 7.5, "detailed_geometry": 30}
TRIPO_3D_P1_TEXT_TEXTURE_CREDITS = {"true": 70, "false": 54}
TRIPO_3D_P1_TEXTURE_CREDITS = {"true": 70, "false": 56}

THREED_DEDICATED_MODEL_IDS: tuple[str, ...] = (
    *THREED_IDS,
    *HUNYUAN_3D_MODELS,
    *MESHY_3D_MODELS,
    *TRIPO_3D_MODELS,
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


def _check_hunyuan_contract(
    errors: list[str],
    model_id: str,
    required: list[str],
    props: dict[str, Any],
    billing: dict[str, Any],
) -> None:
    is_text = model_id.endswith("/text-to-3d")
    _expect_equal(
        errors,
        f"{model_id}.required",
        sorted(required),
        ["prompt"] if is_text else ["image_urls"],
    )

    if model_id.startswith("hunyuan-3d/v3.6/"):
        _expect_equal(
            errors,
            f"{model_id}.generate_type.enum",
            props.get("generate_type", {}).get("enum"),
            list(HUNYUAN_3D_GENERATE_TYPES),
        )
        _expect_equal(
            errors,
            f"{model_id}.face_count.minimum",
            props.get("face_count", {}).get("minimum"),
            HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT["v3.6"][0],
        )
        _expect_equal(
            errors,
            f"{model_id}.face_count.maximum",
            props.get("face_count", {}).get("maximum"),
            HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT["v3.6"][1],
        )
        _expect_equal(
            errors,
            f"{model_id}.texture_resolution.enum",
            props.get("texture_resolution", {}).get("enum"),
            list(HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS),
        )
        _expect_equal(
            errors,
            f"{model_id}.texture_format.enum",
            props.get("texture_format", {}).get("enum"),
            list(HUNYUAN_3D_V36_TEXTURE_FORMATS),
        )
        if is_text:
            _expect_equal(
                errors,
                f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"),
                HUNYUAN_3D_PROMPT_MAX_BY_VARIANT["v3.6"],
            )
            _expect_equal(
                errors,
                f"{model_id}.style.enum",
                props.get("style", {}).get("enum"),
                list(HUNYUAN_3D_V36_STYLES),
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.generation_credits",
                billing.get("generation_credits"),
                HUNYUAN_3D_V36_TEXT_CREDITS,
            )
        else:
            _expect_equal(
                errors,
                f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"),
                1,
            )
            for field in HUNYUAN_3D_MULTIVIEW_FIELDS:
                if field not in props:
                    errors.append(f"{model_id}.properties missing multiview field '{field}'")
            _expect_equal(
                errors,
                f"{model_id}.ao_strength.minimum",
                props.get("ao_strength", {}).get("minimum"),
                0,
            )
            _expect_equal(
                errors,
                f"{model_id}.ao_strength.maximum",
                props.get("ao_strength", {}).get("maximum"),
                1,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.generation_credits",
                billing.get("generation_credits"),
                HUNYUAN_3D_V36_IMAGE_CREDITS,
            )
        return

    if model_id.startswith("hunyuan-3d/v3.1/pro/"):
        _expect_equal(
            errors,
            f"{model_id}.generate_type.enum",
            props.get("generate_type", {}).get("enum"),
            list(HUNYUAN_3D_GENERATE_TYPES),
        )
        _expect_equal(
            errors,
            f"{model_id}.face_count.minimum",
            props.get("face_count", {}).get("minimum"),
            HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT["v3.1-pro"][0],
        )
        _expect_equal(
            errors,
            f"{model_id}.face_count.maximum",
            props.get("face_count", {}).get("maximum"),
            HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT["v3.1-pro"][1],
        )
        if is_text:
            _expect_equal(
                errors,
                f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"),
                HUNYUAN_3D_PROMPT_MAX_BY_VARIANT["v3.1-pro"],
            )
        else:
            _expect_equal(
                errors,
                f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"),
                1,
            )
            for field in HUNYUAN_3D_MULTIVIEW_FIELDS:
                if field not in props:
                    errors.append(f"{model_id}.properties missing multiview field '{field}'")
        _expect_equal(
            errors,
            f"{model_id}.billing.base_credits",
            billing.get("base_credits"),
            HUNYUAN_3D_V31_PRO_BASE_CREDITS,
        )
        _expect_equal(
            errors,
            f"{model_id}.billing.addon_credits",
            billing.get("addon_credits"),
            HUNYUAN_3D_V31_ADDON_CREDITS,
        )
        return

    # hunyuan-3d/v3.1/rapid/*
    if "enable_geometry" not in props:
        errors.append(f"{model_id}.properties missing 'enable_geometry'")
    if "enable_pbr" not in props:
        errors.append(f"{model_id}.properties missing 'enable_pbr'")
    if is_text:
        _expect_equal(
            errors,
            f"{model_id}.prompt.maxLength",
            props.get("prompt", {}).get("maxLength"),
            HUNYUAN_3D_PROMPT_MAX_BY_VARIANT["v3.1-rapid"],
        )
    else:
        _expect_equal(
            errors,
            f"{model_id}.image_urls.maxItems",
            props.get("image_urls", {}).get("maxItems"),
            1,
        )
    _expect_equal(
        errors,
        f"{model_id}.billing.base_credits",
        billing.get("base_credits"),
        HUNYUAN_3D_V31_RAPID_BASE_CREDITS,
    )
    _expect_equal(
        errors,
        f"{model_id}.billing.addon_credits",
        billing.get("addon_credits"),
        HUNYUAN_3D_V31_ADDON_CREDITS,
    )


def _check_meshy_contract(
    errors: list[str],
    model_id: str,
    required: list[str],
    props: dict[str, Any],
    billing: dict[str, Any],
) -> None:
    _expect_set_equal(
        errors,
        f"{model_id}.topology.enum",
        props.get("topology", {}).get("enum"),
        MESHY_3D_TOPOLOGIES,
    )
    _expect_equal(
        errors,
        f"{model_id}.symmetry_mode.enum",
        props.get("symmetry_mode", {}).get("enum"),
        list(MESHY_3D_CATALOG_SYMMETRY_MODES),
    )
    _expect_set_equal(
        errors,
        f"{model_id}.pose_mode.enum",
        props.get("pose_mode", {}).get("enum"),
        MESHY_3D_CATALOG_POSE_MODES,
    )

    if model_id.startswith("meshy-7.1-"):
        is_text = model_id.endswith("-text-to-3d")
        is_multi = model_id.endswith("-multi-image-to-3d")
        _expect_equal(
            errors,
            f"{model_id}.required",
            sorted(required),
            ["prompt"] if is_text else ["image_urls"],
        )
        _expect_equal(
            errors,
            f"{model_id}.target_polycount.minimum",
            props.get("target_polycount", {}).get("minimum"),
            MESHY_3D_MIN_POLYCOUNT,
        )
        _expect_equal(
            errors,
            f"{model_id}.target_polycount.maximum",
            props.get("target_polycount", {}).get("maximum"),
            MESHY_3D_MAX_POLYCOUNT,
        )
        _expect_equal(
            errors,
            f"{model_id}.animation_action_id.minimum",
            props.get("animation_action_id", {}).get("minimum"),
            MESHY_3D_71_ACTION_ID_RANGE[0],
        )
        _expect_equal(
            errors,
            f"{model_id}.animation_action_id.maximum",
            props.get("animation_action_id", {}).get("maximum"),
            MESHY_3D_71_ACTION_ID_RANGE[1],
        )
        _expect_equal(
            errors,
            f"{model_id}.texture_prompt.maxLength",
            props.get("texture_prompt", {}).get("maxLength"),
            MESHY_3D_TEXTURE_PROMPT_MAX,
        )
        if is_text:
            _expect_equal(
                errors,
                f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"),
                MESHY_3D_PROMPT_MAX,
            )
            _expect_equal(
                errors,
                f"{model_id}.mode.enum",
                props.get("mode", {}).get("enum"),
                list(MESHY_3D_CATALOG_MODES),
            )
            _expect_equal(
                errors,
                f"{model_id}.model_type.enum",
                props.get("model_type", {}).get("enum"),
                list(MESHY_3D_71_MODEL_TYPES),
            )
            _expect_equal(
                errors,
                f"{model_id}.geometry_resolution.enum",
                props.get("geometry_resolution", {}).get("enum"),
                list(MESHY_3D_71_GEOMETRY_RESOLUTIONS),
            )
        elif is_multi:
            _expect_equal(
                errors,
                f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"),
                MESHY_3D_MAX_IMAGES,
            )
            if "model_type" in props:
                errors.append(f"{model_id}.properties unexpectedly exposes 'model_type'")
            _expect_equal(
                errors,
                f"{model_id}.geometry_resolution.enum",
                props.get("geometry_resolution", {}).get("enum"),
                list(MESHY_3D_71_MULTI_GEOMETRY_RESOLUTIONS),
            )
        else:
            _expect_equal(
                errors,
                f"{model_id}.image_urls.maxItems",
                props.get("image_urls", {}).get("maxItems"),
                1,
            )
            _expect_equal(
                errors,
                f"{model_id}.model_type.enum",
                props.get("model_type", {}).get("enum"),
                list(MESHY_3D_71_MODEL_TYPES),
            )
            _expect_equal(
                errors,
                f"{model_id}.geometry_resolution.enum",
                props.get("geometry_resolution", {}).get("enum"),
                list(MESHY_3D_71_GEOMETRY_RESOLUTIONS),
            )

        for key, expected_val in MESHY_3D_71_BILLING.items():
            _expect_equal(errors, f"{model_id}.billing.{key}", billing.get(key), expected_val)
        return

    # meshy-6-*
    _expect_equal(
        errors,
        f"{model_id}.prompt.maxLength",
        props.get("prompt", {}).get("maxLength"),
        MESHY_3D_PROMPT_MAX,
    )
    _expect_equal(
        errors,
        f"{model_id}.mode.enum",
        props.get("mode", {}).get("enum"),
        list(MESHY_3D_CATALOG_MODES),
    )
    _expect_equal(
        errors,
        f"{model_id}.image_urls.maxItems",
        props.get("image_urls", {}).get("maxItems"),
        MESHY_3D_MAX_IMAGES,
    )
    _expect_equal(
        errors,
        f"{model_id}.billing.credits",
        billing.get("credits"),
        MESHY_3D_6_FIXED_CREDITS,
    )


def _check_tripo_contract(
    errors: list[str],
    model_id: str,
    props: dict[str, Any],
    billing: dict[str, Any],
) -> None:
    _expect_equal(
        errors,
        f"{model_id}.prompt.maxLength",
        props.get("prompt", {}).get("maxLength"),
        TRIPO_3D_PROMPT_MAX,
    )
    if model_id.startswith("tripo3d-h3.1-"):
        min_faces, max_faces = TRIPO_3D_FACE_LIMIT_RANGE_BY_VARIANT["h3.1"]
        _expect_equal(
            errors,
            f"{model_id}.face_limit.minimum",
            props.get("face_limit", {}).get("minimum"),
            min_faces,
        )
        _expect_equal(
            errors,
            f"{model_id}.face_limit.maximum",
            props.get("face_limit", {}).get("maximum"),
            max_faces,
        )
        _expect_equal(
            errors,
            f"{model_id}.negative_prompt.maxLength",
            props.get("negative_prompt", {}).get("maxLength"),
            TRIPO_3D_PROMPT_MAX,
        )
        _expect_equal(
            errors,
            f"{model_id}.texture_quality.enum",
            props.get("texture_quality", {}).get("enum"),
            list(TRIPO_3D_QUALITIES),
        )
        _expect_equal(
            errors,
            f"{model_id}.geometry_quality.enum",
            props.get("geometry_quality", {}).get("enum"),
            list(TRIPO_3D_QUALITIES),
        )
        _expect_equal(
            errors,
            f"{model_id}.image_urls.maxItems",
            props.get("image_urls", {}).get("maxItems"),
            TRIPO_3D_H31_MAX_IMAGES,
        )
        expected_tex = (
            TRIPO_3D_H31_IMAGE_TEXTURE_CREDITS
            if model_id == TRIPO_3D_IMAGE_MODELS["h3.1"]
            else TRIPO_3D_H31_TEXT_TEXTURE_CREDITS
        )
        _expect_equal(
            errors,
            f"{model_id}.billing.texture_credits",
            billing.get("texture_credits"),
            expected_tex,
        )
        _expect_equal(
            errors,
            f"{model_id}.billing.addon_credits",
            billing.get("addon_credits"),
            TRIPO_3D_H31_ADDON_CREDITS,
        )
        return

    # tripo3d-p1-*
    min_faces, max_faces = TRIPO_3D_FACE_LIMIT_RANGE_BY_VARIANT["p1"]
    _expect_equal(
        errors,
        f"{model_id}.face_limit.minimum",
        props.get("face_limit", {}).get("minimum"),
        min_faces,
    )
    _expect_equal(
        errors,
        f"{model_id}.face_limit.maximum",
        props.get("face_limit", {}).get("maximum"),
        max_faces,
    )
    _expect_equal(
        errors,
        f"{model_id}.image_urls.maxItems",
        props.get("image_urls", {}).get("maxItems"),
        TRIPO_3D_P1_MAX_IMAGES,
    )
    _expect_equal(
        errors,
        f"{model_id}.billing.texture_credits",
        billing.get("texture_credits"),
        TRIPO_3D_P1_TEXT_TEXTURE_CREDITS
        if model_id == TRIPO_3D_TEXT_MODELS["p1"]
        else TRIPO_3D_P1_TEXTURE_CREDITS,
    )


def check_threed_catalog_drift(schemas: dict[str, dict[str, Any]]) -> list[str]:
    """Compare all 29 dedicated 3D model contracts against fetched/snapshot catalog schemas."""
    errors: list[str] = []
    for model_id in THREED_DEDICATED_MODEL_IDS:
        live = schemas.get(model_id)
        if not isinstance(live, dict) or not live:
            errors.append(f"{model_id}: missing or empty catalog schema.")
            continue

        status = live.get("status")
        if status not in (None, "stable", "beta", "active"):
            errors.append(f"{model_id}: unexpected status={status!r}")

        input_schema = live.get("input_schema") or {}
        required = input_schema.get("required") or []
        props = input_schema.get("properties") or {}
        billing = live.get("billing") or {}

        if model_id in THREED_IDS:
            errors.extend(check_contract(model_id, live))
        elif model_id in HUNYUAN_3D_MODELS:
            _check_hunyuan_contract(errors, model_id, required, props, billing)
        elif model_id in MESHY_3D_MODELS:
            _check_meshy_contract(errors, model_id, required, props, billing)
        elif model_id in TRIPO_3D_MODELS:
            _check_tripo_contract(errors, model_id, props, billing)

    return errors
