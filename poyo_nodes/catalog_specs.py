"""Pinned input contracts for dedicated nodes backed by the public catalog.

Use the bundled schema for both widgets and pre-upload validation. Never let a
live catalog refresh silently change an existing workflow's inputs.
"""

from __future__ import annotations

from typing import Any

from .catalog import load_bundled_snapshot

FLUX_31_IMAGES = {"3.1": "flux-3.1-image", "3.1-fast": "flux-3.1-image-fast"}
MUSE_IMAGE = "muse-image-2"
SEEDANCE_26 = {"standard": "seedance-2.6", "flash": "seedance-2.6-flash"}
MUSE_VIDEO = "muse-video-2"
PIXVERSE = "pixverse-v7"
SEED3D_IMAGE = "seed3d/v3/image-to-3d"
SEED3D_TEXTURE = "seed3d/v3/texture"
TRIPO_NEW = (
    *(
        f"tripo3d-{variant}-{mode}-to-3d"
        for variant in ("h3.0", "h3.5", "p2")
        for mode in ("text", "image", "multiview")
    ),
    "tripo3d-p1-multiview-to-3d",
)
IMAGE_IDS = (*FLUX_31_IMAGES.values(), MUSE_IMAGE)
VIDEO_IDS = (*SEEDANCE_26.values(), MUSE_VIDEO, PIXVERSE)
THREED_IDS = (SEED3D_IMAGE, SEED3D_TEXTURE, *TRIPO_NEW)
PINNED_IDS = (*IMAGE_IDS, *VIDEO_IDS, *THREED_IDS)
CONTRACTS = {m["model_id"]: m for m in load_bundled_snapshot() if m["model_id"] in PINNED_IDS}


def fields(model: str) -> dict[str, Any]:
    return CONTRACTS[model]["input_schema"]["properties"]


def check_contract(model: str, live: dict[str, Any]) -> list[str]:
    expected = CONTRACTS.get(model, {})
    errors = []
    for key in ("input_schema", "billing"):
        if not expected.get(key) or live.get(key) != expected[key]:
            errors.append(f"{model}.{key} differs from bundled catalog.")
    return errors


def validate_inputs(model: str, payload: dict[str, Any], **upload_counts: int) -> None:
    """Check scalar values and pending image counts before encoding or uploading."""
    schema = CONTRACTS[model]["input_schema"]
    props = schema["properties"]
    present = set(payload) | {key for key, count in upload_counts.items() if count}
    for key in schema.get("required", ()):
        if key not in present:
            raise ValueError(f"{model} requires {key}.")
    for key in present:
        if key not in props:
            raise ValueError(f"{model} does not support {key}.")
        spec = props[key]
        if spec["type"] == "array":
            count = upload_counts[key] if key in upload_counts else len(payload[key])
            if not spec["minItems"] <= count <= spec["maxItems"]:
                raise ValueError(
                    f"{model} {key} expects {spec['minItems']}-{spec['maxItems']} items."
                )
            continue
        value = payload[key]
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"{model} {key} must be one of {spec['enum']}.")
        if spec["type"] == "integer":
            if type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]:
                raise ValueError(f"{model} {key} must be {spec['minimum']}-{spec['maximum']}.")
        elif spec["type"] == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{model} {key} must be a boolean.")
        elif spec["type"] == "string":
            if not isinstance(value, str) or len(value) < spec.get("minLength", 0):
                raise ValueError(
                    f"{model} {key} requires at least {spec.get('minLength', 0)} characters."
                )
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                raise ValueError(f"{model} {key} exceeds {spec['maxLength']} characters.")
