from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from comfy_api.v0_0_2 import io

from .catalog_specs import TRIPO_NEW, fields, validate_inputs
from .client import (
    DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES,
    PoYoClient,
    PoYoError,
    format_recovery_message,
    record_recent_task,
    sanitize_payload,
    sanitize_text,
)
from .media import (
    collect_reference_images,
    first_file_url,
    image_frame_to_png,
    save_to_comfy_output,
    upload_media_sequence,
)
from .threed_specs import (
    HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT,
    HUNYUAN_3D_GENERATE_TYPES,
    HUNYUAN_3D_IMAGE_MODELS,
    HUNYUAN_3D_PORT_TO_VIEW_FIELD,
    HUNYUAN_3D_PROMPT_MAX_BY_VARIANT,
    HUNYUAN_3D_STYLE_OPTIONS,
    HUNYUAN_3D_TEXT_MODELS,
    HUNYUAN_3D_TEXTURE_FORMAT_OPTIONS,
    HUNYUAN_3D_TEXTURE_RESOLUTION_OPTIONS,
    HUNYUAN_3D_VARIANTS,
    MESHY_3D_71_ACTION_ID_RANGE,
    MESHY_3D_71_MODEL_TYPES,
    MESHY_3D_71_MULTI_GEOMETRY_RESOLUTIONS,
    MESHY_3D_GEOMETRY_RESOLUTION_OPTIONS,
    MESHY_3D_IMAGE_MODELS,
    MESHY_3D_MAX_IMAGES,
    MESHY_3D_MAX_POLYCOUNT,
    MESHY_3D_MIN_POLYCOUNT,
    MESHY_3D_MODES,
    MESHY_3D_MULTI_IMAGE_MODELS,
    MESHY_3D_POSE_MODES,
    MESHY_3D_PROMPT_MAX,
    MESHY_3D_SEED_MAX,
    MESHY_3D_SMART_TOPOLOGY_MAX_POLYCOUNT,
    MESHY_3D_SYMMETRY_MODES,
    MESHY_3D_TEXT_MODELS,
    MESHY_3D_TEXTURE_PROMPT_MAX,
    MESHY_3D_TOPOLOGIES,
    MESHY_3D_VARIANTS,
    PRICING_SNAPSHOT_DATE,
    TRIPO_3D_FACE_LIMIT_RANGE_BY_VARIANT,
    TRIPO_3D_H31_MAX_IMAGES,
    TRIPO_3D_IMAGE_MODELS,
    TRIPO_3D_MULTIVIEW_MODEL,
    TRIPO_3D_PROMPT_MAX,
    TRIPO_3D_QUALITIES,
    TRIPO_3D_SEED_MAX,
    TRIPO_3D_TEXT_MODELS,
    TRIPO_3D_VARIANTS,
)

CATEGORY = "PoYo AI"

_THREED_FILE_TYPES = frozenset({"3d", "model", "glb", "mesh"})
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"})
_PRIMARY_3D_EXTENSIONS = frozenset(
    {".glb", ".gltf", ".fbx", ".obj", ".usdz", ".stl", ".blend", ".usd", ".3mf", ".zip"}
)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unwrap_scalar(name: str, value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) > 1:
            raise ValueError(
                f"Input '{name}' received {len(value)} values, but this PoYo node accepts a "
                "single scalar value per paid call to prevent accidental multi-charge loops."
            )
        item = value[0]
        return default if item is None else item
    return default if value is None else value


def _unwrap_int(name: str, value: Any, default: int) -> int:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        raise ValueError(f"Input '{name}' must be an integer, not a boolean.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if math.isfinite(raw) and raw.is_integer():
            return int(raw)
        raise ValueError(f"Input '{name}' must be an integer (got {raw}).")
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input '{name}' must be an integer (got {raw!r}).") from exc


def _unwrap_float(name: str, value: Any, default: float) -> float:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        raise ValueError(f"Input '{name}' must be a number, not a boolean.")
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input '{name}' must be a number (got {raw!r}).") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Input '{name}' must be a finite number.")
    return parsed


def _unwrap_bool(name: str, value: Any, default: bool) -> bool:
    raw = _unwrap_scalar(name, value, default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    raise ValueError(f"Input '{name}' must be a boolean (got {raw!r}).")


def _unwrap_single_frame(name: str, value: Any) -> Any | None:
    if value is None:
        return None
    frames = collect_reference_images(value, max_count=1000)
    if not frames:
        return None
    if len(frames) > 1:
        raise ValueError(
            f"Input '{name}' received {len(frames)} frames, but accepts at most 1 image frame."
        )
    return frames[0]


def _validate_polling(poll_interval: float, timeout: int) -> None:
    if poll_interval <= 0:
        raise ValueError(f"poll_interval must be greater than 0 (got {poll_interval}).")
    if timeout <= 0:
        raise ValueError(f"timeout must be greater than 0 (got {timeout}).")


def _node_unique_id(cls: type[Any]) -> str | None:
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return None
    uid = getattr(hidden, "unique_id", None)
    if isinstance(uid, (list, tuple)):
        uid = uid[0] if uid else None
    return str(uid) if uid is not None and str(uid) else None


def _check_interrupted() -> None:
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


async def _emit_stage(
    node_id: str | None,
    text: str,
    *,
    progress: tuple[float, float] | None = None,
) -> None:
    if node_id:
        try:
            from server import PromptServer

            instance = getattr(PromptServer, "instance", None)
            if instance is not None and hasattr(instance, "send_progress_text"):
                instance.send_progress_text(text, node_id)
        except Exception:
            pass
    if progress is not None:
        try:
            from .model_nodes import api

            await api.execution.set_progress(value=progress[0], max_value=progress[1])
        except Exception:
            pass


def _standard_3d_outputs() -> list[Any]:
    return [
        io.String.Output(
            display_name="file_url",
            tooltip="Primary 3D model URL (prefers .glb / 3D mesh over preview thumbnails).",
        ),
        io.String.Output(
            display_name="local_path",
            tooltip="Local 3D model file path saved under ComfyUI/output/poyo/.",
        ),
        io.String.Output(
            display_name="task_id",
            tooltip="PoYo task ID for status lookup or recovery.",
        ),
        io.String.Output(
            display_name="response_json",
            tooltip=(
                "Sanitized PoYo status response JSON (contains all secondary artifacts "
                "such as OBJ/FBX, textures, and preview thumbnails)."
            ),
        ),
    ]


def _url_extension(url: str) -> str:
    return Path(urlparse(url).path).suffix.lower()


def _entry_extension(entry: dict[str, Any], url: str) -> str:
    ext = _url_extension(url)
    if ext:
        return ext
    file_name = entry.get("file_name")
    if isinstance(file_name, str) and file_name.strip():
        ext = Path(file_name.strip()).suffix.lower()
        if ext:
            return ext
    fmt = entry.get("format")
    if isinstance(fmt, str) and fmt.strip():
        cleaned = fmt.strip().lower().lstrip(".")
        if cleaned and "/" not in cleaned:
            return f".{cleaned}"
    return ""


def _select_3d_file_url(result: dict[str, Any]) -> str:
    """Pick the primary 3D model URL (preferring .glb and 3D file types over thumbnails)."""
    if not isinstance(result, dict):
        return ""

    files = result.get("files")
    if isinstance(files, list):
        candidates: list[tuple[int, int, str]] = []
        for index, entry in enumerate(files):
            if not isinstance(entry, dict):
                continue
            url = entry.get("file_url") or entry.get("url")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                continue
            entry_type = str(entry.get("file_type") or "").strip().lower()
            ext = _entry_extension(entry, url)
            is_image = entry_type.startswith("image") or ext in _IMAGE_EXTENSIONS
            if is_image:
                continue
            is_3d_type = entry_type in _THREED_FILE_TYPES or entry_type.startswith(("3d", "model"))
            if is_3d_type and ext == ".glb":
                priority = 0
            elif ext == ".glb":
                priority = 1
            elif is_3d_type and ext == ".gltf":
                priority = 2
            elif ext == ".gltf":
                priority = 3
            elif is_3d_type and ext in _PRIMARY_3D_EXTENSIONS:
                priority = 4
            elif is_3d_type and ext == "":
                priority = 5
            elif is_3d_type:
                priority = 6
            elif ext in _PRIMARY_3D_EXTENSIONS:
                priority = 7
            else:
                continue
            candidates.append((priority, index, url))

        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]))
            return candidates[0][2]
        return ""

    fallback = first_file_url(result)
    if fallback and _url_extension(fallback) not in _IMAGE_EXTENSIONS:
        return fallback
    return ""


def _collect_result_file_urls(result: dict[str, Any], primary_url: str) -> list[str]:
    ordered: list[str] = []
    if primary_url:
        ordered.append(primary_url)
    files = result.get("files") if isinstance(result, dict) else None
    if isinstance(files, list):
        for entry in files:
            if not isinstance(entry, dict):
                continue
            url = entry.get("file_url") or entry.get("url")
            if (
                isinstance(url, str)
                and url.startswith(("http://", "https://"))
                and url not in ordered
            ):
                ordered.append(url)
    return ordered


def validate_hunyuan_3d_params(
    *,
    variant: str,
    prompt: str,
    generate_type: str,
    enable_pbr: bool,
    face_count: int,
    style: str,
    texture_resolution: str,
    texture_format: str,
    face_strict_mode: bool,
    seamless_texture: bool,
    bake_lighting: bool,
    ao_strength: float,
    enable_geometry: bool,
    has_image: bool,
    multiview_ports: tuple[str, ...],
) -> tuple[str, dict[str, Any]]:
    if variant not in HUNYUAN_3D_VARIANTS:
        raise ValueError(
            f"Unsupported Hunyuan 3D variant '{variant}'. Expected one of {HUNYUAN_3D_VARIANTS}."
        )
    if generate_type not in HUNYUAN_3D_GENERATE_TYPES:
        raise ValueError(
            f"Unsupported Hunyuan 3D generate_type '{generate_type}'. "
            f"Expected one of {HUNYUAN_3D_GENERATE_TYPES}."
        )
    if style not in HUNYUAN_3D_STYLE_OPTIONS:
        raise ValueError(
            f"Unsupported Hunyuan 3D style '{style}'. Expected one of {HUNYUAN_3D_STYLE_OPTIONS}."
        )
    if texture_resolution not in HUNYUAN_3D_TEXTURE_RESOLUTION_OPTIONS:
        raise ValueError(
            f"Unsupported Hunyuan 3D texture_resolution '{texture_resolution}'. "
            f"Expected one of {HUNYUAN_3D_TEXTURE_RESOLUTION_OPTIONS}."
        )
    if texture_format not in HUNYUAN_3D_TEXTURE_FORMAT_OPTIONS:
        raise ValueError(
            f"Unsupported Hunyuan 3D texture_format '{texture_format}'. "
            f"Expected one of {HUNYUAN_3D_TEXTURE_FORMAT_OPTIONS}."
        )
    if isinstance(face_count, bool) or not isinstance(face_count, int) or face_count < 0:
        raise ValueError(f"face_count must be a non-negative integer (got {face_count!r}).")
    if (
        isinstance(ao_strength, bool)
        or not math.isfinite(ao_strength)
        or not 0.0 <= ao_strength <= 1.0
    ):
        raise ValueError(f"ao_strength must be between 0.0 and 1.0 (got {ao_strength!r}).")

    has_multiview = len(multiview_ports) > 0
    if has_multiview and not has_image:
        raise ValueError(
            "Connect primary 'image' (front view) before connecting multi-view ports "
            f"({', '.join(multiview_ports)})."
        )
    if has_multiview and variant == "v3.1-rapid":
        raise ValueError(
            "Hunyuan 3D v3.1 Rapid does not support multi-view images "
            "(disconnect extra view ports or switch variant to 'v3.6' or 'v3.1-pro')."
        )

    is_v36 = variant == "v3.6"
    is_rapid = variant == "v3.1-rapid"

    if is_rapid:
        if generate_type != "Normal":
            raise ValueError(
                "Hunyuan 3D v3.1 Rapid uses enable_geometry=True instead of "
                "generate_type='Geometry'."
            )
        if face_count > 0:
            raise ValueError(
                "Hunyuan 3D v3.1 Rapid does not support custom face_count "
                "(set face_count=0 or switch variant to 'v3.6' or 'v3.1-pro')."
            )
        if enable_pbr and enable_geometry:
            raise ValueError(
                "enable_pbr=True cannot be combined with enable_geometry=True "
                "(geometry-only untextured output)."
            )
    else:
        if enable_geometry:
            raise ValueError(
                f"enable_geometry is only supported on 'v3.1-rapid' "
                f"(use generate_type='Geometry' on '{variant}')."
            )
        if enable_pbr and generate_type == "Geometry":
            raise ValueError(
                "enable_pbr=True cannot be combined with generate_type='Geometry' "
                "(Geometry returns an untextured white model)."
            )
        if face_count > 0:
            min_faces, max_faces = HUNYUAN_3D_FACE_COUNT_RANGE_BY_VARIANT[variant]
            if not min_faces <= face_count <= max_faces:
                raise ValueError(
                    f"Hunyuan 3D {variant} face_count must be between {min_faces} and {max_faces} "
                    f"(or 0 for model default; got {face_count})."
                )

    if style != "none":
        if not is_v36 or has_image:
            raise ValueError(
                "style is only supported on Hunyuan 3D v3.6 text-to-3D "
                "(disconnect 'image' and set variant='v3.6')."
            )

    if texture_resolution != "default":
        if not is_v36:
            raise ValueError("texture_resolution is only supported on Hunyuan 3D v3.6.")
        if generate_type == "Geometry":
            raise ValueError("texture_resolution requires generate_type='Normal'.")

    if texture_format != "default":
        if not is_v36:
            raise ValueError("texture_format is only supported on Hunyuan 3D v3.6.")
        if generate_type == "Geometry":
            raise ValueError("texture_format requires generate_type='Normal'.")

    if face_strict_mode and not is_v36:
        raise ValueError("face_strict_mode is only supported on Hunyuan 3D v3.6.")

    if seamless_texture:
        if not is_v36:
            raise ValueError("seamless_texture is only supported on Hunyuan 3D v3.6.")
        if generate_type == "Geometry":
            raise ValueError("seamless_texture requires generate_type='Normal'.")

    if bake_lighting:
        if not is_v36 or not has_image:
            raise ValueError(
                "bake_lighting is only supported on Hunyuan 3D v3.6 image-to-3D "
                "(connect 'image' and set variant='v3.6')."
            )
        if generate_type == "Geometry":
            raise ValueError("bake_lighting requires generate_type='Normal'.")

    if ao_strength > 0.0:
        if not is_v36 or not has_image or not has_multiview:
            raise ValueError(
                "ao_strength is only supported on Hunyuan 3D v3.6 multi-view image-to-3D "
                "(connect primary 'image' and at least one extra view port)."
            )
        if generate_type == "Geometry":
            raise ValueError("ao_strength requires generate_type='Normal'.")

    payload: dict[str, Any] = {}
    if has_image:
        model_id = HUNYUAN_3D_IMAGE_MODELS[variant]
    else:
        model_id = HUNYUAN_3D_TEXT_MODELS[variant]
        prompt_clean = str(prompt).strip()
        if not prompt_clean:
            raise ValueError(
                f"Hunyuan 3D {variant} requires a non-empty prompt when no image is connected."
            )
        max_prompt = HUNYUAN_3D_PROMPT_MAX_BY_VARIANT[variant]
        if len(prompt_clean) > max_prompt:
            raise ValueError(
                f"Hunyuan 3D {variant} prompt must be at most {max_prompt} characters "
                f"(got {len(prompt_clean)})."
            )
        payload["prompt"] = prompt_clean
        if is_v36 and style != "none":
            payload["style"] = style

    if is_rapid:
        payload["enable_geometry"] = bool(enable_geometry)
        if not enable_geometry:
            payload["enable_pbr"] = bool(enable_pbr)
    else:
        payload["generate_type"] = generate_type
        if generate_type == "Normal":
            payload["enable_pbr"] = bool(enable_pbr)
        if face_count > 0:
            payload["face_count"] = face_count

    if is_v36:
        if face_strict_mode:
            payload["face_strict_mode"] = True
        if generate_type == "Normal":
            if texture_resolution != "default":
                payload["texture_resolution"] = texture_resolution
            if texture_format != "default":
                payload["texture_format"] = texture_format
            if seamless_texture:
                payload["seamless_texture"] = True
            if has_image and bake_lighting:
                payload["bake_lighting"] = True
            if has_image and has_multiview and ao_strength > 0.0:
                payload["ao_strength"] = float(ao_strength)

    return model_id, payload


def validate_meshy_3d_params(
    *,
    variant: str,
    prompt: str,
    mode: str,
    topology: str,
    target_polycount: int,
    symmetry_mode: str,
    pose_mode: str,
    enable_pbr: bool,
    should_remesh: bool,
    should_texture: bool,
    texture_prompt: str,
    has_texture_image: bool,
    model_type: str,
    geometry_resolution: str,
    enable_rigging: bool,
    rigging_height_meters: float,
    enable_animation: bool,
    animation_action_id: int,
    enable_prompt_expansion: bool,
    enable_safety_checker: bool,
    seed: int,
    image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in MESHY_3D_VARIANTS:
        raise ValueError(
            f"Unsupported Meshy 3D variant '{variant}'. Expected one of {MESHY_3D_VARIANTS}."
        )
    if mode not in MESHY_3D_MODES:
        raise ValueError(f"Unsupported Meshy mode '{mode}'. Expected one of {MESHY_3D_MODES}.")
    if topology not in MESHY_3D_TOPOLOGIES:
        raise ValueError(
            f"Unsupported Meshy topology '{topology}'. Expected one of {MESHY_3D_TOPOLOGIES}."
        )
    if symmetry_mode not in MESHY_3D_SYMMETRY_MODES:
        raise ValueError(
            f"Unsupported Meshy symmetry_mode '{symmetry_mode}'. "
            f"Expected one of {MESHY_3D_SYMMETRY_MODES}."
        )
    normalized_pose = "none" if pose_mode == "" else pose_mode
    if normalized_pose not in MESHY_3D_POSE_MODES:
        raise ValueError(
            f"Unsupported Meshy pose_mode '{pose_mode}'. Expected one of {MESHY_3D_POSE_MODES}."
        )
    if model_type not in MESHY_3D_71_MODEL_TYPES:
        raise ValueError(
            f"Unsupported Meshy model_type '{model_type}'. "
            f"Expected one of {MESHY_3D_71_MODEL_TYPES}."
        )
    if geometry_resolution not in MESHY_3D_GEOMETRY_RESOLUTION_OPTIONS:
        raise ValueError(
            f"Unsupported Meshy geometry_resolution '{geometry_resolution}'. "
            f"Expected one of {MESHY_3D_GEOMETRY_RESOLUTION_OPTIONS}."
        )
    if image_count < 0 or image_count > MESHY_3D_MAX_IMAGES:
        raise ValueError(
            f"Meshy 3D supports at most {MESHY_3D_MAX_IMAGES} reference images "
            f"(got {image_count})."
        )
    if (
        isinstance(target_polycount, bool)
        or not isinstance(target_polycount, int)
        or target_polycount < 0
    ):
        raise ValueError(
            f"target_polycount must be a non-negative integer (got {target_polycount!r})."
        )
    if (
        isinstance(rigging_height_meters, bool)
        or not math.isfinite(rigging_height_meters)
        or rigging_height_meters <= 0
    ):
        raise ValueError(
            "rigging_height_meters must be a positive finite number "
            f"(got {rigging_height_meters!r})."
        )
    if (
        isinstance(animation_action_id, bool)
        or not isinstance(animation_action_id, int)
        or animation_action_id < -1
    ):
        raise ValueError(
            f"animation_action_id must be -1 (default) or a non-negative integer "
            f"(got {animation_action_id!r})."
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < -1 or seed > MESHY_3D_SEED_MAX:
        raise ValueError(
            f"seed must be -1 (random) or between 0 and {MESHY_3D_SEED_MAX} (got {seed!r})."
        )

    is_text = image_count == 0
    is_multi = image_count >= 2
    is_v71 = variant == "7.1"

    if enable_animation and not enable_rigging:
        raise ValueError("Meshy enable_animation=True requires enable_rigging=True.")

    if is_v71 and animation_action_id >= 0:
        min_act, max_act = MESHY_3D_71_ACTION_ID_RANGE
        if not min_act <= animation_action_id <= max_act:
            raise ValueError(
                f"Meshy 7.1 animation_action_id must be between {min_act} and {max_act} "
                f"(or -1 for default; got {animation_action_id})."
            )

    if model_type != "standard":
        if not is_v71:
            raise ValueError("model_type='smart-topology' is only supported on Meshy 7.1.")
        if is_multi:
            raise ValueError(
                "model_type='smart-topology' is not supported on Meshy 7.1 multi-image-to-3D "
                "(use 0 or 1 reference image, or set model_type='standard')."
            )

    if geometry_resolution != "default":
        if not is_v71:
            raise ValueError("geometry_resolution is only supported on Meshy 7.1.")
        if model_type != "standard":
            raise ValueError("geometry_resolution requires model_type='standard'.")
        if is_multi and geometry_resolution not in MESHY_3D_71_MULTI_GEOMETRY_RESOLUTIONS:
            raise ValueError(
                "Meshy 7.1 multi-image-to-3D supports geometry_resolution 'standard' or '2k' only "
                "(4k is not supported)."
            )

    if target_polycount > 0:
        max_poly = (
            MESHY_3D_SMART_TOPOLOGY_MAX_POLYCOUNT
            if (is_v71 and not is_multi and model_type == "smart-topology")
            else MESHY_3D_MAX_POLYCOUNT
        )
        if not MESHY_3D_MIN_POLYCOUNT <= target_polycount <= max_poly:
            raise ValueError(
                f"Meshy target_polycount must be between {MESHY_3D_MIN_POLYCOUNT} and {max_poly} "
                f"(or 0 for model default; got {target_polycount})."
            )

    texture_prompt_clean = str(texture_prompt).strip()
    if len(texture_prompt_clean) > MESHY_3D_TEXTURE_PROMPT_MAX:
        raise ValueError(
            f"texture_prompt must be at most {MESHY_3D_TEXTURE_PROMPT_MAX} characters "
            f"(got {len(texture_prompt_clean)})."
        )

    if is_text:
        model_id = MESHY_3D_TEXT_MODELS[variant]
        prompt_clean = str(prompt).strip()
        if not prompt_clean:
            raise ValueError(
                f"Meshy {variant} requires a non-empty prompt when no reference images are "
                "connected."
            )
        if len(prompt_clean) > MESHY_3D_PROMPT_MAX:
            raise ValueError(
                f"Meshy {variant} prompt must be at most {MESHY_3D_PROMPT_MAX} characters "
                f"(got {len(prompt_clean)})."
            )
        if not should_texture:
            raise ValueError(
                "should_texture=False applies to image-to-3D; set mode='preview' for untextured "
                "text-to-3D."
            )
        if mode == "preview" and (enable_pbr or texture_prompt_clean or has_texture_image):
            raise ValueError(
                "enable_pbr, texture_prompt, and texture_image require mode='full' "
                "(mode='preview' returns untextured geometry)."
            )
    else:
        model_id = (
            MESHY_3D_MULTI_IMAGE_MODELS[variant] if is_multi else MESHY_3D_IMAGE_MODELS[variant]
        )
        if mode != "full":
            raise ValueError(
                "mode='preview' applies to text-to-3D; set should_texture=False for untextured "
                "image-to-3D."
            )
        if seed >= 0:
            raise ValueError(
                "seed is only supported for Meshy text-to-3D (set seed=-1 for image-to-3D)."
            )
        if enable_prompt_expansion:
            raise ValueError("enable_prompt_expansion is only supported for Meshy text-to-3D.")
        if not should_texture and (enable_pbr or texture_prompt_clean or has_texture_image):
            raise ValueError(
                "enable_pbr, texture_prompt, and texture_image require should_texture=True."
            )

    payload: dict[str, Any] = {
        "topology": topology,
        "should_remesh": bool(should_remesh),
        "symmetry_mode": symmetry_mode,
        "enable_pbr": bool(enable_pbr),
        "enable_rigging": bool(enable_rigging),
        "enable_animation": bool(enable_animation),
        "enable_safety_checker": bool(enable_safety_checker),
    }

    if is_text:
        payload["prompt"] = str(prompt).strip()
        payload["mode"] = mode
        payload["enable_prompt_expansion"] = bool(enable_prompt_expansion)
        if seed >= 0:
            payload["seed"] = seed
    else:
        payload["should_texture"] = bool(should_texture)

    if normalized_pose != "none":
        payload["pose_mode"] = normalized_pose
    if target_polycount > 0:
        payload["target_polycount"] = target_polycount
    if texture_prompt_clean:
        payload["texture_prompt"] = texture_prompt_clean
    if enable_rigging:
        payload["rigging_height_meters"] = float(rigging_height_meters)
    if animation_action_id >= 0:
        payload["animation_action_id"] = animation_action_id

    if is_v71:
        if not is_multi:
            payload["model_type"] = model_type
        if geometry_resolution != "default":
            payload["geometry_resolution"] = geometry_resolution

    return model_id, payload


def validate_tripo_3d_params(
    *,
    variant: str,
    prompt: str,
    negative_prompt: str,
    face_limit: int,
    texture: bool,
    pbr: bool,
    quad: bool,
    auto_size: bool,
    geometry_quality: str,
    texture_quality: str,
    model_seed: int,
    texture_seed: int,
    image_seed: int,
    image_count: int,
) -> tuple[str, dict[str, Any]]:
    if variant not in TRIPO_3D_VARIANTS:
        raise ValueError(
            f"Unsupported Tripo3D variant '{variant}'. Expected one of {TRIPO_3D_VARIANTS}."
        )
    if geometry_quality not in TRIPO_3D_QUALITIES:
        raise ValueError(
            f"Unsupported Tripo3D geometry_quality '{geometry_quality}'. "
            f"Expected one of {TRIPO_3D_QUALITIES}."
        )
    if texture_quality not in TRIPO_3D_QUALITIES:
        raise ValueError(
            f"Unsupported Tripo3D texture_quality '{texture_quality}'. "
            f"Expected one of {TRIPO_3D_QUALITIES}."
        )
    if isinstance(face_limit, bool) or not isinstance(face_limit, int) or face_limit < 0:
        raise ValueError(f"face_limit must be a non-negative integer (got {face_limit!r}).")

    for seed_name, seed_val in (
        ("model_seed", model_seed),
        ("texture_seed", texture_seed),
        ("image_seed", image_seed),
    ):
        if (
            isinstance(seed_val, bool)
            or not isinstance(seed_val, int)
            or seed_val < -1
            or seed_val > TRIPO_3D_SEED_MAX
        ):
            raise ValueError(
                f"{seed_name} must be -1 (random) or between 0 and {TRIPO_3D_SEED_MAX} "
                f"(got {seed_val!r})."
            )

    is_p1 = variant == "p1"
    if image_count < 0:
        raise ValueError(f"Invalid image_count: {image_count}.")
    if image_count > TRIPO_3D_H31_MAX_IMAGES:
        raise ValueError("Tripo3D supports at most 4 images.")

    mode = "text" if not image_count else "image" if image_count == 1 else "multiview"
    model = f"tripo3d-{variant}-{mode}-to-3d"
    if model in TRIPO_NEW:
        props = fields(model)
        data: dict[str, Any] = {"texture": texture}
        if mode == "text":
            data["prompt"] = prompt.strip()
        if negative_prompt.strip():
            data["negative_prompt"] = negative_prompt.strip()
        if auto_size or any(seed >= 0 for seed in (model_seed, texture_seed, image_seed)):
            raise ValueError(f"{model} does not support auto_size or seeds.")
        if not texture and (pbr or texture_quality != "standard"):
            raise ValueError("PBR and detailed textures require texture=True.")
        if texture:
            data["pbr"] = pbr
            if "texture_quality" in props or texture_quality != "standard":
                data["texture_quality"] = texture_quality
        if "geometry_quality" in props or geometry_quality != "standard":
            data["geometry_quality"] = geometry_quality
        if "quad" in props or quad:
            data["quad"] = quad
        if face_limit:
            data["face_limit"] = face_limit
            # The catalog bounds span multiple topology and detail modes.
            if variant == "h3.0":
                low, high = (500, 50_000) if quad else (20_000, 1_000_000)
                if not low <= face_limit <= high:
                    raise ValueError(f"H3.0 face_limit must be {low}-{high} for this topology.")
            if variant == "h3.5" and geometry_quality == "standard" and face_limit > 2_000_000:
                raise ValueError("H3.5 face_limit above 2000000 requires detailed geometry.")
            if variant == "p2" and quad and face_limit > 25_000:
                raise ValueError("P2 quad face_limit cannot exceed 25000.")
        validate_inputs(model, data, image_urls=image_count)
        return model, data

    if face_limit > 0:
        min_faces, max_faces = TRIPO_3D_FACE_LIMIT_RANGE_BY_VARIANT[variant]
        if not min_faces <= face_limit <= max_faces:
            raise ValueError(
                f"Tripo3D {variant} face_limit must be between {min_faces} and {max_faces} "
                f"(or 0 for model default; got {face_limit})."
            )

    neg_clean = str(negative_prompt).strip()
    if len(neg_clean) > TRIPO_3D_PROMPT_MAX:
        raise ValueError(
            f"negative_prompt must be at most {TRIPO_3D_PROMPT_MAX} characters "
            f"(got {len(neg_clean)})."
        )

    if is_p1:
        if pbr:
            raise ValueError(
                "pbr is not supported on Tripo3D P1 text/single-image mode "
                "(connect 2-4 views or switch variant)."
            )
        if quad:
            raise ValueError(
                "quad is not supported on Tripo3D P1 (supported on H3.0, H3.1, or P2)."
            )
        if auto_size:
            raise ValueError(
                "auto_size is only supported on Tripo3D H3.1 (switch variant to 'h3.1')."
            )
        if geometry_quality != "standard":
            raise ValueError(
                "geometry_quality='detailed' is not supported on Tripo3D P1 "
                "(supported on H3.1 or H3.5)."
            )
        if texture_quality != "standard":
            raise ValueError(
                "texture_quality='detailed' is not supported on Tripo3D P1 "
                "(supported on H3.0, H3.1, or H3.5)."
            )
        if neg_clean:
            raise ValueError(
                "negative_prompt is not supported on Tripo3D P1 (supported on H-series text-to-3D)."
            )
        if texture_seed >= 0:
            raise ValueError("texture_seed is only supported on Tripo3D H3.1.")
        if image_seed >= 0:
            raise ValueError("image_seed is only supported on Tripo3D H3.1 text-to-3D.")

    if not texture:
        if pbr:
            raise ValueError("Tripo3D pbr=True requires texture=True.")
        if texture_quality != "standard":
            raise ValueError("Tripo3D texture_quality='detailed' requires texture=True.")
        if texture_seed >= 0:
            raise ValueError("Tripo3D texture_seed requires texture=True.")

    is_text = image_count == 0
    if not is_text:
        if neg_clean:
            raise ValueError("negative_prompt is only supported for Tripo3D text-to-3D.")
        if image_seed >= 0:
            raise ValueError("image_seed is only supported for Tripo3D text-to-3D.")

    payload: dict[str, Any] = {"texture": bool(texture)}
    if is_text:
        model_id = TRIPO_3D_TEXT_MODELS[variant]
        prompt_clean = str(prompt).strip()
        if not prompt_clean:
            raise ValueError(
                f"Tripo3D {variant} requires a non-empty prompt when no images are connected."
            )
        if len(prompt_clean) > TRIPO_3D_PROMPT_MAX:
            raise ValueError(
                f"Tripo3D {variant} prompt must be at most {TRIPO_3D_PROMPT_MAX} characters "
                f"(got {len(prompt_clean)})."
            )
        payload["prompt"] = prompt_clean
        if not is_p1:
            if neg_clean:
                payload["negative_prompt"] = neg_clean
            if image_seed >= 0:
                payload["image_seed"] = image_seed
    elif image_count == 1:
        model_id = TRIPO_3D_IMAGE_MODELS[variant]
    else:
        model_id = TRIPO_3D_MULTIVIEW_MODEL

    if face_limit > 0:
        payload["face_limit"] = face_limit
    if model_seed >= 0:
        payload["model_seed"] = model_seed

    if not is_p1:
        payload["geometry_quality"] = geometry_quality
        payload["quad"] = bool(quad)
        payload["auto_size"] = bool(auto_size)
        if texture:
            payload["texture_quality"] = texture_quality
            payload["pbr"] = bool(pbr)
            if texture_seed >= 0:
                payload["texture_seed"] = texture_seed
        else:
            payload["pbr"] = False

    return model_id, payload


async def _run_3d_job(
    cls: type[Any],
    *,
    model_id: str,
    input_data: dict[str, Any],
    image_items: list[tuple[bytes, str, str]],
    named_image_items: dict[str, tuple[bytes, str, str]] | None = None,
    filename: str,
    poll_interval: float,
    timeout: float,
) -> io.NodeOutput:
    node_id = _node_unique_id(cls)
    _check_interrupted()

    client = PoYoClient()
    payload = dict(input_data)
    named_pairs = list((named_image_items or {}).items())
    all_uploads = [*image_items, *(item for _field, item in named_pairs)]

    if all_uploads:
        async def _on_upload_progress(index: int, total: int, file_name: str) -> None:
            await _emit_stage(
                node_id,
                f"Uploading {index}/{total} ({file_name})...",
                progress=(float(index - 1), float(total)),
            )

        urls = await upload_media_sequence(
            client,
            all_uploads,
            on_progress=_on_upload_progress,
            check_interrupted=_check_interrupted,
        )
        await _emit_stage(
            node_id,
            f"Uploaded {len(urls)}/{len(urls)} files.",
            progress=(float(len(urls)), float(len(urls))),
        )
        n_images = len(image_items)
        if n_images > 0:
            payload["image_urls"] = urls[:n_images]
        for (field_name, _item), url in zip(named_pairs, urls[n_images:], strict=True):
            payload[field_name] = url

    _check_interrupted()
    await _emit_stage(node_id, f"Submitting {model_id}...")
    submitted = await asyncio.to_thread(client.submit, model_id, payload)
    task_id = str(submitted.get("task_id") or "")
    if not task_id:
        raise PoYoError("PoYo submit response did not contain a task_id.")

    last_status = str(submitted.get("status") or "not_started")
    result_url = ""
    all_result_urls: list[str] = []
    await _emit_stage(node_id, f"Submitted {model_id} · task_id={task_id}")

    async def _on_status(task: dict[str, Any], elapsed: float) -> None:
        nonlocal last_status
        last_status = str(task.get("status") or last_status)
        server_progress = task.get("progress")
        progress_pair: tuple[float, float] | None = None
        if isinstance(server_progress, (int, float)) and not isinstance(server_progress, bool):
            clamped = max(0.0, min(100.0, float(server_progress)))
            progress_pair = (clamped, 100.0)
        await _emit_stage(
            node_id,
            f"Waiting ({last_status}, {int(elapsed)}s) · task_id={task_id}",
            progress=progress_pair,
        )

    try:
        result = await client.wait(
            task_id,
            poll_interval=poll_interval,
            timeout=timeout,
            on_status=_on_status,
            check_interrupted=_check_interrupted,
        )
        last_status = str(result.get("status") or "finished")
        result_url = _select_3d_file_url(result)
        all_result_urls = _collect_result_file_urls(result, result_url)
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=all_result_urls or None,
            base_url=client.config.base_url,
        )
        if not result_url:
            raise PoYoError(
                format_recovery_message(
                    "PoYo task finished without a 3D model file URL",
                    task_id=task_id,
                    status=last_status,
                ),
                task_id=task_id,
            )

        await _emit_stage(node_id, f"Downloading 3D model · task_id={task_id}")
        content = await asyncio.to_thread(
            client.download, result_url, max_bytes=DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES
        )
        await _emit_stage(node_id, f"Saving 3D model · task_id={task_id}")
        local_path = await asyncio.to_thread(save_to_comfy_output, content, result_url, filename)
    except Exception as exc:
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=all_result_urls or ([result_url] if result_url else None),
            base_url=client.config.base_url,
        )
        await _emit_stage(
            node_id,
            f"Stopped/Failed · task_id={task_id} (recover via PoYo Get Job Status)",
        )
        if isinstance(exc, PoYoError) and exc.task_id == task_id:
            raise
        reason = sanitize_text(
            str(exc) or exc.__class__.__name__,
            api_key=client.config.api_key,
        )
        raise PoYoError(
            format_recovery_message(
                reason,
                task_id=task_id,
                status=last_status,
                file_url=result_url,
            ),
            task_id=task_id,
        ) from exc

    sanitized = sanitize_payload(result, api_key=client.config.api_key)
    await _emit_stage(node_id, f"Done · task_id={task_id}", progress=(1.0, 1.0))
    return io.NodeOutput(result_url, local_path, task_id, _json(sanitized))


class PoYoHunyuan3D(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Hunyuan3D",
            display_name="PoYo Hunyuan 3D",
            category=f"{CATEGORY}/3D",
            description=(
                "Generate 3D meshes (.glb + secondary artifacts in response_json) with Tencent "
                "Hunyuan 3D v3.6, v3.1 Pro, or v3.1 Rapid on PoYo. Auto-routes text-to-3D "
                "(no image) vs image-to-3D (image connected, plus optional multi-view ports on "
                f"v3.6 / v3.1-pro). Ref pricing ({PRICING_SNAPSHOT_DATE}): v3.6 text "
                "Normal=400/Geometry=160, single-view 280/120, multi-view 400/160; v3.1-pro "
                "base 60 (+24 PBR, +24 multi-view, +24 custom face_count != 500k); v3.1-rapid "
                "base 36 (+24 PBR). Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "hunyuan",
                "hunyuan 3d",
                "hunyuan3d",
                "3d",
                "text to 3d",
                "image to 3d",
                "multiview 3d",
                "glb",
                "mesh",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(HUNYUAN_3D_VARIANTS),
                    default="v3.6",
                    tooltip=(
                        "Maps to hunyuan-3d/v3.6/*, hunyuan-3d/v3.1/pro/*, or "
                        "hunyuan-3d/v3.1/rapid/*."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required for text-to-3D (max 1024 chars on v3.6 / v3.1-pro; max 200 "
                        "chars on v3.1-rapid). Omitted automatically when image is connected."
                    ),
                ),
                io.Combo.Input(
                    "generate_type",
                    options=list(HUNYUAN_3D_GENERATE_TYPES),
                    default="Normal",
                    tooltip=(
                        "v3.6 & v3.1-pro: Normal (textured) or Geometry (untextured white mesh). "
                        "On v3.1-rapid, leave Normal and toggle enable_geometry instead."
                    ),
                ),
                io.Boolean.Input(
                    "enable_pbr",
                    default=False,
                    tooltip=(
                        "Generate PBR material maps (metallic, roughness, normal). "
                        "Requires textured mode (cannot combine with Geometry / enable_geometry)."
                    ),
                ),
                io.Int.Input(
                    "face_count",
                    default=0,
                    min=0,
                    max=2_000_000,
                    step=1000,
                    tooltip=(
                        "0 = model default (2,000,000 on v3.6; 500,000 on v3.1-pro with no +24 "
                        "credit surcharge; unused on v3.1-rapid). Ranges: v3.6 1k-2M, "
                        "v3.1-pro 40k-1.5M."
                    ),
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip=(
                        "Optional front-view image (switches to image-to-3D). "
                        "72h TTL temporary upload."
                    ),
                ),
                io.Image.Input(
                    "back_image",
                    optional=True,
                    tooltip="Optional back-view image (v3.6 & v3.1-pro; requires primary image).",
                ),
                io.Image.Input(
                    "left_image",
                    optional=True,
                    tooltip="Optional left-view image (v3.6 & v3.1-pro; requires primary image).",
                ),
                io.Image.Input(
                    "right_image",
                    optional=True,
                    tooltip="Optional right-view image (v3.6 & v3.1-pro; requires primary image).",
                ),
                io.Image.Input(
                    "top_image",
                    optional=True,
                    advanced=True,
                    tooltip="Optional top-view image (v3.6 & v3.1-pro; requires primary image).",
                ),
                io.Image.Input(
                    "bottom_image",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional bottom-view image (v3.6 & v3.1-pro; requires primary image)."
                    ),
                ),
                io.Combo.Input(
                    "style",
                    options=list(HUNYUAN_3D_STYLE_OPTIONS),
                    default="none",
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 text-to-3D texture style preset (none follows the prompt).",
                ),
                io.Combo.Input(
                    "texture_resolution",
                    options=list(HUNYUAN_3D_TEXTURE_RESOLUTION_OPTIONS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 Normal mode texture map resolution (default=4k, or 2k/4k/8k).",
                ),
                io.Combo.Input(
                    "texture_format",
                    options=list(HUNYUAN_3D_TEXTURE_FORMAT_OPTIONS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 Normal mode texture map format (default=jpeg, png/jpg/webp).",
                ),
                io.Boolean.Input(
                    "face_strict_mode",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 only: enforce exact face_count matching.",
                ),
                io.Boolean.Input(
                    "seamless_texture",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 Normal mode only: favor fewer UV texture seams.",
                ),
                io.Boolean.Input(
                    "bake_lighting",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 image-to-3D Normal mode only: bake input lighting into texture.",
                ),
                io.Float.Input(
                    "ao_strength",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    advanced=True,
                    tooltip="v3.6 multi-view Normal mode only: ambient occlusion strength (0-1).",
                ),
                io.Boolean.Input(
                    "enable_geometry",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="v3.1-rapid only: generate untextured white geometry mesh.",
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional filename under ComfyUI/output/poyo/ (blank uses server name)."
                    ),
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
            outputs=_standard_3d_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "v3.6",
        prompt: Any = "",
        generate_type: Any = "Normal",
        enable_pbr: Any = False,
        face_count: Any = 0,
        image: Any = None,
        back_image: Any = None,
        left_image: Any = None,
        right_image: Any = None,
        top_image: Any = None,
        bottom_image: Any = None,
        style: Any = "none",
        texture_resolution: Any = "default",
        texture_format: Any = "default",
        face_strict_mode: Any = False,
        seamless_texture: Any = False,
        bake_lighting: Any = False,
        ao_strength: Any = 0.0,
        enable_geometry: Any = False,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "v3.6"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        gen_type_val = str(_unwrap_scalar("generate_type", generate_type, "Normal"))
        enable_pbr_val = _unwrap_bool("enable_pbr", enable_pbr, False)
        face_count_val = _unwrap_int("face_count", face_count, 0)
        style_val = str(_unwrap_scalar("style", style, "none"))
        tex_res_val = str(_unwrap_scalar("texture_resolution", texture_resolution, "default"))
        tex_fmt_val = str(_unwrap_scalar("texture_format", texture_format, "default"))
        strict_val = _unwrap_bool("face_strict_mode", face_strict_mode, False)
        seamless_val = _unwrap_bool("seamless_texture", seamless_texture, False)
        bake_val = _unwrap_bool("bake_lighting", bake_lighting, False)
        ao_val = _unwrap_float("ao_strength", ao_strength, 0.0)
        enable_geo_val = _unwrap_bool("enable_geometry", enable_geometry, False)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _unwrap_float("poll_interval", poll_interval, 5.0)
        timeout_val = _unwrap_int("timeout", timeout, 1200)
        _validate_polling(poll_interval_val, timeout_val)

        front_frame = _unwrap_single_frame("image", image)
        view_inputs = {
            "back_image": back_image,
            "left_image": left_image,
            "right_image": right_image,
            "top_image": top_image,
            "bottom_image": bottom_image,
        }
        view_frames: list[tuple[str, str, Any]] = []
        for port_name, field_name in HUNYUAN_3D_PORT_TO_VIEW_FIELD:
            frame = _unwrap_single_frame(port_name, view_inputs[port_name])
            if frame is not None:
                view_frames.append((port_name, field_name, frame))

        model_id, input_data = validate_hunyuan_3d_params(
            variant=variant_val,
            prompt=prompt_val,
            generate_type=gen_type_val,
            enable_pbr=enable_pbr_val,
            face_count=face_count_val,
            style=style_val,
            texture_resolution=tex_res_val,
            texture_format=tex_fmt_val,
            face_strict_mode=strict_val,
            seamless_texture=seamless_val,
            bake_lighting=bake_val,
            ao_strength=ao_val,
            enable_geometry=enable_geo_val,
            has_image=front_frame is not None,
            multiview_ports=tuple(port for port, _field, _frame in view_frames),
        )

        image_items: list[tuple[bytes, str, str]] = []
        if front_frame is not None:
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, front_frame)
            image_items.append((png_bytes, "hunyuan3d-front.png", "image/png"))

        named_image_items: dict[str, tuple[bytes, str, str]] = {}
        for port_name, field_name, frame in view_frames:
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            named_image_items[field_name] = (png_bytes, f"hunyuan3d-{port_name}.png", "image/png")

        return await _run_3d_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            image_items=image_items,
            named_image_items=named_image_items,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoMeshy3D(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Meshy3D",
            display_name="PoYo Meshy 3D",
            category=f"{CATEGORY}/3D",
            description=(
                "Generate 3D meshes (.glb + secondary artifacts in response_json) with Meshy 7.1 "
                "or Meshy 6 on PoYo, including optional rigging and animation. Auto-routes by "
                "connected images: 0 -> text-to-3D, 1 -> image-to-3D, 2-4 -> multi-image-to-3D. "
                f"Ref pricing ({PRICING_SNAPSHOT_DATE}): Meshy 7.1 base=72 + textured=36 + "
                "2k/4k geometry=18 + rigging=18 + animation=10.8 PoYo credits; Meshy 6 fixed=60 "
                "credits. Connected images upload to temporary storage (72h TTL)."
            ),
            search_aliases=[
                "meshy",
                "meshy 7.1",
                "meshy 6",
                "3d",
                "text to 3d",
                "image to 3d",
                "multi image to 3d",
                "glb",
                "rigging",
                "animation 3d",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(MESHY_3D_VARIANTS),
                    default="7.1",
                    tooltip="Maps to meshy-7.1-* or meshy-6-* models.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required for text-to-3D (max 600 chars). Omitted automatically when "
                        "reference images are connected (use texture_prompt for texture guidance)."
                    ),
                ),
                io.Combo.Input(
                    "mode",
                    options=list(MESHY_3D_MODES),
                    default="full",
                    tooltip="Text-to-3D only: full (textured) or preview (geometry only).",
                ),
                io.Combo.Input(
                    "topology",
                    options=list(MESHY_3D_TOPOLOGIES),
                    default="triangle",
                    tooltip="Output mesh topology: triangle or quad.",
                ),
                io.Int.Input(
                    "target_polycount",
                    default=0,
                    min=0,
                    max=MESHY_3D_MAX_POLYCOUNT,
                    step=1000,
                    tooltip=(
                        "0 = model default (30,000 standard; 4,000 smart-topology). "
                        "Range: 100-300,000 (100-15,000 for 7.1 smart-topology)."
                    ),
                ),
                io.Combo.Input(
                    "symmetry_mode",
                    options=list(MESHY_3D_SYMMETRY_MODES),
                    default="auto",
                    tooltip="Mesh symmetry mode: auto, off, or on.",
                ),
                io.Boolean.Input(
                    "enable_pbr",
                    default=False,
                    tooltip="Generate PBR maps (requires mode='full' or should_texture=True).",
                ),
                io.Boolean.Input(
                    "should_remesh",
                    default=True,
                    tooltip="Enable mesh remeshing to match target_polycount and topology.",
                ),
                io.Boolean.Input(
                    "should_texture",
                    default=True,
                    tooltip="Image/multi-image mode only: generate textures (+36 credits on 7.1).",
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Optional reference image 1 (or batch of up to 4 images). "
                        "72h TTL temporary upload."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Optional reference image 2 (switches to multi-image-to-3D).",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Optional reference image 3 (multi-image-to-3D).",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Optional reference image 4 (multi-image-to-3D, max 4 total).",
                ),
                io.Image.Input(
                    "texture_image",
                    optional=True,
                    advanced=True,
                    tooltip="Optional reference image guiding texture style (single frame).",
                ),
                io.String.Input(
                    "texture_prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip="Optional texture guidance prompt (max 600 chars).",
                ),
                io.Combo.Input(
                    "pose_mode",
                    options=list(MESHY_3D_POSE_MODES),
                    default="none",
                    optional=True,
                    advanced=True,
                    tooltip="Character pose preset: none, a-pose, or t-pose.",
                ),
                io.Combo.Input(
                    "model_type",
                    options=list(MESHY_3D_71_MODEL_TYPES),
                    default="standard",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Meshy 7.1 text/single-image only: standard or smart-topology "
                        "(smart-topology caps target_polycount at 15,000)."
                    ),
                ),
                io.Combo.Input(
                    "geometry_resolution",
                    options=list(MESHY_3D_GEOMETRY_RESOLUTION_OPTIONS),
                    default="default",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Meshy 7.1 standard mode only: standard, 2k, or 4k (+18 credits for "
                        "2k/4k; multi-image supports standard / 2k only)."
                    ),
                ),
                io.Boolean.Input(
                    "enable_rigging",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Auto-rig humanoid character (+18 credits on Meshy 7.1).",
                ),
                io.Float.Input(
                    "rigging_height_meters",
                    default=1.7,
                    min=0.1,
                    max=10.0,
                    step=0.1,
                    optional=True,
                    advanced=True,
                    tooltip="Rigged character height in meters (> 0; used with enable_rigging).",
                ),
                io.Boolean.Input(
                    "enable_animation",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Apply animation preset (requires enable_rigging=True; "
                        "+10.8 credits on 7.1)."
                    ),
                ),
                io.Int.Input(
                    "animation_action_id",
                    default=-1,
                    min=-1,
                    max=10_000,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "-1 = model default (92 on Meshy 7.1, 1001 on Meshy 6). "
                        "Meshy 7.1 valid range: 0-696."
                    ),
                ),
                io.Boolean.Input(
                    "enable_prompt_expansion",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="Text-to-3D only: expand prompt before generation.",
                ),
                io.Boolean.Input(
                    "enable_safety_checker",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip="Enable input safety checking.",
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=MESHY_3D_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="Text-to-3D only: random seed (-1 lets the server choose).",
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
            outputs=_standard_3d_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "7.1",
        prompt: Any = "",
        mode: Any = "full",
        topology: Any = "triangle",
        target_polycount: Any = 0,
        symmetry_mode: Any = "auto",
        enable_pbr: Any = False,
        should_remesh: Any = True,
        should_texture: Any = True,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        texture_image: Any = None,
        texture_prompt: Any = "",
        pose_mode: Any = "none",
        model_type: Any = "standard",
        geometry_resolution: Any = "default",
        enable_rigging: Any = False,
        rigging_height_meters: Any = 1.7,
        enable_animation: Any = False,
        animation_action_id: Any = -1,
        enable_prompt_expansion: Any = False,
        enable_safety_checker: Any = True,
        seed: Any = -1,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "7.1"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        mode_val = str(_unwrap_scalar("mode", mode, "full"))
        topology_val = str(_unwrap_scalar("topology", topology, "triangle"))
        polycount_val = _unwrap_int("target_polycount", target_polycount, 0)
        symmetry_val = str(_unwrap_scalar("symmetry_mode", symmetry_mode, "auto"))
        enable_pbr_val = _unwrap_bool("enable_pbr", enable_pbr, False)
        should_remesh_val = _unwrap_bool("should_remesh", should_remesh, True)
        should_texture_val = _unwrap_bool("should_texture", should_texture, True)
        tex_prompt_val = str(_unwrap_scalar("texture_prompt", texture_prompt, ""))
        pose_val = str(_unwrap_scalar("pose_mode", pose_mode, "none"))
        model_type_val = str(_unwrap_scalar("model_type", model_type, "standard"))
        geo_res_val = str(_unwrap_scalar("geometry_resolution", geometry_resolution, "default"))
        rigging_val = _unwrap_bool("enable_rigging", enable_rigging, False)
        rig_height_val = _unwrap_float("rigging_height_meters", rigging_height_meters, 1.7)
        animation_val = _unwrap_bool("enable_animation", enable_animation, False)
        action_id_val = _unwrap_int("animation_action_id", animation_action_id, -1)
        expand_val = _unwrap_bool("enable_prompt_expansion", enable_prompt_expansion, False)
        safety_val = _unwrap_bool("enable_safety_checker", enable_safety_checker, True)
        seed_val = _unwrap_int("seed", seed, -1)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _unwrap_float("poll_interval", poll_interval, 5.0)
        timeout_val = _unwrap_int("timeout", timeout, 1200)
        _validate_polling(poll_interval_val, timeout_val)

        ref_frames = collect_reference_images(image_1, image_2, image_3, image_4, max_count=1000)
        tex_frame = _unwrap_single_frame("texture_image", texture_image)

        model_id, input_data = validate_meshy_3d_params(
            variant=variant_val,
            prompt=prompt_val,
            mode=mode_val,
            topology=topology_val,
            target_polycount=polycount_val,
            symmetry_mode=symmetry_val,
            pose_mode=pose_val,
            enable_pbr=enable_pbr_val,
            should_remesh=should_remesh_val,
            should_texture=should_texture_val,
            texture_prompt=tex_prompt_val,
            has_texture_image=tex_frame is not None,
            model_type=model_type_val,
            geometry_resolution=geo_res_val,
            enable_rigging=rigging_val,
            rigging_height_meters=rig_height_val,
            enable_animation=animation_val,
            animation_action_id=action_id_val,
            enable_prompt_expansion=expand_val,
            enable_safety_checker=safety_val,
            seed=seed_val,
            image_count=len(ref_frames),
        )

        image_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            image_items.append((png_bytes, f"meshy3d-image-{idx}.png", "image/png"))

        named_image_items: dict[str, tuple[bytes, str, str]] = {}
        if tex_frame is not None:
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, tex_frame)
            named_image_items["texture_image_url"] = (
                png_bytes,
                "meshy3d-texture.png",
                "image/png",
            )

        return await _run_3d_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            image_items=image_items,
            named_image_items=named_image_items,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoTripo3D(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Tripo3D",
            display_name="PoYo Tripo3D",
            category=f"{CATEGORY}/3D",
            description=(
                "Tripo3D H3.0, H3.1, H3.5, P1 and P2. Connect zero images for text, "
                "one for image-to-3D or 2-4 for multiview (front, left, back, right). "
                "Catalog 2026-12-25. Connected images upload to temporary storage."
            ),
            search_aliases=[
                "tripo",
                "tripo3d",
                "tripo 3d",
                "tripo h3.0",
                "tripo h3.5",
                "tripo p2",
                "tripo h3.1",
                "tripo p1",
                "3d",
                "text to 3d",
                "image to 3d",
                "multiview 3d",
                "glb",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(TRIPO_3D_VARIANTS),
                    default="h3.1",
                    tooltip="All variants support text, image and multiview.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required for text-to-3D (max 1024 chars). Omitted automatically when "
                        "images are connected."
                    ),
                ),
                io.Boolean.Input(
                    "texture",
                    default=True,
                    tooltip="Generate textures (disable for untextured mesh).",
                ),
                io.Boolean.Input(
                    "pbr",
                    default=False,
                    tooltip="Requires texture. On P1, multiview only.",
                ),
                io.Boolean.Input(
                    "quad",
                    default=False,
                    tooltip="Quad mesh for H3.0, H3.1 or P2.",
                ),
                io.Combo.Input(
                    "geometry_quality",
                    options=list(TRIPO_3D_QUALITIES),
                    default="standard",
                    tooltip="H3.1 and H3.5 support detailed geometry.",
                ),
                io.Combo.Input(
                    "texture_quality",
                    options=list(TRIPO_3D_QUALITIES),
                    default="standard",
                    tooltip="H series only. Detailed textures require texture=True.",
                ),
                io.Int.Input(
                    "face_limit",
                    default=0,
                    min=0,
                    max=5_000_000,
                    step=1,
                    tooltip=(
                        "0 = model default. Bounds depend on variant, topology and detail."
                    ),
                ),
                io.Image.Input(
                    "image_1",
                    optional=True,
                    tooltip=(
                        "Front view or batch of 2-4 views (front, left, back, right). "
                        "72h TTL temporary upload."
                    ),
                ),
                io.Image.Input(
                    "image_2",
                    optional=True,
                    tooltip="Left view.",
                ),
                io.Image.Input(
                    "image_3",
                    optional=True,
                    tooltip="Back view.",
                ),
                io.Image.Input(
                    "image_4",
                    optional=True,
                    tooltip="Right view.",
                ),
                io.String.Input(
                    "negative_prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                    tooltip="H series text-to-3D only, max 1024 characters.",
                ),
                io.Boolean.Input(
                    "auto_size",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip="H3.1 only: scale output mesh to real-world dimensions.",
                ),
                io.Int.Input(
                    "model_seed",
                    default=-1,
                    min=-1,
                    max=TRIPO_3D_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="H3.1 or P1 text/single-image only. -1 for auto.",
                ),
                io.Int.Input(
                    "texture_seed",
                    default=-1,
                    min=-1,
                    max=TRIPO_3D_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="H3.1 only: optional texture seed (-1 = auto; requires texture=True).",
                ),
                io.Int.Input(
                    "image_seed",
                    default=-1,
                    min=-1,
                    max=TRIPO_3D_SEED_MAX,
                    step=1,
                    optional=True,
                    advanced=True,
                    tooltip="H3.1 text-to-3D only: optional image seed (-1 = auto).",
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
            outputs=_standard_3d_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "h3.1",
        prompt: Any = "",
        texture: Any = True,
        pbr: Any = False,
        quad: Any = False,
        geometry_quality: Any = "standard",
        texture_quality: Any = "standard",
        face_limit: Any = 0,
        image_1: Any = None,
        image_2: Any = None,
        image_3: Any = None,
        image_4: Any = None,
        negative_prompt: Any = "",
        auto_size: Any = False,
        model_seed: Any = -1,
        texture_seed: Any = -1,
        image_seed: Any = -1,
        filename: Any = "",
        poll_interval: Any = 5.0,
        timeout: Any = 1200,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "h3.1"))
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        texture_val = _unwrap_bool("texture", texture, True)
        pbr_val = _unwrap_bool("pbr", pbr, False)
        quad_val = _unwrap_bool("quad", quad, False)
        geo_q_val = str(_unwrap_scalar("geometry_quality", geometry_quality, "standard"))
        tex_q_val = str(_unwrap_scalar("texture_quality", texture_quality, "standard"))
        face_limit_val = _unwrap_int("face_limit", face_limit, 0)
        neg_prompt_val = str(_unwrap_scalar("negative_prompt", negative_prompt, ""))
        auto_size_val = _unwrap_bool("auto_size", auto_size, False)
        model_seed_val = _unwrap_int("model_seed", model_seed, -1)
        texture_seed_val = _unwrap_int("texture_seed", texture_seed, -1)
        image_seed_val = _unwrap_int("image_seed", image_seed, -1)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _unwrap_float("poll_interval", poll_interval, 5.0)
        timeout_val = _unwrap_int("timeout", timeout, 1200)
        _validate_polling(poll_interval_val, timeout_val)

        ref_frames = collect_reference_images(image_1, image_2, image_3, image_4, max_count=1000)

        model_id, input_data = validate_tripo_3d_params(
            variant=variant_val,
            prompt=prompt_val,
            negative_prompt=neg_prompt_val,
            face_limit=face_limit_val,
            texture=texture_val,
            pbr=pbr_val,
            quad=quad_val,
            auto_size=auto_size_val,
            geometry_quality=geo_q_val,
            texture_quality=tex_q_val,
            model_seed=model_seed_val,
            texture_seed=texture_seed_val,
            image_seed=image_seed_val,
            image_count=len(ref_frames),
        )

        image_items: list[tuple[bytes, str, str]] = []
        for idx, frame in enumerate(ref_frames, start=1):
            png_bytes, _hw = await asyncio.to_thread(image_frame_to_png, frame)
            if model_id in TRIPO_NEW and len(png_bytes) >= 20_000_000:
                raise ValueError("Tripo3D reference images must be under 20 MB.")
            image_items.append((png_bytes, f"tripo3d-view-{idx}.png", "image/png"))

        return await _run_3d_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            image_items=image_items,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


THREED_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoHunyuan3D,
    PoYoMeshy3D,
    PoYoTripo3D,
]
