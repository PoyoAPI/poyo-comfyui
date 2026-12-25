"""Dedicated V3 nodes with controls derived from the pinned PoYo catalog."""

from __future__ import annotations

from typing import Any

from comfy_api.v0_0_2 import io

from .catalog_specs import (
    MUSE_IMAGE,
    MUSE_VIDEO,
    PIXVERSE,
    SEED3D_IMAGE,
    SEED3D_TEXTURE,
    SEEDANCE_26,
    fields,
    validate_inputs,
)
from .media import collect_reference_images
from .model_nodes import _run_image_job, _standard_image_outputs
from .threed_nodes import (
    _run_3d_job,
    _standard_3d_outputs,
    _unwrap_float,
    _unwrap_int,
    _unwrap_scalar,
    _unwrap_single_frame,
)
from .video_nodes import _run_video_job, _standard_video_outputs
from .video_nodes_extra import _encode_frames, _parse_url_lines


def _combo(model: str, name: str, *, omit: bool = False) -> Any:
    spec = fields(model)[name]
    options = list(spec["enum"])
    if omit:
        options.insert(0, "default")
    return io.Combo.Input(
        name, options=options, default=spec.get("default", options[0]), tooltip=spec["description"]
    )


def _schema(
    node_id: str,
    title: str,
    category: str,
    aliases: list[str],
    inputs: list[Any],
    outputs: list[Any],
) -> io.Schema:
    image = category == "Image"
    if not image:
        inputs.append(io.String.Input("filename", default="", optional=True, advanced=True))
    inputs.extend(
        [
            io.Float.Input(
                "poll_interval",
                default=3.0 if image else 5.0,
                min=1.0,
                max=60.0,
                optional=True,
                advanced=True,
            ),
            io.Int.Input(
                "timeout",
                default=600 if image else 1200,
                min=30 if image else 60,
                max=3600,
                optional=True,
                advanced=True,
            ),
        ]
    )
    return io.Schema(
        node_id=f"PoYo_{node_id}",
        display_name=f"PoYo {title}",
        category=f"PoYo AI/{category}",
        description=f"{title} on PoYo. Connected images upload to temporary storage.",
        search_aliases=aliases,
        not_idempotent=True,
        is_input_list=True,
        hidden=[io.Hidden.unique_id],
        inputs=inputs,
        outputs=outputs,
    )


def _job_options(inputs: dict[str, Any], *, image: bool = False) -> dict[str, Any]:
    interval = _unwrap_float("poll_interval", inputs.pop("poll_interval", None), 3 if image else 5)
    timeout = _unwrap_int("timeout", inputs.pop("timeout", None), 600 if image else 1200)
    if not 1 <= interval <= 60 or not (30 if image else 60) <= timeout <= 3600:
        raise ValueError("poll_interval or timeout outside the supported range.")
    options = {"poll_interval": interval, "timeout": timeout}
    if not image:
        options["filename"] = _unwrap_scalar("filename", inputs.pop("filename", None), "")
    return options


def _scalars(model: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Unwrap ComfyUI lists once, preserving explicit False and rejecting multi-call inputs."""
    data = {}
    for name, spec in fields(model).items():
        if spec["type"] == "array" or name.endswith("_image_url"):
            continue
        value = _unwrap_scalar(name, inputs.pop(name, None), spec.get("default"))
        if isinstance(value, str):
            value = value.strip()
        if value is None or (value == "" and name in ("prompt", "video_url", "mesh_url")):
            continue
        if value == "default" and (
            name == "geometry_detail"
            or (name == "aspect_ratio" and model in (PIXVERSE, MUSE_VIDEO))
        ):
            continue
        data[name] = value
    if inputs:
        raise ValueError(f"Unexpected inputs for {model}: {sorted(inputs)}")
    return data


class PoYoMuseImage2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _schema(
            "MuseImage2",
            "Muse Image 2",
            "Image",
            ["muse", MUSE_IMAGE, "text to image", "image editing"],
            [
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=fields(MUSE_IMAGE)["prompt"]["description"],
                ),
                *[_combo(MUSE_IMAGE, k) for k in ("size", "resolution", "output_format")],
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip="Up to 10 images in batch order (@Image1 to @Image10).",
                ),
            ],
            _standard_image_outputs(),
        )

    @classmethod
    async def execute(cls, reference_images=None, **inputs) -> io.NodeOutput:
        options = _job_options(inputs, image=True)
        refs = collect_reference_images(
            reference_images, max_count=fields(MUSE_IMAGE)["image_urls"]["maxItems"]
        )
        data = _scalars(MUSE_IMAGE, inputs)
        validate_inputs(MUSE_IMAGE, data, image_urls=len(refs))
        return await _run_image_job(
            cls,
            model_id=MUSE_IMAGE,
            input_data=data,
            upload_items=await _encode_frames(refs, "muse-image"),
            image_count=len(refs),
            has_mask=False,
            **options,
        )


def _video_schema(model: str, node_id: str, name: str) -> io.Schema:
    props = fields(model)
    seedance = model in SEEDANCE_26.values()
    inputs = []
    if seedance:
        inputs.append(
            io.Combo.Input(
                "variant",
                options=list(SEEDANCE_26),
                default="standard",
                tooltip="Flash: 720p/1080p, up to 10 reference images, 5 videos and 5 audio clips.",
            )
        )
    duration = props["duration"]
    inputs.extend(
        [
            io.String.Input(
                "prompt", default="", multiline=True, tooltip=props["prompt"]["description"]
            ),
            io.Int.Input("duration", default=5, min=duration["minimum"], max=duration["maximum"]),
            _combo(model, "resolution"),
            _combo(model, "aspect_ratio", omit=not seedance),
        ]
    )
    if "generate_audio" in props:
        inputs.append(
            io.Boolean.Input("generate_audio", default=props["generate_audio"]["default"])
        )
    inputs.append(
        io.Image.Input(
            "first_frame",
            optional=True,
            tooltip="Opening frame. Use separately from references and continuation.",
        )
    )
    if seedance:
        inputs.append(io.Image.Input("last_frame", optional=True, tooltip="Requires first_frame."))
    inputs.append(
        io.Image.Input(
            "reference_images", optional=True, tooltip=props["reference_image_urls"]["description"]
        )
    )
    for key in ("reference_video_urls", "reference_audio_urls", "video_url"):
        if key in props:
            inputs.append(
                io.String.Input(
                    key,
                    default="",
                    multiline=key != "video_url",
                    optional=True,
                    tooltip="One HTTP(S) URL per line. " + props[key]["description"],
                )
            )
    return _schema(
        node_id,
        name,
        "Video",
        [model, name, "text to video", "image to video"],
        inputs,
        _standard_video_outputs(),
    )


async def _generate_video(cls, model: str, inputs: dict[str, Any]) -> io.NodeOutput:
    options = _job_options(inputs)
    props = fields(model)
    first = _unwrap_single_frame("first_frame", inputs.pop("first_frame", None))
    last = _unwrap_single_frame("last_frame", inputs.pop("last_frame", None))
    if last is not None and first is None:
        raise ValueError("last_frame requires first_frame.")
    frames = [f for f in (first, last) if f is not None]
    refs = collect_reference_images(
        inputs.pop("reference_images", None), max_count=props["reference_image_urls"]["maxItems"]
    )
    urls = {}
    for key in ("reference_video_urls", "reference_audio_urls"):
        values = _parse_url_lines(
            _unwrap_scalar(key, inputs.pop(key, None), ""),
            field_name=key,
            max_count=props[key]["maxItems"],
        )
        if values:
            urls[key] = values

    data = _scalars(model, inputs)
    data.update(urls)
    if frames and (refs or urls or "video_url" in data):
        raise ValueError("Frame mode cannot be combined with references or video_url.")
    if "video_url" in data:
        _parse_url_lines(data["video_url"], field_name="video_url", max_count=1)
        if "reference_video_urls" in data:
            raise ValueError("Choose either video_url or reference_video_urls.")
    if model != MUSE_VIDEO and "reference_audio_urls" in data:
        if not refs and "reference_video_urls" not in data:
            raise ValueError("Audio requires a reference image or video.")
    if model == PIXVERSE:
        if frames:
            data.pop("aspect_ratio", None)
        else:
            if not data.get("prompt"):
                raise ValueError("PixVerse requires prompt unless first_frame is connected.")
            reference = bool(refs or urls)
            data.setdefault("aspect_ratio", "auto" if reference else "16:9")
            if not reference and data["aspect_ratio"] == "auto":
                raise ValueError("PixVerse text mode requires a fixed aspect ratio.")
    if model in SEEDANCE_26.values() and frames and data["aspect_ratio"] != "auto":
        raise ValueError("Seedance frame mode requires aspect_ratio=auto.")
    validate_inputs(model, data, image_urls=len(frames), reference_image_urls=len(refs))
    if model == PIXVERSE and any(max(f.shape[:2]) > 10000 for f in frames + refs):
        raise ValueError("PixVerse images must be at most 10000 pixels per side.")
    frame_items = await _encode_frames(frames, "frame")
    ref_items = await _encode_frames(refs, "reference")
    if model != MUSE_VIDEO:
        limit = 20 * 1024**2 if model == PIXVERSE else 30_000_000
        if any(len(item[0]) > limit for item in frame_items + ref_items):
            raise ValueError(f"{model} images must be at most {limit} bytes each.")
    return await _run_video_job(
        cls,
        model_id=model,
        input_data=data,
        frame_items=frame_items,
        ref_items=ref_items,
        **options,
    )


class PoYoSeedance26(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _video_schema(SEEDANCE_26["standard"], "Seedance26", "Seedance 2.6")

    @classmethod
    async def execute(cls, variant="standard", **inputs) -> io.NodeOutput:
        variant = _unwrap_scalar("variant", variant, "standard")
        if variant not in SEEDANCE_26:
            raise ValueError(f"Unsupported Seedance 2.6 variant: {variant}")
        return await _generate_video(cls, SEEDANCE_26[variant], inputs)


class PoYoMuseVideo2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _video_schema(MUSE_VIDEO, "MuseVideo2", "Muse Video 2")

    @classmethod
    async def execute(cls, **inputs) -> io.NodeOutput:
        return await _generate_video(cls, MUSE_VIDEO, inputs)


class PoYoPixVerseV7(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _video_schema(PIXVERSE, "PixVerseV7", "PixVerse V7")

    @classmethod
    async def execute(cls, **inputs) -> io.NodeOutput:
        return await _generate_video(cls, PIXVERSE, inputs)


_VIEWS = ("front", "back", "left", "right", "top", "bottom")
_FACE_RANGES = {
    "low": (10_000, 500_000),
    "medium": (30_000, 1_000_000),
    "high": (30_000, 2_000_000),
    "xhigh": (1_500_000, 2_500_000),
    "ultra": (2_000_000, 3_500_000),
}


def _seed3d_schema(model: str, node_id: str, title: str) -> io.Schema:
    props = fields(model)
    inputs = [io.Image.Input("front", tooltip=props["image_urls"]["description"])]
    if model == SEED3D_TEXTURE:
        inputs.extend(
            [
                io.String.Input("mesh_url", default="", tooltip=props["mesh_url"]["description"]),
                io.Boolean.Input("preserve_uv", default=False),
            ]
        )
    else:
        inputs.extend(
            [
                io.Boolean.Input("texture", default=True),
                _combo(model, "geometry_quality"),
                _combo(model, "geometry_detail", omit=True),
                io.Int.Input(
                    "face_count",
                    min=0,
                    max=props["face_count"]["maximum"],
                    default=0,
                    tooltip="0 uses the model default. " + props["face_count"]["description"],
                ),
            ]
        )
    inputs.extend([_combo(model, "texture_resolution"), _combo(model, "output_format")])
    inputs.extend(io.Image.Input(view, optional=True) for view in _VIEWS[1:])
    return _schema(
        node_id,
        title,
        "3D",
        ["seed3d", "seed 3d", model, "mesh"],
        inputs,
        _standard_3d_outputs(),
    )


async def _seed3d(cls, model: str, inputs: dict[str, Any]) -> io.NodeOutput:
    options = _job_options(inputs)
    views = {}
    for view in _VIEWS:
        frame = _unwrap_single_frame(view, inputs.pop(view, None))
        if frame is not None:
            height, width = frame.shape[:2]
            if (
                min(height, width) < 300
                or max(height, width) > 6000
                or not 0.4 <= width / height <= 2.5
            ):
                raise ValueError(f"{view} must be 300-6000 px per side with ratio 0.4-2.5.")
            views[view] = frame
    if "front" not in views:
        raise ValueError("Seed3D requires a front image.")
    data = _scalars(model, inputs)
    if model == SEED3D_TEXTURE:
        if not _parse_url_lines(data.get("mesh_url", ""), field_name="mesh_url", max_count=1):
            raise ValueError("mesh_url must point to an untextured GLB.")
    else:
        quality = data["geometry_quality"]
        if type(data.get("face_count")) is int and data["face_count"] == 0:
            del data["face_count"]
        if "geometry_detail" in data and quality in ("low", "medium"):
            raise ValueError("geometry_detail requires high, xhigh or ultra geometry.")
        if not data["texture"]:
            data.pop("texture_resolution")
        elif data["output_format"] == "stl":
            raise ValueError("STL requires texture=False.")
    validate_inputs(model, data, image_urls=1)
    if "face_count" in data:
        low, high = _FACE_RANGES[data["geometry_quality"]]
        if not low <= data["face_count"] <= high:
            raise ValueError(f"face_count must be {low}-{high} at this quality.")
    files = await _encode_frames(list(views.values()), "seed3d")
    if any(len(item[0]) > 30_000_000 for item in files):
        raise ValueError("Each Seed3D view must be at most 30 MB.")
    named = {
        f"{view}_image_url": item
        for view, item in zip(views, files, strict=True)
        if view != "front"
    }
    return await _run_3d_job(
        cls,
        model_id=model,
        input_data=data,
        image_items=files[:1],
        named_image_items=named,
        **options,
    )


class PoYoSeed3D(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _seed3d_schema(SEED3D_IMAGE, "Seed3D", "Seed3D 3.0 Image to 3D")

    @classmethod
    async def execute(cls, **inputs) -> io.NodeOutput:
        return await _seed3d(cls, SEED3D_IMAGE, inputs)


class PoYoSeed3DTexture(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _seed3d_schema(SEED3D_TEXTURE, "Seed3DTexture", "Seed3D 3.0 Texture")

    @classmethod
    async def execute(cls, **inputs) -> io.NodeOutput:
        return await _seed3d(cls, SEED3D_TEXTURE, inputs)


CATALOG_NODE_CLASSES = [
    PoYoMuseImage2,
    PoYoSeedance26,
    PoYoMuseVideo2,
    PoYoPixVerseV7,
    PoYoSeed3D,
    PoYoSeed3DTexture,
]
