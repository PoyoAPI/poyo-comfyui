"""Exercise V3 execution through the actual upload and submit boundaries, without credentials."""

import asyncio
from unittest.mock import Mock

import numpy as np
import pytest

from poyo_nodes.catalog_specs import CONTRACTS, PINNED_IDS, check_contract
from poyo_nodes.media import UploadRateLimiter
from scripts.check_catalog_drift import DEDICATED_MODEL_IDS
from tests.test_nodes_schema import _load_nodes_module

FRAME = np.zeros((1, 300, 300, 3), dtype=np.float32)
PAIR = np.repeat(FRAME, 2, axis=0)
URL = "https://example.org/"
AUDIO = URL + "audio.wav"
VIDEO = URL + "source.mp4"


class Submitted(Exception):
    """Stop immediately after recording the request, before polling."""


@pytest.fixture
def run_node(monkeypatch):
    nodes = _load_nodes_module(monkeypatch)
    extension = asyncio.run(nodes.comfy_entrypoint())
    classes = {c.define_schema().node_id: c for c in asyncio.run(extension.get_node_list())}
    client = Mock()
    client.submit.side_effect = Submitted
    client.upload_bytes.side_effect = lambda *a, **kw: {"file_url": URL + kw["file_name"]}
    monkeypatch.setattr(UploadRateLimiter, "wait_seconds", lambda self: 0)
    for module in ("model_nodes", "video_nodes", "threed_nodes"):
        monkeypatch.setattr(f"poyo_nodes.{module}.PoYoClient", lambda: client)

    def run(node, *, invalid=False, **kwargs):
        client.reset_mock()
        with pytest.raises(ValueError if invalid else Submitted):
            asyncio.run(classes["PoYo_" + node].execute(**{k: [v] for k, v in kwargs.items()}))
        if invalid:
            client.upload_bytes.assert_not_called()
            client.submit.assert_not_called()
            return
        client.submit.assert_called_once()
        model, data = client.submit.call_args.args
        spec = CONTRACTS[model]["input_schema"]
        assert set(spec.get("required", ())) <= data.keys() <= spec["properties"].keys()
        return model, data

    return run


def test_catalog_contract_coverage():
    assert len(DEDICATED_MODEL_IDS) == len(set(DEDICATED_MODEL_IDS)) == 97
    assert len(PINNED_IDS) == len(CONTRACTS) == 19
    for model, contract in CONTRACTS.items():
        assert model in DEDICATED_MODEL_IDS
        for key in ("input_schema", "billing"):
            assert check_contract(model, {**contract, key: {}})


@pytest.mark.parametrize("variant,suffix", [("3.1", ""), ("3.1-fast", "-fast")])
def test_flux_unified_image_id(run_node, variant, suffix):
    for image in (None, PAIR):
        model, data = run_node(
            "FluxImage",
            variant=variant,
            prompt=" red fox ",
            size="7:5",
            resolution="4K",
            image_1=image,
            output_format="jpeg",
        )
        assert model == "flux-3.1-image" + suffix
        assert data["prompt"] == "red fox" and "n" not in data
        assert len(data.get("image_urls", [])) == (2 if image is not None else 0)


def test_muse_image(run_node):
    model, data = run_node("MuseImage2", prompt="@Image1 at dawn", reference_images=PAIR)
    assert model == "muse-image-2"
    assert data == {
        "prompt": "@Image1 at dawn",
        "size": "auto",
        "resolution": "2K",
        "output_format": "png",
        "image_urls": [URL + "muse-image-1.png", URL + "muse-image-2.png"],
    }


def test_seedance_modes(run_node):
    model, data = run_node(
        "Seedance26",
        prompt="move",
        duration=30,
        resolution="4k",
        first_frame=FRAME,
        last_frame=FRAME,
        generate_audio=False,
    )
    assert model == "seedance-2.6"
    assert data["image_urls"] == [URL + "frame-1.png", URL + "frame-2.png"]
    assert data["aspect_ratio"] == "auto" and data["generate_audio"] is False
    model, data = run_node(
        "Seedance26",
        variant="flash",
        prompt="move",
        duration=4,
        resolution="1080p",
        reference_images=PAIR,
        reference_video_urls=VIDEO,
        reference_audio_urls=AUDIO + "\n" + URL + "two.wav",
    )
    assert model == "seedance-2.6-flash" and data["generate_audio"] is True
    assert data["reference_video_urls"] == [VIDEO]
    assert data["reference_audio_urls"] == [AUDIO, URL + "two.wav"]
    assert len(data["reference_image_urls"]) == 2 and "image_urls" not in data


def test_muse_video_modes(run_node):
    for mode in ({"video_url": VIDEO}, {"reference_video_urls": VIDEO}, {}):
        model, data = run_node("MuseVideo2", prompt="snow", reference_audio_urls=AUDIO, **mode)
        assert model == "muse-video-2" and data["resolution"] == "720p"
        assert data["reference_audio_urls"] == [AUDIO] and "aspect_ratio" not in data
        assert set(mode) <= data.keys()


def test_pixverse_modes(run_node):
    model, data = run_node("PixVerseV7", first_frame=FRAME, duration=60, resolution="2k")
    assert model == "pixverse-v7" and "prompt" not in data and "aspect_ratio" not in data
    assert data["generate_audio"] is False
    _, data = run_node("PixVerseV7", prompt="snow", duration=3)
    assert data["aspect_ratio"] == "16:9"
    _, data = run_node(
        "PixVerseV7", prompt="snow", reference_images=FRAME, reference_audio_urls=AUDIO
    )
    assert data["aspect_ratio"] == "auto"


@pytest.mark.parametrize(
    "quality,low,high",
    [
        ("low", 10000, 500000),
        ("medium", 30000, 1000000),
        ("high", 30000, 2000000),
        ("xhigh", 1500000, 2500000),
        ("ultra", 2000000, 3500000),
    ],
)
def test_seed3d_tiers(run_node, quality, low, high):
    for count in (low - 1, low, high, high + 1):
        result = run_node(
            "Seed3D",
            front=FRAME,
            back=FRAME,
            geometry_quality=quality,
            face_count=count,
            invalid=not low <= count <= high,
        )
        if result:
            model, data = result
            assert model == "seed3d/v3/image-to-3d" and data["face_count"] == count
            assert data["image_urls"] == [URL + "seed3d-1.png"]
            assert data["back_image_url"] == URL + "seed3d-2.png"


def test_seed3d_texture_and_stl(run_node):
    _, data = run_node("Seed3D", front=FRAME, texture=False, output_format="stl", face_count=0)
    assert "face_count" not in data and "texture_resolution" not in data
    model, data = run_node(
        "Seed3DTexture",
        front=FRAME,
        top=FRAME,
        mesh_url=URL + "mesh.glb",
        texture_resolution="8k",
        preserve_uv=True,
    )
    assert model == "seed3d/v3/texture" and data["preserve_uv"] is True
    assert data["top_image_url"] == URL + "seed3d-2.png" and "texture" not in data


@pytest.mark.parametrize("variant", ["p1", "p2", "h3.0", "h3.5"])
def test_tripo_routes(run_node, variant):
    for mode, frame in (("text", None), ("image", FRAME), ("multiview", PAIR)):
        if variant == "p1" and mode != "multiview":
            continue
        model, data = run_node("Tripo3D", variant=variant, prompt="statue", image_1=frame, pbr=True)
        assert model == f"tripo3d-{variant}-{mode}-to-3d"
        assert ("prompt" in data) == (mode == "text")
        assert data["pbr"] is True
        assert ("image_urls" in data) == (mode != "text")


@pytest.mark.parametrize(
    "node,params",
    [
        ("Seedance26", {"duration": 4, "prompt": " "}),
        ("Seedance26", {"prompt": "sky"}),
        ("Seedance26", {"prompt": "sky", "duration": 31}),
        ("Seedance26", {"prompt": "sky", "duration": 4, "variant": "flash", "resolution": "4k"}),
        ("Seedance26", {"prompt": "sky", "duration": 4, "last_frame": FRAME}),
        ("Seedance26", {"prompt": "sky", "duration": 4, "reference_audio_urls": AUDIO}),
        (
            "Seedance26",
            {
                "prompt": "sky",
                "duration": 4,
                "variant": "flash",
                "reference_video_urls": (VIDEO + "\n") * 6,
            },
        ),
        (
            "Seedance26",
            {"prompt": "sky", "duration": 4, "first_frame": FRAME, "reference_images": FRAME},
        ),
        ("MuseVideo2", {"prompt": "sky", "reference_video_urls": VIDEO, "video_url": VIDEO}),
        ("MuseVideo2", {"prompt": "sky", "video_url": "file:///video"}),
        ("MuseVideo2", {"prompt": "sky", "duration": 3}),
        ("MuseVideo2", {"prompt": "sky", "resolution": "1080p"}),
        ("PixVerseV7", {"prompt": "sky", "aspect_ratio": "auto"}),
        ("PixVerseV7", {"reference_images": FRAME}),
        ("PixVerseV7", {"prompt": "sky", "reference_audio_urls": AUDIO}),
        ("PixVerseV7", {"prompt": "x" * 20001}),
        ("PixVerseV7", {"prompt": "sky", "duration": 61}),
        ("MuseImage2", {"prompt": "sky", "resolution": "4K"}),
        ("MuseImage2", {"prompt": "sky", "reference_images": [FRAME] * 11}),
        ("MuseImage2", {"prompt": " "}),
        ("FluxImage", {"variant": "3.1", "prompt": "ab"}),
        ("FluxImage", {"variant": "3.1-fast", "prompt": "sky", "n": 2}),
        ("FluxImage", {"variant": "3.1", "prompt": "sky", "output_format": "webp"}),
        ("Seed3D", {"front": PAIR}),
        ("Seed3D", {"front": FRAME, "geometry_detail": "micro"}),
        ("Seed3D", {"front": FRAME, "output_format": "stl"}),
        ("Seed3DTexture", {"front": FRAME}),
        ("Seed3DTexture", {"mesh_url": URL + "mesh.glb"}),
        ("Seed3DTexture", {"front": FRAME, "mesh_url": URL + "mesh.glb", "output_format": "stl"}),
        ("Tripo3D", {"variant": "h3.0", "prompt": "dog", "face_limit": 19999}),
        ("Tripo3D", {"variant": "h3.0", "prompt": "dog", "quad": True, "face_limit": 50001}),
        ("Tripo3D", {"variant": "h3.5", "prompt": "dog", "face_limit": 2000001}),
        ("Tripo3D", {"variant": "h3.5", "prompt": "dog", "quad": True}),
        ("Tripo3D", {"variant": "p2", "image_1": FRAME, "quad": True, "face_limit": 25001}),
        ("Tripo3D", {"variant": "p1", "image_1": PAIR, "model_seed": 1}),
        ("Tripo3D", {"variant": "h3.0", "image_1": FRAME, "negative_prompt": "bad"}),
    ],
)
def test_reject_before_upload(run_node, node, params):
    run_node(node, invalid=True, **params)


def test_variant_boundaries(run_node):
    _, data = run_node(
        "Tripo3D", variant="h3.5", geometry_quality="detailed", face_limit=5_000_000, prompt="tower"
    )
    assert data["face_limit"] == 5_000_000 and "quad" not in data
    _, data = run_node("Tripo3D", variant="h3.0", quad=True, face_limit=500, prompt="tower")
    assert data["quad"] and "geometry_quality" not in data
    run_node("FluxImage", variant="3.1", prompt="sky", enable_safety_checker="false", invalid=True)
    run_node(
        "Seedance26", prompt="sky", duration=4, first_frame=FRAME, aspect_ratio="1:1", invalid=True
    )
    run_node(
        "Seedance26",
        prompt="sky",
        duration=4,
        variant="flash",
        reference_images=[FRAME] * 11,
        invalid=True,
    )


def test_public_catalog_drift_reports_missing_models(monkeypatch):
    from scripts import check_catalog_drift as drift

    sample = [item for key, item in CONTRACTS.items() if key != "pixverse-v7"]
    get_catalog = Mock(return_value=sample)
    monkeypatch.setattr(drift.PoYoClient, "list_public_models", get_catalog)
    errors = drift.check_online()
    get_catalog.assert_called_once()
    assert any("pixverse-v7" in message for message in errors)
    assert any("nano-banana-3" in message for message in errors)
    assert not any("seedance-2.6" in message for message in errors)
