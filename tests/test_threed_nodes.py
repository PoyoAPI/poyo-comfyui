import asyncio
import importlib
import json
import sys
import types

import numpy as np
import pytest

from poyo_nodes import client as client_mod
from poyo_nodes.catalog_specs import CONTRACTS, THREED_IDS
from poyo_nodes.client import DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES, PoYoError
from poyo_nodes.config import PoYoConfig
from poyo_nodes.threed_specs import (
    HUNYUAN_3D_MULTIVIEW_FIELDS,
    HUNYUAN_3D_V31_ADDON_CREDITS,
    HUNYUAN_3D_V36_IMAGE_CREDITS,
    HUNYUAN_3D_V36_STYLES,
    HUNYUAN_3D_V36_TEXT_CREDITS,
    HUNYUAN_3D_V36_TEXTURE_FORMATS,
    HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS,
    MESHY_3D_71_BILLING,
    THREED_DEDICATED_MODEL_IDS,
    TRIPO_3D_H31_ADDON_CREDITS,
    TRIPO_3D_H31_IMAGE_TEXTURE_CREDITS,
    TRIPO_3D_H31_TEXT_TEXTURE_CREDITS,
    TRIPO_3D_P1_TEXT_TEXTURE_CREDITS,
    TRIPO_3D_P1_TEXTURE_CREDITS,
    check_threed_catalog_drift,
)
from tests.conftest import install_fake_comfy_api, install_tensor_shim


def _load_threed_module(monkeypatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.threed_nodes", None)
    return importlib.import_module("poyo_nodes.threed_nodes")


class Stub3DPoYoClient:
    def __init__(
        self,
        *,
        files: list[dict] | None = None,
        download_bytes_by_url: dict[str, bytes] | None = None,
        download_error: Exception | None = None,
        wait_error: Exception | None = None,
        task_id: str = "task-3d-001",
    ) -> None:
        self.config = PoYoConfig("sk-secret-3d-9999", "https://api.example")
        self.uploads: list[tuple[str, bytes]] = []
        self.submissions: list[tuple[str, dict]] = []
        self.downloads: list[tuple[str, dict]] = []
        self._task_id = task_id
        self._files = (
            files
            if files is not None
            else [
                {"file_url": "https://cdn.example/preview.png", "file_type": "image"},
                {"file_url": "https://cdn.example/model.obj.zip", "file_type": "3d"},
                {"file_url": "https://cdn.example/model.glb", "file_type": "3d"},
            ]
        )
        self._download_bytes_by_url = download_bytes_by_url or {}
        self._download_error = download_error
        self._wait_error = wait_error

    def upload_bytes(self, content: bytes, *, file_name: str, content_type=None, retries: int = 1):
        del content_type, retries
        self.uploads.append((file_name, content))
        return {"file_url": f"https://cdn.example/uploads/{len(self.uploads)}-{file_name}"}

    def submit(self, model: str, input_data: dict, **_kwargs):
        self.submissions.append((model, dict(input_data)))
        client_mod.record_recent_task(self._task_id, model=model, status="not_started")
        return {"task_id": self._task_id, "status": "not_started"}

    async def wait(self, task_id: str, *, on_status=None, check_interrupted=None, **_kwargs):
        if check_interrupted:
            check_interrupted()
        if on_status:
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 45}, 4.0)
            if hasattr(maybe, "__await__"):
                await maybe
        if self._wait_error is not None:
            raise self._wait_error
        return {
            "task_id": task_id,
            "status": "finished",
            "email": "private-3d@example.com",
            "api_key": "sk-secret-3d-9999",
            "files": self._files,
        }

    def download(self, url: str, **kwargs) -> bytes:
        self.downloads.append((url, dict(kwargs)))
        if self._download_error is not None:
            raise self._download_error
        return self._download_bytes_by_url.get(url, b"glTF\x02\x00\x00\x00FAKE_GLB")


def _install_fake_save(monkeypatch, td_mod, tmp_path):
    saved: list[tuple[str, bytes, str]] = []

    def fake_save(content: bytes, url: str, filename: str = "") -> str:
        name = filename.strip() or url.rsplit("/", 1)[-1] or "mesh.glb"
        dest = tmp_path / "poyo" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        saved.append((url, content, str(dest)))
        return str(dest)

    monkeypatch.setattr(td_mod, "save_to_comfy_output", fake_save)
    return saved


def _frame(count: int = 1) -> np.ndarray:
    return np.ones((count, 8, 8, 3), dtype=np.float32)


def test_threed_node_schemas_match_v3_contract(monkeypatch):
    td = _load_threed_module(monkeypatch)
    assert td.THREED_NODE_CLASSES == [td.PoYoHunyuan3D, td.PoYoMeshy3D, td.PoYoTripo3D]

    expected_outputs = [
        ("file_url", "STRING"),
        ("local_path", "STRING"),
        ("task_id", "STRING"),
        ("response_json", "STRING"),
    ]
    expected_ids = {
        "PoYo_Hunyuan3D": "PoYo Hunyuan 3D",
        "PoYo_Meshy3D": "PoYo Meshy 3D",
        "PoYo_Tripo3D": "PoYo Tripo3D",
    }

    schemas = [cls.define_schema() for cls in td.THREED_NODE_CLASSES]
    assert {s.node_id: s.display_name for s in schemas} == expected_ids

    for schema in schemas:
        assert schema.category == "PoYo AI/3D"
        assert schema.is_api_node is False
        assert schema.is_output_node is False
        assert schema.not_idempotent is True
        assert schema.is_input_list is True
        assert schema.hidden == ["UNIQUE_ID"]
        assert len(schema.search_aliases) >= 5
        date = "2026-12-25" if schema.node_id == "PoYo_Tripo3D" else "2026-12-16"
        assert date in schema.description
        actual_outputs = [(o.kwargs.get("display_name"), o.io_type) for o in schema.outputs]
        assert actual_outputs == expected_outputs
        input_ids = [inp.args[0] for inp in schema.inputs]
        assert "extra_input_json" not in input_ids


def test_select_3d_file_url_prefers_glb_and_skips_thumbnails(monkeypatch):
    td = _load_threed_module(monkeypatch)

    # Thumbnail first, then OBJ zip, then GLB -> picks GLB.
    assert (
        td._select_3d_file_url(
            {
                "files": [
                    {"file_url": "https://cdn.example/thumb.png", "file_type": "image"},
                    {"file_url": "https://cdn.example/archive.zip", "file_type": "3d"},
                    {"file_url": "https://cdn.example/mesh.glb?sig=1", "file_type": "3d"},
                ]
            }
        )
        == "https://cdn.example/mesh.glb?sig=1"
    )

    # Preserves order among multiple GLBs (primary model_glb before animation_glb).
    assert (
        td._select_3d_file_url(
            {
                "files": [
                    {"file_url": "https://cdn.example/model.glb", "file_type": "3d"},
                    {"file_url": "https://cdn.example/anim.glb", "file_type": "3d"},
                ]
            }
        )
        == "https://cdn.example/model.glb"
    )

    # Picks GLB even if file_type is empty/other, skipping thumbnail.
    assert (
        td._select_3d_file_url(
            {
                "files": [
                    {"file_url": "https://cdn.example/preview.webp", "file_type": ""},
                    {"file_url": "https://cdn.example/asset.glb", "file_type": "other"},
                ]
            }
        )
        == "https://cdn.example/asset.glb"
    )

    # Picks non-GLB 3D mesh with model/mesh/glb file types or opaque 3D URL.
    assert (
        td._select_3d_file_url(
            {
                "files": [
                    {"file_url": "https://cdn.example/thumb.jpg", "file_type": "image"},
                    {"file_url": "https://cdn.example/character.fbx", "file_type": "model"},
                ]
            }
        )
        == "https://cdn.example/character.fbx"
    )
    assert (
        td._select_3d_file_url(
            {
                "files": [
                    {"file_url": "https://cdn.example/thumb.png", "file_type": "image"},
                    {"file_url": "https://cdn.example/3d/opaque-id", "file_type": "3d"},
                ]
            }
        )
        == "https://cdn.example/3d/opaque-id"
    )

    # Thumbnail-only response returns empty string (never treats PNG as a 3D mesh).
    assert (
        td._select_3d_file_url(
            {"files": [{"file_url": "https://cdn.example/thumb.png", "file_type": "image"}]}
        )
        == ""
    )

    # Fallback when files[] is absent: accepts .glb, rejects .png.
    assert (
        td._select_3d_file_url({"file_url": "https://cdn.example/direct.glb"})
        == "https://cdn.example/direct.glb"
    )
    assert td._select_3d_file_url({"file_url": "https://cdn.example/thumb.png"}) == ""


def test_hunyuan_3d_validation_routing_and_multiview(monkeypatch, tmp_path):
    td = _load_threed_module(monkeypatch)
    stub = Stub3DPoYoClient()
    monkeypatch.setattr(td, "PoYoClient", lambda: stub)
    _install_fake_save(monkeypatch, td, tmp_path)

    img = _frame(1)
    bad_cases = [
        {"variant": ["v9.9"], "prompt": ["chair"]},
        {"variant": ["v3.6"], "prompt": ["   "]},
        {"variant": ["v3.6"], "prompt": ["x" * 1025]},
        {"variant": ["v3.1-pro"], "prompt": ["x" * 1025]},
        {"variant": ["v3.1-rapid"], "prompt": ["x" * 201]},
        {"variant": ["v3.6"], "prompt": ["ok"], "back_image": [img]},  # missing front image
        {
            "variant": ["v3.1-rapid"],
            "image": [img],
            "back_image": [img],
        },  # rapid forbids multiview
        {"variant": ["v3.6"], "prompt": ["ok"], "face_count": [999]},
        {"variant": ["v3.6"], "prompt": ["ok"], "face_count": [2_000_001]},
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "face_count": [39_999]},
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "face_count": [1_500_001]},
        {"variant": ["v3.1-rapid"], "prompt": ["ok"], "face_count": [50_000]},
        {
            "variant": ["v3.6"],
            "prompt": ["ok"],
            "generate_type": ["Geometry"],
            "enable_pbr": [True],
        },
        {
            "variant": ["v3.1-rapid"],
            "prompt": ["ok"],
            "enable_geometry": [True],
            "enable_pbr": [True],
        },
        {"variant": ["v3.6"], "prompt": ["ok"], "enable_geometry": [True]},
        {"variant": ["v3.1-rapid"], "prompt": ["ok"], "generate_type": ["Geometry"]},
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "style": ["cartoon"]},
        {"variant": ["v3.6"], "image": [img], "style": ["cartoon"]},
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "texture_resolution": ["8k"]},
        {
            "variant": ["v3.6"],
            "prompt": ["ok"],
            "generate_type": ["Geometry"],
            "texture_format": ["png"],
        },
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "face_strict_mode": [True]},
        {"variant": ["v3.1-pro"], "prompt": ["ok"], "seamless_texture": [True]},
        {"variant": ["v3.6"], "prompt": ["ok"], "bake_lighting": [True]},
        {"variant": ["v3.6"], "image": [img], "ao_strength": [0.5]},  # needs multiview
        {"variant": ["v3.6"], "image": [_frame(2)]},  # multi-frame on single-frame port
        {"variant": ["v3.6", "v3.1-pro"], "prompt": ["ok"]},  # multi-scalar rejected
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(td.PoYoHunyuan3D.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. v3.6 text-to-3d with style & 8k PNG texture
    out = asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.6"],
            prompt=["blue porcelain teapot"],
            generate_type=["Normal"],
            enable_pbr=[True],
            face_count=[300_000],
            style=["qinghuaci"],
            texture_resolution=["8k"],
            texture_format=["png"],
            face_strict_mode=[True],
            seamless_texture=[True],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "hunyuan-3d/v3.6/text-to-3d"
    assert p1 == {
        "prompt": "blue porcelain teapot",
        "style": "qinghuaci",
        "generate_type": "Normal",
        "enable_pbr": True,
        "face_count": 300_000,
        "face_strict_mode": True,
        "texture_resolution": "8k",
        "texture_format": "png",
        "seamless_texture": True,
    }
    file_url, local_path, task_id, resp_json = out.args
    assert file_url == "https://cdn.example/model.glb"
    assert local_path.endswith("model.glb")
    assert task_id == "task-3d-001"
    assert "private-3d@example.com" not in resp_json
    assert "sk-secret-3d-9999" not in resp_json

    # 2. v3.6 multi-view image-to-3d (prompt ignored, flat *_image_url fields populated)
    asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.6"],
            prompt=["ignored when image connected"],
            image=[img],
            back_image=[img],
            left_image=[img],
            top_image=[img],
            bake_lighting=[True],
            ao_strength=[0.4],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "hunyuan-3d/v3.6/image-to-3d"
    assert "prompt" not in p2 and "style" not in p2 and "face_count" not in p2
    assert len(p2["image_urls"]) == 1
    assert p2["back_image_url"].endswith("hunyuan3d-back_image.png")
    assert p2["left_image_url"].endswith("hunyuan3d-left_image.png")
    assert p2["top_image_url"].endswith("hunyuan3d-top_image.png")
    assert p2["bake_lighting"] is True
    assert p2["ao_strength"] == pytest.approx(0.4)

    # 3. v3.1-pro text-to-3d & multi-view image-to-3d
    asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.1-pro"],
            prompt=["sci-fi cargo drone"],
            face_count=[500_000],
            enable_pbr=[True],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "hunyuan-3d/v3.1/pro/text-to-3d"
    assert p3 == {
        "prompt": "sci-fi cargo drone",
        "generate_type": "Normal",
        "enable_pbr": True,
        "face_count": 500_000,
    }

    asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.1-pro"],
            image=[img],
            right_image=[img],
            bottom_image=[img],
            generate_type=["Geometry"],
        )
    )
    m4, p4 = stub.submissions[-1]
    assert m4 == "hunyuan-3d/v3.1/pro/image-to-3d"
    assert p4["generate_type"] == "Geometry"
    assert "enable_pbr" not in p4
    assert p4["right_image_url"].endswith("hunyuan3d-right_image.png")
    assert p4["bottom_image_url"].endswith("hunyuan3d-bottom_image.png")

    # 4. v3.1-rapid text-to-3d & image-to-3d
    asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.1-rapid"],
            prompt=["wooden treasure chest"],
            enable_pbr=[True],
        )
    )
    m5, p5 = stub.submissions[-1]
    assert m5 == "hunyuan-3d/v3.1/rapid/text-to-3d"
    assert p5 == {"prompt": "wooden treasure chest", "enable_geometry": False, "enable_pbr": True}

    asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.1-rapid"],
            image=[img],
            enable_geometry=[True],
        )
    )
    m6, p6 = stub.submissions[-1]
    assert m6 == "hunyuan-3d/v3.1/rapid/image-to-3d"
    assert p6["enable_geometry"] is True
    assert "enable_pbr" not in p6 and "generate_type" not in p6 and "face_count" not in p6


def test_meshy_3d_validation_routing_and_options(monkeypatch, tmp_path):
    td = _load_threed_module(monkeypatch)
    stub = Stub3DPoYoClient()
    monkeypatch.setattr(td, "PoYoClient", lambda: stub)
    _install_fake_save(monkeypatch, td, tmp_path)

    img = _frame(1)
    bad_cases = [
        {"variant": ["5"], "prompt": ["robot"]},
        {"variant": ["7.1"], "prompt": ["   "]},
        {"variant": ["7.1"], "prompt": ["a" * 601]},
        {"variant": ["7.1"], "image_1": [_frame(5)]},  # > 4 images
        {"variant": ["7.1"], "prompt": ["robot"], "enable_animation": [True]},  # needs rigging
        {"variant": ["6"], "prompt": ["robot"], "enable_animation": [True]},
        {"variant": ["6"], "prompt": ["robot"], "model_type": ["smart-topology"]},
        {
            "variant": ["7.1"],
            "image_1": [img],
            "image_2": [img],
            "model_type": ["smart-topology"],
        },  # multi-image forbids model_type
        {
            "variant": ["7.1"],
            "prompt": ["robot"],
            "model_type": ["smart-topology"],
            "geometry_resolution": ["2k"],
        },
        {
            "variant": ["7.1"],
            "prompt": ["robot"],
            "model_type": ["smart-topology"],
            "target_polycount": [15_001],
        },
        {"variant": ["6"], "prompt": ["robot"], "geometry_resolution": ["2k"]},
        {
            "variant": ["7.1"],
            "image_1": [img],
            "image_2": [img],
            "geometry_resolution": ["4k"],
        },  # multi-image forbids 4k
        {"variant": ["7.1"], "prompt": ["robot"], "target_polycount": [50]},
        {"variant": ["7.1"], "prompt": ["robot"], "target_polycount": [300_001]},
        {
            "variant": ["7.1"],
            "prompt": ["robot"],
            "enable_rigging": [True],
            "enable_animation": [True],
            "animation_action_id": [697],
        },
        {"variant": ["7.1"], "prompt": ["robot"], "rigging_height_meters": [0.0]},
        {"variant": ["7.1"], "prompt": ["robot"], "should_texture": [False]},
        {"variant": ["7.1"], "prompt": ["robot"], "mode": ["preview"], "enable_pbr": [True]},
        {"variant": ["7.1"], "image_1": [img], "mode": ["preview"]},
        {"variant": ["7.1"], "image_1": [img], "seed": [42]},
        {"variant": ["7.1"], "image_1": [img], "enable_prompt_expansion": [True]},
        {
            "variant": ["7.1"],
            "image_1": [img],
            "image_2": [img],
            "should_texture": [False],
            "enable_pbr": [True],
        },
        {
            "variant": ["7.1"],
            "image_1": [img],
            "should_texture": [False],
            "texture_prompt": ["brushed brass"],
        },
        {
            "variant": ["7.1"],
            "image_1": [img],
            "should_texture": [False],
            "texture_image": [img],
        },
        {"variant": ["7.1"], "prompt": ["robot"], "texture_prompt": ["t" * 601]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(td.PoYoMeshy3D.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Meshy 7.1 text-to-3d with rigging, animation, smart-topology, seed
    asyncio.run(
        td.PoYoMeshy3D.execute(
            variant=["7.1"],
            prompt=["ceramic robot hero"],
            mode=["full"],
            topology=["quad"],
            model_type=["smart-topology"],
            target_polycount=[8000],
            pose_mode=["t-pose"],
            enable_pbr=[True],
            enable_rigging=[True],
            rigging_height_meters=[1.8],
            enable_animation=[True],
            animation_action_id=[92],
            enable_prompt_expansion=[True],
            seed=[1234],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "meshy-7.1-text-to-3d"
    assert "should_texture" not in p1
    assert p1["model_type"] == "smart-topology"
    assert p1["target_polycount"] == 8000
    assert p1["pose_mode"] == "t-pose"
    assert p1["enable_rigging"] is True
    assert p1["rigging_height_meters"] == pytest.approx(1.8)
    assert p1["enable_animation"] is True
    assert p1["animation_action_id"] == 92
    assert p1["seed"] == 1234

    # 2. Meshy 7.1 single image-to-3d with 4k geometry & texture_image
    asyncio.run(
        td.PoYoMeshy3D.execute(
            variant=["7.1"],
            image_1=[img],
            texture_image=[img],
            texture_prompt=["weathered copper"],
            geometry_resolution=["4k"],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "meshy-7.1-image-to-3d"
    assert "prompt" not in p2 and "mode" not in p2 and "seed" not in p2
    assert p2["model_type"] == "standard"
    assert p2["geometry_resolution"] == "4k"
    assert p2["should_texture"] is True
    assert len(p2["image_urls"]) == 1
    assert p2["texture_image_url"].endswith("meshy3d-texture.png")
    assert p2["texture_prompt"] == "weathered copper"

    # 3. Meshy 7.1 multi-image-to-3d (NEVER sends model_type!)
    asyncio.run(
        td.PoYoMeshy3D.execute(
            variant=["7.1"],
            image_1=[img],
            image_2=[img],
            image_3=[img],
            geometry_resolution=["2k"],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "meshy-7.1-multi-image-to-3d"
    assert "model_type" not in p3
    assert "pose_mode" not in p3
    assert "target_polycount" not in p3
    assert "animation_action_id" not in p3
    assert p3["geometry_resolution"] == "2k"
    assert len(p3["image_urls"]) == 3

    # 4. Meshy 6 text / single-image / multi-image (allows action_id 1001, omits 7.1-only fields)
    asyncio.run(
        td.PoYoMeshy3D.execute(
            variant=["6"],
            prompt=["explorer backpack"],
            enable_rigging=[True],
            enable_animation=[True],
            animation_action_id=[1001],
        )
    )
    m4, p4 = stub.submissions[-1]
    assert m4 == "meshy-6-text-to-3d"
    assert p4["animation_action_id"] == 1001
    assert "model_type" not in p4 and "geometry_resolution" not in p4

    asyncio.run(td.PoYoMeshy3D.execute(variant=["6"], image_1=[img]))
    assert stub.submissions[-1][0] == "meshy-6-image-to-3d"

    asyncio.run(td.PoYoMeshy3D.execute(variant=["6"], image_1=[_frame(2)]))
    m6, p6 = stub.submissions[-1]
    assert m6 == "meshy-6-multi-image-to-3d"
    assert len(p6["image_urls"]) == 2


def test_tripo_3d_validation_routing_and_options(monkeypatch, tmp_path):
    td = _load_threed_module(monkeypatch)
    stub = Stub3DPoYoClient()
    monkeypatch.setattr(td, "PoYoClient", lambda: stub)
    _install_fake_save(monkeypatch, td, tmp_path)

    img = _frame(1)
    bad_cases = [
        {"variant": ["v2"], "prompt": ["helmet"]},
        {"variant": ["h3.1"], "prompt": ["   "]},
        {"variant": ["h3.1"], "prompt": ["x" * 1025]},
        {"variant": ["p1"], "prompt": ["   "]},
        {"variant": ["p1"], "image_1": [img], "image_2": [img], "face_limit": [499]},
        {"variant": ["h3.1"], "image_1": [_frame(5)]},  # > 4 images
        {"variant": ["h3.1"], "prompt": ["ok"], "face_limit": [999]},
        {"variant": ["h3.1"], "prompt": ["ok"], "face_limit": [2_000_001]},
        {"variant": ["p1"], "prompt": ["ok"], "face_limit": [47]},
        {"variant": ["p1"], "prompt": ["ok"], "face_limit": [20_001]},
        {"variant": ["p1"], "prompt": ["ok"], "pbr": [True]},
        {"variant": ["p1"], "prompt": ["ok"], "quad": [True]},
        {"variant": ["p1"], "prompt": ["ok"], "auto_size": [True]},
        {"variant": ["p1"], "prompt": ["ok"], "geometry_quality": ["detailed"]},
        {"variant": ["p1"], "prompt": ["ok"], "texture_quality": ["detailed"]},
        {"variant": ["p1"], "prompt": ["ok"], "negative_prompt": ["low quality"]},
        {"variant": ["p1"], "prompt": ["ok"], "texture_seed": [5]},
        {"variant": ["p1"], "prompt": ["ok"], "image_seed": [5]},
        {"variant": ["h3.1"], "prompt": ["ok"], "texture": [False], "pbr": [True]},
        {
            "variant": ["h3.1"],
            "prompt": ["ok"],
            "texture": [False],
            "texture_quality": ["detailed"],
        },
        {"variant": ["h3.1"], "prompt": ["ok"], "texture": [False], "texture_seed": [10]},
        {"variant": ["h3.1"], "image_1": [img], "negative_prompt": ["blurry"]},
        {"variant": ["h3.1"], "image_1": [img], "image_seed": [10]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(td.PoYoTripo3D.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. H3.1 text-to-3d with full options
    asyncio.run(
        td.PoYoTripo3D.execute(
            variant=["h3.1"],
            prompt=["samurai kabuto helmet"],
            negative_prompt=["blurry"],
            texture=[True],
            pbr=[True],
            quad=[True],
            auto_size=[True],
            geometry_quality=["detailed"],
            texture_quality=["detailed"],
            face_limit=[50_000],
            model_seed=[11],
            texture_seed=[22],
            image_seed=[33],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "tripo3d-h3.1-text-to-3d"
    assert p1 == {
        "prompt": "samurai kabuto helmet",
        "negative_prompt": "blurry",
        "texture": True,
        "pbr": True,
        "quad": True,
        "auto_size": True,
        "geometry_quality": "detailed",
        "texture_quality": "detailed",
        "face_limit": 50_000,
        "model_seed": 11,
        "texture_seed": 22,
        "image_seed": 33,
    }

    # 2. H3.1 image-to-3d untextured (forces pbr=False, omits texture_quality)
    asyncio.run(
        td.PoYoTripo3D.execute(
            variant=["h3.1"],
            image_1=[img],
            texture=[False],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "tripo3d-h3.1-image-to-3d"
    assert "prompt" not in p2 and "texture_quality" not in p2
    assert p2["texture"] is False and p2["pbr"] is False
    assert len(p2["image_urls"]) == 1

    # 3. H3.1 multiview-to-3d
    asyncio.run(
        td.PoYoTripo3D.execute(
            variant=["h3.1"],
            image_1=[img],
            image_2=[img],
            image_3=[img],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "tripo3d-h3.1-multiview-to-3d"
    assert len(p3["image_urls"]) == 3

    # 4. P1 text-to-3d & single-image-to-3d (clean payload with no H3.1-only fields)
    asyncio.run(
        td.PoYoTripo3D.execute(
            variant=["p1"],
            prompt=["miniature pirate ship"],
            texture=[True],
            face_limit=[12_000],
            model_seed=[7],
        )
    )
    m4, p4 = stub.submissions[-1]
    assert m4 == "tripo3d-p1-text-to-3d"
    assert p4 == {
        "prompt": "miniature pirate ship",
        "texture": True,
        "face_limit": 12_000,
        "model_seed": 7,
    }

    asyncio.run(
        td.PoYoTripo3D.execute(
            variant=["p1"],
            image_1=[img],
            texture=[False],
        )
    )
    m5, p5 = stub.submissions[-1]
    assert m5 == "tripo3d-p1-image-to-3d"
    assert p5 == {"texture": False, "image_urls": p5["image_urls"]}
    assert len(p5["image_urls"]) == 1


def test_run_3d_job_download_limit_progress_and_3_layer_recovery(monkeypatch, tmp_path):
    td = _load_threed_module(monkeypatch)
    _install_fake_save(monkeypatch, td, tmp_path)

    progress_events: list[tuple[str, str]] = []
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(
            send_progress_text=lambda text, nid: progress_events.append((nid, text))
        )
    )
    monkeypatch.setitem(sys.modules, "server", fake_server)
    td.PoYoHunyuan3D.hidden = types.SimpleNamespace(unique_id="node-3d-7")

    # Happy path: verifies 500 MB max_bytes, progress text with task_id, and secondary artifacts.
    ok_stub = Stub3DPoYoClient(task_id="task-3d-ok")
    monkeypatch.setattr(td, "PoYoClient", lambda: ok_stub)
    out = asyncio.run(
        td.PoYoHunyuan3D.execute(
            variant=["v3.6"],
            prompt=["brass lantern"],
            filename=["lantern.glb"],
        )
    )
    assert ok_stub.downloads == [
        ("https://cdn.example/model.glb", {"max_bytes": DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES})
    ]
    assert out.args[0] == "https://cdn.example/model.glb"
    assert out.args[1].endswith("lantern.glb")
    assert out.args[2] == "task-3d-ok"
    parsed = json.loads(out.args[3])
    assert len(parsed["files"]) == 3  # secondary preview & obj.zip preserved in response_json
    assert any(nid == "node-3d-7" and "task_id=task-3d-ok" in msg for nid, msg in progress_events)

    # Recovery path 1: download failure preserves task_id across all 3 layers.
    fail_dl_stub = Stub3DPoYoClient(
        task_id="task-3d-dlfail",
        download_error=PoYoError("CDN connection reset"),
    )
    monkeypatch.setattr(td, "PoYoClient", lambda: fail_dl_stub)
    with pytest.raises(PoYoError) as dl_exc:
        asyncio.run(td.PoYoHunyuan3D.execute(variant=["v3.6"], prompt=["recover dl"]))
    assert dl_exc.value.task_id == "task-3d-dlfail"
    assert "task_id=task-3d-dlfail" in str(dl_exc.value)
    assert "Do NOT re-run generation" in str(dl_exc.value)
    assert "https://cdn.example/model.glb" in str(dl_exc.value)
    recent_lines = client_mod.RECENT_TASKS_PATH.read_text(encoding="utf-8")
    assert "task-3d-dlfail" in recent_lines
    assert any("Stopped/Failed · task_id=task-3d-dlfail" in msg for _nid, msg in progress_events)

    # Recovery path 2: thumbnail-only output raises recovery error rather than saving a PNG.
    thumb_only_stub = Stub3DPoYoClient(
        task_id="task-3d-thumbonly",
        files=[{"file_url": "https://cdn.example/only-preview.png", "file_type": "image"}],
    )
    monkeypatch.setattr(td, "PoYoClient", lambda: thumb_only_stub)
    with pytest.raises(PoYoError) as thumb_exc:
        asyncio.run(td.PoYoHunyuan3D.execute(variant=["v3.6"], prompt=["missing mesh"]))
    assert thumb_exc.value.task_id == "task-3d-thumbonly"
    assert "without a 3D model file URL" in str(thumb_exc.value)
    assert "Do NOT re-run generation" in str(thumb_exc.value)

    # Recovery path 3: wait interruption/error preserves task_id.
    wait_fail_stub = Stub3DPoYoClient(
        task_id="task-3d-waitfail",
        wait_error=RuntimeError("interrupted by user"),
    )
    monkeypatch.setattr(td, "PoYoClient", lambda: wait_fail_stub)
    with pytest.raises(PoYoError) as wait_exc:
        asyncio.run(td.PoYoHunyuan3D.execute(variant=["v3.6"], prompt=["cancel test"]))
    assert wait_exc.value.task_id == "task-3d-waitfail"
    assert "task_id=task-3d-waitfail" in str(wait_exc.value)
    assert "Do NOT re-run generation" in str(wait_exc.value)


def _build_valid_threed_schemas() -> dict[str, dict]:
    mv_props = {field: {"type": "string", "format": "uri"} for field in HUNYUAN_3D_MULTIVIEW_FIELDS}
    meshy_common = {
        "topology": {"enum": ["quad", "triangle"]},
        "symmetry_mode": {"enum": ["off", "auto", "on"]},
        "pose_mode": {"enum": ["a-pose", "t-pose", ""]},
        "target_polycount": {"minimum": 100, "maximum": 300_000},
        "animation_action_id": {"minimum": 0, "maximum": 696},
        "texture_prompt": {"maxLength": 600},
    }
    meshy6_props = {
        "prompt": {"maxLength": 600},
        "mode": {"enum": ["preview", "full"]},
        "topology": {"enum": ["quad", "triangle"]},
        "symmetry_mode": {"enum": ["off", "auto", "on"]},
        "pose_mode": {"enum": ["a-pose", "t-pose", ""]},
        "image_urls": {"maxItems": 4},
    }
    tripo_h31_props = {
        "prompt": {"maxLength": 1024},
        "negative_prompt": {"maxLength": 1024},
        "face_limit": {"minimum": 1000, "maximum": 2_000_000},
        "texture_quality": {"enum": ["standard", "detailed"]},
        "geometry_quality": {"enum": ["standard", "detailed"]},
        "image_urls": {"maxItems": 4},
    }
    tripo_p1_props = {
        "prompt": {"maxLength": 1024},
        "face_limit": {"minimum": 48, "maximum": 20_000},
        "image_urls": {"maxItems": 1},
    }
    return {
        "hunyuan-3d/v3.6/text-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 1024},
                    "style": {"enum": list(HUNYUAN_3D_V36_STYLES)},
                    "generate_type": {"enum": ["Normal", "Geometry"]},
                    "face_count": {"minimum": 1000, "maximum": 2_000_000},
                    "texture_resolution": {"enum": list(HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS)},
                    "texture_format": {"enum": list(HUNYUAN_3D_V36_TEXTURE_FORMATS)},
                },
            },
            "billing": {"generation_credits": HUNYUAN_3D_V36_TEXT_CREDITS},
        },
        "hunyuan-3d/v3.6/image-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["image_urls"],
                "properties": {
                    "image_urls": {"maxItems": 1},
                    "generate_type": {"enum": ["Normal", "Geometry"]},
                    "face_count": {"minimum": 1000, "maximum": 2_000_000},
                    "texture_resolution": {"enum": list(HUNYUAN_3D_V36_TEXTURE_RESOLUTIONS)},
                    "texture_format": {"enum": list(HUNYUAN_3D_V36_TEXTURE_FORMATS)},
                    "ao_strength": {"minimum": 0, "maximum": 1},
                    **mv_props,
                },
            },
            "billing": {"generation_credits": HUNYUAN_3D_V36_IMAGE_CREDITS},
        },
        "hunyuan-3d/v3.1/pro/text-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 1024},
                    "generate_type": {"enum": ["Normal", "Geometry"]},
                    "face_count": {"minimum": 40_000, "maximum": 1_500_000},
                },
            },
            "billing": {"base_credits": 60, "addon_credits": HUNYUAN_3D_V31_ADDON_CREDITS},
        },
        "hunyuan-3d/v3.1/pro/image-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["image_urls"],
                "properties": {
                    "image_urls": {"maxItems": 1},
                    "generate_type": {"enum": ["Normal", "Geometry"]},
                    "face_count": {"minimum": 40_000, "maximum": 1_500_000},
                    **mv_props,
                },
            },
            "billing": {"base_credits": 60, "addon_credits": HUNYUAN_3D_V31_ADDON_CREDITS},
        },
        "hunyuan-3d/v3.1/rapid/text-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 200},
                    "enable_pbr": {"type": "boolean"},
                    "enable_geometry": {"type": "boolean"},
                },
            },
            "billing": {"base_credits": 36, "addon_credits": HUNYUAN_3D_V31_ADDON_CREDITS},
        },
        "hunyuan-3d/v3.1/rapid/image-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["image_urls"],
                "properties": {
                    "image_urls": {"maxItems": 1},
                    "enable_pbr": {"type": "boolean"},
                    "enable_geometry": {"type": "boolean"},
                },
            },
            "billing": {"base_credits": 36, "addon_credits": HUNYUAN_3D_V31_ADDON_CREDITS},
        },
        "meshy-7.1-text-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    **meshy_common,
                    "prompt": {"maxLength": 600},
                    "mode": {"enum": ["preview", "full"]},
                    "model_type": {"enum": ["standard", "smart-topology"]},
                    "geometry_resolution": {"enum": ["standard", "2k", "4k"]},
                },
            },
            "billing": dict(MESHY_3D_71_BILLING),
        },
        "meshy-7.1-image-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["image_urls"],
                "properties": {
                    **meshy_common,
                    "image_urls": {"maxItems": 1},
                    "model_type": {"enum": ["standard", "smart-topology"]},
                    "geometry_resolution": {"enum": ["standard", "2k", "4k"]},
                },
            },
            "billing": dict(MESHY_3D_71_BILLING),
        },
        "meshy-7.1-multi-image-to-3d": {
            "status": "stable",
            "input_schema": {
                "required": ["image_urls"],
                "properties": {
                    **meshy_common,
                    "image_urls": {"maxItems": 4},
                    "geometry_resolution": {"enum": ["standard", "2k"]},
                },
            },
            "billing": dict(MESHY_3D_71_BILLING),
        },
        "meshy-6-text-to-3d": {
            "status": "stable",
            "input_schema": {"properties": meshy6_props},
            "billing": {"credits": 60},
        },
        "meshy-6-image-to-3d": {
            "status": "stable",
            "input_schema": {"properties": meshy6_props},
            "billing": {"credits": 60},
        },
        "meshy-6-multi-image-to-3d": {
            "status": "stable",
            "input_schema": {"properties": meshy6_props},
            "billing": {"credits": 60},
        },
        "tripo3d-h3.1-text-to-3d": {
            "status": "stable",
            "input_schema": {"properties": tripo_h31_props},
            "billing": {
                "texture_credits": TRIPO_3D_H31_TEXT_TEXTURE_CREDITS,
                "addon_credits": TRIPO_3D_H31_ADDON_CREDITS,
            },
        },
        "tripo3d-h3.1-image-to-3d": {
            "status": "stable",
            "input_schema": {"properties": tripo_h31_props},
            "billing": {
                "texture_credits": TRIPO_3D_H31_IMAGE_TEXTURE_CREDITS,
                "addon_credits": TRIPO_3D_H31_ADDON_CREDITS,
            },
        },
        "tripo3d-h3.1-multiview-to-3d": {
            "status": "stable",
            "input_schema": {"properties": tripo_h31_props},
            "billing": {
                "texture_credits": TRIPO_3D_H31_TEXT_TEXTURE_CREDITS,
                "addon_credits": TRIPO_3D_H31_ADDON_CREDITS,
            },
        },
        "tripo3d-p1-text-to-3d": {
            "status": "stable",
            "input_schema": {"properties": tripo_p1_props},
            "billing": {"texture_credits": TRIPO_3D_P1_TEXT_TEXTURE_CREDITS},
        },
        "tripo3d-p1-image-to-3d": {
            "status": "stable",
            "input_schema": {"properties": tripo_p1_props},
            "billing": {"texture_credits": TRIPO_3D_P1_TEXTURE_CREDITS},
        },
    }


def test_threed_catalog_drift_checker():
    assert len(THREED_DEDICATED_MODEL_IDS) == 29
    assert len(set(THREED_DEDICATED_MODEL_IDS)) == 29

    schemas = _build_valid_threed_schemas() | {m: CONTRACTS[m] for m in THREED_IDS}
    assert check_threed_catalog_drift(schemas) == []

    # Mutate schemas to confirm drift detection catches missing models, enum, range, and billing.
    drifted = _build_valid_threed_schemas() | {m: CONTRACTS[m] for m in THREED_IDS}
    del drifted["tripo3d-p1-image-to-3d"]
    drifted["meshy-7.1-multi-image-to-3d"]["input_schema"]["properties"]["model_type"] = {}
    drifted["hunyuan-3d/v3.1/rapid/text-to-3d"]["input_schema"]["properties"]["prompt"][
        "maxLength"
    ] = 500
    drifted["meshy-6-text-to-3d"]["billing"]["credits"] = 80
    errors = check_threed_catalog_drift(drifted)
    assert any("tripo3d-p1-image-to-3d" in err for err in errors)
    assert any("meshy-7.1-multi-image-to-3d" in err and "model_type" in err for err in errors)
    assert any("hunyuan-3d/v3.1/rapid/text-to-3d.prompt.maxLength" in err for err in errors)
    assert any("meshy-6-text-to-3d.billing.credits" in err for err in errors)
