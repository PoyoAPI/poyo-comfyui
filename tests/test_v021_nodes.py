import asyncio
import importlib
import io
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from poyo_nodes import client as client_mod
from poyo_nodes.client import PoYoError
from poyo_nodes.config import PoYoConfig
from tests.conftest import install_fake_comfy_api, install_tensor_shim


def _make_png(width: int = 8, height: int = 6, color=(200, 100, 50, 128)) -> bytes:
    img = Image.new("RGBA", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_modules(monkeypatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.model_nodes", None)
    sys.modules.pop("poyo_nodes.video_nodes", None)
    mn = importlib.import_module("poyo_nodes.model_nodes")
    vn = importlib.import_module("poyo_nodes.video_nodes")
    return mn, vn


class StubPoYoClient:
    def __init__(
        self,
        *,
        files: list[dict] | None = None,
        download_bytes_by_url: dict[str, bytes] | None = None,
        download_error: Exception | None = None,
        account_payload: dict | None = None,
    ) -> None:
        self.config = PoYoConfig("sk-secret-v021-9999", "https://api.example")
        self.uploads: list[tuple[str, bytes]] = []
        self.submissions: list[tuple[str, dict]] = []
        self.downloads: list[str] = []
        self._files = files or [
            {"file_url": "https://cdn.example/out-1.png", "file_type": "image"}
        ]
        self._download_bytes_by_url = download_bytes_by_url or {}
        self._download_error = download_error
        self._account_payload = account_payload or {
            "email": "private-user@example.com",
            "credits_amount": 1234.567,
        }

    def account(self) -> dict:
        return dict(self._account_payload)

    def upload_bytes(self, content: bytes, *, file_name: str, content_type=None, retries: int = 1):
        self.uploads.append((file_name, content))
        return {"file_url": f"https://cdn.example/uploads/{len(self.uploads)}-{file_name}"}

    def submit(self, model: str, input_data: dict, **_kwargs):
        self.submissions.append((model, dict(input_data)))
        client_mod.record_recent_task("task-v021-1", model=model, status="not_started")
        return {"task_id": "task-v021-1", "status": "not_started"}

    async def wait(self, task_id: str, *, on_status=None, check_interrupted=None, **_kwargs):
        if check_interrupted:
            check_interrupted()
        if on_status:
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 60}, 3.0)
            if hasattr(maybe, "__await__"):
                await maybe
        return {
            "task_id": task_id,
            "status": "finished",
            "email": "leak@example.com",
            "files": self._files,
        }

    def download(self, url: str, **_kwargs) -> bytes:
        self.downloads.append(url)
        if self._download_error is not None:
            raise self._download_error
        return self._download_bytes_by_url.get(url, _make_png())


def test_kling_4_image_validation_and_multi_image_batch(monkeypatch):
    mn, _vn = _load_modules(monkeypatch)
    img1 = _make_png(8, 6, (255, 0, 0, 255))
    img2 = _make_png(8, 6, (0, 255, 0, 128))
    stub = StubPoYoClient(
        files=[
            {"file_url": "https://cdn.example/k1.png", "file_type": "image"},
            {"file_url": "https://cdn.example/k2.png", "file_type": "image"},
        ],
        download_bytes_by_url={
            "https://cdn.example/k1.png": img1,
            "https://cdn.example/k2.png": img2,
        },
    )
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"prompt": ["   "]},
        {"prompt": ["ok"], "enable_sequential": [False], "n": [10]},
        {"prompt": ["ok"], "enable_sequential": [True], "n": [1]},
        {"prompt": ["ok"], "resolution": ["1K"]},
        {"prompt": ["ok"], "image_1": [np.ones((11, 4, 4, 3), dtype=np.float32)]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mn.PoYoKling4Image.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    out = asyncio.run(
        mn.PoYoKling4Image.execute(
            prompt=["storyboard test"],
            size=["16:9"],
            resolution=["2K"],
            n=[2],
            enable_sequential=[True],
        )
    )
    model_id, payload = stub.submissions[0]
    assert model_id == "kling-4.0-image"
    assert payload == {
        "prompt": "storyboard test",
        "size": "16:9",
        "resolution": "2K",
        "enable_sequential": True,
        "n": 2,
    }
    rgb, mask, rgba, task_id, first_url, resp_json = out.args
    assert rgb.shape == (2, 6, 8, 3)
    assert mask.shape == (2, 6, 8)
    assert rgba.shape == (2, 6, 8, 4)
    assert task_id == "task-v021-1"
    assert first_url == "https://cdn.example/k1.png"
    assert "leak@example.com" not in resp_json


def test_seedream_55_validation_and_transparent_edit(monkeypatch):
    mn, _vn = _load_modules(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"prompt": ["four"]},  # < 5 chars
        {"prompt": ["valid prompt"], "size": ["auto"]},  # auto requires image_urls
        {
            "prompt": ["valid prompt"],
            "size": ["1:1"],
            "background": ["transparent"],
            "output_format": ["jpeg"],
        },
        {"prompt": ["valid prompt"], "image_1": [np.ones((11, 4, 4, 3), dtype=np.float32)]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mn.PoYoSeedream55.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    out = asyncio.run(
        mn.PoYoSeedream55.execute(
            prompt=["transparent sticker cutout"],
            size=["auto"],
            resolution=["1.5K"],
            background=["transparent"],
            output_format=["png"],
            image_1=[ref],
            enable_safety_checker=[False],
        )
    )
    model_id, payload = stub.submissions[0]
    assert model_id == "seedream-5.5"
    assert payload["size"] == "auto"
    assert payload["resolution"] == "1.5K"
    assert payload["background"] == "transparent"
    assert payload["enable_safety_checker"] is False
    assert len(payload["image_urls"]) == 1
    assert out.args[2].shape == (1, 6, 8, 4)


def test_qwen_image_3_variant_mapping_and_seed_handling(monkeypatch):
    mn, _vn = _load_modules(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["ultra"], "prompt": ["hi"]},
        {"variant": ["standard"], "prompt": ["   "]},
        {"variant": ["standard"], "prompt": ["hi"], "seed": [-2]},
        {
            "variant": ["pro"],
            "prompt": ["hi"],
            "image_1": [np.ones((4, 4, 4, 3), dtype=np.float32)],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mn.PoYoQwenImage3.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    asyncio.run(
        mn.PoYoQwenImage3.execute(
            variant=["standard"],
            prompt=["crisp poster"],
            negative_prompt=["   "],
            seed=[-1],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "qwen-image-3"
    assert "variant" not in p1
    assert "negative_prompt" not in p1
    assert "seed" not in p1

    asyncio.run(
        mn.PoYoQwenImage3.execute(
            variant=["pro"],
            prompt=["editorial photo"],
            negative_prompt=["blurry"],
            seed=[0],
            resolution=["2K"],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "qwen-image-3-pro"
    assert p2["negative_prompt"] == "blurry"
    assert p2["seed"] == 0
    assert p2["resolution"] == "2K"


def test_veo_31_validation_native_video_output_and_recovery(monkeypatch, tmp_path):
    _mn, vn = _load_modules(monkeypatch)
    stub = StubPoYoClient(
        files=[{"file_url": "https://cdn.example/veo.mp4", "file_type": "video"}],
        download_bytes_by_url={"https://cdn.example/veo.mp4": b"FAKE_MP4_BYTES"},
    )
    monkeypatch.setattr(vn, "PoYoClient", lambda: stub)
    saved_mp4 = tmp_path / "poyo" / "veo.mp4"

    def fake_save(content, url, filename=""):
        saved_mp4.parent.mkdir(parents=True, exist_ok=True)
        saved_mp4.write_bytes(content)
        return str(saved_mp4)

    monkeypatch.setattr(vn, "save_to_comfy_output", fake_save)

    frame = np.ones((1, 8, 8, 3), dtype=np.float32)
    bad_cases = [
        {"variant": ["lite"], "prompt": ["walk"], "resolution": ["4k"]},
        {"variant": ["lite"], "prompt": ["walk"], "resolution": ["1080p"], "duration": ["4"]},
        {"variant": ["lite"], "prompt": ["walk"], "generation_type": ["reference"]},
        {
            "variant": ["lite"],
            "prompt": ["walk"],
            "duration": ["6"],
            "first_frame": [frame],
            "last_frame": [frame],
        },
        {"variant": ["fast"], "prompt": ["walk"], "last_frame": [frame]},  # missing first_frame
        {
            "variant": ["fast"],
            "prompt": ["walk"],
            "generation_type": ["frame"],
            "first_frame": [frame],
        },  # frame requires 2 images
        {
            "variant": ["fast"],
            "prompt": ["walk"],
            "duration": ["4"],
            "first_frame": [frame],
            "last_frame": [frame],
            "reference_image_3": [frame],
        },  # 3 images require duration 8
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vn.PoYoVeo31.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # Happy path: 3-image reference mode, aspect_ratio="auto" omitted, native VIDEO + PreviewVideo.
    out = asyncio.run(
        vn.PoYoVeo31.execute(
            variant=["fast"],
            prompt=["cinematic tracking shot"],
            duration=["8"],
            resolution=["1080p"],
            aspect_ratio=["auto"],
            sound=[True],
            first_frame=[frame],
            last_frame=[frame],
            reference_image_3=[frame],
        )
    )
    model_id, payload = stub.submissions[0]
    assert model_id == "veo3.1-fast-official"
    assert "aspect_ratio" not in payload
    assert payload["duration"] == 8
    assert payload["generation_type"] == "reference"
    assert len(payload["image_urls"]) == 3

    video_obj, video_url, local_path, task_id, resp_json = out.args
    assert video_obj == ("VideoFromFile", str(saved_mp4))
    assert video_url == "https://cdn.example/veo.mp4"
    assert local_path == str(saved_mp4)
    assert task_id == "task-v021-1"
    assert "leak@example.com" not in resp_json
    assert out.kwargs["ui"][0] == "PreviewVideo"

    # Post-submit download failure gives recovery error with task_id & video URL.
    failing_stub = StubPoYoClient(
        files=[{"file_url": "https://cdn.example/veo.mp4", "file_type": "video"}],
        download_error=PoYoError("CDN reset"),
    )
    monkeypatch.setattr(vn, "PoYoClient", lambda: failing_stub)
    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(vn.PoYoVeo31.execute(variant=["fast"], prompt=["recover test"]))
    assert "task_id=task-v021-1" in str(exc_info.value)
    assert "Do NOT re-run generation" in str(exc_info.value)


def test_kling_video_variants_i2v_aspect_omission_and_draft_upgrade(monkeypatch, tmp_path):
    _mn, vn = _load_modules(monkeypatch)
    stub = StubPoYoClient(
        files=[{"file_url": "https://cdn.example/kling.mp4", "file_type": "video"}],
        download_bytes_by_url={"https://cdn.example/kling.mp4": b"KLING_MP4"},
    )
    monkeypatch.setattr(vn, "PoYoClient", lambda: stub)
    saved_mp4 = tmp_path / "poyo" / "kling.mp4"
    monkeypatch.setattr(
        vn,
        "save_to_comfy_output",
        lambda content, url, filename="": (
            saved_mp4.parent.mkdir(parents=True, exist_ok=True),
            saved_mp4.write_bytes(content),
            str(saved_mp4),
        )[2],
    )

    frame = np.ones((1, 8, 8, 3), dtype=np.float32)
    bad_cases = [
        {"variant": ["4.5-preview"], "prompt": ["hi"], "resolution": ["720p"]},
        {"variant": ["4.0"], "prompt": ["hi"], "resolution": ["480p"]},
        {"variant": ["4.0-flash"], "prompt": ["hi"], "resolution": ["1080p"]},
        {"variant": ["4.0-flash"], "prompt": ["hi"], "resolution": ["720p"], "duration": [25]},
        {
            "variant": ["4.0-flash"],
            "prompt": ["hi"],
            "resolution": ["720p"],
            "first_frame": [frame],
            "last_frame": [frame],
        },
        {
            "variant": ["4.5-preview"],
            "prompt": ["hi"],
            "resolution": ["1080p"],
            "first_frame": [frame],
            "reference_images": [frame],
        },
        {
            "variant": ["4.5-preview"],
            "prompt": ["   "],
            "resolution": ["1080p"],
            "reference_images": [frame],
        },
        {
            "variant": ["4.5-preview"],
            "prompt": ["hi"],
            "resolution": ["1080p"],
            "reference_images": [np.ones((10, 8, 8, 3), dtype=np.float32)],
        },
        {
            "variant": ["4.5-preview"],
            "draft_task_id": ["DRAFT123"],
            "reference_images": [frame],
        },
        {
            "variant": ["4.0"],
            "prompt": ["hi"],
            "resolution": ["720p"],
            "dynamic_range": ["hdr"],
        },
        {"variant": ["4.0"], "draft_task_id": ["DRAFT123"], "resolution": ["720p"]},
        {
            "variant": ["4.5-preview"],
            "draft_task_id": ["DRAFT123"],
            "first_frame": [frame],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vn.PoYoKlingVideo.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Kling 4.5 Preview draft_task_id sends ONLY draft_task_id (no conflicting fields).
    asyncio.run(
        vn.PoYoKlingVideo.execute(
            variant=["4.5-preview"],
            prompt=["ignored in draft mode"],
            duration=[10],
            resolution=["480p"],
            draft_task_id=["  TASK_DRAFT_480P  "],
        )
    )
    assert stub.submissions[-1] == ("kling-4.5-preview", {"draft_task_id": "TASK_DRAFT_480P"})

    # 2. Kling 4.5 Preview I2V allows blank prompt and omits aspect_ratio.
    asyncio.run(
        vn.PoYoKlingVideo.execute(
            variant=["4.5-preview"],
            prompt=[""],
            duration=[6],
            resolution=["1080p"],
            aspect_ratio=["16:9"],
            first_frame=[frame],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "kling-4.5-preview"
    assert "prompt" not in p2
    assert "aspect_ratio" not in p2
    assert len(p2["image_urls"]) == 1

    # 3. Kling 4.5 Preview reference-to-video sends reference_image_urls (up to 9) & aspect_ratio.
    two_refs = np.ones((2, 8, 8, 3), dtype=np.float32)
    asyncio.run(
        vn.PoYoKlingVideo.execute(
            variant=["4.5-preview"],
            prompt=["The character from @Image1 walks inside @Image2"],
            duration=[10],
            resolution=["1080p"],
            aspect_ratio=["16:9"],
            reference_images=[two_refs],
        )
    )
    m_ref, p_ref = stub.submissions[-1]
    assert m_ref == "kling-4.5-preview"
    assert "image_urls" not in p_ref
    assert p_ref["prompt"] == "The character from @Image1 walks inside @Image2"
    assert p_ref["aspect_ratio"] == "16:9"
    assert p_ref["duration"] == 10
    assert len(p_ref["reference_image_urls"]) == 2

    # 4. Kling 4.0 HDR at 1080p with reference_images sends reference_image_urls & aspect_ratio.
    asyncio.run(
        vn.PoYoKlingVideo.execute(
            variant=["4.0"],
            prompt=["neon rain city"],
            duration=[8],
            resolution=["1080p"],
            aspect_ratio=["21:9"],
            dynamic_range=["hdr"],
            reference_images=[frame],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "kling-4.0"
    assert p3["dynamic_range"] == "hdr"
    assert p3["aspect_ratio"] == "21:9"
    assert len(p3["reference_image_urls"]) == 1


def test_account_balance_node_redacts_email_and_emits_progress(monkeypatch):
    _mn, vn = _load_modules(monkeypatch)
    stub = StubPoYoClient(
        account_payload={
            "email": "secret-owner@example.com",
            "api_key": "sk-never-show-12345",
            "credits_amount": 456.789,
        }
    )
    monkeypatch.setattr(vn, "PoYoClient", lambda: stub)

    progress: list[tuple[str, str]] = []
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(
            send_progress_text=lambda text, nid: progress.append((nid, text))
        )
    )
    monkeypatch.setitem(sys.modules, "server", fake_server)
    vn.PoYoAccountBalance.hidden = types.SimpleNamespace(unique_id="bal-node-1")

    out = asyncio.run(vn.PoYoAccountBalance.execute())
    credits_val, credits_text, resp_json = out.args
    assert credits_val == pytest.approx(456.789)
    assert credits_text == "456.79"
    parsed = json.loads(resp_json)
    assert "email" not in parsed
    assert "api_key" not in parsed
    assert "secret-owner@example.com" not in resp_json
    assert any(nid == "bal-node-1" and "456.79" in text for nid, text in progress)


def test_kling_45_drift_checker_verifies_reference_image_urls_and_property_set():
    from scripts.check_catalog_drift import check_model_contract

    valid_live = {
        "status": "stable",
        "input_schema": {
            "required": [],
            "properties": {
                "prompt": {"type": "string", "maxLength": 52000},
                "duration": {"type": "integer", "minimum": 3, "maximum": 45},
                "resolution": {"type": "string", "enum": ["480p", "1080p"]},
                "aspect_ratio": {
                    "type": "string",
                    "enum": ["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"],
                },
                "image_urls": {"type": "array", "maxItems": 2},
                "reference_image_urls": {"type": "array", "maxItems": 9},
                "draft_task_id": {"type": "string"},
            },
        },
        "billing": {"resolution_credits": {"480p": 8.8, "1080p": 35.4}},
    }
    assert check_model_contract("kling-4.5-preview", valid_live) == []

    drifted = json.loads(json.dumps(valid_live))
    drifted["input_schema"]["properties"]["reference_image_urls"]["maxItems"] = 12
    drifted["input_schema"]["properties"]["new_unhandled_param"] = {"type": "string"}
    errors = check_model_contract("kling-4.5-preview", drifted)
    assert any("reference_image_urls.maxItems" in err for err in errors)
    assert any("kling-4.5-preview.properties" in err for err in errors)
