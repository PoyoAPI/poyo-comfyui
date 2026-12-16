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
from scripts import check_catalog_drift
from tests.conftest import install_fake_comfy_api, install_tensor_shim


def _make_transparent_png(width: int = 8, height: int = 6) -> bytes:
    img = Image.new("RGBA", (width, height), (200, 100, 50, 128))
    img.putpixel((0, 0), (255, 0, 0, 255))
    img.putpixel((1, 0), (0, 0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_model_nodes(monkeypatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.model_nodes", None)
    return importlib.import_module("poyo_nodes.model_nodes")


class StubPoYoClient:
    def __init__(
        self,
        *,
        png_bytes: bytes | None = None,
        download_error: Exception | None = None,
        wait_error: Exception | None = None,
        status_payload: dict | None = None,
    ) -> None:
        self.config = PoYoConfig("sk-test-secret-9999", "https://api.example")
        self.uploads: list[tuple[str, bytes]] = []
        self.submissions: list[tuple[str, dict]] = []
        self.downloads: list[str] = []
        self._png_bytes = png_bytes or _make_transparent_png()
        self._download_error = download_error
        self._wait_error = wait_error
        self._status_payload = status_payload

    def upload_bytes(self, content: bytes, *, file_name: str, content_type=None, retries: int = 1):
        self.uploads.append((file_name, content))
        return {"file_url": f"https://cdn.example/uploads/{len(self.uploads)}-{file_name}"}

    def submit(self, model: str, input_data: dict, **_kwargs):
        self.submissions.append((model, dict(input_data)))
        client_mod.record_recent_task("task-paid-42", model=model, status="not_started")
        return {"task_id": "task-paid-42", "status": "not_started"}

    async def wait(self, task_id: str, *, on_status=None, check_interrupted=None, **_kwargs):
        if check_interrupted:
            check_interrupted()
        if on_status:
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 50}, 2.0)
            if hasattr(maybe, "__await__"):
                await maybe
        if self._wait_error is not None:
            raise self._wait_error
        return self._status_payload or {
            "task_id": task_id,
            "status": "finished",
            "email": "private@example.com",
            "api_key": "sk-test-secret-9999",
            "files": [{"file_url": "https://cdn.example/result.png", "file_type": "image"}],
        }

    def download(self, url: str, **_kwargs) -> bytes:
        self.downloads.append(url)
        if self._download_error is not None:
            raise self._download_error
        return self._png_bytes


def test_nano_banana_3_validation_blocks_before_upload_or_submit(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    valid_mask = np.ones((1, 8, 8), dtype=np.float32)

    bad_cases = [
        {"prompt": ["hi"]},  # < 3 chars
        {"prompt": ["a" * 20001]},  # > 20000 chars
        {
            "prompt": ["valid prompt"],
            "resolution": ["8K"],
            "background": ["transparent"],
            "output_format": ["jpeg"],
        },
        {
            "prompt": ["valid prompt"],
            "resolution": ["8K"],
            "background": ["auto"],
            "output_format": ["png"],
        },
        {
            "prompt": ["valid prompt"],
            "resolution": ["1K"],
            "background": ["transparent"],
            "output_format": ["jpeg"],
        },
        {"prompt": ["valid prompt"], "mask": [valid_mask]},  # mask without reference image
        {
            "prompt": ["valid prompt"],
            "image_1": [np.ones((15, 4, 4, 3), dtype=np.float32)],
        },  # > 14 refs
        {
            "prompt": ["valid prompt"],
            "image_1": [ref],
            "mask": [np.ones((1, 16, 16), dtype=np.float32)],
        },  # size mismatch
        {
            "prompt": ["valid prompt"],
            "image_1": [ref],
            "mask": [np.zeros((1, 64, 64), dtype=np.float32)],
        },  # 64x64 dummy
        {"prompt": ["prompt 1", "prompt 2"]},  # multi-element scalar list
    ]

    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mn.PoYoNanoBanana3.execute(**kwargs))

    assert stub.uploads == []
    assert stub.submissions == []


def test_nano_banana_3_transparent_and_mask_edit_end_to_end(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    ref_a = np.full((1, 12, 16, 4), 0.5, dtype=np.float32)
    ref_b = np.full((1, 8, 8, 3), 0.25, dtype=np.float32)
    mask = np.zeros((1, 12, 16), dtype=np.float32)
    mask[0, 0:4, 0:4] = 1.0

    output = asyncio.run(
        mn.PoYoNanoBanana3.execute(
            prompt=["  Make the cup ceramic blue  "],
            size=["1:1"],
            resolution=["2K"],
            background=["transparent"],
            output_format=["png"],
            enable_web_search=[True],
            image_1=[ref_a, ref_b],  # heterogeneous list -> single paid submit!
            mask=[mask],
            invert_mask=[True],
        )
    )

    assert len(stub.submissions) == 1
    model_id, payload = stub.submissions[0]
    assert model_id == "nano-banana-3"
    assert payload["prompt"] == "Make the cup ceramic blue"
    assert payload["enable_web_search"] is True
    assert len(payload["image_urls"]) == 2
    assert "mask_url" in payload
    # Verify mask uploaded as lossless binary grayscale PNG with inversion applied.
    mask_name, mask_bytes = stub.uploads[-1]
    assert mask_name == "nano-banana-mask.png"
    decoded_mask = Image.open(io.BytesIO(mask_bytes))
    assert decoded_mask.mode == "L"
    assert decoded_mask.size == (16, 12)
    mask_arr = np.asarray(decoded_mask)
    assert mask_arr[0, 0] == 0  # inverted
    assert mask_arr[10, 10] == 255

    rgb, out_mask, rgba, task_id, image_url, resp_json = output.args
    assert rgb.shape == (1, 6, 8, 3)
    assert out_mask.shape == (1, 6, 8)
    assert rgba.shape == (1, 6, 8, 4)
    assert task_id == "task-paid-42"
    assert image_url == "https://cdn.example/result.png"
    assert "private@example.com" not in resp_json
    assert "sk-test-secret-9999" not in resp_json
    assert output.kwargs["ui"][0] == "PreviewImage"


def test_gpt_image_26_validation_and_payload_mapping(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    # Validation failures produce zero uploads & zero submissions.
    bad_cases = [
        {"variant": ["fixed"], "prompt": ["hi"]},
        {"variant": ["sunburst"], "prompt": ["   "]},
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "background": ["transparent"],
            "output_format": ["jpeg"],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "output_format": ["png"],
            "output_compression": [80],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "output_format": ["png"],
            "output_compression": [0],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [1000],
            "custom_height": [1024],
        },  # not % 16
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [512],
            "custom_height": [512],
        },  # < 655360 px
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [3840],
            "custom_height": [1024],
        },  # > 3:1 ratio
        {
            "variant": ["sunburst"],
            "prompt": ["hi"],
            "image_1": [np.ones((17, 4, 4, 3), dtype=np.float32)],
        },  # > 16 refs
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(mn.PoYoGptImage26.execute(**kwargs))
    assert stub.uploads == []
    assert stub.submissions == []

    # Case 1: match_reference WITH ref image omits "size"; variant maps to model_id without leaking.
    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    asyncio.run(
        mn.PoYoGptImage26.execute(
            variant=["flare"],
            prompt=["edit this"],
            size=["match_reference"],
            image_1=[ref],
            moderation=["default"],
            complexity=["default"],
            output_compression=[-1],
        )
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "gpt-image-2.6-flare"
    assert "variant" not in payload
    assert "size" not in payload
    assert "custom_width" not in payload
    assert "custom_height" not in payload
    assert "moderation" not in payload
    assert "complexity" not in payload
    assert "output_compression" not in payload
    assert len(payload["image_urls"]) == 1

    # Case 2: match_reference WITHOUT ref image falls back to "1:1".
    asyncio.run(
        mn.PoYoGptImage26.execute(
            variant=["sunburst"],
            prompt=["text to image"],
            size=["match_reference"],
        )
    )
    assert stub.submissions[-1][1]["size"] == "1:1"

    # Case 3: custom size + compression=0 on webp.
    asyncio.run(
        mn.PoYoGptImage26.execute(
            variant=["sunburst"],
            prompt=["custom webp"],
            size=["custom"],
            custom_width=[1024],
            custom_height=[1536],
            background=["transparent"],
            output_format=["webp"],
            moderation=["low"],
            complexity=["medium"],
            output_compression=[0],
        )
    )
    model_id2, payload2 = stub.submissions[-1]
    assert model_id2 == "gpt-image-2.6-sunburst"
    assert payload2["size"] == "1024x1536"
    assert payload2["moderation"] == "low"
    assert payload2["complexity"] == "medium"
    assert payload2["output_compression"] == 0


def test_bria_rmbg_3_single_image_guard_and_blank_prompt_omission(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    # Batch > 1 rejected before upload.
    with pytest.raises(ValueError, match="exactly 1 image"):
        asyncio.run(mn.PoYoBriaRmbg3.execute(image=[np.ones((2, 8, 8, 3), dtype=np.float32)]))
    # List of 2 images rejected before upload.
    with pytest.raises(ValueError, match="exactly 1 image"):
        asyncio.run(
            mn.PoYoBriaRmbg3.execute(
                image=[
                    np.ones((1, 8, 8, 3), dtype=np.float32),
                    np.ones((1, 8, 8, 3), dtype=np.float32),
                ]
            )
        )
    # Prompt > 2000 chars rejected before upload.
    with pytest.raises(ValueError, match="2000"):
        asyncio.run(
            mn.PoYoBriaRmbg3.execute(
                image=[np.ones((1, 8, 8, 3), dtype=np.float32)],
                prompt=["x" * 2001],
            )
        )
    assert stub.uploads == []
    assert stub.submissions == []

    # Blank prompt omits "prompt" field.
    asyncio.run(
        mn.PoYoBriaRmbg3.execute(image=[np.ones((1, 8, 8, 3), dtype=np.float32)], prompt=["   "])
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "bria-rmbg-3.0"
    assert "prompt" not in payload
    assert len(payload["image_urls"]) == 1

    # Non-blank prompt sends trimmed prompt.
    asyncio.run(
        mn.PoYoBriaRmbg3.execute(
            image=[np.ones((1, 8, 8, 3), dtype=np.float32)],
            prompt=["  keep the coffee cup  "],
        )
    )
    assert stub.submissions[-1][1]["prompt"] == "keep the coffee cup"


def test_post_submit_download_failure_preserves_task_id_journal_and_progress_text(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient(download_error=PoYoError("CDN reset"))
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    progress_texts: list[tuple[str, str]] = []
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(
            send_progress_text=lambda text, nid: progress_texts.append((nid, text))
        )
    )
    monkeypatch.setitem(sys.modules, "server", fake_server)
    mn.PoYoNanoBanana3.hidden = types.SimpleNamespace(unique_id="node-99")

    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(mn.PoYoNanoBanana3.execute(prompt=["test recovery flow"]))

    assert len(stub.submissions) == 1
    msg = str(exc_info.value)
    assert "task_id=task-paid-42" in msg
    assert "file_url=https://cdn.example/result.png" in msg
    assert "Do NOT re-run generation" in msg
    assert any(nid == "node-99" and "task-paid-42" in text for nid, text in progress_texts)

    # Recovery journal persisted task_id and file_urls before download failed.
    entries = [
        json.loads(line)
        for line in client_mod.RECENT_TASKS_PATH.read_text(encoding="utf-8").splitlines()
    ]
    assert entries[-1]["task_id"] == "task-paid-42"
    assert entries[-1]["file_urls"] == ["https://cdn.example/result.png"]


def test_post_submit_cancel_interrupt_preserves_task_id_and_recovery(monkeypatch):
    mn = _load_model_nodes(monkeypatch)
    stub = StubPoYoClient(wait_error=RuntimeError("Execution interrupted"))
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(mn.PoYoNanoBanana3.execute(prompt=["cancel after submit"]))

    assert len(stub.submissions) == 1
    msg = str(exc_info.value)
    assert "task_id=task-paid-42" in msg
    assert "Do NOT re-run generation" in msg
    assert exc_info.value.task_id == "task-paid-42"


def test_catalog_drift_script_offline_and_contract_detection():
    assert check_catalog_drift.check_offline() == []

    # Intentional drift in nano-banana-3 resolution pricing is caught.
    bad_live = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                "prompt": {"minLength": 3, "maxLength": 20000},
                "size": {"enum": ["auto"], "default": "auto"},
                "resolution": {"enum": ["1K"], "default": "1K"},
                "background": {"enum": ["auto"]},
                "output_format": {"enum": ["png"]},
                "image_urls": {"maxItems": 14},
                "enable_web_search": {"type": "boolean"},
                "mask_url": {"type": "string"},
            },
        },
        "billing": {"resolution_credits": {"1K": 999}},
    }
    drift = check_catalog_drift.check_model_contract("nano-banana-3", bad_live)
    assert any("resolution_credits" in err for err in drift)
    assert any("size.enum" in err for err in drift)
