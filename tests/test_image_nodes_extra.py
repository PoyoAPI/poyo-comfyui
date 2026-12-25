import asyncio
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from poyo_nodes import client as client_mod
from poyo_nodes.catalog_specs import CONTRACTS, IMAGE_IDS
from poyo_nodes.client import PoYoError
from poyo_nodes.config import PoYoConfig
from poyo_nodes.image_specs_extra import (
    FLUX_2_FLEX_RESOLUTION_CREDITS,
    FLUX_2_MAX_IMAGES,
    FLUX_2_PRO_RESOLUTION_CREDITS,
    FLUX_2_PROMPT_MAX,
    FLUX_2_PROMPT_MIN,
    FLUX_2_RESOLUTIONS,
    FLUX_2_SIZES,
    FLUX_3_KLEIN_FORMATS,
    FLUX_3_KLEIN_MAX_IMAGES,
    FLUX_3_KLEIN_N_RANGE,
    FLUX_3_KLEIN_PRESET_SIZES,
    FLUX_3_KLEIN_RESOLUTION_CREDITS,
    FLUX_3_KLEIN_RESOLUTIONS,
    GPT_IMAGE_25_FORMATS,
    GPT_IMAGE_25_MAX_IMAGES,
    GPT_IMAGE_25_PRICE_TABLE,
    GPT_IMAGE_25_PROMPT_MAX,
    GPT_IMAGE_25_PROMPT_MIN,
    GPT_IMAGE_25_QUALITIES,
    GPT_IMAGE_25_REF_INPUT_IMAGE_CREDITS,
    GPT_IMAGE_25_RESOLUTIONS,
    GROK_IMAGE_20_PRICE_TABLE,
    GROK_IMAGE_20_PROMPT_MAX,
    GROK_IMAGE_20_QUALITIES,
    GROK_IMAGE_ASPECT_RATIOS,
    GROK_IMAGE_INPUT_IMAGE_CREDITS,
    GROK_IMAGE_MAX_IMAGES,
    GROK_IMAGE_N_RANGE,
    GROK_IMAGE_QUALITY_RESOLUTION_CREDITS,
    GROK_IMAGE_RESOLUTIONS,
    IDEOGRAM_46_CATALOG_BACKGROUNDS,
    IDEOGRAM_46_CONTEXT_WINDOWS,
    IDEOGRAM_46_EDIT_CREDITS,
    IDEOGRAM_46_EDIT_PRECISIONS,
    IDEOGRAM_46_MAX_REF_IMAGES,
    IDEOGRAM_46_N_RANGE,
    IDEOGRAM_46_PROMPT_MAX,
    IDEOGRAM_46_PROMPT_MIN,
    IDEOGRAM_46_QUALITIES,
    IDEOGRAM_46_SEED_MAX,
    IDEOGRAM_46_T2I_CREDITS,
    IMAGE_BACKGROUNDS,
    IMAGE_EXTRA_DEDICATED_MODEL_IDS,
    NANO_BANANA_2_LITE_FIXED_CREDITS,
    NANO_BANANA_2_LITE_SIZES,
    NANO_BANANA_2_MAX_IMAGES_BY_VARIANT,
    NANO_BANANA_2_OFFICIAL_FORMATS,
    NANO_BANANA_2_OFFICIAL_RESOLUTION_CREDITS,
    NANO_BANANA_2_OFFICIAL_RESOLUTIONS,
    NANO_BANANA_2_OFFICIAL_SIZES,
    NANO_BANANA_2_PROMPT_MAX_BY_VARIANT,
    NANO_BANANA_21_RESOLUTION_CREDITS,
    NANO_BANANA_21_RESOLUTIONS,
    NANO_BANANA_21_SIZES,
    NANO_BANANA_PRO_FORMATS,
    NANO_BANANA_PRO_RESOLUTION_CREDITS,
    NANO_BANANA_PRO_RESOLUTIONS,
    NANO_BANANA_PRO_SIZES,
    PRICING_SNAPSHOT_DATE,
    RECRAFT_41_CREDITS_BY_MODEL,
    RECRAFT_41_MAX_COLORS,
    RECRAFT_41_PROMPT_MAX,
    RECRAFT_41_PROMPT_MIN,
    RECRAFT_41_SIZES,
    check_image_extra_catalog_drift,
)
from tests.conftest import install_fake_comfy_api, install_tensor_shim


def _make_png(width: int = 8, height: int = 6, color=(200, 100, 50, 128)) -> bytes:
    img = Image.new("RGBA", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_extra_modules(monkeypatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.model_nodes", None)
    sys.modules.pop("poyo_nodes.image_nodes_extra", None)
    mn = importlib.import_module("poyo_nodes.model_nodes")
    ex = importlib.import_module("poyo_nodes.image_nodes_extra")
    return mn, ex


class StubPoYoClient:
    def __init__(
        self,
        *,
        files: list[dict] | None = None,
        download_bytes_by_url: dict[str, bytes] | None = None,
        download_error: Exception | None = None,
    ) -> None:
        self.config = PoYoConfig("sk-secret-extra-9999", "https://api.example")
        self.uploads: list[tuple[str, bytes]] = []
        self.submissions: list[tuple[str, dict]] = []
        self.downloads: list[str] = []
        self._files = files or [
            {"file_url": "https://cdn.example/out-1.png", "file_type": "image"}
        ]
        self._download_bytes_by_url = download_bytes_by_url or {}
        self._download_error = download_error

    def upload_bytes(self, content: bytes, *, file_name: str, content_type=None, retries: int = 1):
        self.uploads.append((file_name, content))
        return {"file_url": f"https://cdn.example/uploads/{len(self.uploads)}-{file_name}"}

    def submit(self, model: str, input_data: dict, **_kwargs):
        self.submissions.append((model, dict(input_data)))
        client_mod.record_recent_task("task-extra-42", model=model, status="not_started")
        return {"task_id": "task-extra-42", "status": "not_started"}

    async def wait(self, task_id: str, *, on_status=None, check_interrupted=None, **_kwargs):
        if check_interrupted:
            check_interrupted()
        if on_status:
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 50}, 2.0)
            if hasattr(maybe, "__await__"):
                await maybe
        return {
            "task_id": task_id,
            "status": "finished",
            "email": "private-extra@example.com",
            "api_key": "sk-secret-extra-9999",
            "files": self._files,
        }

    def download(self, url: str, **_kwargs) -> bytes:
        self.downloads.append(url)
        if self._download_error is not None:
            raise self._download_error
        return self._download_bytes_by_url.get(url, _make_png())


def test_extra_node_schemas_and_contracts(monkeypatch):
    _mn, ex = _load_extra_modules(monkeypatch)
    assert len(ex.IMAGE_EXTRA_NODE_CLASSES) == 6

    expected_outputs = [
        ("image", "IMAGE"),
        ("mask", "MASK"),
        ("rgba_image", "IMAGE"),
        ("task_id", "STRING"),
        ("image_url", "STRING"),
        ("response_json", "STRING"),
    ]
    expected_nodes = {
        "PoYo_GptImage25": "PoYo GPT Image 2.5",
        "PoYo_NanoBanana2": "PoYo Nano Banana 2 / Pro",
        "PoYo_FluxImage": "PoYo FLUX Image",
        "PoYo_GrokImage": "PoYo Grok Imagine Image",
        "PoYo_Recraft4": "PoYo Recraft v4.1",
        "PoYo_Ideogram": "PoYo Ideogram v4.6",
    }

    schemas = {
        cls.define_schema().node_id: cls.define_schema() for cls in ex.IMAGE_EXTRA_NODE_CLASSES
    }
    assert set(schemas) == set(expected_nodes)

    for node_id, display_name in expected_nodes.items():
        schema = schemas[node_id]
        assert schema.display_name == display_name
        assert schema.category == "PoYo AI/Image"
        assert schema.is_api_node is False
        assert schema.is_output_node is False
        assert schema.not_idempotent is True
        assert schema.is_input_list is True
        assert schema.hidden == ["UNIQUE_ID"]
        assert len(schema.search_aliases) >= 5
        assert PRICING_SNAPSHOT_DATE in schema.description
        actual_outputs = [(o.kwargs.get("display_name"), o.io_type) for o in schema.outputs]
        assert actual_outputs == expected_outputs
        input_ids = [inp.args[0] for inp in schema.inputs]
        assert "extra_input_json" not in input_ids

    assert "mask" not in [inp.args[0] for inp in schemas["PoYo_GptImage25"].inputs]
    assert "mask" in [inp.args[0] for inp in schemas["PoYo_Ideogram"].inputs]


def test_gpt_image_25_validation_and_payload_mapping(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["turbo"], "prompt": ["hello"]},
        {"variant": ["sunburst"], "prompt": ["   "]},
        {"variant": ["sunburst"], "prompt": ["a" * 32001]},
        {
            "variant": ["sunburst"],
            "prompt": ["cutout"],
            "background": ["transparent"],
            "output_format": ["jpeg"],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["bad custom"],
            "size": ["custom"],
            "custom_width": [1000],
            "custom_height": [1024],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["too small"],
            "size": ["custom"],
            "custom_width": [512],
            "custom_height": [512],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["ratio > 3"],
            "size": ["custom"],
            "custom_width": [3840],
            "custom_height": [1024],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["too many pixels"],
            "size": ["custom"],
            "custom_width": [3840],
            "custom_height": [2400],
        },
        {
            "variant": ["sunburst"],
            "prompt": ["bool width"],
            "size": ["custom"],
            "custom_width": [True],
            "custom_height": [1024],
        },
        {
            "variant": ["flare"],
            "prompt": ["too many refs"],
            "image_1": [np.ones((17, 4, 4, 3), dtype=np.float32)],
        },
        {"variant": ["sunburst", "flare"], "prompt": ["multi-scalar"]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoGptImage25.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # match_reference with image omits size; flare maps cleanly.
    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    out = asyncio.run(
        ex.PoYoGptImage25.execute(
            variant=["flare"],
            prompt=["  warm studio backdrop  "],
            size=["match_reference"],
            quality=["xhigh"],
            resolution=["2K"],
            image_1=[ref],
        )
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "gpt-image-2.5-flare"
    assert payload["prompt"] == "warm studio backdrop"
    assert "size" not in payload
    assert "variant" not in payload
    assert payload["quality"] == "xhigh"
    assert payload["resolution"] == "2K"
    assert len(payload["image_urls"]) == 1
    assert "private-extra@example.com" not in out.args[5]
    assert "sk-secret-extra-9999" not in out.args[5]

    # match_reference without ref falls back to 1:1.
    asyncio.run(
        ex.PoYoGptImage25.execute(
            variant=["sunburst"],
            prompt=["clean product shot"],
            size=["match_reference"],
        )
    )
    assert stub.submissions[-1][0] == "gpt-image-2.5-sunburst"
    assert stub.submissions[-1][1]["size"] == "1:1"

    # Custom WxH + transparent webp.
    asyncio.run(
        ex.PoYoGptImage25.execute(
            variant=["sunburst"],
            prompt=["transparent robot"],
            size=["custom"],
            custom_width=[1024],
            custom_height=[1536],
            background=["transparent"],
            output_format=["webp"],
            resolution=["4K"],
        )
    )
    assert stub.submissions[-1][1]["size"] == "1024x1536"
    assert stub.submissions[-1][1]["background"] == "transparent"
    assert stub.submissions[-1][1]["output_format"] == "webp"


def test_nano_banana_2_all_variants_routing_and_guards(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["v9"], "prompt": ["hi"]},
        {"variant": ["2.1"], "prompt": ["   "]},
        {"variant": ["pro"], "prompt": ["a" * 10001]},
        {"variant": ["2.1"], "prompt": ["hi"], "size": ["auto"]},  # auto edit-only on 2.1
        {"variant": ["2.1"], "prompt": ["hi"], "size": ["4:1"]},  # extreme only on 2-official
        {"variant": ["2-lite"], "prompt": ["hi"], "size": ["1:8"]},
        {"variant": ["pro"], "prompt": ["hi"], "size": ["8:1"]},
        {"variant": ["2.1"], "prompt": ["hi"], "resolution": ["0.5K"]},
        {"variant": ["pro"], "prompt": ["hi"], "resolution": ["0.5K"]},
        {"variant": ["2-lite"], "prompt": ["hi"], "resolution": ["1K"]},
        {"variant": ["2-lite"], "prompt": ["hi"], "resolution": ["2K"]},
        {"variant": ["2.1"], "prompt": ["hi"], "output_format": ["png"]},
        {"variant": ["2-lite"], "prompt": ["hi"], "output_format": ["png"]},
        {"variant": ["pro"], "prompt": ["hi"], "output_format": ["webp"]},
        {"variant": ["pro"], "prompt": ["hi"], "output_format": ["jpeg"]},
        {"variant": ["2.1"], "prompt": ["hi"], "enable_web_search": [True]},
        {"variant": ["2-lite"], "prompt": ["hi"], "enable_web_search": [True]},
        {"variant": ["2.1"], "prompt": ["hi"], "seed": [42]},
        {"variant": ["2-lite"], "prompt": ["hi"], "seed": [0]},
        {"variant": ["pro"], "prompt": ["hi"], "seed": [123]},
        {"variant": ["2-official"], "prompt": ["hi"], "seed": [-2]},
        {"variant": ["2-official"], "prompt": ["hi"], "seed": [True]},
        {
            "variant": ["2.1"],
            "prompt": ["hi"],
            "image_1": [np.ones((11, 4, 4, 3), dtype=np.float32)],
        },
        {
            "variant": ["2-official"],
            "prompt": ["hi"],
            "image_1": [np.ones((15, 4, 4, 3), dtype=np.float32)],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoNanoBanana2.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    ref = np.ones((1, 8, 8, 3), dtype=np.float32)

    # 1. nano-banana-2.1 T2I & edit (single model ID).
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["2.1"], prompt=["cat"], size=["16:9"], resolution=["2K"]
        )
    )
    assert stub.submissions[-1] == (
        "nano-banana-2.1",
        {"prompt": "cat", "size": "16:9", "resolution": "2K"},
    )
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["2.1"], prompt=["watercolor"], size=["auto"], image_1=[ref]
        )
    )
    m, p = stub.submissions[-1]
    assert m == "nano-banana-2.1" and p["size"] == "auto" and len(p["image_urls"]) == 1

    # 2. nano-banana-2-official T2I (0.5K, 4:1, webp, seed, google_search) & auto -edit.
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["2-official"],
            prompt=["banner"],
            size=["4:1"],
            resolution=["0.5K"],
            output_format=["webp"],
            enable_web_search=[True],
            seed=[24680],
        )
    )
    assert stub.submissions[-1] == (
        "nano-banana-2-official",
        {
            "prompt": "banner",
            "size": "4:1",
            "resolution": "0.5K",
            "output_format": "webp",
            "google_search": True,
            "seed": 24680,
        },
    )
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["2-official"], prompt=["edit banner"], size=["auto"], image_1=[ref]
        )
    )
    assert stub.submissions[-1][0] == "nano-banana-2-official-edit"

    # 3. nano-banana-2-lite T2I (auto omits size) & auto -edit.
    asyncio.run(ex.PoYoNanoBanana2.execute(variant=["2-lite"], prompt=["red cube"], size=["auto"]))
    assert stub.submissions[-1] == ("nano-banana-2-lite", {"prompt": "red cube"})
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["2-lite"], prompt=["blue studio"], size=["16:9"], image_1=[ref]
        )
    )
    m, p = stub.submissions[-1]
    assert m == "nano-banana-2-lite-edit" and p["size"] == "16:9" and "resolution" not in p

    # 4. nano-banana-pro T2I (jpg + enable_web_search) & auto -edit.
    asyncio.run(
        ex.PoYoNanoBanana2.execute(
            variant=["pro"],
            prompt=["swimming dog"],
            size=["auto"],
            resolution=["4K"],
            output_format=["jpg"],
            enable_web_search=[True],
        )
    )
    assert stub.submissions[-1] == (
        "nano-banana-pro",
        {
            "prompt": "swimming dog",
            "size": "auto",
            "resolution": "4K",
            "output_format": "jpg",
            "enable_web_search": True,
        },
    )
    asyncio.run(ex.PoYoNanoBanana2.execute(variant=["pro"], prompt=["sharpen"], image_1=[ref]))
    assert stub.submissions[-1][0] == "nano-banana-pro-edit"


def test_flux_image_variants_auto_edit_custom_size_and_batch(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    img1 = _make_png(8, 6, (255, 0, 0, 255))
    img2 = _make_png(8, 6, (0, 255, 0, 255))
    stub = StubPoYoClient(
        files=[
            {"file_url": "https://cdn.example/f1.png", "file_type": "image"},
            {"file_url": "https://cdn.example/f2.png", "file_type": "image"},
        ],
        download_bytes_by_url={
            "https://cdn.example/f1.png": img1,
            "https://cdn.example/f2.png": img2,
        },
    )
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["dev"], "prompt": ["hello"]},
        {"variant": ["3-klein"], "prompt": ["   "]},
        {"variant": ["2-pro"], "prompt": ["hi"]},  # < 3 chars
        {"variant": ["2-flex"], "prompt": ["x" * 5001]},
        {"variant": ["3-klein"], "prompt": ["fox"], "size": ["auto"]},
        {"variant": ["2-pro"], "prompt": ["fox"], "size": ["custom"]},
        {"variant": ["2-flex"], "prompt": ["fox"], "resolution": ["4K"]},
        {"variant": ["2-pro"], "prompt": ["fox"], "n": [2]},
        {"variant": ["3-klein"], "prompt": ["fox"], "n": [5]},
        {"variant": ["3-klein"], "prompt": ["fox"], "n": [True]},
        {"variant": ["2-pro"], "prompt": ["fox"], "output_format": ["png"]},
        {"variant": ["2-flex"], "prompt": ["fox"], "enable_safety_checker": [False]},
        {
            "variant": ["3-klein"],
            "prompt": ["fox"],
            "size": ["custom"],
            "custom_width": [1536],
            "custom_height": [1024],
            "resolution": ["1K"],  # must be 2K
        },
        {
            "variant": ["3-klein"],
            "prompt": ["fox"],
            "size": ["custom"],
            "custom_width": [1000],
            "custom_height": [1024],
            "resolution": ["1K"],  # not multiple of 16
        },
        {
            "variant": ["3-klein"],
            "prompt": ["fox"],
            "image_1": [np.ones((11, 4, 4, 3), dtype=np.float32)],
        },
        {
            "variant": ["2-pro"],
            "prompt": ["fox"],
            "image_1": [np.ones((9, 4, 4, 3), dtype=np.float32)],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoFluxImage.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 3-klein custom 2K + multi-output batch of 2.
    out = asyncio.run(
        ex.PoYoFluxImage.execute(
            variant=["3-klein"],
            prompt=["editorial portrait"],
            size=["custom"],
            custom_width=[1536],
            custom_height=[1024],
            resolution=["2K"],
            n=[2],
            output_format=["webp"],
            enable_safety_checker=[False],
        )
    )
    assert stub.submissions[-1] == (
        "flux-3-klein",
        {
            "prompt": "editorial portrait",
            "size": "1536x1024",
            "resolution": "2K",
            "n": 2,
            "enable_safety_checker": False,
            "output_format": "webp",
        },
    )
    assert out.args[0].shape == (2, 6, 8, 3)

    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    asyncio.run(ex.PoYoFluxImage.execute(variant=["3-klein"], prompt=["edit fox"], image_1=[ref]))
    assert stub.submissions[-1][0] == "flux-3-klein-edit"

    # 2-pro & 2-flex T2I and auto -edit.
    asyncio.run(
        ex.PoYoFluxImage.execute(
            variant=["2-pro"], prompt=["sunset"], size=["16:9"], resolution=["2K"]
        )
    )
    assert stub.submissions[-1] == (
        "flux-2-pro",
        {"prompt": "sunset", "size": "16:9", "resolution": "2K"},
    )
    asyncio.run(
        ex.PoYoFluxImage.execute(
            variant=["2-pro"],
            prompt=["add flowers"],
            size=["auto"],
            resolution=["1K"],
            image_1=[ref],
        )
    )
    m, p = stub.submissions[-1]
    assert m == "flux-2-pro-edit" and p["size"] == "auto" and len(p["image_urls"]) == 1

    asyncio.run(
        ex.PoYoFluxImage.execute(
            variant=["2-flex"], prompt=["jar logo"], size=["1:1"], resolution=["1K"]
        )
    )
    assert stub.submissions[-1][0] == "flux-2-flex"
    asyncio.run(
        ex.PoYoFluxImage.execute(
            variant=["2-flex"],
            prompt=["restyle jar"],
            size=["3:2"],
            resolution=["2K"],
            image_1=[ref],
        )
    )
    assert stub.submissions[-1][0] == "flux-2-flex-edit"


def test_grok_image_variants_validation_and_multi_output(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    stub = StubPoYoClient(
        files=[
            {"file_url": "https://cdn.example/g1.png", "file_type": "image"},
            {"file_url": "https://cdn.example/g2.png", "file_type": "image"},
        ],
    )
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["3.0"], "prompt": ["hello"]},
        {"variant": ["2.0"], "prompt": ["   "]},
        {"variant": ["2.0"], "prompt": ["a" * 8001]},
        {"variant": ["quality"], "prompt": ["speaker"], "quality": ["low"]},
        {"variant": ["2.0"], "prompt": ["speaker"], "n": [5]},
        {"variant": ["2.0"], "prompt": ["speaker"], "n": [False]},
        {
            "variant": ["2.0"],
            "prompt": ["speaker"],
            "image_1": [np.ones((4, 4, 4, 3), dtype=np.float32)],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoGrokImage.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    out = asyncio.run(
        ex.PoYoGrokImage.execute(
            variant=["2.0"],
            prompt=["glass perfume bottle"],
            aspect_ratio=["16:9"],
            resolution=["2K"],
            quality=["low"],
            n=[2],
        )
    )
    assert stub.submissions[-1] == (
        "grok-imagine-image-2.0",
        {
            "prompt": "glass perfume bottle",
            "aspect_ratio": "16:9",
            "resolution": "2K",
            "n": 2,
            "quality": "low",
        },
    )
    assert out.args[0].shape == (2, 6, 8, 3)

    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    asyncio.run(
        ex.PoYoGrokImage.execute(
            variant=["quality"],
            prompt=["matte black speaker"],
            aspect_ratio=["2:3"],
            resolution=["2K"],
            quality=["default"],
            n=[1],
            image_1=[ref],
            image_2=[ref],
        )
    )
    m, p = stub.submissions[-1]
    assert m == "grok-imagine-image-quality"
    assert "quality" not in p
    assert len(p["image_urls"]) == 2


def test_recraft_4_variants_and_hex_color_conversion(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    stub = StubPoYoClient()
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    bad_cases = [
        {"variant": ["vector"], "prompt": ["poster"]},
        {"variant": ["standard"], "prompt": ["   "]},
        {"variant": ["standard"], "prompt": ["x" * 10001]},
        {"variant": ["standard"], "prompt": ["poster"], "size": ["21:9"]},
        {"variant": ["standard"], "prompt": ["poster"], "background_color": ["#FFF"]},
        {"variant": ["standard"], "prompt": ["poster"], "background_color": ["#GGGGGG"]},
        {"variant": ["standard"], "prompt": ["poster"], "colors": ["#FF0000, , #00FF00"]},
        {"variant": ["standard"], "prompt": ["poster"], "colors": ", ".join(["#112233"] * 11)},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoRecraft4.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # Blank color fields omitted.
    asyncio.run(
        ex.PoYoRecraft4.execute(variant=["flash"], prompt=["fishing village"], size=["3:4"])
    )
    assert stub.submissions[-1] == (
        "recraft-v4.1-flash",
        {"prompt": "fishing village", "size": "3:4"},
    )

    # Hex converted to exact {r, g, b} dicts for pro & standard.
    asyncio.run(
        ex.PoYoRecraft4.execute(
            variant=["pro"],
            prompt=["desert highway"],
            size=["16:9"],
            background_color=["#F5E6DC"],
            colors=["ff5733, #282C5C"],
        )
    )
    assert stub.submissions[-1] == (
        "recraft-v4.1-pro",
        {
            "prompt": "desert highway",
            "size": "16:9",
            "colors": [{"r": 255, "g": 87, "b": 51}, {"r": 40, "g": 44, "b": 92}],
            "background_color": {"r": 245, "g": 230, "b": 220},
        },
    )

    asyncio.run(ex.PoYoRecraft4.execute(variant=["standard"], prompt=["jazz poster"]))
    assert stub.submissions[-1][0] == "recraft-v4.1"


def test_ideogram_46_t2i_edit_mask_convention_refs_and_recovery(monkeypatch):
    mn, ex = _load_extra_modules(monkeypatch)
    stub = StubPoYoClient(
        files=[
            {"file_url": "https://cdn.example/i1.png", "file_type": "image"},
            {"file_url": "https://cdn.example/i2.png", "file_type": "image"},
        ],
    )
    monkeypatch.setattr(mn, "PoYoClient", lambda: stub)

    src = np.ones((1, 12, 16, 3), dtype=np.float32)
    ref = np.ones((1, 8, 8, 3), dtype=np.float32)
    valid_mask = np.zeros((1, 12, 16), dtype=np.float32)
    valid_mask[0, 0:4, 0:4] = 1.0

    bad_cases = [
        {"prompt": ["   "]},
        {"prompt": ["a" * 10001]},
        {"prompt": ["hi"], "n": [9]},
        {"prompt": ["hi"], "seed": [-2]},
        {"prompt": ["hi"], "seed": [True]},
        {"prompt": ["hi"], "edit_precision": ["high"]},  # T2I rejects high
        {"prompt": ["hi"], "context_window": ["auto"]},  # T2I rejects auto
        {"prompt": ["hi"], "reference_1": [ref]},  # missing source_image
        {"prompt": ["hi"], "mask": [valid_mask]},  # missing source_image
        {
            "prompt": ["hi"],
            "source_image": [np.ones((2, 12, 16, 3), dtype=np.float32)],
        },  # >1 source
        {
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [1000],  # not multiple of 32
            "custom_height": [1024],
        },
        {
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [256],
            "custom_height": [2048],  # 8:1 > 6:1
        },
        {
            "prompt": ["hi"],
            "size": ["custom"],
            "custom_width": [2080],
            "custom_height": [2048],
            "quality": ["very_low"],  # 4K tier rejects very_low
        },
        {
            "prompt": ["edit"],
            "source_image": [src],
            "context_window": ["auto"],
            "edit_precision": ["high"],
        },  # context_window=auto requires mask
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [valid_mask],
            "context_window": ["auto"],
            "edit_precision": ["regular"],
        },  # context_window=auto requires high
        {
            "prompt": ["edit"],
            "source_image": [src],
            "edit_precision": ["high"],
            "background": ["transparent"],
        },  # high rejects background
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [valid_mask],
            "size": ["1:1"],
        },  # mask requires auto size
        {
            "prompt": ["edit"],
            "source_image": [src],
            "edit_precision": ["high"],
            "size": ["1:1"],
        },  # high requires auto size
        {
            "prompt": ["edit"],
            "source_image": [src],
            "reference_1": [np.ones((5, 8, 8, 3), dtype=np.float32)],
        },  # >4 refs
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [valid_mask],
            "reference_1": [np.ones((4, 8, 8, 3), dtype=np.float32)],
        },  # >3 refs with mask
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [np.zeros((1, 64, 64), dtype=np.float32)],
        },  # 64x64 dummy mask
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [np.zeros((1, 12, 16), dtype=np.float32)],
        },  # empty mask
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [np.ones((1, 12, 16), dtype=np.float32)],
        },  # all-editable (no preserved white pixels)
        {
            "prompt": ["edit"],
            "source_image": [src],
            "mask": [np.ones((1, 8, 8), dtype=np.float32)],
        },  # dimension mismatch
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(ex.PoYoIdeogram.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. T2I custom 4K + transparent + seed + multi-output batch.
    out = asyncio.run(
        ex.PoYoIdeogram.execute(
            prompt=["SUMMER JAZZ NIGHTS"],
            size=["custom"],
            custom_width=[2048],
            custom_height=[3072],
            quality=["high"],
            n=[2],
            background=["transparent"],
            seed=[42],
        )
    )
    assert stub.submissions[-1] == (
        "ideogram-v4.6",
        {
            "prompt": "SUMMER JAZZ NIGHTS",
            "size": "2048x3072",
            "quality": "high",
            "n": 2,
            "background": "transparent",
            "seed": 42,
        },
    )
    assert out.args[0].shape == (2, 6, 8, 3)

    # 2. Edit with mask (no refs): verify Ideogram black=edit (0), white=keep (255).
    asyncio.run(
        ex.PoYoIdeogram.execute(
            prompt=["Change sign to OPEN LATE"],
            size=["auto"],
            quality=["high"],
            source_image=[src],
            mask=[valid_mask],
            edit_precision=["high"],
            context_window=["auto"],
        )
    )
    m_edit, p_edit = stub.submissions[-1]
    assert m_edit == "ideogram-v4.6-edit"
    assert p_edit["edit_precision"] == "high"
    assert p_edit["context_window"] == "auto"
    assert "background" not in p_edit
    assert len(p_edit["image_urls"]) == 1
    assert "mask_url" in p_edit
    assert "reference_image_urls" not in p_edit
    mask_name, mask_bytes = stub.uploads[-1]
    assert mask_name == "ideogram-mask.png"
    mask_arr = np.asarray(Image.open(io.BytesIO(mask_bytes)))
    assert mask_arr.shape == (12, 16)
    assert mask_arr[0, 0] == 0  # M=1.0 -> black (edit)
    assert mask_arr[10, 10] == 255  # M=0.0 -> white (keep)

    # 3. Edit with source + 2 refs + inverted mask: single sequential upload & exact fields.
    stub.uploads.clear()
    asyncio.run(
        ex.PoYoIdeogram.execute(
            prompt=["Restyle sign"],
            size=["auto"],
            quality=["medium"],
            source_image=[src],
            reference_1=[ref],
            reference_2=[ref],
            mask=[valid_mask],
            invert_mask=[True],
            edit_precision=["high"],
            context_window=["auto"],
        )
    )
    m_ref, p_ref = stub.submissions[-1]
    assert m_ref == "ideogram-v4.6-edit"
    assert len(stub.uploads) == 4
    assert len(p_ref["image_urls"]) == 1
    assert len(p_ref["reference_image_urls"]) == 2
    assert p_ref["mask_url"].endswith("ideogram-mask.png")
    inv_arr = np.asarray(Image.open(io.BytesIO(stub.uploads[-1][1])))
    assert inv_arr[0, 0] == 255  # inverted: keep
    assert inv_arr[10, 10] == 0  # inverted: edit

    # 4. Recovery error preserves task_id on post-submit download failure.
    failing_stub = StubPoYoClient(download_error=PoYoError("CDN reset"))
    monkeypatch.setattr(mn, "PoYoClient", lambda: failing_stub)
    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(ex.PoYoIdeogram.execute(prompt=["recovery test"]))
    assert "task_id=task-extra-42" in str(exc_info.value)
    assert "Do NOT re-run generation" in str(exc_info.value)


def _build_valid_catalog_schemas() -> dict[str, dict]:
    gpt25 = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                "prompt": {
                    "minLength": GPT_IMAGE_25_PROMPT_MIN,
                    "maxLength": GPT_IMAGE_25_PROMPT_MAX,
                },
                "quality": {"enum": list(GPT_IMAGE_25_QUALITIES)},
                "resolution": {"enum": list(GPT_IMAGE_25_RESOLUTIONS)},
                "background": {"enum": list(IMAGE_BACKGROUNDS)},
                "output_format": {"enum": list(GPT_IMAGE_25_FORMATS)},
                "image_urls": {"maxItems": GPT_IMAGE_25_MAX_IMAGES},
            },
        },
        "billing": {
            "price_table": GPT_IMAGE_25_PRICE_TABLE,
            "input_image_credits": GPT_IMAGE_25_REF_INPUT_IMAGE_CREDITS,
        },
    }
    nb2_official = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                "prompt": {"maxLength": NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["2-official"]},
                "size": {"enum": list(NANO_BANANA_2_OFFICIAL_SIZES)},
                "resolution": {"enum": list(NANO_BANANA_2_OFFICIAL_RESOLUTIONS)},
                "output_format": {"enum": list(NANO_BANANA_2_OFFICIAL_FORMATS)},
                "seed": {"type": "integer"},
                "google_search": {"type": "boolean"},
            },
        },
        "billing": {"resolution_credits": NANO_BANANA_2_OFFICIAL_RESOLUTION_CREDITS},
    }
    nb2_lite = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                "prompt": {"type": "string"},
                "size": {"enum": list(NANO_BANANA_2_LITE_SIZES)},
                "image_urls": {"maxItems": NANO_BANANA_2_MAX_IMAGES_BY_VARIANT["2-lite"]},
            },
        },
        "billing": {"credits": NANO_BANANA_2_LITE_FIXED_CREDITS},
    }
    nb_pro = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                "prompt": {"maxLength": NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["pro"]},
                "size": {"enum": list(NANO_BANANA_PRO_SIZES)},
                "resolution": {"enum": list(NANO_BANANA_PRO_RESOLUTIONS)},
                "output_format": {"enum": list(NANO_BANANA_PRO_FORMATS)},
                "n": {"enum": [1]},
                "enable_web_search": {"type": "boolean"},
            },
        },
        "billing": {"resolution_credits": NANO_BANANA_PRO_RESOLUTION_CREDITS},
    }
    flux3_props = {
        "prompt": {"minLength": 1},
        "n": {"minimum": FLUX_3_KLEIN_N_RANGE[0], "maximum": FLUX_3_KLEIN_N_RANGE[1]},
        "size": {"oneOf": [{"enum": list(FLUX_3_KLEIN_PRESET_SIZES)}, {"pattern": "^\\d+x\\d+$"}]},
        "resolution": {"enum": list(FLUX_3_KLEIN_RESOLUTIONS)},
        "output_format": {"enum": list(FLUX_3_KLEIN_FORMATS)},
        "enable_safety_checker": {"type": "boolean"},
    }
    flux2_pro = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt", "size", "resolution"],
            "properties": {
                "prompt": {"minLength": FLUX_2_PROMPT_MIN, "maxLength": FLUX_2_PROMPT_MAX},
                "size": {"enum": list(FLUX_2_SIZES)},
                "resolution": {"enum": list(FLUX_2_RESOLUTIONS)},
                "image_urls": {"maxItems": FLUX_2_MAX_IMAGES},
            },
        },
        "billing": {"resolution_credits": FLUX_2_PRO_RESOLUTION_CREDITS},
    }
    flux2_flex = {
        **flux2_pro,
        "billing": {"resolution_credits": FLUX_2_FLEX_RESOLUTION_CREDITS},
    }

    def _recraft(model_id: str) -> dict:
        return {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {
                        "minLength": RECRAFT_41_PROMPT_MIN,
                        "maxLength": RECRAFT_41_PROMPT_MAX,
                    },
                    "size": {"enum": list(RECRAFT_41_SIZES)},
                    "colors": {"maxItems": RECRAFT_41_MAX_COLORS},
                    "background_color": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                },
            },
            "billing": {"credits": RECRAFT_41_CREDITS_BY_MODEL[model_id]},
        }

    return {
        "gpt-image-2.5-sunburst": gpt25,
        "gpt-image-2.5-flare": gpt25,
        "nano-banana-2.1": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {
                        "minLength": 1,
                        "maxLength": NANO_BANANA_2_PROMPT_MAX_BY_VARIANT["2.1"],
                    },
                    "size": {"enum": list(NANO_BANANA_21_SIZES)},
                    "resolution": {"enum": list(NANO_BANANA_21_RESOLUTIONS)},
                    "image_urls": {"maxItems": NANO_BANANA_2_MAX_IMAGES_BY_VARIANT["2.1"]},
                },
            },
            "billing": {"resolution_credits": NANO_BANANA_21_RESOLUTION_CREDITS},
        },
        "nano-banana-2-official": nb2_official,
        "nano-banana-2-official-edit": nb2_official,
        "nano-banana-2-lite": nb2_lite,
        "nano-banana-2-lite-edit": nb2_lite,
        "nano-banana-pro": nb_pro,
        "nano-banana-pro-edit": nb_pro,
        "flux-3-klein": {
            "status": "stable",
            "input_schema": {"required": ["prompt"], "properties": flux3_props},
            "billing": {"resolution_credits": FLUX_3_KLEIN_RESOLUTION_CREDITS},
        },
        "flux-3-klein-edit": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt", "image_urls"],
                "properties": {**flux3_props, "image_urls": {"maxItems": FLUX_3_KLEIN_MAX_IMAGES}},
            },
            "billing": {"resolution_credits": FLUX_3_KLEIN_RESOLUTION_CREDITS},
        },
        "flux-2-pro": flux2_pro,
        "flux-2-pro-edit": flux2_pro,
        "flux-2-flex": flux2_flex,
        "flux-2-flex-edit": flux2_flex,
        "grok-imagine-image-2.0": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"minLength": 1, "maxLength": GROK_IMAGE_20_PROMPT_MAX},
                    "n": {"minimum": GROK_IMAGE_N_RANGE[0], "maximum": GROK_IMAGE_N_RANGE[1]},
                    "aspect_ratio": {"enum": list(GROK_IMAGE_ASPECT_RATIOS)},
                    "resolution": {"enum": list(GROK_IMAGE_RESOLUTIONS)},
                    "quality": {"enum": list(GROK_IMAGE_20_QUALITIES)},
                    "image_urls": {"maxItems": GROK_IMAGE_MAX_IMAGES},
                },
            },
            "billing": {
                "price_table": GROK_IMAGE_20_PRICE_TABLE,
                "input_image_credits": GROK_IMAGE_INPUT_IMAGE_CREDITS,
            },
        },
        "grok-imagine-image-quality": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string"},
                    "n": {"minimum": GROK_IMAGE_N_RANGE[0]},
                    "aspect_ratio": {"enum": list(GROK_IMAGE_ASPECT_RATIOS)},
                    "resolution": {"enum": list(GROK_IMAGE_RESOLUTIONS)},
                    "image_urls": {"maxItems": GROK_IMAGE_MAX_IMAGES},
                },
            },
            "billing": {
                "resolution_credits": GROK_IMAGE_QUALITY_RESOLUTION_CREDITS,
                "input_image_credits": GROK_IMAGE_INPUT_IMAGE_CREDITS,
            },
        },
        "recraft-v4.1": _recraft("recraft-v4.1"),
        "recraft-v4.1-pro": _recraft("recraft-v4.1-pro"),
        "recraft-v4.1-flash": _recraft("recraft-v4.1-flash"),
        "ideogram-v4.6": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {
                        "minLength": IDEOGRAM_46_PROMPT_MIN,
                        "maxLength": IDEOGRAM_46_PROMPT_MAX,
                    },
                    "n": {"minimum": IDEOGRAM_46_N_RANGE[0], "maximum": IDEOGRAM_46_N_RANGE[1]},
                    "seed": {"minimum": 0, "maximum": IDEOGRAM_46_SEED_MAX},
                    "quality": {"enum": list(IDEOGRAM_46_QUALITIES)},
                    "background": {"enum": list(IDEOGRAM_46_CATALOG_BACKGROUNDS)},
                },
            },
            "billing": {"size_quality_credits": IDEOGRAM_46_T2I_CREDITS},
        },
        "ideogram-v4.6-edit": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt", "image_urls"],
                "properties": {
                    "prompt": {
                        "minLength": IDEOGRAM_46_PROMPT_MIN,
                        "maxLength": IDEOGRAM_46_PROMPT_MAX,
                    },
                    "n": {"minimum": IDEOGRAM_46_N_RANGE[0], "maximum": IDEOGRAM_46_N_RANGE[1]},
                    "seed": {"minimum": 0, "maximum": IDEOGRAM_46_SEED_MAX},
                    "quality": {"enum": list(IDEOGRAM_46_QUALITIES)},
                    "background": {"enum": list(IDEOGRAM_46_CATALOG_BACKGROUNDS)},
                    "image_urls": {"minItems": 1, "maxItems": 1},
                    "reference_image_urls": {"maxItems": IDEOGRAM_46_MAX_REF_IMAGES},
                    "edit_precision": {"enum": list(IDEOGRAM_46_EDIT_PRECISIONS)},
                    "context_window": {"enum": list(IDEOGRAM_46_CONTEXT_WINDOWS)},
                },
            },
            "billing": {"size_quality_credits": IDEOGRAM_46_EDIT_CREDITS},
        },
    }


def test_image_extra_snapshot_presence_and_drift_checker():
    assert len(IMAGE_EXTRA_DEDICATED_MODEL_IDS) == 25

    snapshot_path = (
        Path(__file__).resolve().parent.parent / "poyo_nodes" / "catalog_snapshot.json"
    )
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    by_id = {item["model_id"]: item for item in snapshot["items"]}
    for model_id in IMAGE_EXTRA_DEDICATED_MODEL_IDS:
        assert model_id in by_id, f"Missing {model_id} in catalog_snapshot.json"
        assert by_id[model_id]["service_type"] == "generate"

    valid = _build_valid_catalog_schemas() | {m: CONTRACTS[m] for m in IMAGE_IDS}
    assert check_image_extra_catalog_drift(valid) == []

    # Mutate pricing, enum, and remove one model -> drift detector catches all three.
    mutated = dict(valid)
    mutated.pop("recraft-v4.1-flash")
    mutated["flux-3-klein"] = {
        "status": "stable",
        "input_schema": {
            "required": ["prompt"],
            "properties": {
                **valid["flux-3-klein"]["input_schema"]["properties"],
                "n": {"minimum": 1, "maximum": 8},
            },
        },
        "billing": {"resolution_credits": {"1K": 99}},
    }
    drift = check_image_extra_catalog_drift(mutated)
    assert any("recraft-v4.1-flash" in err for err in drift)
    assert any("flux-3-klein.n.maximum" in err for err in drift)
    assert any("flux-3-klein.billing.resolution_credits" in err for err in drift)
