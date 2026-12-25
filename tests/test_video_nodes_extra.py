from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from poyo_nodes import client as client_mod
from poyo_nodes.catalog_specs import CONTRACTS, VIDEO_IDS
from poyo_nodes.client import PoYoError
from poyo_nodes.config import PoYoConfig
from poyo_nodes.video_specs_extra import (
    FLUX_31_ASPECT_RATIOS,
    FLUX_31_FAST_CREDITS,
    FLUX_31_R2V_CREDITS,
    FLUX_31_RESOLUTIONS,
    FLUX_31_T2V_I2V_CREDITS,
    GROK_VIDEO_15_ASPECT_RATIOS,
    GROK_VIDEO_15_INPUT_IMAGE_CREDITS,
    GROK_VIDEO_15_RESOLUTION_CREDITS,
    GROK_VIDEO_15_RESOLUTIONS,
    HAILUO_03_ASPECT_RATIOS,
    HAILUO_03_CREDITS_PER_SECOND,
    HAILUO_03_EXTRA_REF_IMAGE_CREDITS,
    HAILUO_03_FREE_REF_IMAGES,
    HAILUO_23_PRICE_TABLE,
    RUNWAY_GEN45_ASPECT_RATIOS,
    RUNWAY_GEN45_DURATION_CREDITS,
    SEEDANCE_25_ASPECT_RATIOS,
    SEEDANCE_25_FLASH_CREDIT_RULES,
    SEEDANCE_25_STANDARD_CREDIT_RULES,
    VIDEO_EXTRA_DEDICATED_MODEL_IDS,
    WAN_30_ASPECT_RATIOS,
    WAN_30_PRIME_CREDITS,
    WAN_30_PRIME_MODELS,
    WAN_30_RESOLUTIONS,
    WAN_30_STANDARD_CREDITS,
    WAN_30_STANDARD_MODELS,
    check_video_extra_catalog_drift,
)
from tests.conftest import install_fake_comfy_api, install_tensor_shim


def _load_video_modules(monkeypatch: pytest.MonkeyPatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.video_nodes", None)
    sys.modules.pop("poyo_nodes.video_nodes_extra", None)
    vn = importlib.import_module("poyo_nodes.video_nodes")
    vne = importlib.import_module("poyo_nodes.video_nodes_extra")
    return vn, vne


class StubVideoClient:
    def __init__(
        self,
        *,
        video_url: str = "https://cdn.example/out.mp4",
        download_bytes: bytes = b"FAKE_MP4_DATA",
        download_error: Exception | None = None,
    ) -> None:
        self.config = PoYoConfig("sk-secret-video-extra-9999", "https://api.example")
        self.uploads: list[tuple[str, bytes]] = []
        self.submissions: list[tuple[str, dict[str, Any]]] = []
        self.downloads: list[str] = []
        self._video_url = video_url
        self._download_bytes = download_bytes
        self._download_error = download_error

    def upload_bytes(
        self,
        content: bytes,
        *,
        file_name: str,
        content_type: str | None = None,
        retries: int = 1,
    ) -> dict[str, Any]:
        del content_type, retries
        self.uploads.append((file_name, content))
        return {"file_url": f"https://cdn.example/uploads/{len(self.uploads)}-{file_name}"}

    def submit(self, model: str, input_data: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        self.submissions.append((model, dict(input_data)))
        client_mod.record_recent_task("task-vid-extra-1", model=model, status="not_started")
        return {"task_id": "task-vid-extra-1", "status": "not_started"}

    async def wait(
        self,
        task_id: str,
        *,
        on_status: Any = None,
        check_interrupted: Any = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if check_interrupted:
            check_interrupted()
        if on_status:
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 50}, 2.0)
            if hasattr(maybe, "__await__"):
                await maybe
        return {
            "task_id": task_id,
            "status": "finished",
            "email": "private-user@example.com",
            "files": [{"file_url": self._video_url, "file_type": "video"}],
        }

    def download(self, url: str, **_kwargs: Any) -> bytes:
        self.downloads.append(url)
        if self._download_error is not None:
            raise self._download_error
        return self._download_bytes


def _patch_video_runtime(
    monkeypatch: pytest.MonkeyPatch,
    vn: Any,
    tmp_path: Path,
    stub: StubVideoClient,
    filename: str = "out.mp4",
) -> Path:
    monkeypatch.setattr(vn, "PoYoClient", lambda: stub)
    saved_mp4 = tmp_path / "poyo" / filename

    def _fake_save(content: bytes, url: str, name: str = "") -> str:
        del url, name
        saved_mp4.parent.mkdir(parents=True, exist_ok=True)
        saved_mp4.write_bytes(content)
        return str(saved_mp4)

    monkeypatch.setattr(vn, "save_to_comfy_output", _fake_save)
    return saved_mp4


def _frame(count: int = 1) -> np.ndarray:
    return np.ones((count, 8, 8, 3), dtype=np.float32)


def test_video_extra_schemas_and_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    _vn, vne = _load_video_modules(monkeypatch)
    classes = vne.VIDEO_EXTRA_NODE_CLASSES
    assert len(classes) == 6
    assert classes == [
        vne.PoYoSeedance25,
        vne.PoYoFlux3Video,
        vne.PoYoWanVideo,
        vne.PoYoHailuoVideo,
        vne.PoYoGrokVideo,
        vne.PoYoRunwayGen45,
    ]

    expected_meta = {
        "PoYo_Seedance25": "PoYo Seedance 2.5",
        "PoYo_Flux3Video": "PoYo FLUX 3.1 Video",
        "PoYo_WanVideo": "PoYo Wan 3.0 Video",
        "PoYo_HailuoVideo": "PoYo Hailuo Video",
        "PoYo_GrokVideo": "PoYo Grok Imagine Video 1.5",
        "PoYo_RunwayGen45": "PoYo Runway Gen-4.5",
    }
    expected_outputs = [
        ("video", "VIDEO"),
        ("video_url", "STRING"),
        ("local_path", "STRING"),
        ("task_id", "STRING"),
        ("response_json", "STRING"),
    ]

    by_id = {}
    for cls in classes:
        schema = cls.define_schema()
        by_id[schema.node_id] = schema
        assert schema.display_name == expected_meta[schema.node_id]
        assert schema.category == "PoYo AI/Video"
        assert schema.is_api_node is False
        assert schema.is_output_node is False
        assert schema.not_idempotent is True
        assert schema.is_input_list is True
        assert schema.hidden == ["UNIQUE_ID"]
        assert len(schema.search_aliases) >= 5
        assert "2026-12-16" in schema.description
        input_ids = [inp.args[0] for inp in schema.inputs]
        assert "extra_input_json" not in input_ids
        actual_outputs = [(o.kwargs.get("display_name"), o.io_type) for o in schema.outputs]
        assert actual_outputs == expected_outputs

    assert set(by_id) == set(expected_meta)
    # Grok 1.5 and Runway Gen-4.5 accept max 1 start frame; never expose dead last_frame ports.
    assert "last_frame" not in [inp.args[0] for inp in by_id["PoYo_GrokVideo"].inputs]
    assert "last_frame" not in [inp.args[0] for inp in by_id["PoYo_RunwayGen45"].inputs]


def test_seedance_25_validation_and_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/seedance.mp4")
    saved_mp4 = _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "seedance.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"variant": ["pro"], "prompt": ["city"]},
        {"variant": ["standard"], "prompt": ["   "]},
        {"variant": ["standard"], "prompt": ["a", "b"]},
        {"variant": ["standard"], "prompt": ["city"], "duration": [3]},
        {"variant": ["standard"], "prompt": ["city"], "duration": [31]},
        {"variant": ["standard"], "prompt": ["city"], "duration": [True]},
        {"variant": ["flash"], "prompt": ["city"], "resolution": ["1080p"]},
        {"variant": ["flash"], "prompt": ["city"], "resolution": ["4k"]},
        {"variant": ["standard"], "prompt": ["city"], "aspect_ratio": ["3:2"]},
        {"variant": ["standard"], "prompt": ["city"], "last_frame": [f1]},
        {
            "variant": ["standard"],
            "prompt": ["city"],
            "first_frame": [f1],
            "reference_images": [f1],
        },
        {
            "variant": ["standard"],
            "prompt": ["city"],
            "first_frame": [f1],
            "reference_video_url": ["https://cdn.example/ref.mp4"],
        },
        {
            "variant": ["flash"],
            "prompt": ["city"],
            "reference_audio_url": ["https://cdn.example/beat.mp3"],
        },
        {"variant": ["flash"], "prompt": ["city"], "reference_images": [_frame(11)]},
        {"variant": ["standard"], "prompt": ["city"], "reference_images": [_frame(31)]},
        {
            "variant": ["flash"],
            "prompt": ["city"],
            "reference_video_url": [
                "\n".join(f"https://cdn.example/v{i}.mp4" for i in range(6))
            ],
        },
        {
            "variant": ["standard"],
            "prompt": ["city"],
            "reference_video_url": ["file:///etc/passwd"],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoSeedance25.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Standard T2V at 4k with generate_audio=False
    out = asyncio.run(
        vne.PoYoSeedance25.execute(
            variant=["standard"],
            prompt=["aerial view of neon skyline"],
            duration=[8],
            resolution=["4k"],
            aspect_ratio=["21:9"],
            generate_audio=[False],
        )
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "seedance-2.5"
    assert payload == {
        "prompt": "aerial view of neon skyline",
        "duration": 8,
        "resolution": "4k",
        "aspect_ratio": "21:9",
        "generate_audio": False,
    }
    video_obj, video_url, local_path, task_id, resp_json = out.args
    assert video_obj == ("VideoFromFile", str(saved_mp4))
    assert video_url == "https://cdn.example/seedance.mp4"
    assert local_path == str(saved_mp4)
    assert task_id == "task-vid-extra-1"
    assert "private-user@example.com" not in resp_json
    assert out.kwargs["ui"][0] == "PreviewVideo"

    # 2. Flash first+last frame I2V omits aspect_ratio automatically
    asyncio.run(
        vne.PoYoSeedance25.execute(
            variant=["flash"],
            prompt=["smooth transition"],
            duration=[5],
            resolution=["720p"],
            aspect_ratio=["16:9"],
            first_frame=[f1],
            last_frame=[f1],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "seedance-2.5-flash"
    assert "aspect_ratio" not in p2
    assert len(p2["image_urls"]) == 2
    assert "reference_image_urls" not in p2

    # 3. Flash R2V with ref images + ref video + ref audio
    asyncio.run(
        vne.PoYoSeedance25.execute(
            variant=["flash"],
            prompt=["@Image1 dances like @Video1 to @Audio1"],
            duration=[6],
            resolution=["480p"],
            aspect_ratio=["9:16"],
            reference_images=[_frame(2)],
            reference_video_url=["https://cdn.example/motion.mp4"],
            reference_audio_url=["https://cdn.example/rhythm.mp3"],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "seedance-2.5-flash"
    assert p3["aspect_ratio"] == "9:16"
    assert len(p3["reference_image_urls"]) == 2
    assert p3["reference_video_urls"] == ["https://cdn.example/motion.mp4"]
    assert p3["reference_audio_urls"] == ["https://cdn.example/rhythm.mp3"]
    assert "image_urls" not in p3


def test_flux_31_video_auto_routing_and_fast_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/flux.mp4")
    _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "flux.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"variant": ["3.0"], "prompt": ["storm"]},
        {"variant": ["3.1"], "prompt": [""]},
        {"variant": ["3.1"], "prompt": ["storm"], "duration": [4]},
        {"variant": ["3.1"], "prompt": ["storm"], "duration": [21]},
        {"variant": ["3.1"], "prompt": ["storm"], "resolution": ["480p"]},
        {"variant": ["3.1"], "prompt": ["storm"], "aspect_ratio": ["adaptive"]},
        {"variant": ["3.1-fast"], "prompt": ["storm"], "first_frame": [f1]},
        {"variant": ["3.1-fast"], "prompt": ["storm"], "reference_images": [f1]},
        {
            "variant": ["3.1-fast"],
            "prompt": ["storm"],
            "reference_video_url": ["https://cdn.example/v.mp4"],
        },
        {
            "variant": ["3.1-fast"],
            "prompt": ["storm"],
            "reference_audio_url": ["https://cdn.example/a.mp3"],
        },
        {
            "variant": ["3.1"],
            "prompt": ["storm"],
            "first_frame": [f1],
            "reference_images": [f1],
        },
        {
            "variant": ["3.1"],
            "prompt": ["storm"],
            "first_frame": [f1],
            "reference_audio_url": ["https://cdn.example/a.mp3"],
        },
        {
            "variant": ["3.1"],
            "prompt": ["storm"],
            "reference_images": [_frame(6)],
            "reference_video_url": ["https://cdn.example/v1.mp4\nhttps://cdn.example/v2.mp4"],
            "reference_audio_url": ["https://cdn.example/a1.mp3"],
        },
        {
            "variant": ["3.1"],
            "prompt": ["storm"],
            "reference_audio_url": ["ftp://cdn.example/a.mp3"],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoFlux3Video.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Standard T2V
    asyncio.run(
        vne.PoYoFlux3Video.execute(
            variant=["3.1"],
            prompt=["viking longship"],
            duration=[8],
            resolution=["1080p"],
            aspect_ratio=["2:1"],
        )
    )
    assert stub.submissions[-1] == (
        "flux-3.1/text-to-video",
        {"prompt": "viking longship", "duration": 8, "resolution": "1080p", "aspect_ratio": "2:1"},
    )

    # 2. Standard I2V
    asyncio.run(
        vne.PoYoFlux3Video.execute(
            variant=["3.1"],
            prompt=["dragon dives"],
            duration=[5],
            resolution=["720p"],
            aspect_ratio=["16:9"],
            first_frame=[f1],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "flux-3.1/image-to-video"
    assert len(p2["image_urls"]) == 1
    assert "reference_image_urls" not in p2
    assert p2["aspect_ratio"] == "16:9"

    # 3. Standard R2V sends reference images under `image_urls` (NOT `reference_image_urls`!)
    asyncio.run(
        vne.PoYoFlux3Video.execute(
            variant=["3.1"],
            prompt=["woman from image 1 delivers audio 1"],
            duration=[6],
            resolution=["720p"],
            aspect_ratio=["16:9"],
            reference_images=[_frame(2)],
            reference_video_url=["https://cdn.example/v1.mp4"],
            reference_audio_url=["https://cdn.example/a1.mp3"],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "flux-3.1/reference-to-video"
    assert len(p3["image_urls"]) == 2
    assert "reference_image_urls" not in p3
    assert p3["reference_video_urls"] == ["https://cdn.example/v1.mp4"]
    assert p3["reference_audio_urls"] == ["https://cdn.example/a1.mp3"]

    # 4. Fast T2V
    asyncio.run(
        vne.PoYoFlux3Video.execute(
            variant=["3.1-fast"],
            prompt=["rally car drifts in snow"],
            duration=[5],
            resolution=["720p"],
            aspect_ratio=["auto"],
        )
    )
    assert stub.submissions[-1][0] == "flux-3.1-fast/text-to-video"


def test_wan_30_video_tiers_auto_routing_and_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/wan.mp4")
    _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "wan.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"tier": ["ultra"], "prompt": ["cat"]},
        {"tier": ["standard"], "prompt": [""]},  # T2V requires prompt
        {"tier": ["prime"], "prompt": ["   "], "reference_images": [f1]},  # R2V requires prompt
        {"tier": ["standard"], "prompt": ["x" * 20001]},
        {"tier": ["standard"], "prompt": ["cat"], "duration": [1]},
        {"tier": ["standard"], "prompt": ["cat"], "duration": [31]},
        {"tier": ["standard"], "prompt": ["cat"], "resolution": ["4k"]},
        {"tier": ["standard"], "prompt": ["cat"], "aspect_ratio": ["auto"]},
        {"tier": ["standard"], "prompt": ["cat"], "seed": [-2]},
        {"tier": ["standard"], "prompt": ["cat"], "seed": [2147483648]},
        {"tier": ["standard"], "prompt": ["cat"], "seed": [True]},
        {"tier": ["standard"], "prompt": ["cat"], "audio": ["false"]},
        {"tier": ["standard"], "prompt": ["cat"], "last_frame": [f1]},
        {
            "tier": ["standard"],
            "prompt": ["cat"],
            "first_frame": [f1],
            "reference_images": [f1],
        },
        {"tier": ["standard"], "prompt": ["cat"], "reference_images": [_frame(11)]},
        {
            "tier": ["standard"],
            "prompt": ["cat"],
            "reference_video_url": [
                "\n".join(f"https://cdn.example/v{i}.mp4" for i in range(6))
            ],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoWanVideo.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Standard T2V omits seed when -1
    asyncio.run(
        vne.PoYoWanVideo.execute(
            tier=["standard"],
            prompt=["kitten on moonlit rooftop"],
            duration=[5],
            resolution=["720p"],
            aspect_ratio=["16:9"],
            audio=[True],
            seed=[-1],
            enable_safety_checker=[True],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "wan3.0-text-to-video"
    assert "seed" not in p1
    assert p1["audio"] is True
    assert p1["enable_safety_checker"] is True

    # 2. Prime I2V allows blank prompt, sends explicit seed=0, audio=False, 2 frames
    asyncio.run(
        vne.PoYoWanVideo.execute(
            tier=["prime"],
            prompt=[""],
            duration=[8],
            resolution=["1080p"],
            aspect_ratio=["adaptive"],
            audio=[False],
            seed=[0],
            enable_safety_checker=[False],
            first_frame=[f1],
            last_frame=[f1],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "wan3.0-prime-image-to-video"
    assert "prompt" not in p2
    assert p2["seed"] == 0
    assert p2["audio"] is False
    assert p2["enable_safety_checker"] is False
    assert len(p2["image_urls"]) == 2

    # 3. Prime R2V routes to wan3.0-prime-reference-to-video
    asyncio.run(
        vne.PoYoWanVideo.execute(
            tier=["prime"],
            prompt=["Image1 moves like Video1 with Audio1"],
            duration=[10],
            resolution=["480p"],
            aspect_ratio=["9:16"],
            reference_images=[_frame(2)],
            reference_video_url=["https://cdn.example/m.mp4"],
            reference_audio_url=["https://cdn.example/a.mp3"],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "wan3.0-prime-reference-to-video"
    assert len(p3["reference_image_urls"]) == 2
    assert p3["reference_video_urls"] == ["https://cdn.example/m.mp4"]
    assert p3["reference_audio_urls"] == ["https://cdn.example/a.mp3"]
    assert "image_urls" not in p3


def test_hailuo_video_03_and_23_contracts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/hailuo.mp4")
    _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "hailuo.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"variant": ["02"], "prompt": ["city"]},
        {"variant": ["03"], "prompt": [""]},
        {"variant": ["03"], "prompt": ["x" * 2001]},
        {"variant": ["2.3"], "prompt": ["x" * 5001], "duration": [6], "resolution": ["768p"]},
        {"variant": ["03"], "prompt": ["city"], "resolution": ["768p"]},
        {"variant": ["03"], "prompt": ["city"], "resolution": ["1080p"]},
        {"variant": ["03"], "prompt": ["city"], "duration": [4]},
        {"variant": ["03"], "prompt": ["city"], "duration": [16]},
        {"variant": ["03"], "prompt": ["city"], "last_frame": [f1]},
        {
            "variant": ["03"],
            "prompt": ["city"],
            "first_frame": [f1],
            "reference_images": [f1],
        },
        {
            "variant": ["03"],
            "prompt": ["city"],
            "reference_audio_url": ["https://cdn.example/a.mp3"],
        },
        {"variant": ["03"], "prompt": ["city"], "reference_images": [_frame(10)]},
        {
            "variant": ["03"],
            "prompt": ["city"],
            "reference_video_url": [
                "\n".join(f"https://cdn.example/v{i}.mp4" for i in range(4))
            ],
        },
        {"variant": ["2.3"], "prompt": ["drone"], "duration": [6], "resolution": ["2K"]},
        {"variant": ["2.3"], "prompt": ["drone"], "duration": [5], "resolution": ["768p"]},
        {"variant": ["2.3"], "prompt": ["drone"], "duration": [10], "resolution": ["1080p"]},
        {
            "variant": ["2.3"],
            "prompt": ["drone"],
            "duration": [6],
            "resolution": ["768p"],
            "first_frame": [f1],
            "last_frame": [f1],
        },
        {
            "variant": ["2.3"],
            "prompt": ["drone"],
            "duration": [6],
            "resolution": ["768p"],
            "reference_images": [f1],
        },
        {
            "variant": ["2.3"],
            "prompt": ["drone"],
            "duration": [6],
            "resolution": ["768p"],
            "reference_video_url": ["https://cdn.example/v.mp4"],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoHailuoVideo.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. Hailuo 03 T2V omits prompt_optimizer, sends aspect_ratio & 2K
    asyncio.run(
        vne.PoYoHailuoVideo.execute(
            variant=["03"],
            prompt=["coastal city at sunrise"],
            duration=[8],
            resolution=["2K"],
            aspect_ratio=["16:9"],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "hailuo-03"
    assert p1 == {
        "prompt": "coastal city at sunrise",
        "duration": 8,
        "resolution": "2K",
        "aspect_ratio": "16:9",
    }

    # 2. Hailuo 03 I2V omits aspect_ratio (forbidden by backend)
    asyncio.run(
        vne.PoYoHailuoVideo.execute(
            variant=["03"],
            prompt=["glide forward"],
            duration=[6],
            resolution=["2K"],
            aspect_ratio=["16:9"],
            first_frame=[f1],
            last_frame=[f1],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "hailuo-03"
    assert "aspect_ratio" not in p2
    assert len(p2["image_urls"]) == 2

    # 3. Hailuo 03 R2V
    asyncio.run(
        vne.PoYoHailuoVideo.execute(
            variant=["03"],
            prompt=["Image 1 follows Video 1 with Audio 1"],
            duration=[10],
            resolution=["2K"],
            aspect_ratio=["adaptive"],
            reference_images=[_frame(2)],
            reference_video_url=["https://cdn.example/m.mp4"],
            reference_audio_url=["https://cdn.example/a.mp3"],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "hailuo-03"
    assert p3["aspect_ratio"] == "adaptive"
    assert len(p3["reference_image_urls"]) == 2
    assert p3["reference_video_urls"] == ["https://cdn.example/m.mp4"]
    assert p3["reference_audio_urls"] == ["https://cdn.example/a.mp3"]

    # 4. Hailuo 2.3 T2V (768p, 10s, prompt_optimizer=False)
    uploads_before = len(stub.uploads)
    asyncio.run(
        vne.PoYoHailuoVideo.execute(
            variant=["2.3"],
            prompt=["dancer on a small drone"],
            duration=[10],
            resolution=["768p"],
            prompt_optimizer=[False],
        )
    )
    m4, p4 = stub.submissions[-1]
    assert m4 == "hailuo-2.3"
    assert len(stub.uploads) == uploads_before
    assert p4 == {
        "prompt": "dancer on a small drone",
        "duration": 10,
        "resolution": "768p",
        "prompt_optimizer": False,
    }

    # 5. Hailuo 2.3 I2V (1080p, 6s) uploads single start_image_url string (NOT image_urls)
    asyncio.run(
        vne.PoYoHailuoVideo.execute(
            variant=["2.3"],
            prompt=["camera rises smoothly"],
            duration=[6],
            resolution=["1080p"],
            first_frame=[f1],
            prompt_optimizer=[True],
        )
    )
    m5, p5 = stub.submissions[-1]
    assert m5 == "hailuo-2.3"
    assert len(stub.uploads) == uploads_before + 1
    assert isinstance(p5["start_image_url"], str)
    assert p5["start_image_url"].startswith("https://cdn.example/uploads/")
    assert "image_urls" not in p5
    assert "aspect_ratio" not in p5
    assert p5["prompt_optimizer"] is True


def test_grok_video_15_validation_and_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/grok.mp4")
    _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "grok.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"prompt": [""]},
        {"prompt": ["x" * 4097]},
        {"prompt": ["sunrise"], "duration": [0]},
        {"prompt": ["sunrise"], "duration": [16]},
        {"prompt": ["sunrise"], "duration": [True]},
        {"prompt": ["sunrise"], "resolution": ["4k"]},
        {"prompt": ["sunrise"], "aspect_ratio": ["auto"]},
        {"prompt": ["sunrise"], "aspect_ratio": ["21:9"]},
        {"prompt": ["sunrise"], "first_frame": [f1], "reference_images": [f1]},
        {"prompt": ["sunrise"], "reference_images": [_frame(8)]},
        {"prompt": ["sunrise"], "resolution": ["1080p"], "reference_images": [f1]},
        {"prompt": ["sunrise"], "first_frame": [_frame(2)]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoGrokVideo.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. T2V at 1080p
    asyncio.run(
        vne.PoYoGrokVideo.execute(
            prompt=["cinematic city at sunrise"],
            duration=[12],
            resolution=["1080p"],
            aspect_ratio=["3:2"],
        )
    )
    assert stub.submissions[-1] == (
        "grok-imagine-video-1.5",
        {
            "prompt": "cinematic city at sunrise",
            "duration": 12,
            "resolution": "1080p",
            "aspect_ratio": "3:2",
        },
    )

    # 2. I2V at 1080p omits aspect_ratio automatically
    asyncio.run(
        vne.PoYoGrokVideo.execute(
            prompt=["slow push-in"],
            duration=[6],
            resolution=["1080p"],
            aspect_ratio=["16:9"],
            first_frame=[f1],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "grok-imagine-video-1.5"
    assert "aspect_ratio" not in p2
    assert len(p2["image_urls"]) == 1
    assert "reference_image_urls" not in p2

    # 3. R2V at 720p keeps aspect_ratio and uses reference_image_urls
    asyncio.run(
        vne.PoYoGrokVideo.execute(
            prompt=["<IMAGE_0> meets <IMAGE_1> in a neon street"],
            duration=[8],
            resolution=["720p"],
            aspect_ratio=["9:16"],
            reference_images=[_frame(3)],
        )
    )
    m3, p3 = stub.submissions[-1]
    assert m3 == "grok-imagine-video-1.5"
    assert p3["aspect_ratio"] == "9:16"
    assert len(p3["reference_image_urls"]) == 3
    assert "image_urls" not in p3


def test_runway_gen45_validation_seed_and_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vn, vne = _load_video_modules(monkeypatch)
    stub = StubVideoClient(video_url="https://cdn.example/runway.mp4")
    _patch_video_runtime(monkeypatch, vn, tmp_path, stub, "runway.mp4")

    f1 = _frame(1)
    bad_cases: list[dict[str, Any]] = [
        {"prompt": [""]},
        {"prompt": ["x" * 1801]},
        {"prompt": ["chameleon"], "duration": ["6"]},
        {"prompt": ["chameleon"], "duration": [True]},
        {"prompt": ["chameleon"], "aspect_ratio": ["auto"]},
        {"prompt": ["chameleon"], "seed": [-2]},
        {"prompt": ["chameleon"], "seed": [2147483648]},
        {"prompt": ["chameleon"], "seed": [False]},
        {"prompt": ["chameleon"], "first_frame": [_frame(2)]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(vne.PoYoRunwayGen45.execute(**kwargs))
    assert stub.uploads == [] and stub.submissions == []

    # 1. T2V with seed=-1 omits seed and converts duration combo string to int
    asyncio.run(
        vne.PoYoRunwayGen45.execute(
            prompt=["rainbow chameleon in lego jungle"],
            duration=["5"],
            aspect_ratio=["16:9"],
            seed=[-1],
        )
    )
    assert stub.submissions[-1] == (
        "runway-gen-4.5",
        {"prompt": "rainbow chameleon in lego jungle", "duration": 5, "aspect_ratio": "16:9"},
    )

    # 2. I2V with explicit seed and 10s duration
    asyncio.run(
        vne.PoYoRunwayGen45.execute(
            prompt=["pan slowly across landscape"],
            duration=["10"],
            aspect_ratio=["21:9"],
            first_frame=[f1],
            seed=[42],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "runway-gen-4.5"
    assert p2["duration"] == 10
    assert p2["aspect_ratio"] == "21:9"
    assert p2["seed"] == 42
    assert len(p2["image_urls"]) == 1

    # 3. Post-submit download failure surfaces task_id recovery message
    failing_stub = StubVideoClient(download_error=PoYoError("CDN timeout"))
    _patch_video_runtime(monkeypatch, vn, tmp_path, failing_stub, "runway-fail.mp4")
    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(vne.PoYoRunwayGen45.execute(prompt=["recovery test"], duration=["5"]))
    assert "task_id=task-vid-extra-1" in str(exc_info.value)
    assert "Do NOT re-run generation" in str(exc_info.value)


def _build_valid_extra_schemas() -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {
        "seedance-2.5": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt", "duration", "resolution"],
                "properties": {
                    "duration": {"minimum": 4, "maximum": 30},
                    "resolution": {"enum": ["480p", "720p", "1080p", "4k"]},
                    "aspect_ratio": {"enum": list(SEEDANCE_25_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 2},
                    "reference_image_urls": {"maxItems": 30},
                    "reference_video_urls": {"maxItems": 10},
                    "reference_audio_urls": {"maxItems": 10},
                    "generate_audio": {"type": "boolean"},
                },
            },
            "billing": {"credit_rules": SEEDANCE_25_STANDARD_CREDIT_RULES},
        },
        "seedance-2.5-flash": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt", "duration"],
                "properties": {
                    "duration": {"minimum": 4, "maximum": 30},
                    "resolution": {"enum": ["480p", "720p"]},
                    "aspect_ratio": {"enum": list(SEEDANCE_25_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 2},
                    "reference_image_urls": {"maxItems": 10},
                    "reference_video_urls": {"maxItems": 5},
                    "reference_audio_urls": {"maxItems": 5},
                    "generate_audio": {"type": "boolean"},
                },
            },
            "billing": {"credit_rules": SEEDANCE_25_FLASH_CREDIT_RULES},
        },
        "flux-3.1/text-to-video": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "duration": {"minimum": 5, "maximum": 20},
                    "resolution": {"enum": list(FLUX_31_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(FLUX_31_ASPECT_RATIOS)},
                },
            },
            "billing": {"resolution_credits_per_second": FLUX_31_T2V_I2V_CREDITS},
        },
        "flux-3.1/image-to-video": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt", "image_urls"],
                "properties": {
                    "duration": {"minimum": 5, "maximum": 20},
                    "resolution": {"enum": list(FLUX_31_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(FLUX_31_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 1},
                },
            },
            "billing": {"resolution_credits_per_second": FLUX_31_T2V_I2V_CREDITS},
        },
        "flux-3.1/reference-to-video": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "duration": {"minimum": 5, "maximum": 20},
                    "resolution": {"enum": list(FLUX_31_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(FLUX_31_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 8},
                    "reference_video_urls": {"maxItems": 8},
                    "reference_audio_urls": {"maxItems": 8},
                },
            },
            "billing": {"resolution_credits_per_second": FLUX_31_R2V_CREDITS},
        },
        "flux-3.1-fast/text-to-video": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "duration": {"minimum": 5, "maximum": 20},
                    "resolution": {"enum": list(FLUX_31_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(FLUX_31_ASPECT_RATIOS)},
                },
            },
            "billing": {"resolution_credits_per_second": FLUX_31_FAST_CREDITS},
        },
        "hailuo-03": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 2000},
                    "duration": {"minimum": 5, "maximum": 15},
                    "resolution": {"enum": ["2K"]},
                    "aspect_ratio": {"enum": list(HAILUO_03_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 2},
                    "reference_image_urls": {"maxItems": 9},
                    "reference_video_urls": {"maxItems": 3},
                    "reference_audio_urls": {"maxItems": 3},
                },
            },
            "billing": {
                "parameters": {
                    "credits_per_second": HAILUO_03_CREDITS_PER_SECOND,
                    "free_reference_images": HAILUO_03_FREE_REF_IMAGES,
                    "extra_reference_image_credits": HAILUO_03_EXTRA_REF_IMAGE_CREDITS,
                }
            },
        },
        "hailuo-2.3": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 5000},
                    "duration": {"enum": [6, 10]},
                    "resolution": {"enum": ["768p", "1080p"]},
                    "start_image_url": {"type": "string"},
                    "prompt_optimizer": {"type": "boolean"},
                },
            },
            "billing": {"price_table": HAILUO_23_PRICE_TABLE},
        },
        "grok-imagine-video-1.5": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 4096},
                    "duration": {"minimum": 1, "maximum": 15},
                    "resolution": {"enum": list(GROK_VIDEO_15_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(GROK_VIDEO_15_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 1},
                    "reference_image_urls": {"maxItems": 7},
                },
            },
            "billing": {
                "resolution_credits": GROK_VIDEO_15_RESOLUTION_CREDITS,
                "input_image_credits": GROK_VIDEO_15_INPUT_IMAGE_CREDITS,
            },
        },
        "runway-gen-4.5": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"maxLength": 1800},
                    "duration": {"enum": [5, 10]},
                    "aspect_ratio": {"enum": list(RUNWAY_GEN45_ASPECT_RATIOS)},
                    "image_urls": {"maxItems": 1},
                    "seed": {"type": "integer"},
                },
            },
            "billing": {"duration_credits": RUNWAY_GEN45_DURATION_CREDITS},
        },
    }
    for model_id in (*WAN_30_STANDARD_MODELS, *WAN_30_PRIME_MODELS):
        schemas[model_id] = {
            "status": "stable",
            "input_schema": {
                "properties": {
                    "prompt": {"maxLength": 20000},
                    "duration": {"minimum": 2, "maximum": 30},
                    "resolution": {"enum": list(WAN_30_RESOLUTIONS)},
                    "aspect_ratio": {"enum": list(WAN_30_ASPECT_RATIOS)},
                    "audio": {"type": "boolean"},
                    "enable_safety_checker": {"type": "boolean"},
                    "seed": {"minimum": 0, "maximum": 2147483647},
                    "image_urls": {"maxItems": 2},
                    "reference_image_urls": {"maxItems": 10},
                    "reference_video_urls": {"maxItems": 5},
                    "reference_audio_urls": {"maxItems": 5},
                }
            },
            "billing": {
                "resolution_credits": (
                    WAN_30_PRIME_CREDITS
                    if model_id in WAN_30_PRIME_MODELS
                    else WAN_30_STANDARD_CREDITS
                )
            },
        }
    return schemas


def test_video_extra_catalog_drift_check() -> None:
    assert len(VIDEO_EXTRA_DEDICATED_MODEL_IDS) == 20
    valid = _build_valid_extra_schemas() | {m: CONTRACTS[m] for m in VIDEO_IDS}
    assert check_video_extra_catalog_drift(valid) == []

    # Mutate several contracts to verify drift detection fires cleanly.
    mutated = _build_valid_extra_schemas() | {m: CONTRACTS[m] for m in VIDEO_IDS}
    mutated.pop("runway-gen-4.5")
    mutated["seedance-2.5-flash"]["input_schema"]["properties"]["resolution"]["enum"] = ["480p"]
    mutated["flux-3.1/reference-to-video"]["input_schema"]["properties"][
        "reference_image_urls"
    ] = {"maxItems": 8}
    mutated["hailuo-2.3"]["billing"]["price_table"] = {"768p": {"6": 99}}
    mutated["grok-imagine-video-1.5"]["input_schema"]["properties"]["image_urls"]["maxItems"] = 2

    errors = check_video_extra_catalog_drift(mutated)
    assert any("runway-gen-4.5" in err for err in errors)
    assert any("seedance-2.5-flash.resolution.enum" in err for err in errors)
    assert any("flux-3.1/reference-to-video" in err for err in errors)
    assert any("hailuo-2.3.billing.price_table" in err for err in errors)
    assert any("grok-imagine-video-1.5.image_urls.maxItems" in err for err in errors)
