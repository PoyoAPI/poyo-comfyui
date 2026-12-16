import asyncio
import io
import json
import time

import numpy as np
import pytest
from PIL import Image

from poyo_nodes import catalog, media
from poyo_nodes.client import PoYoError
from poyo_nodes.media import (
    UploadRateLimiter,
    bytes_list_to_image_batch,
    bytes_to_image_and_mask_and_rgba,
    collect_reference_images,
    extract_file_urls,
    first_file_url,
    image_frame_to_png,
    mask_tensor_to_binary_png,
    parse_json_object,
    safe_filename,
    upload_media_sequence,
)
from tests.conftest import install_tensor_shim


def test_catalog_cache_round_trip(tmp_path):
    path = tmp_path / "catalog.json"
    items = [{"model_id": "image/a", "category": "image", "service_type": "generate"}]
    catalog._write_cache(path, items)
    assert catalog._read_cache(path, 60) == items
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["fetched_at"] <= time.time()


def test_catalog_cache_isolates_by_base_url(tmp_path):
    p1 = catalog.cache_path_for_base_url("https://api.poyo.ai", base_dir=tmp_path)
    p2 = catalog.cache_path_for_base_url("https://staging.poyo.ai/", base_dir=tmp_path)
    p3 = catalog.cache_path_for_base_url("https://api.poyo.ai/", base_dir=tmp_path)
    assert p1 != p2
    assert p1 == p3


def test_model_options_filter_and_preserve_primary_default_and_manual_option(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "get_catalog",
        lambda: [
            {"model_id": "image/b", "category": "image", "service_type": "generate"},
            {"model_id": "aaa-text2img", "category": "text2img", "service_type": "generate"},
            {"model_id": "aaa-img2img", "category": "img2img", "service_type": "generate"},
            {"model_id": "aaa-tool", "category": "image_tools", "service_type": "generate"},
            {"model_id": "chat/a", "category": "text", "service_type": "chat"},
            {"model_id": "image/a", "category": "image", "service_type": "generate"},
            {"model_id": "vid/main", "category": "video", "service_type": "generate"},
            {"model_id": "aaa-img2vid", "category": "img2vid", "service_type": "generate"},
            {"model_id": "vid2vid-only", "category": "video2video", "service_type": "generate"},
            {"model_id": "aud/main", "category": "audio", "service_type": "generate"},
            {"model_id": "suno-lyrics", "category": "text2audio", "service_type": "generate"},
            {"model_id": "suno-stems", "category": "audio2audio", "service_type": "generate"},
        ],
    )
    # Primary "image" category stays sorted first so v0.1.0 default ("image/a") never shifts.
    assert catalog.model_options("image") == [
        "image/a",
        "image/b",
        "aaa-img2img",
        "aaa-text2img",
        "aaa-tool",
        catalog.MANUAL_MODEL_OPTION,
    ]
    # Video merges img2vid/text2vid after primary "video", excluding video2video.
    assert catalog.model_options("video") == [
        "vid/main",
        "aaa-img2vid",
        catalog.MANUAL_MODEL_OPTION,
    ]
    # Audio intentionally excludes text2audio/audio2audio.
    assert catalog.model_options("audio") == [
        "aud/main",
        catalog.MANUAL_MODEL_OPTION,
    ]
    assert catalog.model_options(service_type="chat") == [
        "chat/a",
        catalog.MANUAL_MODEL_OPTION,
    ]


def test_catalog_offline_falls_back_to_stale_cache_then_bundled_snapshot(tmp_path, monkeypatch):
    cache_file = tmp_path / "cache.json"
    # 1. Stale cache exists, live fetch fails -> returns stale cache.
    cache_file.write_text(
        json.dumps(
            {
                "fetched_at": 1.0,
                "items": [
                    {"model_id": "stale/model", "category": "image", "service_type": "generate"}
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        catalog, "_fetch_live_catalog", lambda *_a, **_k: (_ for _ in ()).throw(OSError("offline"))
    )
    items = catalog.get_catalog(cache_path=cache_file, max_age=60)
    assert items == [{"model_id": "stale/model", "category": "image", "service_type": "generate"}]

    # 2. No cache exists, live fetch fails -> returns bundled catalog_snapshot.json.
    missing_cache = tmp_path / "missing.json"
    bundled = catalog.get_catalog(cache_path=missing_cache, max_age=60)
    bundled_ids = {item["model_id"] for item in bundled}
    assert "nano-banana-3" in bundled_ids
    assert "gpt-image-2.6-sunburst" in bundled_ids
    assert "gpt-image-2.6-flare" in bundled_ids
    assert "bria-rmbg-3.0" in bundled_ids


def test_catalog_anonymous_fetch_when_no_api_key(monkeypatch):
    called = []
    monkeypatch.setattr(
        catalog,
        "load_config",
        lambda: (_ for _ in ()).throw(RuntimeError("PoYo API key is not configured")),
    )
    monkeypatch.setattr(
        catalog.PoYoClient,
        "list_public_models",
        classmethod(
            lambda cls, **kwargs: (
                called.append(kwargs),
                [{"model_id": "public/model", "category": "image", "service_type": "generate"}],
            )[1]
        ),
    )
    items = catalog._fetch_live_catalog("https://api.poyo.ai")
    assert len(called) == 1
    assert called[0]["retries"] == 1
    assert items[0]["model_id"] == "public/model"


def test_manual_model_override():
    assert (
        catalog.resolve_model(catalog.MANUAL_MODEL_OPTION, "vendor/new-model")
        == "vendor/new-model"
    )
    with pytest.raises(ValueError, match="model ID"):
        catalog.resolve_model(catalog.MANUAL_MODEL_OPTION)


def test_media_helpers_keep_response_untouched():
    response = {"files": [{"file_url": "https://cdn.example/result.png"}]}
    assert first_file_url(response) == "https://cdn.example/result.png"
    assert extract_file_urls(response, file_type="image") == ["https://cdn.example/result.png"]
    assert response == {"files": [{"file_url": "https://cdn.example/result.png"}]}
    assert parse_json_object('{"prompt":"hi"}') == {"prompt": "hi"}
    assert safe_filename("https://cdn.example/a%20b.mp4", "my result.mp4") == "my_result.mp4"


def test_json_input_must_be_an_object():
    with pytest.raises(ValueError, match="object"):
        parse_json_object("[]")


def _encode_pil(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_bytes_to_image_and_mask_and_rgba_all_alpha_modes_and_roundtrip(monkeypatch):
    install_tensor_shim(monkeypatch)

    # 1. RGBA PNG with opaque, semi-transparent, and fully transparent pixels.
    rgba_src = Image.new("RGBA", (3, 2))
    rgba_src.putdata(
        [
            (255, 0, 0, 255),
            (0, 255, 0, 128),
            (0, 0, 255, 0),
            (10, 20, 30, 255),
            (40, 50, 60, 64),
            (70, 80, 90, 0),
        ]
    )
    rgb, mask, rgba = bytes_to_image_and_mask_and_rgba(_encode_pil(rgba_src, "PNG"))
    rgb_np, mask_np, rgba_np = rgb.numpy(), mask.numpy(), rgba.numpy()
    assert rgb_np.shape == (1, 2, 3, 3)
    assert mask_np.shape == (1, 2, 3)
    assert rgba_np.shape == (1, 2, 3, 4)
    # ComfyUI JoinImageWithAlpha convention: alpha = 1.0 - mask
    np.testing.assert_allclose(1.0 - mask_np, rgba_np[..., 3], atol=1e-6)
    assert mask_np[0, 0, 0] == pytest.approx(0.0, abs=1 / 255)
    assert mask_np[0, 0, 1] == pytest.approx(1.0 - 128 / 255, abs=1 / 255)
    assert mask_np[0, 0, 2] == pytest.approx(1.0, abs=1 / 255)

    # Simulate SaveImage RGBA write + reload round-trip (alpha error <= 1/255).
    saved_uint8 = (np.clip(rgba_np[0], 0.0, 1.0) * 255.0).round().astype(np.uint8)
    reloaded = np.asarray(Image.open(io.BytesIO(_encode_pil(Image.fromarray(saved_uint8, "RGBA")))))
    np.testing.assert_allclose(reloaded[..., 3] / 255.0, rgba_np[0, ..., 3], atol=1 / 255)

    # 2. LA grayscale + alpha PNG.
    la_src = Image.new("LA", (2, 1))
    la_src.putdata([(200, 255), (100, 0)])
    _rgb_la, mask_la, rgba_la = bytes_to_image_and_mask_and_rgba(_encode_pil(la_src, "PNG"))
    assert mask_la.numpy()[0, 0, 0] == pytest.approx(0.0, abs=1 / 255)
    assert mask_la.numpy()[0, 0, 1] == pytest.approx(1.0, abs=1 / 255)
    assert rgba_la.numpy().shape == (1, 1, 2, 4)

    # 3. Palette mode "P" PNG with transparency index.
    p_src = Image.new("P", (2, 1))
    p_src.putpalette([255, 0, 0, 0, 255, 0] + [0] * (256 * 3 - 6))
    p_src.putdata([0, 1])
    p_bytes = _encode_pil(p_src, "PNG", transparency=1)
    _rgb_p, mask_p, rgba_p = bytes_to_image_and_mask_and_rgba(p_bytes)
    assert mask_p.numpy()[0, 0, 0] == pytest.approx(0.0, abs=1 / 255)
    assert mask_p.numpy()[0, 0, 1] == pytest.approx(1.0, abs=1 / 255)
    assert rgba_p.numpy()[0, 0, 1, 3] == pytest.approx(0.0, abs=1 / 255)

    # 4. EXIF-rotated (Orientation=6 -> 90 deg CW transpose: 4x2 becomes 2x4) transparent PNG.
    rot_src = Image.new("RGBA", (4, 2), (255, 0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    rot_bytes = _encode_pil(rot_src, "PNG", exif=exif)
    rgb_r, mask_r, rgba_r = bytes_to_image_and_mask_and_rgba(rot_bytes)
    assert rgb_r.numpy().shape == (1, 4, 2, 3)
    assert mask_r.numpy().shape == (1, 4, 2)
    assert rgba_r.numpy().shape == (1, 4, 2, 4)
    assert mask_r.numpy()[0, 0, 0] == pytest.approx(1.0, abs=1 / 255)

    # 5. Opaque JPEG -> mask all zeros, rgba alpha all ones.
    jpg_src = Image.new("RGB", (4, 3), (120, 140, 160))
    rgb_j, mask_j, rgba_j = bytes_to_image_and_mask_and_rgba(_encode_pil(jpg_src, "JPEG"))
    assert rgb_j.numpy().shape == (1, 3, 4, 3)
    assert np.all(mask_j.numpy() == 0.0)
    assert np.all(rgba_j.numpy()[..., 3] == 1.0)


def test_bytes_to_image_rejects_oversized_dimensions(monkeypatch):
    install_tensor_shim(monkeypatch)
    img = Image.new("RGB", (20, 20), (0, 0, 0))
    with pytest.raises(PoYoError, match="safety limit"):
        bytes_to_image_and_mask_and_rgba(_encode_pil(img, "PNG"), max_pixels=100)


def test_bytes_list_to_image_batch_equal_mixed_padding_and_oom_guard(monkeypatch):
    install_tensor_shim(monkeypatch)
    img_a = _encode_pil(Image.new("RGBA", (6, 4), (255, 0, 0, 255)), "PNG")
    img_b = _encode_pil(Image.new("RGBA", (6, 4), (0, 255, 0, 128)), "PNG")
    rgb, mask, rgba = bytes_list_to_image_batch([img_a, img_b])
    assert rgb.numpy().shape == (2, 4, 6, 3)
    assert mask.numpy().shape == (2, 4, 6)
    assert rgba.numpy().shape == (2, 4, 6, 4)

    # Mixed dimensions center-pad smaller frame with transparent alpha instead of stretching.
    img_tall = _encode_pil(Image.new("RGB", (4, 8), (0, 0, 255)), "PNG")
    rgb_m, mask_m, rgba_m = bytes_list_to_image_batch([img_a, img_tall])
    assert rgb_m.numpy().shape == (2, 8, 6, 3)
    assert mask_m.numpy().shape == (2, 8, 6)
    assert rgba_m.numpy().shape == (2, 8, 6, 4)
    # Frame 0 (4x6) padded vertically at top/bottom -> top row transparent (mask=1.0, alpha=0.0).
    assert mask_m.numpy()[0, 0, 0] == pytest.approx(1.0)
    assert rgba_m.numpy()[0, 0, 0, 3] == pytest.approx(0.0)
    # Center pixel of Frame 0 stays opaque red.
    assert rgba_m.numpy()[0, 4, 3, 0] == pytest.approx(1.0)
    assert rgba_m.numpy()[0, 4, 3, 3] == pytest.approx(1.0)

    # Cumulative batch pixel cap blocks OOM before decoding.
    with pytest.raises(PoYoError, match="Batch total decoded pixels"):
        bytes_list_to_image_batch([img_a, img_b], max_total_pixels=40)


def test_mask_tensor_to_binary_png_encoding_and_guards():
    mask = np.zeros((4, 6), dtype=np.float32)
    mask[0:2, 0:3] = 0.75
    mask[2, 0] = 0.49
    png = mask_tensor_to_binary_png(mask, expected_hw=(4, 6), invert=False)
    decoded = Image.open(io.BytesIO(png))
    assert decoded.mode == "L"
    assert decoded.size == (6, 4)
    arr = np.asarray(decoded)
    assert set(np.unique(arr)).issubset({0, 255})
    assert arr[0, 0] == 255
    assert arr[2, 0] == 0

    inv_png = mask_tensor_to_binary_png(mask, expected_hw=(4, 6), invert=True)
    inv_arr = np.asarray(Image.open(io.BytesIO(inv_png)))
    assert inv_arr[0, 0] == 0
    assert inv_arr[2, 0] == 255

    # Reject LoadImage 64x64 all-zero dummy mask.
    dummy_64 = np.zeros((1, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="64x64 placeholder"):
        mask_tensor_to_binary_png(dummy_64, expected_hw=(128, 128))

    # Reject dimension mismatch.
    wrong_size = np.ones((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="must match"):
        mask_tensor_to_binary_png(wrong_size, expected_hw=(4, 6))

    # Reject empty selection.
    empty = np.zeros((4, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="completely empty"):
        mask_tensor_to_binary_png(empty, expected_hw=(4, 6))


def test_collect_reference_images_flattens_ports_lists_and_batches_in_order():
    batch = np.stack(
        [np.full((4, 4, 3), 0.1, dtype=np.float32), np.full((4, 4, 3), 0.2, dtype=np.float32)]
    )
    heterogeneous_list = [
        np.full((1, 6, 8, 3), 0.3, dtype=np.float32),
        np.full((1, 10, 5, 4), 0.4, dtype=np.float32),
    ]
    single = np.full((1, 3, 3, 3), 0.5, dtype=np.float32)

    frames = collect_reference_images(batch, heterogeneous_list, None, single, max_count=14)
    assert len(frames) == 5
    assert [round(float(f[0, 0, 0]), 1) for f in frames] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert frames[3].shape == (10, 5, 4)

    # Preserve RGBA when encoding 4-channel frame.
    png_bytes, hw = image_frame_to_png(frames[3])
    assert hw == (10, 5)
    assert Image.open(io.BytesIO(png_bytes)).mode == "RGBA"

    # Reject overflow cleanly before encoding.
    with pytest.raises(ValueError, match="Too many reference images"):
        collect_reference_images(batch, heterogeneous_list, single, max_count=4)


def test_upload_media_sequence_pacing_and_429_retry_preserves_order(monkeypatch):
    fake_time = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        fake_time[0] += seconds

    monkeypatch.setattr(media.asyncio, "sleep", fake_sleep)
    limiter = UploadRateLimiter(limit=10, window_seconds=60.0, clock=lambda: fake_time[0])

    attempts: dict[str, int] = {}

    class StubClient:
        def upload_bytes(self, content, *, file_name, content_type=None, retries=1):
            assert retries == 1
            attempts[file_name] = attempts.get(file_name, 0) + 1
            if file_name == "img-3.png" and attempts[file_name] == 1:
                raise PoYoError("rate limited", status_code=429, retry_after=7.0)
            return {"file_url": f"https://cdn.example/{file_name}"}

    items = [(b"data", f"img-{i}.png", "image/png") for i in range(1, 13)]
    urls = asyncio.run(upload_media_sequence(StubClient(), items, limiter=limiter))

    assert urls == [f"https://cdn.example/img-{i}.png" for i in range(1, 13)]
    assert attempts["img-3.png"] == 2
    assert 7.0 in sleeps
    # 12 uploads with 10/60s window + 1 retry = 13 requests -> limiter must have paced > 0s.
    assert any(s > 10.0 for s in sleeps)
