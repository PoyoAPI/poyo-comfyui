from __future__ import annotations

import asyncio
import io
import json
import re
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .client import PoYoClient, PoYoError

MAX_DECODE_PIXELS = 80_000_000
MAX_BATCH_DECODE_PIXELS = 160_000_000
UPLOAD_RATE_LIMIT_COUNT = 10
UPLOAD_RATE_LIMIT_WINDOW_SECONDS = 60.0
MAX_UPLOAD_RETRY_AFTER_SECONDS = 65.0
MAX_UPLOAD_RETRIES = 3


def parse_json_object(value: str, field_name: str = "JSON") -> dict[str, Any]:
    if not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must be a JSON object.")
    return parsed


def first_file_url(value: object) -> str:
    """Find the first public media URL without changing the API response shape."""
    if isinstance(value, dict):
        for key in ("file_url", "image_url", "video_url", "audio_url", "download_url", "url"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                return candidate
        for key in ("files", "output", "data", "images", "videos", "audios"):
            candidate = first_file_url(value.get(key))
            if candidate:
                return candidate
    elif isinstance(value, list):
        for item in value:
            candidate = first_file_url(item)
            if candidate:
                return candidate
    return ""


def extract_file_urls(value: object, *, file_type: str = "") -> list[str]:
    """Extract ordered result URLs from PoYo status payloads (`files[]` first)."""
    urls: list[str] = []
    if isinstance(value, dict):
        files = value.get("files")
        if isinstance(files, list):
            for entry in files:
                if not isinstance(entry, dict):
                    continue
                entry_type = str(entry.get("file_type") or "").lower()
                if file_type and entry_type and not entry_type.startswith(file_type.lower()):
                    continue
                url = entry.get("file_url") or entry.get("url")
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    urls.append(url)
    if urls:
        return urls
    fallback = first_file_url(value)
    return [fallback] if fallback else []


def image_tensor_to_png(image: Any) -> bytes:
    """Legacy v0.1.0 helper: encode first frame of IMAGE tensor as PNG."""
    import numpy as np
    from PIL import Image

    tensor = image[0] if len(image.shape) == 4 else image
    array = tensor.detach().cpu().numpy()
    array = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


def bytes_to_image_tensor(content: bytes) -> Any:
    """Legacy v0.1.0 helper: decode image bytes to RGB [1, H, W, 3] tensor."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)[None,]


def _to_numpy(tensor: Any) -> Any:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    import numpy as np

    return np.asarray(tensor)


def _tensor_from_numpy(array: Any) -> Any:
    import torch

    return torch.from_numpy(array)


def _has_alpha_or_transparency(source: Any) -> bool:
    if source.mode in ("RGBA", "LA", "PA"):
        return True
    if "transparency" in getattr(source, "info", {}):
        return True
    return False


def _decode_image_arrays(
    content: bytes,
    *,
    max_pixels: int = MAX_DECODE_PIXELS,
) -> tuple[Any, Any, Any]:
    """Decode single image bytes into (rgb [H,W,3], mask [H,W], rgba [H,W,4]) float32 arrays."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(content)) as source:
        width, height = source.size
        if width <= 0 or height <= 0:
            raise PoYoError("Decoded image has invalid dimensions.")
        if width * height > max_pixels:
            raise PoYoError(
                f"Decoded image ({width}x{height} = {width * height} px) exceeds safety limit "
                f"of {max_pixels} pixels."
            )
        has_alpha = _has_alpha_or_transparency(source)
        transparency = source.info.get("transparency")
        oriented = ImageOps.exif_transpose(source)
        if has_alpha:
            if (
                transparency is not None
                and "transparency" not in oriented.info
                and oriented.mode == source.mode
            ):
                oriented.info["transparency"] = transparency
            rgba_img = oriented.convert("RGBA")
            rgba_arr = np.asarray(rgba_img, dtype=np.float32) / 255.0
            rgb_arr = np.ascontiguousarray(rgba_arr[:, :, :3])
            alpha_arr = rgba_arr[:, :, 3]
            mask_arr = np.ascontiguousarray(1.0 - alpha_arr)
        else:
            rgb_img = oriented.convert("RGB")
            rgb_arr = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.float32) / 255.0)
            h, w, _ = rgb_arr.shape
            ones = np.ones((h, w, 1), dtype=np.float32)
            rgba_arr = np.ascontiguousarray(np.concatenate((rgb_arr, ones), axis=-1))
            mask_arr = np.zeros((h, w), dtype=np.float32)
    return rgb_arr, mask_arr, rgba_arr


def bytes_to_image_and_mask_and_rgba(
    content: bytes,
    *,
    max_pixels: int = MAX_DECODE_PIXELS,
) -> tuple[Any, Any, Any]:
    """Decode image bytes into ComfyUI (rgb_image, mask, rgba_image) tensors.

    - rgb_image:  [1, H, W, 3] float32 in [0, 1]
    - mask:       [1, H, W]    float32 in [0, 1], ComfyUI convention M = 1.0 - alpha
                  (transparent = 1.0, opaque = 0.0; matches LoadImage / JoinImageWithAlpha)
    - rgba_image: [1, H, W, 4] float32 in [0, 1] (alpha preserved for direct SaveImage/PreviewImage)
    """
    rgb_arr, mask_arr, rgba_arr = _decode_image_arrays(content, max_pixels=max_pixels)
    rgb_tensor = _tensor_from_numpy(rgb_arr)[None,]
    mask_tensor = _tensor_from_numpy(mask_arr)[None,]
    rgba_tensor = _tensor_from_numpy(rgba_arr)[None,]
    return rgb_tensor, mask_tensor, rgba_tensor


def bytes_list_to_image_batch(
    contents: list[bytes],
    *,
    max_single_pixels: int = MAX_DECODE_PIXELS,
    max_total_pixels: int = MAX_BATCH_DECODE_PIXELS,
) -> tuple[Any, Any, Any]:
    """Decode 1..N images into stacked ComfyUI (rgb [N,H,W,3], mask [N,H,W], rgba [N,H,W,4]).

    Validates cumulative decoded pixels before allocating tensors to prevent OOM.
    If frames have mixed dimensions (e.g., sequential series), center-pads smaller frames
    with transparent alpha rather than distorting aspect ratios.
    """
    import numpy as np
    from PIL import Image

    if not contents:
        raise PoYoError("No image files returned to decode.")

    total_pixels = 0
    for idx, raw in enumerate(contents, start=1):
        with Image.open(io.BytesIO(raw)) as probe:
            w, h = probe.size
            if w <= 0 or h <= 0:
                raise PoYoError(f"Decoded image #{idx} has invalid dimensions.")
            px = w * h
            if px > max_single_pixels:
                raise PoYoError(
                    f"Decoded image #{idx} ({w}x{h} = {px} px) exceeds per-image safety limit "
                    f"of {max_single_pixels} pixels."
                )
            total_pixels += px
            if total_pixels > max_total_pixels:
                raise PoYoError(
                    f"Batch total decoded pixels ({total_pixels} px across {len(contents)} images) "
                    f"exceeds safety limit of {max_total_pixels} pixels. Lower 'n' or resolution."
                )

    decoded = [_decode_image_arrays(raw, max_pixels=max_single_pixels) for raw in contents]
    max_h = max(arr[0].shape[0] for arr in decoded)
    max_w = max(arr[0].shape[1] for arr in decoded)
    if len(decoded) * max_h * max_w > max_total_pixels:
        raise PoYoError(
            f"Padded batch size ({len(decoded)}x{max_w}x{max_h}) exceeds safety limit "
            f"of {max_total_pixels} pixels."
        )

    rgb_list: list[Any] = []
    mask_list: list[Any] = []
    rgba_list: list[Any] = []
    for rgb_arr, mask_arr, rgba_arr in decoded:
        h, w = rgb_arr.shape[:2]
        if (h, w) == (max_h, max_w):
            rgb_list.append(rgb_arr)
            mask_list.append(mask_arr)
            rgba_list.append(rgba_arr)
        else:
            pad_rgb = np.zeros((max_h, max_w, 3), dtype=np.float32)
            pad_mask = np.ones((max_h, max_w), dtype=np.float32)
            pad_rgba = np.zeros((max_h, max_w, 4), dtype=np.float32)
            y0 = (max_h - h) // 2
            x0 = (max_w - w) // 2
            pad_rgb[y0 : y0 + h, x0 : x0 + w] = rgb_arr
            pad_mask[y0 : y0 + h, x0 : x0 + w] = mask_arr
            pad_rgba[y0 : y0 + h, x0 : x0 + w] = rgba_arr
            rgb_list.append(pad_rgb)
            mask_list.append(pad_mask)
            rgba_list.append(pad_rgba)

    rgb_batch = np.ascontiguousarray(np.stack(rgb_list, axis=0))
    mask_batch = np.ascontiguousarray(np.stack(mask_list, axis=0))
    rgba_batch = np.ascontiguousarray(np.stack(rgba_list, axis=0))
    return (
        _tensor_from_numpy(rgb_batch),
        _tensor_from_numpy(mask_batch),
        _tensor_from_numpy(rgba_batch),
    )


def create_comfy_video_output(local_path: str) -> Any:
    """Wrap a saved local video file in ComfyUI V3's native VideoFromFile object."""
    from comfy_api.v0_0_2 import InputImpl

    return InputImpl.VideoFromFile(local_path)


def collect_reference_images(*port_inputs: Any, max_count: int) -> list[Any]:
    """Flatten reference images across ports, ComfyUI lists, and BHWC batches in order.

    Order: port_1..port_N -> list element order -> batch index order.
    Raises ValueError before encoding/uploading if total count exceeds max_count.
    """
    frames: list[Any] = []
    for port_val in port_inputs:
        if port_val is None:
            continue
        items = port_val if isinstance(port_val, (list, tuple)) else [port_val]
        for item in items:
            if item is None:
                continue
            arr = _to_numpy(item)
            if arr.ndim == 4:
                for batch_idx in range(arr.shape[0]):
                    frames.append(arr[batch_idx])
            elif arr.ndim == 3:
                frames.append(arr)
            else:
                raise ValueError(
                    f"Expected IMAGE tensor with 3 or 4 dimensions, got shape {arr.shape}."
                )
    if len(frames) > max_count:
        raise ValueError(
            f"Too many reference images: received {len(frames)}, maximum allowed is {max_count}. "
            "Reduce connected images rather than truncating silently."
        )
    return frames


def image_frame_to_png(frame: Any) -> tuple[bytes, tuple[int, int]]:
    """Encode a single [H, W, C] float frame (RGB or RGBA) as lossless PNG.

    Returns (png_bytes, (height, width)).
    """
    import numpy as np
    from PIL import Image

    arr = _to_numpy(frame)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected single image frame, got batch of {arr.shape[0]}.")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported image frame shape {arr.shape}; expected [H, W, 3|4].")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    uint8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    output = io.BytesIO()
    Image.fromarray(uint8, mode=mode).save(output, format="PNG")
    return output.getvalue(), (height, width)


def mask_tensor_to_binary_png(
    mask: Any,
    *,
    expected_hw: tuple[int, int],
    invert: bool = False,
) -> bytes:
    """Encode a ComfyUI MASK tensor to a lossless binary black-and-white PNG.

    Convention (Nano Banana 3): white (255) = editable region, black (0) = preserved region.
    Input ComfyUI MASK uses M >= 0.5 as selected region (unless invert=True).
    """
    import numpy as np
    from PIL import Image

    arr = _to_numpy(mask)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(
                f"Mask input must contain exactly 1 mask, got batch of {arr.shape[0]}."
            )
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected MASK tensor with 2 or 3 dimensions, got shape {arr.shape}.")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    # Guard against ComfyUI LoadImage's 64x64 all-zero dummy mask for opaque images.
    if (height, width) == (64, 64) and expected_hw != (64, 64) and not np.any(arr > 0):
        raise ValueError(
            "Connected mask appears to be an empty 64x64 placeholder (typical from LoadImage on "
            "an image without alpha). Paint a mask in MaskEditor or disconnect the mask input."
        )
    if (height, width) != expected_hw:
        exp_h, exp_w = expected_hw
        raise ValueError(
            f"Mask dimensions ({width}x{height}) must match the first reference image "
            f"({exp_w}x{exp_h}). Resize the mask before connecting."
        )

    selected = arr >= 0.5
    if invert:
        selected = ~selected
    if not bool(np.any(selected)):
        raise ValueError(
            "Mask selection is completely empty (no editable pixels). "
            "Paint a non-empty edit area or toggle invert_mask."
        )

    uint8 = np.where(selected, np.uint8(255), np.uint8(0))
    output = io.BytesIO()
    Image.fromarray(uint8, mode="L").save(output, format="PNG")
    return output.getvalue()


class UploadRateLimiter:
    """Client-side sliding-window pacer for PoYo's 10 uploads / 60s user rate limit."""

    def __init__(
        self,
        *,
        limit: int = UPLOAD_RATE_LIMIT_COUNT,
        window_seconds: float = UPLOAD_RATE_LIMIT_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = max(1, limit)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._timestamps: deque[float] = deque()

    def wait_seconds(self) -> float:
        now = self._clock()
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) < self.limit:
            return 0.0
        return max(0.0, self._timestamps[0] + self.window_seconds - now + 0.1)

    def record(self) -> None:
        now = self._clock()
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        self._timestamps.append(now)


_SHARED_UPLOAD_LIMITER = UploadRateLimiter()


async def _cancellable_sleep(
    seconds: float,
    check_interrupted: Callable[[], None] | None,
) -> None:
    if seconds <= 0:
        return
    if check_interrupted is None:
        await asyncio.sleep(seconds)
        return
    remaining = seconds
    while remaining > 0:
        check_interrupted()
        step = min(0.5, remaining)
        await asyncio.sleep(step)
        remaining -= step


async def upload_media_sequence(
    client: PoYoClient,
    items: list[tuple[bytes, str, str]],
    *,
    limiter: UploadRateLimiter | None = None,
    on_progress: Callable[[int, int, str], Any] | None = None,
    check_interrupted: Callable[[], None] | None = None,
) -> list[str]:
    """Upload PNG/media payloads sequentially with rate-limit pacing and 429 retry.

    Preserves exact input order. Aborts immediately if any upload fails so no paid
    generation request is submitted with partial inputs.
    """
    active_limiter = limiter or _SHARED_UPLOAD_LIMITER
    total = len(items)
    urls: list[str] = []

    for index, (content, file_name, content_type) in enumerate(items, start=1):
        if check_interrupted:
            check_interrupted()
        if on_progress:
            maybe = on_progress(index, total, file_name)
            if hasattr(maybe, "__await__"):
                await maybe

        uploaded_url = ""
        for attempt in range(MAX_UPLOAD_RETRIES):
            wait_sec = active_limiter.wait_seconds()
            if wait_sec > 0:
                await _cancellable_sleep(wait_sec, check_interrupted)
            if check_interrupted:
                check_interrupted()
            try:
                active_limiter.record()
                response = await asyncio.to_thread(
                    client.upload_bytes,
                    content,
                    file_name=file_name,
                    content_type=content_type,
                    retries=1,
                )
                uploaded_url = first_file_url(response)
                if not uploaded_url:
                    raise PoYoError(f"PoYo upload response for {file_name} had no file URL.")
                break
            except PoYoError as exc:
                is_retryable = exc.status_code == 429 or (
                    exc.status_code is not None and exc.status_code >= 500
                )
                if attempt + 1 >= MAX_UPLOAD_RETRIES or not is_retryable:
                    raise
                delay = (
                    min(float(exc.retry_after), MAX_UPLOAD_RETRY_AFTER_SECONDS)
                    if exc.retry_after is not None
                    else float(2**attempt)
                )
                await _cancellable_sleep(delay, check_interrupted)

        urls.append(uploaded_url)

    return urls


def audio_to_wav(audio: dict[str, Any]) -> bytes:
    import numpy as np

    waveform = audio.get("waveform")
    sample_rate = int(audio.get("sample_rate") or 44100)
    if waveform is None:
        raise ValueError("ComfyUI AUDIO input has no waveform.")
    samples = waveform[0].detach().cpu().float().clamp(-1.0, 1.0).numpy()
    if samples.ndim == 1:
        samples = samples[None, :]
    pcm = (samples.T * 32767.0).round().astype(np.int16)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(samples.shape[0])
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()


def bytes_to_audio(content: bytes) -> dict[str, Any]:
    import av
    import numpy as np
    import torch

    with av.open(io.BytesIO(content)) as container:
        stream = next((stream for stream in container.streams if stream.type == "audio"), None)
        if stream is None:
            raise ValueError("The PoYo result does not contain an audio stream.")
        frames = []
        sample_rate = int(stream.codec_context.sample_rate or stream.rate or 44100)
        for frame in container.decode(stream):
            array = frame.to_ndarray()
            if array.ndim == 1:
                array = array[None, :]
            if np.issubdtype(array.dtype, np.integer):
                scale = max(abs(np.iinfo(array.dtype).min), np.iinfo(array.dtype).max)
                array = array.astype(np.float32) / float(scale)
            else:
                array = array.astype(np.float32)
            frames.append(array)
            sample_rate = int(frame.sample_rate or sample_rate)
    if not frames:
        raise ValueError("The PoYo audio result is empty.")
    waveform = torch.from_numpy(np.concatenate(frames, axis=1)).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": sample_rate}


def safe_filename(url: str, requested: str = "") -> str:
    name = requested.strip() or Path(urlparse(url).path).name or "poyo-result.bin"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name[:180] or "poyo-result.bin"


def save_to_comfy_output(content: bytes, url: str, filename: str = "") -> str:
    import folder_paths

    output_directory = Path(folder_paths.get_output_directory()) / "poyo"
    output_directory.mkdir(parents=True, exist_ok=True)
    path = output_directory / safe_filename(url, filename)
    if path.exists():
        stem, suffix = path.stem, path.suffix
        index = 2
        while path.exists():
            path = output_directory / f"{stem}-{index}{suffix}"
            index += 1
    path.write_bytes(content)
    return str(path)
