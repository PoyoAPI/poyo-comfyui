from __future__ import annotations

import io
import json
import re
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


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


def image_tensor_to_png(image: Any) -> bytes:
    import numpy as np
    from PIL import Image

    tensor = image[0] if len(image.shape) == 4 else image
    array = tensor.detach().cpu().numpy()
    array = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


def bytes_to_image_tensor(content: bytes) -> Any:
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)[None,]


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
