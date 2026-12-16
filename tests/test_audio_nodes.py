from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from poyo_nodes import audio_specs
from poyo_nodes import client as client_mod
from poyo_nodes.client import PoYoError
from poyo_nodes.config import PoYoConfig
from tests.conftest import FakeTensor, install_fake_comfy_api, install_tensor_shim


def _fake_audio_dict(sample_rate: int = 24000, samples: int = 120) -> dict[str, Any]:
    return {
        "waveform": FakeTensor(np.zeros((1, 1, samples), dtype=np.float32)),
        "sample_rate": sample_rate,
    }


def _load_audio_nodes(monkeypatch: pytest.MonkeyPatch):
    install_fake_comfy_api(monkeypatch)
    install_tensor_shim(monkeypatch)
    sys.modules.pop("poyo_nodes.audio_nodes", None)
    return importlib.import_module("poyo_nodes.audio_nodes")


class StubAudioClient:
    def __init__(
        self,
        *,
        files: list[dict[str, Any]] | None = None,
        download_bytes_by_url: dict[str, bytes] | None = None,
        download_error: Exception | None = None,
        wait_error: Exception | None = None,
        task_id: str = "task-audio-42",
    ) -> None:
        self.config = PoYoConfig("sk-audio-secret-9999", "https://api.example")
        self.submissions: list[tuple[str, dict[str, Any]]] = []
        self.downloads: list[str] = []
        self._files = (
            [{"file_url": "https://cdn.example/out.mp3", "file_type": "audio"}]
            if files is None
            else files
        )
        self._download_bytes_by_url = download_bytes_by_url or {}
        self._download_error = download_error
        self._wait_error = wait_error
        self._task_id = task_id

    def submit(self, model: str, input_data: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        self.submissions.append((model, dict(input_data)))
        return {"task_id": self._task_id, "status": "not_started"}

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
            maybe = on_status({"task_id": task_id, "status": "running", "progress": 55}, 2.0)
            if hasattr(maybe, "__await__"):
                await maybe
        if self._wait_error is not None:
            raise self._wait_error
        return {
            "task_id": task_id,
            "status": "finished",
            "email": "private-audio@example.com",
            "api_key": "sk-audio-secret-9999",
            "files": self._files,
        }

    def download(self, url: str, **_kwargs: Any) -> bytes:
        self.downloads.append(url)
        if self._download_error is not None:
            raise self._download_error
        return self._download_bytes_by_url.get(url, b"FAKE_AUDIO_BYTES")


def _wire_audio_env(
    monkeypatch: pytest.MonkeyPatch,
    an: Any,
    stub: StubAudioClient,
    tmp_path: Path,
    *,
    decode_fn: Any = None,
) -> Path:
    saved_dir = tmp_path / "poyo"
    monkeypatch.setattr(an, "PoYoClient", lambda: stub)

    def _fake_save(content: bytes, url: str, filename: str = "") -> str:
        saved_dir.mkdir(parents=True, exist_ok=True)
        name = filename.strip() or Path(url).name or "audio.bin"
        out_path = saved_dir / name
        out_path.write_bytes(content)
        return str(out_path)

    monkeypatch.setattr(an, "save_to_comfy_output", _fake_save)
    monkeypatch.setattr(
        an,
        "bytes_to_audio",
        decode_fn or (lambda _content: _fake_audio_dict()),
    )
    return saved_dir


def test_audio_node_schemas_match_v3_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    an = _load_audio_nodes(monkeypatch)
    expected_nodes = [
        ("PoYo_ElevenLabsTTS", "PoYo ElevenLabs TTS"),
        ("PoYo_ElevenLabsMusic", "PoYo ElevenLabs Music"),
        ("PoYo_MiniMaxMusic", "PoYo MiniMax Music 2.6"),
        ("PoYo_SeedTTS3", "PoYo Seed TTS 3.0"),
        ("PoYo_GeminiTTS", "PoYo Gemini 3.8 TTS"),
    ]
    assert len(an.AUDIO_NODE_CLASSES) == 5

    expected_outputs = [
        ("audio", "AUDIO"),
        ("audio_url", "STRING"),
        ("local_path", "STRING"),
        ("task_id", "STRING"),
        ("response_json", "STRING"),
    ]
    for cls, (exp_id, exp_name) in zip(an.AUDIO_NODE_CLASSES, expected_nodes, strict=True):
        schema = cls.define_schema()
        assert schema.node_id == exp_id
        assert schema.display_name == exp_name
        assert schema.category == "PoYo AI/Audio"
        assert schema.is_api_node is False
        assert schema.is_output_node is False
        assert schema.not_idempotent is True
        assert schema.is_input_list is True
        assert "UNIQUE_ID" in schema.hidden
        assert len(schema.search_aliases) >= 5
        assert audio_specs.PRICING_SNAPSHOT_DATE in schema.description
        actual_outputs = [(o.kwargs.get("display_name"), o.io_type) for o in schema.outputs]
        assert actual_outputs == expected_outputs
        input_ids = [inp.args[0] for inp in schema.inputs]
        assert "extra_input_json" not in input_ids


def test_elevenlabs_tts_validation_variants_and_timestamps_filtering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    stub = StubAudioClient(
        files=[
            {"file_url": "https://cdn.example/timestamps.json", "file_type": "other"},
            {"file_url": "https://cdn.example/speech.opus", "file_type": "audio"},
        ],
        download_bytes_by_url={"https://cdn.example/speech.opus": b"OPUS_DATA"},
    )
    _wire_audio_env(monkeypatch, an, stub, tmp_path)

    bad_cases = [
        {"variant": ["v2"], "text": ["hello"]},
        {"variant": ["v4"], "text": ["   "]},
        {"variant": ["v4"], "text": ["a" * 5001]},
        {"variant": ["v4-turbo"], "text": ["a" * 5001]},
        {"variant": ["v3"], "text": ["a" * 5001]},
        {"variant": ["turbo-2.5"], "text": ["a" * 40001]},
        {"variant": ["v4"], "text": ["hi"], "stability": [1.5]},
        {"variant": ["v4"], "text": ["hi"], "stability": [True]},
        {"variant": ["v4"], "text": ["hi"], "similarity_boost": [-0.1]},
        {"variant": ["v3"], "text": ["hi"], "similarity_boost": [0.9]},  # v3 forbids similarity
        {"variant": ["v4"], "text": ["hi"], "speed": [1.1]},  # speed is turbo-2.5 only
        {"variant": ["v4-turbo"], "text": ["hi"], "speed": [0.9]},
        {"variant": ["v3"], "text": ["hi"], "speed": [1.05]},
        {"variant": ["turbo-2.5"], "text": ["hi"], "speed": [0.69]},
        {"variant": ["turbo-2.5"], "text": ["hi"], "speed": [1.21]},
        {"variant": ["v3"], "text": ["hi"], "output_format": ["pcm_24000"]},  # v4/v4-turbo only
        {"variant": ["turbo-2.5"], "text": ["hi"], "output_format": ["opus_48000_128"]},
        {"variant": ["v4"], "text": ["hi"], "output_format": ["wav_44100"]},
        {"variant": ["v4"], "text": ["hi"], "apply_text_normalization": ["strict"]},
        {"variant": ["v4"], "text": ["one", "two"]},  # multi-element scalar guard
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(an.PoYoElevenLabsTTS.execute(**kwargs))
    assert stub.submissions == []

    # 1. V4 with custom voice_override, timestamps=True, and non-default output_format.
    out = asyncio.run(
        an.PoYoElevenLabsTTS.execute(
            variant=["v4"],
            text=["  Hello from PoYo!  "],
            voice=["Rachel"],
            voice_override=["custom_voice_id_987"],
            stability=[0.6],
            similarity_boost=[0.85],
            speed=[1.0],
            output_format=["opus_48000_128"],
            language_code=["en"],
            apply_text_normalization=["on"],
            timestamps=[True],
        )
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "elevenlabs-v4-tts"
    assert payload == {
        "text": "Hello from PoYo!",
        "voice": "custom_voice_id_987",
        "stability": 0.6,
        "similarity_boost": 0.85,
        "output_format": "opus_48000_128",
        "apply_text_normalization": "on",
        "timestamps": True,
        "language_code": "en",
    }
    assert "speed" not in payload

    # Verify timestamps.json (file_type="other") was skipped in favor of audio file.
    audio_out, audio_url, local_path, task_id, resp_json = out.args
    assert audio_out["sample_rate"] == 24000
    assert audio_url == "https://cdn.example/speech.opus"
    assert Path(local_path).read_bytes() == b"OPUS_DATA"
    assert task_id == "task-audio-42"
    assert "private-audio@example.com" not in resp_json
    assert "sk-audio-secret-9999" not in resp_json
    assert out.kwargs["ui"][0] == "PreviewAudio"

    # 2. V4 Turbo omits blank language_code.
    asyncio.run(
        an.PoYoElevenLabsTTS.execute(
            variant=["v4-turbo"],
            text=["Fast speech"],
            language_code=["   "],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "elevenlabs-v4-turbo-tts"
    assert "language_code" not in p2
    assert p2["output_format"] == "mp3_44100_128"

    # 3. V3 omits output_format, similarity_boost, and speed.
    asyncio.run(an.PoYoElevenLabsTTS.execute(variant=["v3"], text=["Expressive line"]))
    m3, p3 = stub.submissions[-1]
    assert m3 == "elevenlabs-v3-tts"
    assert set(p3) == {"text", "voice", "stability", "apply_text_normalization", "timestamps"}

    # 4. Turbo 2.5 accepts >5000 chars and speed, omits output_format.
    long_text = "word " * 1200  # 6000 chars (> 5000, <= 40000)
    asyncio.run(
        an.PoYoElevenLabsTTS.execute(
            variant=["turbo-2.5"],
            text=[long_text],
            speed=[1.15],
            similarity_boost=[0.8],
        )
    )
    m4, p4 = stub.submissions[-1]
    assert m4 == "elevenlabs-tts-turbo-2-5"
    assert p4["speed"] == 1.15
    assert p4["similarity_boost"] == 0.8
    assert "output_format" not in p4


def test_elevenlabs_music_validation_prompt_to_text_and_fallback_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    stub = StubAudioClient(
        # Non-standard file_type exercises fallback to extract_file_urls(result).
        files=[{"file_url": "https://cdn.example/score.mp3", "file_type": "music"}],
        download_bytes_by_url={"https://cdn.example/score.mp3": b"MUSIC_MP3"},
    )
    _wire_audio_env(monkeypatch, an, stub, tmp_path)

    bad_cases = [
        {"prompt": ["   "]},
        {"prompt": ["a" * 4101]},
        {"prompt": ["synth wave"], "duration": [-1]},
        {"prompt": ["synth wave"], "duration": [2]},
        {"prompt": ["synth wave"], "duration": [601]},
        {"prompt": ["synth wave"], "duration": [True]},
        {"prompt": ["synth wave"], "duration": [float("inf")]},
        {"prompt": ["synth wave"], "output_format": ["flac_48000"]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(an.PoYoElevenLabsMusic.execute(**kwargs))
    assert stub.submissions == []

    # Explicit duration maps prompt -> text.
    out = asyncio.run(
        an.PoYoElevenLabsMusic.execute(
            prompt=["  Cinematic ambient synth score  "],
            duration=[45],
            is_instrumental=[True],
            output_format=["opus_48000_128"],
        )
    )
    model_id, payload = stub.submissions[-1]
    assert model_id == "elevenlabs-music"
    assert payload == {
        "text": "Cinematic ambient synth score",
        "duration": 45,
        "is_instrumental": True,
        "output_format": "opus_48000_128",
    }
    assert "prompt" not in payload
    assert out.args[1] == "https://cdn.example/score.mp3"

    # duration=0 omits duration so ElevenLabs chooses length automatically.
    asyncio.run(
        an.PoYoElevenLabsMusic.execute(
            prompt=["Upbeat pop jingle"],
            duration=[0],
            is_instrumental=[False],
        )
    )
    _m2, p2 = stub.submissions[-1]
    assert "duration" not in p2
    assert p2["text"] == "Upbeat pop jingle"


def test_minimax_music_validation_lyrics_rules_and_audio_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    stub = StubAudioClient()
    _wire_audio_env(monkeypatch, an, stub, tmp_path)

    bad_cases = [
        {"prompt": ["too short"], "is_instrumental": [True]},  # 9 chars (< 10)
        {"prompt": ["a" * 2001], "is_instrumental": [True]},
        {
            "prompt": ["City pop 80s synth groove"],
            "lyrics": ["   "],
            "is_instrumental": [False],
            "lyrics_optimizer": [False],
        },
        {
            "prompt": ["City pop 80s synth groove"],
            "lyrics": ["x" * 3501],
        },
        {
            "prompt": ["City pop 80s synth groove"],
            "is_instrumental": [True],
            "sample_rate": ["48000"],
        },
        {
            "prompt": ["City pop 80s synth groove"],
            "is_instrumental": [True],
            "bitrate": ["192000"],
        },
        {
            "prompt": ["City pop 80s synth groove"],
            "is_instrumental": [True],
            "audio_format": ["ogg"],
        },
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(an.PoYoMiniMaxMusic.execute(**kwargs))
    assert stub.submissions == []

    # 1. Vocal track with lyrics + custom audio_setting.
    asyncio.run(
        an.PoYoMiniMaxMusic.execute(
            prompt=["City pop, 80s retro, warm synth bass"],
            lyrics=["[Verse]\nNeon lights along the bay"],
            is_instrumental=[False],
            lyrics_optimizer=[False],
            sample_rate=["32000"],
            bitrate=["128000"],
            audio_format=["wav"],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "minimax-music-2.6"
    assert p1 == {
        "prompt": "City pop, 80s retro, warm synth bass",
        "lyrics": "[Verse]\nNeon lights along the bay",
        "is_instrumental": False,
        "lyrics_optimizer": False,
        "audio_setting": {
            "sample_rate": 32000,
            "bitrate": 128000,
            "format": "wav",
        },
    }

    # 2. Instrumental mode allows blank lyrics and omits lyrics field.
    asyncio.run(
        an.PoYoMiniMaxMusic.execute(
            prompt=["Minimal piano and soft strings at dawn"],
            lyrics=[""],
            is_instrumental=[True],
            lyrics_optimizer=[False],
        )
    )
    _m2, p2 = stub.submissions[-1]
    assert "lyrics" not in p2
    assert p2["is_instrumental"] is True

    # 3. lyrics_optimizer=True allows blank lyrics and omits lyrics field.
    asyncio.run(
        an.PoYoMiniMaxMusic.execute(
            prompt=["Cinematic pop ballad with piano intro"],
            lyrics=[""],
            is_instrumental=[False],
            lyrics_optimizer=[True],
        )
    )
    _m3, p3 = stub.submissions[-1]
    assert "lyrics" not in p3
    assert p3["lyrics_optimizer"] is True


def test_seed_tts_3_validation_and_dialect_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    stub = StubAudioClient()
    _wire_audio_env(monkeypatch, an, stub, tmp_path)

    bad_cases = [
        {"text": [""]},
        {"text": ["a" * 10001]},
        {"text": ["hi"], "voice": ["nonexistent_voice"]},
        {"text": ["hi"], "language_code": ["xx-unknown"]},
        {"text": ["hi"], "speed": [0.49]},
        {"text": ["hi"], "speed": [2.01]},
        {"text": ["hi"], "volume": [0.4]},
        {"text": ["hi"], "volume": [2.5]},
        {"text": ["hi"], "pitch": [-13]},
        {"text": ["hi"], "pitch": [13]},
        {"text": ["hi"], "pitch": [1.5]},
        {"text": ["hi"], "pitch": [True]},
        {"text": ["hi"], "output_format": ["wav"]},
        {"text": ["hi"], "style_instructions": ["s" * 1001]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(an.PoYoSeedTTS3.execute(**kwargs))
    assert stub.submissions == []

    # 1. Dialect + style instructions + ogg_opus.
    asyncio.run(
        an.PoYoSeedTTS3.execute(
            text=["[laughs] Hello world!"],
            voice=["lin_zhiya_zh"],
            language_code=["zh-CN-x-sichuan"],
            speed=[1.15],
            pitch=[-2],
            volume=[0.9],
            output_format=["ogg_opus"],
            style_instructions=["Warm and upbeat storytelling."],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "seed-tts-3.0"
    assert p1 == {
        "text": "[laughs] Hello world!",
        "voice": "lin_zhiya_zh",
        "language_code": "zh-CN-x-sichuan",
        "speed": 1.15,
        "pitch": -2,
        "volume": 0.9,
        "output_format": "ogg_opus",
        "style_instructions": "Warm and upbeat storytelling.",
    }

    # 2. Blank style_instructions is omitted.
    asyncio.run(an.PoYoSeedTTS3.execute(text=["Plain line"], style_instructions=["   "]))
    _m2, p2 = stub.submissions[-1]
    assert "style_instructions" not in p2


def test_gemini_tts_validation_and_variants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    stub = StubAudioClient()
    _wire_audio_env(monkeypatch, an, stub, tmp_path)

    bad_cases = [
        {"variant": ["pro"], "text": ["hi"]},
        {"variant": ["flash"], "text": ["   "]},
        {"variant": ["flash"], "text": ["hi"], "voice": ["Rachel"]},
        {"variant": ["flash"], "text": ["hi"], "enable_safety_checker": ["yes"]},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            asyncio.run(an.PoYoGeminiTTS.execute(**kwargs))
    assert stub.submissions == []

    # 1. Flash variant omits blank style_instructions (avoids billing empty instructions).
    asyncio.run(
        an.PoYoGeminiTTS.execute(
            variant=["flash"],
            text=["Hello from Gemini Flash!"],
            voice=["Kore"],
            style_instructions=["   "],
        )
    )
    m1, p1 = stub.submissions[-1]
    assert m1 == "gemini-3.8-flash-tts"
    assert p1 == {
        "text": "Hello from Gemini Flash!",
        "voice": "Kore",
        "enable_safety_checker": True,
    }

    # 2. Flash Lite variant with style_instructions and safety toggle.
    asyncio.run(
        an.PoYoGeminiTTS.execute(
            variant=["flash-lite"],
            text=["Quick update."],
            voice=["Puck"],
            style_instructions=["Calm news anchor."],
            enable_safety_checker=[False],
        )
    )
    m2, p2 = stub.submissions[-1]
    assert m2 == "gemini-3.8-flash-lite-tts"
    assert p2 == {
        "text": "Quick update.",
        "voice": "Puck",
        "style_instructions": "Calm news anchor.",
        "enable_safety_checker": False,
    }


def test_audio_job_three_layer_recovery_and_stage_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    an = _load_audio_nodes(monkeypatch)
    progress: list[tuple[str, str]] = []
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(
            send_progress_text=lambda text, nid: progress.append((nid, text))
        )
    )
    monkeypatch.setitem(sys.modules, "server", fake_server)
    an.PoYoGeminiTTS.hidden = types.SimpleNamespace(unique_id="audio-node-7")

    # 1. Download failure emits progress, journals task_id, and raises recovery error.
    failing_download = StubAudioClient(
        files=[{"file_url": "https://cdn.example/voice.wav", "file_type": "audio"}],
        download_error=PoYoError("CDN reset sk-audio-secret-9999"),
        task_id="task-dl-fail",
    )
    _wire_audio_env(monkeypatch, an, failing_download, tmp_path)
    with pytest.raises(PoYoError) as exc_dl:
        asyncio.run(an.PoYoGeminiTTS.execute(variant=["flash"], text=["Recover me"]))
    msg_dl = str(exc_dl.value)
    assert "task_id=task-dl-fail" in msg_dl
    assert "file_url=https://cdn.example/voice.wav" in msg_dl
    assert "Do NOT re-run generation" in msg_dl
    assert "sk-audio-secret-9999" not in msg_dl
    assert any(nid == "audio-node-7" and "task-dl-fail" in text for nid, text in progress)

    journal_lines = client_mod.RECENT_TASKS_PATH.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in journal_lines]
    dl_entry = next(item for item in entries if item["task_id"] == "task-dl-fail")
    assert dl_entry["model"] == "gemini-3.8-flash-tts"
    assert dl_entry["file_urls"] == ["https://cdn.example/voice.wav"]

    # 2. Decode failure (e.g. raw headerless PCM) keeps saved local file and includes recovery info.
    decode_stub = StubAudioClient(
        files=[{"file_url": "https://cdn.example/raw.pcm", "file_type": "audio"}],
        download_bytes_by_url={"https://cdn.example/raw.pcm": b"\x00\x01\x02\x03"},
        task_id="task-decode-fail",
    )
    saved_dir = _wire_audio_env(
        monkeypatch,
        an,
        decode_stub,
        tmp_path,
        decode_fn=lambda _raw: (_ for _ in ()).throw(ValueError("No container header")),
    )
    with pytest.raises(PoYoError) as exc_dec:
        asyncio.run(an.PoYoGeminiTTS.execute(variant=["flash"], text=["Decode fail"]))
    msg_dec = str(exc_dec.value)
    assert "task_id=task-decode-fail" in msg_dec
    assert "file_url=https://cdn.example/raw.pcm" in msg_dec
    assert str(saved_dir / "raw.pcm") in msg_dec
    assert (saved_dir / "raw.pcm").exists()

    # 3. Missing audio URL returns recovery error with task_id.
    empty_files_stub = StubAudioClient(files=[], task_id="task-empty-files")
    _wire_audio_env(monkeypatch, an, empty_files_stub, tmp_path)
    with pytest.raises(PoYoError) as exc_empty:
        asyncio.run(an.PoYoGeminiTTS.execute(variant=["flash"], text=["Empty files"]))
    assert "task_id=task-empty-files" in str(exc_empty.value)


def _matching_audio_schemas() -> dict[str, dict[str, Any]]:
    el_fmt = list(audio_specs.ELEVENLABS_AUDIO_OUTPUT_FORMATS)
    el_norm = list(audio_specs.ELEVENLABS_TEXT_NORMALIZATION)
    return {
        "elevenlabs-v4-tts": {
            "status": "stable",
            "input_schema": {
                "required": ["text"],
                "properties": {
                    "text": {"minLength": 1, "maxLength": 5000},
                    "stability": {"minimum": 0, "maximum": 1},
                    "similarity_boost": {"minimum": 0, "maximum": 1},
                    "output_format": {"enum": el_fmt},
                    "apply_text_normalization": {"enum": el_norm},
                },
            },
            "billing": {"credits_per_1000_characters": 16},
        },
        "elevenlabs-v4-turbo-tts": {
            "status": "stable",
            "input_schema": {
                "required": ["text"],
                "properties": {
                    "text": {"minLength": 1, "maxLength": 5000},
                    "stability": {"minimum": 0, "maximum": 1},
                    "similarity_boost": {"minimum": 0, "maximum": 1},
                    "output_format": {"enum": el_fmt},
                    "apply_text_normalization": {"enum": el_norm},
                },
            },
            "billing": {"credits_per_1000_characters": 8},
        },
        "elevenlabs-v3-tts": {
            "status": "stable",
            "input_schema": {
                "required": ["text"],
                "properties": {
                    "text": {"minLength": 1, "maxLength": 5000},
                    "stability": {"minimum": 0, "maximum": 1},
                    "apply_text_normalization": {"enum": el_norm},
                },
            },
            "billing": {"input_credits": 16},
        },
        "elevenlabs-tts-turbo-2-5": {
            "status": "stable",
            "input_schema": {
                "required": ["text"],
                "properties": {
                    "text": {"minLength": 1, "maxLength": 40000},
                    "stability": {"minimum": 0, "maximum": 1},
                    "similarity_boost": {"minimum": 0, "maximum": 1},
                    "speed": {"minimum": 0.7, "maximum": 1.2},
                    "apply_text_normalization": {"enum": el_norm},
                },
            },
            "billing": {"credits_per_unit": 8},
        },
        "elevenlabs-music": {
            "status": "stable",
            "input_schema": {
                "properties": {
                    "text": {"maxLength": 4100},
                    "duration": {"minimum": 3, "maximum": 600},
                    "output_format": {"enum": el_fmt},
                },
            },
            "billing": {"credits_per_unit": 128},
        },
        "minimax-music-2.6": {
            "status": "stable",
            "input_schema": {
                "required": ["prompt"],
                "properties": {
                    "prompt": {"minLength": 10, "maxLength": 2000},
                    "lyrics": {"maxLength": 3500},
                    "audio_setting": {
                        "properties": {
                            "sample_rate": {"enum": list(audio_specs.MINIMAX_MUSIC_SAMPLE_RATES)},
                            "bitrate": {"enum": list(audio_specs.MINIMAX_MUSIC_BITRATES)},
                            "format": {"enum": list(audio_specs.MINIMAX_MUSIC_FORMATS)},
                        }
                    },
                },
            },
            "billing": {"credits": 20},
        },
        "seed-tts-3.0": {
            "status": "stable",
            "input_schema": {
                "required": ["text"],
                "properties": {
                    "text": {"minLength": 1, "maxLength": 10000},
                    "style_instructions": {"maxLength": 1000},
                    "speed": {"minimum": 0.5, "maximum": 2},
                    "volume": {"minimum": 0.5, "maximum": 2},
                    "pitch": {"minimum": -12, "maximum": 12},
                    "voice": {"enum": [*audio_specs.SEED_TTS_3_VOICES, None]},
                    "language_code": {"enum": [*audio_specs.SEED_TTS_3_LANGUAGE_CODES, None]},
                    "output_format": {"enum": [*audio_specs.SEED_TTS_3_FORMATS, None]},
                },
            },
            "billing": {"credits_per_1000_characters": 4},
        },
        "gemini-3.8-flash-tts": {
            "status": "stable",
            "input_schema": {
                "properties": {
                    "text": {"minLength": 1},
                    "voice": {"enum": list(audio_specs.GEMINI_TTS_VOICES)},
                    "style_instructions": {"type": "string"},
                    "enable_safety_checker": {"type": "boolean"},
                },
            },
            "billing": {"credits_per_1000_characters": 9},
        },
        "gemini-3.8-flash-lite-tts": {
            "status": "stable",
            "input_schema": {
                "properties": {
                    "text": {"minLength": 1},
                    "voice": {"enum": list(audio_specs.GEMINI_TTS_VOICES)},
                    "style_instructions": {"type": "string"},
                    "enable_safety_checker": {"type": "boolean"},
                },
            },
            "billing": {"credits_per_1000_characters": 6},
        },
    }


def test_audio_specs_counts_and_catalog_drift_checker() -> None:
    assert len(audio_specs.AUDIO_DEDICATED_MODEL_IDS) == 9
    assert len(set(audio_specs.AUDIO_DEDICATED_MODEL_IDS)) == 9
    assert len(audio_specs.SEED_TTS_3_VOICES) == 520
    assert len(audio_specs.SEED_TTS_3_VOICES_SET) == 520
    assert len(audio_specs.SEED_TTS_3_LANGUAGE_CODES) == 120
    assert len(audio_specs.SEED_TTS_3_LANGUAGE_CODES_SET) == 120
    assert len(audio_specs.GEMINI_TTS_VOICES) == 30
    assert len(audio_specs.ELEVENLABS_AUDIO_OUTPUT_FORMATS) == 19

    schemas = _matching_audio_schemas()
    assert audio_specs.check_audio_catalog_drift(schemas) == []

    # Mutate billing, enum, and delete one model to confirm drift detection catches all three.
    schemas["minimax-music-2.6"]["billing"]["credits"] = 25
    schemas["seed-tts-3.0"]["input_schema"]["properties"]["output_format"]["enum"] = ["mp3", "wav"]
    del schemas["gemini-3.8-flash-lite-tts"]
    errors = audio_specs.check_audio_catalog_drift(schemas)
    assert any("minimax-music-2.6.billing.credits" in err for err in errors)
    assert any("seed-tts-3.0.output_format.enum" in err for err in errors)
    assert any("gemini-3.8-flash-lite-tts: missing" in err for err in errors)
