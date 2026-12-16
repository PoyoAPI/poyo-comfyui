from __future__ import annotations

import asyncio
import json
import math
from typing import Any

from comfy_api.v0_0_2 import io, ui

from .audio_specs import (
    ELEVENLABS_AUDIO_OUTPUT_FORMATS,
    ELEVENLABS_DEFAULT_OUTPUT_FORMAT,
    ELEVENLABS_MUSIC_DEFAULT_DURATION,
    ELEVENLABS_MUSIC_DURATION_MAX,
    ELEVENLABS_MUSIC_DURATION_MIN,
    ELEVENLABS_MUSIC_MODEL,
    ELEVENLABS_MUSIC_PROMPT_MAX,
    ELEVENLABS_MUSIC_PROMPT_MIN,
    ELEVENLABS_TEXT_NORMALIZATION,
    ELEVENLABS_TTS_DEFAULT_SIMILARITY,
    ELEVENLABS_TTS_DEFAULT_SPEED,
    ELEVENLABS_TTS_DEFAULT_STABILITY,
    ELEVENLABS_TTS_DEFAULT_VOICE,
    ELEVENLABS_TTS_OUTPUT_FORMAT_VARIANTS,
    ELEVENLABS_TTS_PRESET_VOICES,
    ELEVENLABS_TTS_SIMILARITY_RANGE,
    ELEVENLABS_TTS_SIMILARITY_VARIANTS,
    ELEVENLABS_TTS_SPEED_RANGE,
    ELEVENLABS_TTS_SPEED_VARIANTS,
    ELEVENLABS_TTS_STABILITY_RANGE,
    ELEVENLABS_TTS_TEXT_MAX_BY_VARIANT,
    ELEVENLABS_TTS_TEXT_MIN,
    ELEVENLABS_TTS_VARIANT_TO_MODEL,
    ELEVENLABS_TTS_VARIANTS,
    GEMINI_TTS_DEFAULT_VOICE,
    GEMINI_TTS_VARIANT_TO_MODEL,
    GEMINI_TTS_VARIANTS,
    GEMINI_TTS_VOICES,
    MINIMAX_MUSIC_BITRATE_OPTIONS,
    MINIMAX_MUSIC_BITRATES,
    MINIMAX_MUSIC_DEFAULT_BITRATE,
    MINIMAX_MUSIC_DEFAULT_FORMAT,
    MINIMAX_MUSIC_DEFAULT_SAMPLE_RATE,
    MINIMAX_MUSIC_FORMATS,
    MINIMAX_MUSIC_LYRICS_MAX,
    MINIMAX_MUSIC_MODEL,
    MINIMAX_MUSIC_PROMPT_MAX,
    MINIMAX_MUSIC_PROMPT_MIN,
    MINIMAX_MUSIC_SAMPLE_RATE_OPTIONS,
    MINIMAX_MUSIC_SAMPLE_RATES,
    PRICING_SNAPSHOT_DATE,
    SEED_TTS_3_DEFAULT_FORMAT,
    SEED_TTS_3_DEFAULT_LANGUAGE,
    SEED_TTS_3_DEFAULT_VOICE,
    SEED_TTS_3_FORMATS,
    SEED_TTS_3_LANGUAGE_CODES,
    SEED_TTS_3_LANGUAGE_CODES_SET,
    SEED_TTS_3_MODEL,
    SEED_TTS_3_PITCH_RANGE,
    SEED_TTS_3_SPEED_RANGE,
    SEED_TTS_3_STYLE_MAX,
    SEED_TTS_3_TEXT_MAX,
    SEED_TTS_3_TEXT_MIN,
    SEED_TTS_3_VOICES,
    SEED_TTS_3_VOICES_SET,
    SEED_TTS_3_VOLUME_RANGE,
)
from .client import (
    PoYoClient,
    PoYoError,
    format_recovery_message,
    record_recent_task,
    sanitize_payload,
    sanitize_text,
)
from .media import (
    bytes_to_audio,
    extract_file_urls,
    save_to_comfy_output,
)

CATEGORY = "PoYo AI"
DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES = 200 * 1024 * 1024


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unwrap_scalar(name: str, value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return default
        if len(value) > 1:
            raise ValueError(
                f"Input '{name}' received {len(value)} values, but this PoYo node accepts a "
                "single scalar value per paid call to prevent accidental multi-charge loops."
            )
        item = value[0]
        return default if item is None else item
    return default if value is None else value


def _validate_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Input '{name}' must be a boolean (got {value!r}).")
    return value


def _validate_finite_float(name: str, value: Any, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Input '{name}' must be a number between {low:g} and {high:g}.")
    num = float(value)
    if not math.isfinite(num) or not low <= num <= high:
        raise ValueError(
            f"Input '{name}' must be a finite number between {low:g} and {high:g} (got {value!r})."
        )
    return num


def _validate_int_in_range(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Input '{name}' must be an integer between {low} and {high}.")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(
            f"Input '{name}' must be an integer between {low} and {high} (got {value!r})."
        )
    ival = int(value)
    if not low <= ival <= high:
        raise ValueError(
            f"Input '{name}' must be an integer between {low} and {high} (got {ival})."
        )
    return ival


def _parse_int_choice(name: str, value: Any, allowed: tuple[int, ...]) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Input '{name}' must be one of {allowed} (got {value!r}).")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Input '{name}' must be one of {allowed} (got {value!r}).")
        parsed = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise ValueError(f"Input '{name}' must be one of {allowed} (got {value!r}).") from exc
    else:
        raise ValueError(f"Input '{name}' must be one of {allowed} (got {value!r}).")
    if parsed not in allowed:
        raise ValueError(f"Input '{name}' must be one of {allowed} (got {parsed}).")
    return parsed


def _node_unique_id(cls: type[Any]) -> str | None:
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return None
    uid = getattr(hidden, "unique_id", None)
    if isinstance(uid, (list, tuple)):
        uid = uid[0] if uid else None
    return str(uid) if uid is not None and str(uid) else None


def _check_interrupted() -> None:
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


async def _emit_stage(
    node_id: str | None,
    text: str,
    *,
    progress: tuple[float, float] | None = None,
) -> None:
    if node_id:
        try:
            from server import PromptServer

            instance = getattr(PromptServer, "instance", None)
            if instance is not None and hasattr(instance, "send_progress_text"):
                instance.send_progress_text(text, node_id)
        except Exception:
            pass
    if progress is not None:
        try:
            from .model_nodes import api

            await api.execution.set_progress(value=progress[0], max_value=progress[1])
        except Exception:
            pass


def _standard_audio_outputs() -> list[Any]:
    return [
        io.Audio.Output(
            display_name="audio",
            tooltip=(
                "Native ComfyUI AUDIO output decoded from the PoYo result "
                "(connect directly to SaveAudio or PreviewAudio)."
            ),
        ),
        io.String.Output(
            display_name="audio_url",
            tooltip="Original PoYo result audio URL.",
        ),
        io.String.Output(
            display_name="local_path",
            tooltip="Local audio file path saved under ComfyUI/output/poyo/.",
        ),
        io.String.Output(
            display_name="task_id",
            tooltip="PoYo task ID for status lookup or recovery via PoYo Get Job Status.",
        ),
        io.String.Output(
            display_name="response_json",
            tooltip="Sanitized PoYo status response JSON (credentials and email redacted).",
        ),
    ]


def validate_elevenlabs_tts_params(
    *,
    variant: str,
    text: str,
    voice: str,
    voice_override: str,
    stability: Any,
    similarity_boost: Any,
    speed: Any,
    language_code: str,
    output_format: str,
    apply_text_normalization: str,
    timestamps: Any,
) -> tuple[str, dict[str, Any]]:
    if variant not in ELEVENLABS_TTS_VARIANTS:
        raise ValueError(
            f"Unsupported ElevenLabs TTS variant '{variant}'. "
            f"Expected one of {ELEVENLABS_TTS_VARIANTS}."
        )
    text_clean = str(text).strip()
    max_text = ELEVENLABS_TTS_TEXT_MAX_BY_VARIANT[variant]
    if len(text_clean) < ELEVENLABS_TTS_TEXT_MIN or len(text_clean) > max_text:
        raise ValueError(
            f"ElevenLabs {variant} text must be {ELEVENLABS_TTS_TEXT_MIN}-{max_text} characters "
            f"after trimming (got {len(text_clean)})."
        )

    voice_override_clean = str(voice_override).strip()
    resolved_voice = voice_override_clean or str(voice).strip()
    if not resolved_voice:
        raise ValueError("ElevenLabs TTS voice cannot be empty.")

    stability_val = _validate_finite_float(
        "stability", stability, *ELEVENLABS_TTS_STABILITY_RANGE
    )
    similarity_val = _validate_finite_float(
        "similarity_boost", similarity_boost, *ELEVENLABS_TTS_SIMILARITY_RANGE
    )
    speed_val = _validate_finite_float("speed", speed, *ELEVENLABS_TTS_SPEED_RANGE)

    if output_format not in ELEVENLABS_AUDIO_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported ElevenLabs output_format '{output_format}'."
        )
    norm_clean = str(apply_text_normalization).strip().lower()
    if norm_clean not in ELEVENLABS_TEXT_NORMALIZATION:
        raise ValueError(
            f"Unsupported apply_text_normalization '{apply_text_normalization}'. "
            f"Expected one of {ELEVENLABS_TEXT_NORMALIZATION}."
        )
    timestamps_val = _validate_bool("timestamps", timestamps)
    lang_clean = str(language_code).strip()

    # Enforce per-variant backend field contracts before submitting.
    if (
        variant not in ELEVENLABS_TTS_SIMILARITY_VARIANTS
        and abs(similarity_val - ELEVENLABS_TTS_DEFAULT_SIMILARITY) > 1e-9
    ):
        raise ValueError(
            f"similarity_boost is not supported on ElevenLabs variant='{variant}'. "
            f"Leave similarity_boost at default {ELEVENLABS_TTS_DEFAULT_SIMILARITY} or "
            "switch to variant 'v4', 'v4-turbo', or 'turbo-2.5'."
        )
    if (
        variant not in ELEVENLABS_TTS_SPEED_VARIANTS
        and abs(speed_val - ELEVENLABS_TTS_DEFAULT_SPEED) > 1e-9
    ):
        raise ValueError(
            f"speed is only supported on ElevenLabs variant='turbo-2.5' "
            f"(got speed={speed_val} for variant='{variant}'). "
            f"Leave speed at {ELEVENLABS_TTS_DEFAULT_SPEED:g} or switch to 'turbo-2.5'."
        )
    if (
        variant not in ELEVENLABS_TTS_OUTPUT_FORMAT_VARIANTS
        and output_format != ELEVENLABS_DEFAULT_OUTPUT_FORMAT
    ):
        raise ValueError(
            f"output_format='{output_format}' is only supported on ElevenLabs variants "
            f"'v4' and 'v4-turbo' (not '{variant}'). Leave output_format at default "
            f"'{ELEVENLABS_DEFAULT_OUTPUT_FORMAT}' or switch to 'v4' / 'v4-turbo'."
        )

    payload: dict[str, Any] = {
        "text": text_clean,
        "voice": resolved_voice,
        "stability": stability_val,
        "apply_text_normalization": norm_clean,
        "timestamps": timestamps_val,
    }
    if variant in ELEVENLABS_TTS_SIMILARITY_VARIANTS:
        payload["similarity_boost"] = similarity_val
    if variant in ELEVENLABS_TTS_SPEED_VARIANTS:
        payload["speed"] = speed_val
    if variant in ELEVENLABS_TTS_OUTPUT_FORMAT_VARIANTS:
        payload["output_format"] = output_format
    if lang_clean:
        payload["language_code"] = lang_clean

    return ELEVENLABS_TTS_VARIANT_TO_MODEL[variant], payload


def validate_elevenlabs_music_params(
    *,
    prompt: str,
    duration: Any,
    is_instrumental: Any,
    output_format: str,
) -> tuple[str, dict[str, Any]]:
    prompt_clean = str(prompt).strip()
    if (
        len(prompt_clean) < ELEVENLABS_MUSIC_PROMPT_MIN
        or len(prompt_clean) > ELEVENLABS_MUSIC_PROMPT_MAX
    ):
        raise ValueError(
            f"ElevenLabs Music prompt must be {ELEVENLABS_MUSIC_PROMPT_MIN}-"
            f"{ELEVENLABS_MUSIC_PROMPT_MAX} characters after trimming "
            f"(got {len(prompt_clean)})."
        )

    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError(
            f"ElevenLabs Music duration must be 0 (auto) or between "
            f"{ELEVENLABS_MUSIC_DURATION_MIN} and {ELEVENLABS_MUSIC_DURATION_MAX} seconds."
        )
    dur_float = float(duration)
    if not math.isfinite(dur_float):
        raise ValueError("ElevenLabs Music duration must be a finite number.")
    if dur_float != 0.0 and not (
        ELEVENLABS_MUSIC_DURATION_MIN <= dur_float <= ELEVENLABS_MUSIC_DURATION_MAX
    ):
        raise ValueError(
            f"ElevenLabs Music duration must be 0 (auto) or between "
            f"{ELEVENLABS_MUSIC_DURATION_MIN} and {ELEVENLABS_MUSIC_DURATION_MAX} seconds "
            f"(got {duration!r})."
        )

    instrumental_val = _validate_bool("is_instrumental", is_instrumental)
    fmt_clean = str(output_format).strip().lower()
    if fmt_clean not in ELEVENLABS_AUDIO_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported ElevenLabs Music output_format '{output_format}'.")

    # ElevenLabs Music public API expects the prompt in the 'text' field.
    payload: dict[str, Any] = {
        "text": prompt_clean,
        "is_instrumental": instrumental_val,
        "output_format": fmt_clean,
    }
    if dur_float > 0.0:
        payload["duration"] = int(dur_float) if dur_float.is_integer() else dur_float

    return ELEVENLABS_MUSIC_MODEL, payload


def validate_minimax_music_params(
    *,
    prompt: str,
    lyrics: str,
    is_instrumental: Any,
    lyrics_optimizer: Any,
    sample_rate: Any,
    bitrate: Any,
    audio_format: str,
) -> tuple[str, dict[str, Any]]:
    prompt_clean = str(prompt).strip()
    if (
        len(prompt_clean) < MINIMAX_MUSIC_PROMPT_MIN
        or len(prompt_clean) > MINIMAX_MUSIC_PROMPT_MAX
    ):
        raise ValueError(
            f"MiniMax Music 2.6 prompt must be {MINIMAX_MUSIC_PROMPT_MIN}-"
            f"{MINIMAX_MUSIC_PROMPT_MAX} characters after trimming "
            f"(got {len(prompt_clean)})."
        )

    instrumental_val = _validate_bool("is_instrumental", is_instrumental)
    optimizer_val = _validate_bool("lyrics_optimizer", lyrics_optimizer)

    lyrics_clean = str(lyrics).strip()
    if not lyrics_clean and not instrumental_val and not optimizer_val:
        raise ValueError(
            "MiniMax Music 2.6 requires non-empty lyrics unless is_instrumental or "
            "lyrics_optimizer is enabled."
        )
    if len(lyrics_clean) > MINIMAX_MUSIC_LYRICS_MAX:
        raise ValueError(
            f"MiniMax Music 2.6 lyrics must be at most {MINIMAX_MUSIC_LYRICS_MAX} characters "
            f"(got {len(lyrics_clean)})."
        )

    sr_int = _parse_int_choice("sample_rate", sample_rate, MINIMAX_MUSIC_SAMPLE_RATES)
    br_int = _parse_int_choice("bitrate", bitrate, MINIMAX_MUSIC_BITRATES)
    fmt_clean = str(audio_format).strip().lower()
    if fmt_clean not in MINIMAX_MUSIC_FORMATS:
        raise ValueError(
            f"Unsupported MiniMax Music audio_format '{audio_format}'. "
            f"Expected one of {MINIMAX_MUSIC_FORMATS}."
        )

    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "is_instrumental": instrumental_val,
        "lyrics_optimizer": optimizer_val,
        "audio_setting": {
            "sample_rate": sr_int,
            "bitrate": br_int,
            "format": fmt_clean,
        },
    }
    if lyrics_clean:
        payload["lyrics"] = lyrics_clean

    return MINIMAX_MUSIC_MODEL, payload


def validate_seed_tts_3_params(
    *,
    text: str,
    voice: str,
    speed: Any,
    pitch: Any,
    volume: Any,
    language_code: str,
    output_format: str,
    style_instructions: str,
) -> tuple[str, dict[str, Any]]:
    text_clean = str(text).strip()
    if len(text_clean) < SEED_TTS_3_TEXT_MIN or len(text_clean) > SEED_TTS_3_TEXT_MAX:
        raise ValueError(
            f"Seed TTS 3.0 text must be {SEED_TTS_3_TEXT_MIN}-{SEED_TTS_3_TEXT_MAX} characters "
            f"after trimming (got {len(text_clean)})."
        )

    voice_clean = str(voice).strip()
    if voice_clean not in SEED_TTS_3_VOICES_SET:
        raise ValueError(
            f"Unsupported Seed TTS 3.0 voice '{voice}'. Select one of the 520 preset voices."
        )

    lang_clean = str(language_code).strip()
    if lang_clean not in SEED_TTS_3_LANGUAGE_CODES_SET:
        raise ValueError(
            f"Unsupported Seed TTS 3.0 language_code '{language_code}'. "
            "Use 'auto' or a supported language/dialect code."
        )

    speed_val = _validate_finite_float("speed", speed, *SEED_TTS_3_SPEED_RANGE)
    pitch_val = _validate_int_in_range("pitch", pitch, *SEED_TTS_3_PITCH_RANGE)
    volume_val = _validate_finite_float("volume", volume, *SEED_TTS_3_VOLUME_RANGE)

    fmt_clean = str(output_format).strip()
    if fmt_clean not in SEED_TTS_3_FORMATS:
        raise ValueError(
            f"Unsupported Seed TTS 3.0 output_format '{output_format}'. "
            f"Expected one of {SEED_TTS_3_FORMATS}."
        )

    style_clean = str(style_instructions).strip()
    if len(style_clean) > SEED_TTS_3_STYLE_MAX:
        raise ValueError(
            f"Seed TTS 3.0 style_instructions must be at most {SEED_TTS_3_STYLE_MAX} characters "
            f"(got {len(style_clean)})."
        )

    payload: dict[str, Any] = {
        "text": text_clean,
        "voice": voice_clean,
        "language_code": lang_clean,
        "speed": speed_val,
        "pitch": pitch_val,
        "volume": volume_val,
        "output_format": fmt_clean,
    }
    if style_clean:
        payload["style_instructions"] = style_clean

    return SEED_TTS_3_MODEL, payload


def validate_gemini_tts_params(
    *,
    variant: str,
    text: str,
    voice: str,
    style_instructions: str,
    enable_safety_checker: Any,
) -> tuple[str, dict[str, Any]]:
    if variant not in GEMINI_TTS_VARIANTS:
        raise ValueError(
            f"Unsupported Gemini 3.8 TTS variant '{variant}'. "
            f"Expected one of {GEMINI_TTS_VARIANTS}."
        )

    text_clean = str(text).strip()
    if not text_clean:
        raise ValueError("Gemini 3.8 TTS text is required and cannot be empty.")

    voice_clean = str(voice).strip()
    if voice_clean not in GEMINI_TTS_VOICES:
        raise ValueError(
            f"Unsupported Gemini 3.8 TTS voice '{voice}'. Expected one of {GEMINI_TTS_VOICES}."
        )

    safety_val = _validate_bool("enable_safety_checker", enable_safety_checker)
    style_clean = str(style_instructions).strip()

    payload: dict[str, Any] = {
        "text": text_clean,
        "voice": voice_clean,
        "enable_safety_checker": safety_val,
    }
    # Gemini TTS bills style_instructions characters, so omit when blank.
    if style_clean:
        payload["style_instructions"] = style_clean

    return GEMINI_TTS_VARIANT_TO_MODEL[variant], payload


async def _run_audio_job(
    cls: type[Any],
    *,
    model_id: str,
    input_data: dict[str, Any],
    filename: str,
    poll_interval: float,
    timeout: float,
) -> io.NodeOutput:
    node_id = _node_unique_id(cls)
    _check_interrupted()

    client = PoYoClient()
    payload = dict(input_data)

    await _emit_stage(node_id, f"Submitting {model_id}...")
    submitted = await asyncio.to_thread(client.submit, model_id, payload)
    task_id = str(submitted.get("task_id") or "")
    if not task_id:
        raise PoYoError("PoYo submit response did not contain a task_id.")

    last_status = str(submitted.get("status") or "not_started")
    result_url = ""
    local_path = ""
    record_recent_task(
        task_id,
        model=model_id,
        status=last_status,
        base_url=client.config.base_url,
    )
    await _emit_stage(node_id, f"Submitted {model_id} · task_id={task_id}")

    async def _on_status(task: dict[str, Any], elapsed: float) -> None:
        nonlocal last_status
        last_status = str(task.get("status") or last_status)
        server_progress = task.get("progress")
        progress_pair: tuple[float, float] | None = None
        if isinstance(server_progress, (int, float)) and not isinstance(server_progress, bool):
            clamped = max(0.0, min(100.0, float(server_progress)))
            progress_pair = (clamped, 100.0)
        await _emit_stage(
            node_id,
            f"Waiting ({last_status}, {int(elapsed)}s) · task_id={task_id}",
            progress=progress_pair,
        )

    try:
        result = await client.wait(
            task_id,
            poll_interval=poll_interval,
            timeout=timeout,
            on_status=_on_status,
            check_interrupted=_check_interrupted,
        )
        last_status = str(result.get("status") or "finished")
        urls = extract_file_urls(result, file_type="audio")
        if not urls:
            urls = extract_file_urls(result)
        result_url = urls[0] if urls else ""
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=urls,
            base_url=client.config.base_url,
        )
        if not result_url:
            raise PoYoError(
                format_recovery_message(
                    "PoYo task finished without an audio file URL",
                    task_id=task_id,
                    status=last_status,
                ),
                task_id=task_id,
            )

        await _emit_stage(node_id, f"Downloading audio · task_id={task_id}")
        content = await asyncio.to_thread(
            client.download, result_url, max_bytes=DEFAULT_MAX_AUDIO_DOWNLOAD_BYTES
        )
        await _emit_stage(node_id, f"Saving audio · task_id={task_id}")
        local_path = await asyncio.to_thread(save_to_comfy_output, content, result_url, filename)
        await _emit_stage(node_id, f"Decoding audio · task_id={task_id}")
        audio_output = await asyncio.to_thread(bytes_to_audio, content)
    except Exception as exc:
        record_recent_task(
            task_id,
            model=model_id,
            status=last_status,
            file_urls=[result_url] if result_url else None,
            base_url=client.config.base_url,
        )
        await _emit_stage(
            node_id,
            f"Stopped/Failed · task_id={task_id} (recover via PoYo Get Job Status)",
        )
        if isinstance(exc, PoYoError) and exc.task_id == task_id:
            raise
        reason = sanitize_text(
            str(exc) or exc.__class__.__name__,
            api_key=client.config.api_key,
        )
        if local_path:
            reason = f"{reason} (file saved locally at {local_path})"
        raise PoYoError(
            format_recovery_message(
                reason,
                task_id=task_id,
                status=last_status,
                file_url=result_url,
            ),
            task_id=task_id,
        ) from exc

    sanitized = sanitize_payload(result, api_key=client.config.api_key)
    await _emit_stage(node_id, f"Done · task_id={task_id}", progress=(1.0, 1.0))

    if hasattr(ui, "PreviewAudio"):
        return io.NodeOutput(
            audio_output,
            result_url,
            local_path,
            task_id,
            _json(sanitized),
            ui=ui.PreviewAudio(audio_output, cls=cls),
        )
    return io.NodeOutput(audio_output, result_url, local_path, task_id, _json(sanitized))


class PoYoElevenLabsTTS(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_ElevenLabsTTS",
            display_name="PoYo ElevenLabs TTS",
            category=f"{CATEGORY}/Audio",
            description=(
                "Generate natural speech with ElevenLabs TTS on PoYo (V4, V4 Turbo, V3, or "
                "Turbo 2.5). Ref pricing ("
                f"{PRICING_SNAPSHOT_DATE}): v4=16, v4-turbo=8, v3=16, turbo-2.5=8 PoYo credits "
                "per 1,000 characters."
            ),
            search_aliases=[
                "elevenlabs",
                "elevenlabs tts",
                "elevenlabs v4",
                "elevenlabs v3",
                "elevenlabs turbo",
                "text to speech",
                "tts",
                "voiceover",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(ELEVENLABS_TTS_VARIANTS),
                    default="v4",
                    tooltip=(
                        "Maps to elevenlabs-v4-tts, elevenlabs-v4-turbo-tts, "
                        "elevenlabs-v3-tts, or elevenlabs-tts-turbo-2-5."
                    ),
                ),
                io.String.Input(
                    "text",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Speech text (1-5000 chars for v4/v4-turbo/v3; 1-40000 for turbo-2.5). "
                        f"Ref pricing ({PRICING_SNAPSHOT_DATE}): 8-16 credits / 1,000 chars."
                    ),
                ),
                io.Combo.Input(
                    "voice",
                    options=list(ELEVENLABS_TTS_PRESET_VOICES),
                    default=ELEVENLABS_TTS_DEFAULT_VOICE,
                    tooltip="Prebuilt ElevenLabs voice preset (or override with voice_override).",
                ),
                io.Float.Input(
                    "stability",
                    default=ELEVENLABS_TTS_DEFAULT_STABILITY,
                    min=ELEVENLABS_TTS_STABILITY_RANGE[0],
                    max=ELEVENLABS_TTS_STABILITY_RANGE[1],
                    step=0.05,
                    tooltip="Voice stability from 0.0 (expressive) to 1.0 (consistent).",
                ),
                io.Float.Input(
                    "similarity_boost",
                    default=ELEVENLABS_TTS_DEFAULT_SIMILARITY,
                    min=ELEVENLABS_TTS_SIMILARITY_RANGE[0],
                    max=ELEVENLABS_TTS_SIMILARITY_RANGE[1],
                    step=0.05,
                    tooltip=(
                        "Voice similarity from 0.0 to 1.0 (v4, v4-turbo, turbo-2.5; leave at "
                        "0.75 for v3)."
                    ),
                ),
                io.Float.Input(
                    "speed",
                    default=ELEVENLABS_TTS_DEFAULT_SPEED,
                    min=ELEVENLABS_TTS_SPEED_RANGE[0],
                    max=ELEVENLABS_TTS_SPEED_RANGE[1],
                    step=0.05,
                    tooltip=(
                        "Speech speed 0.7-1.2 (turbo-2.5 only; leave at 1.0 for v4/v4-turbo/v3)."
                    ),
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(ELEVENLABS_AUDIO_OUTPUT_FORMATS),
                    default=ELEVENLABS_DEFAULT_OUTPUT_FORMAT,
                    tooltip=(
                        "Audio format (v4 / v4-turbo only; leave at mp3_44100_128 for v3 / "
                        "turbo-2.5). mp3_* and opus_* decode natively into ComfyUI AUDIO."
                    ),
                ),
                io.String.Input(
                    "voice_override",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Optional custom ElevenLabs voice name or voice ID; overrides voice "
                        "preset when non-blank."
                    ),
                ),
                io.String.Input(
                    "language_code",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional ISO 639-1 language code (e.g. en, fr, ja); blank = auto.",
                ),
                io.Combo.Input(
                    "apply_text_normalization",
                    options=list(ELEVENLABS_TEXT_NORMALIZATION),
                    default="auto",
                    optional=True,
                    advanced=True,
                    tooltip="Normalize numbers, dates, and currencies (auto, on, or off).",
                ),
                io.Boolean.Input(
                    "timestamps",
                    default=False,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Request word-level timing JSON alongside audio (accessible via "
                        "response_json)."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_audio_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "v4",
        text: Any = "",
        voice: Any = ELEVENLABS_TTS_DEFAULT_VOICE,
        stability: Any = ELEVENLABS_TTS_DEFAULT_STABILITY,
        similarity_boost: Any = ELEVENLABS_TTS_DEFAULT_SIMILARITY,
        speed: Any = ELEVENLABS_TTS_DEFAULT_SPEED,
        output_format: Any = ELEVENLABS_DEFAULT_OUTPUT_FORMAT,
        voice_override: Any = "",
        language_code: Any = "",
        apply_text_normalization: Any = "auto",
        timestamps: Any = False,
        filename: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "v4"))
        text_val = str(_unwrap_scalar("text", text, ""))
        voice_val = str(_unwrap_scalar("voice", voice, ELEVENLABS_TTS_DEFAULT_VOICE))
        voice_override_val = str(_unwrap_scalar("voice_override", voice_override, ""))
        stability_val = _unwrap_scalar("stability", stability, ELEVENLABS_TTS_DEFAULT_STABILITY)
        similarity_val = _unwrap_scalar(
            "similarity_boost", similarity_boost, ELEVENLABS_TTS_DEFAULT_SIMILARITY
        )
        speed_val = _unwrap_scalar("speed", speed, ELEVENLABS_TTS_DEFAULT_SPEED)
        language_val = str(_unwrap_scalar("language_code", language_code, ""))
        format_val = str(
            _unwrap_scalar("output_format", output_format, ELEVENLABS_DEFAULT_OUTPUT_FORMAT)
        )
        norm_val = str(_unwrap_scalar("apply_text_normalization", apply_text_normalization, "auto"))
        timestamps_val = _unwrap_scalar("timestamps", timestamps, False)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _validate_finite_float(
            "poll_interval", _unwrap_scalar("poll_interval", poll_interval, 3.0), 1.0, 60.0
        )
        timeout_val = _validate_int_in_range(
            "timeout", _unwrap_scalar("timeout", timeout, 600), 30, 3600
        )

        model_id, input_data = validate_elevenlabs_tts_params(
            variant=variant_val,
            text=text_val,
            voice=voice_val,
            voice_override=voice_override_val,
            stability=stability_val,
            similarity_boost=similarity_val,
            speed=speed_val,
            language_code=language_val,
            output_format=format_val,
            apply_text_normalization=norm_val,
            timestamps=timestamps_val,
        )

        return await _run_audio_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoElevenLabsMusic(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_ElevenLabsMusic",
            display_name="PoYo ElevenLabs Music",
            category=f"{CATEGORY}/Audio",
            description=(
                "Generate studio-grade music from a text description with ElevenLabs Music on "
                f"PoYo (3-600s or auto length, optional instrumental mode). Ref pricing "
                f"({PRICING_SNAPSHOT_DATE}): 128 PoYo credits per started minute."
            ),
            search_aliases=[
                "elevenlabs",
                "elevenlabs music",
                "music",
                "ai music",
                "song",
                "instrumental",
                "soundtrack",
                "bgm",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Music prompt (1-4100 chars; mapped to API 'text' field). "
                        f"Ref pricing ({PRICING_SNAPSHOT_DATE}): 128 credits / started minute."
                    ),
                ),
                io.Int.Input(
                    "duration",
                    default=ELEVENLABS_MUSIC_DEFAULT_DURATION,
                    min=0,
                    max=ELEVENLABS_MUSIC_DURATION_MAX,
                    step=1,
                    tooltip=(
                        "Track length in seconds (3-600; 0 omits duration for auto length). "
                        "Billed per started 60s minute."
                    ),
                ),
                io.Boolean.Input(
                    "is_instrumental",
                    default=False,
                    tooltip="When True, forces instrumental-only music without vocals.",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(ELEVENLABS_AUDIO_OUTPUT_FORMATS),
                    default=ELEVENLABS_DEFAULT_OUTPUT_FORMAT,
                    tooltip=(
                        "Output audio format (mp3_* and opus_* decode natively to ComfyUI AUDIO)."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_audio_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: Any = "",
        duration: Any = ELEVENLABS_MUSIC_DEFAULT_DURATION,
        is_instrumental: Any = False,
        output_format: Any = ELEVENLABS_DEFAULT_OUTPUT_FORMAT,
        filename: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        duration_val = _unwrap_scalar("duration", duration, ELEVENLABS_MUSIC_DEFAULT_DURATION)
        instrumental_val = _unwrap_scalar("is_instrumental", is_instrumental, False)
        format_val = str(
            _unwrap_scalar("output_format", output_format, ELEVENLABS_DEFAULT_OUTPUT_FORMAT)
        )
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _validate_finite_float(
            "poll_interval", _unwrap_scalar("poll_interval", poll_interval, 3.0), 1.0, 60.0
        )
        timeout_val = _validate_int_in_range(
            "timeout", _unwrap_scalar("timeout", timeout, 600), 30, 3600
        )

        model_id, input_data = validate_elevenlabs_music_params(
            prompt=prompt_val,
            duration=duration_val,
            is_instrumental=instrumental_val,
            output_format=format_val,
        )

        return await _run_audio_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoMiniMaxMusic(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_MiniMaxMusic",
            display_name="PoYo MiniMax Music 2.6",
            category=f"{CATEGORY}/Audio",
            description=(
                "Generate full songs or instrumentals with MiniMax Music 2.6 on PoYo (style "
                "prompt + lyrics, auto lyrics optimizer, or instrumental mode). Ref pricing "
                f"({PRICING_SNAPSHOT_DATE}): 20 PoYo credits per track (fixed)."
            ),
            search_aliases=[
                "minimax",
                "minimax music",
                "minimax 2.6",
                "music",
                "song",
                "lyrics",
                "vocal",
                "ai music",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Required style/mood prompt (10-2000 chars). "
                        f"Ref pricing ({PRICING_SNAPSHOT_DATE}): 20 credits / track."
                    ),
                ),
                io.String.Input(
                    "lyrics",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Song lyrics (<=3500 chars, e.g. [Verse]/[Chorus]). Required unless "
                        "is_instrumental or lyrics_optimizer is enabled."
                    ),
                ),
                io.Boolean.Input(
                    "is_instrumental",
                    default=False,
                    tooltip="Generate instrumental-only music without vocals.",
                ),
                io.Boolean.Input(
                    "lyrics_optimizer",
                    default=False,
                    tooltip="Auto-generate lyrics from prompt when lyrics is blank.",
                ),
                io.Combo.Input(
                    "sample_rate",
                    options=list(MINIMAX_MUSIC_SAMPLE_RATE_OPTIONS),
                    default=MINIMAX_MUSIC_DEFAULT_SAMPLE_RATE,
                    optional=True,
                    advanced=True,
                    tooltip="Output sample rate in Hz (mapped to audio_setting.sample_rate).",
                ),
                io.Combo.Input(
                    "bitrate",
                    options=list(MINIMAX_MUSIC_BITRATE_OPTIONS),
                    default=MINIMAX_MUSIC_DEFAULT_BITRATE,
                    optional=True,
                    advanced=True,
                    tooltip="Output bitrate in bps (mapped to audio_setting.bitrate).",
                ),
                io.Combo.Input(
                    "audio_format",
                    options=list(MINIMAX_MUSIC_FORMATS),
                    default=MINIMAX_MUSIC_DEFAULT_FORMAT,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Output format: mp3, wav, or pcm (mapped to audio_setting.format). "
                        "mp3 and wav decode natively to ComfyUI AUDIO."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_audio_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: Any = "",
        lyrics: Any = "",
        is_instrumental: Any = False,
        lyrics_optimizer: Any = False,
        sample_rate: Any = MINIMAX_MUSIC_DEFAULT_SAMPLE_RATE,
        bitrate: Any = MINIMAX_MUSIC_DEFAULT_BITRATE,
        audio_format: Any = MINIMAX_MUSIC_DEFAULT_FORMAT,
        filename: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        prompt_val = str(_unwrap_scalar("prompt", prompt, ""))
        lyrics_val = str(_unwrap_scalar("lyrics", lyrics, ""))
        instrumental_val = _unwrap_scalar("is_instrumental", is_instrumental, False)
        optimizer_val = _unwrap_scalar("lyrics_optimizer", lyrics_optimizer, False)
        sr_val = _unwrap_scalar("sample_rate", sample_rate, MINIMAX_MUSIC_DEFAULT_SAMPLE_RATE)
        br_val = _unwrap_scalar("bitrate", bitrate, MINIMAX_MUSIC_DEFAULT_BITRATE)
        format_val = str(_unwrap_scalar("audio_format", audio_format, MINIMAX_MUSIC_DEFAULT_FORMAT))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _validate_finite_float(
            "poll_interval", _unwrap_scalar("poll_interval", poll_interval, 3.0), 1.0, 60.0
        )
        timeout_val = _validate_int_in_range(
            "timeout", _unwrap_scalar("timeout", timeout, 600), 30, 3600
        )

        model_id, input_data = validate_minimax_music_params(
            prompt=prompt_val,
            lyrics=lyrics_val,
            is_instrumental=instrumental_val,
            lyrics_optimizer=optimizer_val,
            sample_rate=sr_val,
            bitrate=br_val,
            audio_format=format_val,
        )

        return await _run_audio_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoSeedTTS3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_SeedTTS3",
            display_name="PoYo Seed TTS 3.0",
            category=f"{CATEGORY}/Audio",
            description=(
                "Convert up to 10,000 characters into expressive multilingual speech with Seed "
                "TTS 3.0 on PoYo (520 preset voices, 119 languages & dialects, audio tags like "
                "[laughs], style instructions, speed/pitch/volume). Ref pricing "
                f"({PRICING_SNAPSHOT_DATE}): 4 PoYo credits per 1,000 characters "
                "(style_instructions is free)."
            ),
            search_aliases=[
                "seed tts",
                "seed-tts-3.0",
                "bytedance tts",
                "doubao tts",
                "text to speech",
                "tts",
                "multilingual tts",
                "dialect",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.String.Input(
                    "text",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Text to speak (1-10000 chars; supports [laughs]/[sighs] tags). "
                        f"Ref pricing ({PRICING_SNAPSHOT_DATE}): 4 credits / 1,000 chars."
                    ),
                ),
                io.Combo.Input(
                    "voice",
                    options=list(SEED_TTS_3_VOICES),
                    default=SEED_TTS_3_DEFAULT_VOICE,
                    tooltip="Preset voice (520 options; suffix indicates primary language).",
                ),
                io.Combo.Input(
                    "language_code",
                    options=list(SEED_TTS_3_LANGUAGE_CODES),
                    default=SEED_TTS_3_DEFAULT_LANGUAGE,
                    tooltip=(
                        "Language or dialect code (auto detects from text; supports regional "
                        "accents such as zh-CN-x-sichuan or yue)."
                    ),
                ),
                io.Float.Input(
                    "speed",
                    default=1.0,
                    min=SEED_TTS_3_SPEED_RANGE[0],
                    max=SEED_TTS_3_SPEED_RANGE[1],
                    step=0.05,
                    tooltip="Speech speed multiplier from 0.5 to 2.0 (1.0 = normal).",
                ),
                io.Int.Input(
                    "pitch",
                    default=0,
                    min=SEED_TTS_3_PITCH_RANGE[0],
                    max=SEED_TTS_3_PITCH_RANGE[1],
                    step=1,
                    tooltip="Pitch shift in integer semitones from -12 to +12 (0 = normal).",
                ),
                io.Float.Input(
                    "volume",
                    default=1.0,
                    min=SEED_TTS_3_VOLUME_RANGE[0],
                    max=SEED_TTS_3_VOLUME_RANGE[1],
                    step=0.05,
                    tooltip="Volume multiplier from 0.5 to 2.0 (1.0 = normal).",
                ),
                io.Combo.Input(
                    "output_format",
                    options=list(SEED_TTS_3_FORMATS),
                    default=SEED_TTS_3_DEFAULT_FORMAT,
                    tooltip="Output format: mp3 (24 kHz) or ogg_opus (48 kHz).",
                ),
                io.String.Input(
                    "style_instructions",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip=(
                        "Optional tone/emotion/pace direction (<=1000 chars; not billed; "
                        "omitted when blank)."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_audio_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        text: Any = "",
        voice: Any = SEED_TTS_3_DEFAULT_VOICE,
        language_code: Any = SEED_TTS_3_DEFAULT_LANGUAGE,
        speed: Any = 1.0,
        pitch: Any = 0,
        volume: Any = 1.0,
        output_format: Any = SEED_TTS_3_DEFAULT_FORMAT,
        style_instructions: Any = "",
        filename: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        text_val = str(_unwrap_scalar("text", text, ""))
        voice_val = str(_unwrap_scalar("voice", voice, SEED_TTS_3_DEFAULT_VOICE))
        lang_val = str(_unwrap_scalar("language_code", language_code, SEED_TTS_3_DEFAULT_LANGUAGE))
        speed_val = _unwrap_scalar("speed", speed, 1.0)
        pitch_val = _unwrap_scalar("pitch", pitch, 0)
        volume_val = _unwrap_scalar("volume", volume, 1.0)
        format_val = str(_unwrap_scalar("output_format", output_format, SEED_TTS_3_DEFAULT_FORMAT))
        style_val = str(_unwrap_scalar("style_instructions", style_instructions, ""))
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _validate_finite_float(
            "poll_interval", _unwrap_scalar("poll_interval", poll_interval, 3.0), 1.0, 60.0
        )
        timeout_val = _validate_int_in_range(
            "timeout", _unwrap_scalar("timeout", timeout, 600), 30, 3600
        )

        model_id, input_data = validate_seed_tts_3_params(
            text=text_val,
            voice=voice_val,
            speed=speed_val,
            pitch=pitch_val,
            volume=volume_val,
            language_code=lang_val,
            output_format=format_val,
            style_instructions=style_val,
        )

        return await _run_audio_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


class PoYoGeminiTTS(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GeminiTTS",
            display_name="PoYo Gemini 3.8 TTS",
            category=f"{CATEGORY}/Audio",
            description=(
                "Generate native WAV speech with Google Gemini 3.8 Flash / Flash Lite TTS on "
                "PoYo (30 prebuilt voices + natural-language style instructions). Ref pricing "
                f"({PRICING_SNAPSHOT_DATE}): flash=9, flash-lite=6 PoYo credits per 1,000 "
                "characters (includes style_instructions)."
            ),
            search_aliases=[
                "gemini",
                "gemini tts",
                "gemini 3.8",
                "google tts",
                "text to speech",
                "tts",
                "wav speech",
            ],
            is_api_node=False,
            is_output_node=False,
            not_idempotent=True,
            is_input_list=True,
            hidden=[io.Hidden.unique_id],
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=list(GEMINI_TTS_VARIANTS),
                    default="flash",
                    tooltip="Maps to gemini-3.8-flash-tts or gemini-3.8-flash-lite-tts.",
                ),
                io.String.Input(
                    "text",
                    default="",
                    multiline=True,
                    tooltip=(
                        "Single-speaker transcript (up to 8192 input tokens). Ref pricing "
                        f"({PRICING_SNAPSHOT_DATE}): flash=9 / flash-lite=6 credits / 1,000 chars."
                    ),
                ),
                io.Combo.Input(
                    "voice",
                    options=list(GEMINI_TTS_VOICES),
                    default=GEMINI_TTS_DEFAULT_VOICE,
                    tooltip="Prebuilt Gemini voice (30 voices; default Kore).",
                ),
                io.String.Input(
                    "style_instructions",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip=(
                        "Optional global delivery style separate from transcript (omitted when "
                        "blank; counts toward billed characters when provided)."
                    ),
                ),
                io.Boolean.Input(
                    "enable_safety_checker",
                    default=True,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Enable input safety checking (default True; disabling may require "
                        "account authorization)."
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Optional filename under ComfyUI/output/poyo/.",
                ),
                io.Float.Input(
                    "poll_interval",
                    default=3.0,
                    min=1.0,
                    max=60.0,
                    step=1.0,
                    optional=True,
                    advanced=True,
                    tooltip="Status polling interval in seconds.",
                ),
                io.Int.Input(
                    "timeout",
                    default=600,
                    min=30,
                    max=3600,
                    optional=True,
                    advanced=True,
                    tooltip="Maximum wait time in seconds before returning a recovery error.",
                ),
            ],
            outputs=_standard_audio_outputs(),
        )

    @classmethod
    async def execute(
        cls,
        variant: Any = "flash",
        text: Any = "",
        voice: Any = GEMINI_TTS_DEFAULT_VOICE,
        style_instructions: Any = "",
        enable_safety_checker: Any = True,
        filename: Any = "",
        poll_interval: Any = 3.0,
        timeout: Any = 600,
    ) -> io.NodeOutput:
        variant_val = str(_unwrap_scalar("variant", variant, "flash"))
        text_val = str(_unwrap_scalar("text", text, ""))
        voice_val = str(_unwrap_scalar("voice", voice, GEMINI_TTS_DEFAULT_VOICE))
        style_val = str(_unwrap_scalar("style_instructions", style_instructions, ""))
        safety_val = _unwrap_scalar("enable_safety_checker", enable_safety_checker, True)
        filename_val = str(_unwrap_scalar("filename", filename, ""))
        poll_interval_val = _validate_finite_float(
            "poll_interval", _unwrap_scalar("poll_interval", poll_interval, 3.0), 1.0, 60.0
        )
        timeout_val = _validate_int_in_range(
            "timeout", _unwrap_scalar("timeout", timeout, 600), 30, 3600
        )

        model_id, input_data = validate_gemini_tts_params(
            variant=variant_val,
            text=text_val,
            voice=voice_val,
            style_instructions=style_val,
            enable_safety_checker=safety_val,
        )

        return await _run_audio_job(
            cls,
            model_id=model_id,
            input_data=input_data,
            filename=filename_val,
            poll_interval=poll_interval_val,
            timeout=timeout_val,
        )


AUDIO_NODE_CLASSES: list[type[io.ComfyNode]] = [
    PoYoElevenLabsTTS,
    PoYoElevenLabsMusic,
    PoYoMiniMaxMusic,
    PoYoSeedTTS3,
    PoYoGeminiTTS,
]
