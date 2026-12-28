from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from comfy_api.v0_0_2 import ComfyAPI, ComfyExtension, io, ui

from .catalog import model_options, resolve_model
from .client import DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES, PoYoClient, PoYoError
from .media import (
    audio_to_wav,
    bytes_to_audio,
    bytes_to_image_tensor,
    first_file_url,
    image_tensor_to_png,
    parse_json_object,
    save_to_comfy_output,
)

api = ComfyAPI()
CATEGORY = "PoYo AI"
logger = logging.getLogger("poyo_nodes")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _task_id(response: dict[str, Any]) -> str:
    task_id = str(response.get("task_id") or "")
    if not task_id:
        raise PoYoError("PoYo submit response did not contain a task_id.")
    return task_id


def _apply_prompt(input_data: dict[str, Any], prompt: str) -> dict[str, Any]:
    if prompt.strip():
        input_data["prompt"] = prompt.strip()
    return input_data


async def _upload_connected_media(
    client: PoYoClient,
    input_data: dict[str, Any],
    media_field: str,
    image: Any | None,
    audio: dict[str, Any] | None,
) -> None:
    if image is not None and audio is not None:
        raise ValueError("Connect either IMAGE or AUDIO, not both.")
    uploaded: dict[str, Any] | None = None
    if image is not None:
        content = await asyncio.to_thread(image_tensor_to_png, image)
        uploaded = await asyncio.to_thread(
            client.upload_bytes, content, file_name="comfyui-input.png", content_type="image/png"
        )
    elif audio is not None:
        content = await asyncio.to_thread(audio_to_wav, audio)
        uploaded = await asyncio.to_thread(
            client.upload_bytes, content, file_name="comfyui-input.wav", content_type="audio/wav"
        )
    if uploaded is None:
        return
    url = first_file_url(uploaded)
    if not url:
        raise PoYoError("PoYo upload response did not contain a file URL.")
    input_data[media_field] = [url] if media_field.endswith("_urls") else url


async def _wait_for_result(
    client: PoYoClient,
    task_id: str,
    poll_interval: float,
    timeout: float,
) -> dict[str, Any]:
    async def progress(value: float, max_value: float) -> None:
        await api.execution.set_progress(value=value, max_value=max_value)

    return await client.wait(
        task_id,
        poll_interval=poll_interval,
        timeout=timeout,
        progress=progress,
    )


class PoYoSubmitJob(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_SubmitJob",
            display_name="PoYo Submit Job",
            category=f"{CATEGORY}/Jobs",
            description=(
                "Submit any model using its existing PoYo catalog model ID and input schema."
            ),
            not_idempotent=True,
            inputs=[
                io.String.Input("model_id", default=""),
                io.String.Input("input_json", default="{}", multiline=True),
                io.String.Input("prompt", default="", multiline=True, optional=True),
                io.String.Input("callback_url", default="", advanced=True, optional=True),
            ],
            outputs=[
                io.String.Output(display_name="task_id"),
                io.String.Output(display_name="status"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls, model_id: str, input_json: str, prompt: str = "", callback_url: str = ""
    ) -> io.NodeOutput:
        input_data = _apply_prompt(parse_json_object(input_json, "input_json"), prompt)
        response = await asyncio.to_thread(
            PoYoClient().submit, model_id.strip(), input_data, callback_url=callback_url.strip()
        )
        return io.NodeOutput(
            _task_id(response), str(response.get("status") or "not_started"), _json(response)
        )


class PoYoGetJobStatus(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GetJobStatus",
            display_name="PoYo Get Job Status",
            category=f"{CATEGORY}/Jobs",
            inputs=[io.String.Input("task_id", default="")],
            outputs=[
                io.String.Output(display_name="status"),
                io.String.Output(display_name="files_json"),
                io.String.Output(display_name="output_json"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(cls, task_id: str) -> io.NodeOutput:
        result = await asyncio.to_thread(PoYoClient().status, task_id.strip())
        return io.NodeOutput(
            str(result.get("status") or ""),
            _json(result.get("files") or []),
            _json(result.get("output")),
            _json(result),
        )


class PoYoAwaitJob(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_AwaitJob",
            display_name="PoYo Await Job",
            category=f"{CATEGORY}/Jobs",
            description=(
                "Wait while the task is not_started/running; finish on finished and raise on "
                "failed."
            ),
            not_idempotent=True,
            inputs=[
                io.String.Input("task_id", default=""),
                io.Float.Input("poll_interval", default=3.0, min=1.0, max=60.0, step=1.0),
                io.Int.Input("timeout", default=3600, min=1, max=86400),
            ],
            outputs=[
                io.String.Output(display_name="status"),
                io.String.Output(display_name="files_json"),
                io.String.Output(display_name="output_json"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(cls, task_id: str, poll_interval: float, timeout: int) -> io.NodeOutput:
        client = PoYoClient()

        result = await _wait_for_result(
            client, task_id.strip(), poll_interval=poll_interval, timeout=timeout
        )
        return io.NodeOutput(
            str(result.get("status") or ""),
            _json(result.get("files") or []),
            _json(result.get("output")),
            _json(result),
        )


class PoYoRunModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_RunModel",
            display_name="PoYo Run Any Model",
            category=f"{CATEGORY}/Generate",
            description=(
                "Generic catalog-backed node for every current and future PoYo generation model."
            ),
            not_idempotent=True,
            inputs=[
                io.String.Input("model_id", default=""),
                io.String.Input("input_json", default="{}", multiline=True),
                io.String.Input("prompt", default="", multiline=True, optional=True),
                io.String.Input("media_field", default="image_urls", advanced=True),
                io.Image.Input("image", optional=True),
                io.Audio.Input("audio", optional=True),
                io.Boolean.Input("wait_for_result", default=True),
                io.Float.Input("poll_interval", default=3.0, min=1.0, max=60.0, step=1.0),
                io.Int.Input("timeout", default=3600, min=1, max=86400),
            ],
            outputs=[
                io.String.Output(display_name="task_id"),
                io.String.Output(display_name="status"),
                io.String.Output(display_name="files_json"),
                io.String.Output(display_name="output_json"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        model_id: str,
        input_json: str,
        prompt: str = "",
        media_field: str = "image_urls",
        image: Any | None = None,
        audio: dict[str, Any] | None = None,
        wait_for_result: bool = True,
        poll_interval: float = 3.0,
        timeout: int = 3600,
    ) -> io.NodeOutput:
        client = PoYoClient()
        input_data = _apply_prompt(parse_json_object(input_json, "input_json"), prompt)
        await _upload_connected_media(client, input_data, media_field.strip(), image, audio)
        submitted = await asyncio.to_thread(client.submit, model_id.strip(), input_data)
        task_id = _task_id(submitted)
        result = submitted
        if wait_for_result:
            result = await _wait_for_result(client, task_id, poll_interval, timeout)
        return io.NodeOutput(
            task_id,
            str(result.get("status") or ""),
            _json(result.get("files") or []),
            _json(result.get("output")),
            _json(result),
        )


class PoYoGenerateImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GenerateImage",
            display_name="PoYo Generate Image",
            category=f"{CATEGORY}/Generate",
            not_idempotent=True,
            inputs=[
                io.Combo.Input("model", options=model_options("image")),
                io.String.Input("prompt", default="", multiline=True),
                io.Image.Input("image", optional=True),
                io.String.Input("model_id_override", default="", advanced=True, optional=True),
                io.String.Input("input_json", default="{}", multiline=True, advanced=True),
                io.String.Input("media_field", default="image_urls", advanced=True),
                io.Float.Input("poll_interval", default=3.0, min=1.0, max=60.0, step=1.0),
                io.Int.Input("timeout", default=3600, min=1, max=86400),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="task_id"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        prompt: str,
        image: Any | None = None,
        model_id_override: str = "",
        input_json: str = "{}",
        media_field: str = "image_urls",
        poll_interval: float = 3.0,
        timeout: int = 3600,
    ) -> io.NodeOutput:
        model_id = resolve_model(model, model_id_override)
        input_data = _apply_prompt(parse_json_object(input_json, "input_json"), prompt)
        client = PoYoClient()
        await _upload_connected_media(client, input_data, media_field.strip(), image, None)
        submitted = await asyncio.to_thread(client.submit, model_id, input_data)
        task_id = _task_id(submitted)
        result = await _wait_for_result(client, task_id, poll_interval, timeout)
        url = first_file_url(result)
        if not url:
            raise PoYoError(f"PoYo task {task_id} finished without an image file URL.")
        content = await asyncio.to_thread(client.download, url)
        output = await asyncio.to_thread(bytes_to_image_tensor, content)
        return io.NodeOutput(output, task_id, _json(result), ui=ui.PreviewImage(output, cls=cls))


class PoYoGenerateVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GenerateVideo",
            display_name="PoYo Generate Video",
            category=f"{CATEGORY}/Generate",
            not_idempotent=True,
            inputs=[
                io.Combo.Input("model", options=model_options("video")),
                io.String.Input("prompt", default="", multiline=True),
                io.Image.Input("image", optional=True),
                io.String.Input("model_id_override", default="", advanced=True, optional=True),
                io.String.Input("input_json", default="{}", multiline=True, advanced=True),
                io.String.Input("media_field", default="image_urls", advanced=True),
                io.String.Input("filename", default="", advanced=True, optional=True),
                io.Float.Input("poll_interval", default=3.0, min=1.0, max=60.0, step=1.0),
                io.Int.Input("timeout", default=3600, min=1, max=86400),
            ],
            outputs=[
                io.String.Output(display_name="file_url"),
                io.String.Output(display_name="local_path"),
                io.String.Output(display_name="task_id"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        prompt: str,
        image: Any | None = None,
        model_id_override: str = "",
        input_json: str = "{}",
        media_field: str = "image_urls",
        filename: str = "",
        poll_interval: float = 3.0,
        timeout: int = 3600,
    ) -> io.NodeOutput:
        model_id = resolve_model(model, model_id_override)
        input_data = _apply_prompt(parse_json_object(input_json, "input_json"), prompt)
        client = PoYoClient()
        await _upload_connected_media(client, input_data, media_field.strip(), image, None)
        submitted = await asyncio.to_thread(client.submit, model_id, input_data)
        task_id = _task_id(submitted)
        result = await _wait_for_result(client, task_id, poll_interval, timeout)
        url = first_file_url(result)
        if not url:
            raise PoYoError(f"PoYo task {task_id} finished without a video file URL.")
        content = await asyncio.to_thread(
            client.download, url, max_bytes=DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES
        )
        path = await asyncio.to_thread(save_to_comfy_output, content, url, filename)
        return io.NodeOutput(url, path, task_id, _json(result))


class PoYoGenerateAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_GenerateAudio",
            display_name="PoYo Generate Audio",
            category=f"{CATEGORY}/Generate",
            not_idempotent=True,
            inputs=[
                io.Combo.Input("model", options=model_options("audio")),
                io.String.Input("prompt", default="", multiline=True),
                io.Audio.Input("audio", optional=True),
                io.String.Input("model_id_override", default="", advanced=True, optional=True),
                io.String.Input("input_json", default="{}", multiline=True, advanced=True),
                io.String.Input("media_field", default="audio_url", advanced=True),
                io.Float.Input("poll_interval", default=3.0, min=1.0, max=60.0, step=1.0),
                io.Int.Input("timeout", default=3600, min=1, max=86400),
            ],
            outputs=[
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="task_id"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        prompt: str,
        audio: dict[str, Any] | None = None,
        model_id_override: str = "",
        input_json: str = "{}",
        media_field: str = "audio_url",
        poll_interval: float = 3.0,
        timeout: int = 3600,
    ) -> io.NodeOutput:
        model_id = resolve_model(model, model_id_override)
        input_data = _apply_prompt(parse_json_object(input_json, "input_json"), prompt)
        client = PoYoClient()
        await _upload_connected_media(client, input_data, media_field.strip(), None, audio)
        submitted = await asyncio.to_thread(client.submit, model_id, input_data)
        task_id = _task_id(submitted)
        result = await _wait_for_result(client, task_id, poll_interval, timeout)
        url = first_file_url(result)
        if not url:
            raise PoYoError(f"PoYo task {task_id} finished without an audio file URL.")
        content = await asyncio.to_thread(client.download, url)
        output = await asyncio.to_thread(bytes_to_audio, content)
        return io.NodeOutput(output, task_id, _json(result), ui=ui.PreviewAudio(output, cls=cls))


class PoYoUploadMedia(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_UploadMedia",
            display_name="PoYo Upload Media",
            category=f"{CATEGORY}/Files",
            not_idempotent=True,
            inputs=[
                io.Image.Input("image", optional=True),
                io.Audio.Input("audio", optional=True),
                io.String.Input("file_path", default="", optional=True),
            ],
            outputs=[
                io.String.Output(display_name="file_url"),
                io.String.Output(display_name="response_json"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        image: Any | None = None,
        audio: dict[str, Any] | None = None,
        file_path: str = "",
    ) -> io.NodeOutput:
        supplied = sum((image is not None, audio is not None, bool(file_path.strip())))
        if supplied != 1:
            raise ValueError("Provide exactly one of image, audio, or file_path.")
        client = PoYoClient()
        if image is not None:
            content = await asyncio.to_thread(image_tensor_to_png, image)
            response = await asyncio.to_thread(
                client.upload_bytes,
                content,
                file_name="comfyui-input.png",
                content_type="image/png",
            )
        elif audio is not None:
            content = await asyncio.to_thread(audio_to_wav, audio)
            response = await asyncio.to_thread(
                client.upload_bytes,
                content,
                file_name="comfyui-input.wav",
                content_type="audio/wav",
            )
        else:
            response = await asyncio.to_thread(client.upload_file, file_path.strip())
        url = first_file_url(response)
        if not url:
            raise PoYoError("PoYo upload response did not contain a file URL.")
        return io.NodeOutput(url, _json(response))


class PoYoSaveResultFile(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_SaveResultFile",
            display_name="PoYo Save Result File",
            category=f"{CATEGORY}/Files",
            is_output_node=True,
            not_idempotent=True,
            inputs=[
                io.String.Input("file_url", default=""),
                io.String.Input("filename", default="", optional=True),
            ],
            outputs=[io.String.Output(display_name="local_path")],
        )

    @classmethod
    async def execute(cls, file_url: str, filename: str = "") -> io.NodeOutput:
        client = PoYoClient()
        content = await asyncio.to_thread(
            client.download, file_url.strip(), max_bytes=DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES
        )
        path = await asyncio.to_thread(save_to_comfy_output, content, file_url, filename)
        return io.NodeOutput(path)


class PoYoChat(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PoYo_Chat",
            display_name="PoYo Chat",
            category=f"{CATEGORY}/Chat",
            not_idempotent=True,
            inputs=[
                io.Combo.Input("model", options=model_options(service_type="chat")),
                io.Combo.Input(
                    "protocol",
                    options=["openai-chat", "openai-responses", "anthropic", "gemini"],
                ),
                io.String.Input("request_json", default="{}", multiline=True),
                io.String.Input("model_id_override", default="", advanced=True, optional=True),
            ],
            outputs=[io.String.Output(display_name="response_json")],
        )

    @classmethod
    async def execute(
        cls, model: str, protocol: str, request_json: str, model_id_override: str = ""
    ) -> io.NodeOutput:
        model_id = resolve_model(model, model_id_override)
        request = parse_json_object(request_json, "request_json")
        response = await asyncio.to_thread(PoYoClient().chat, model_id, protocol, request)
        return io.NodeOutput(_json(response))


class PoYoExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        legacy_nodes: list[type[io.ComfyNode]] = [
            PoYoSubmitJob,
            PoYoGetJobStatus,
            PoYoAwaitJob,
            PoYoRunModel,
            PoYoGenerateImage,
            PoYoGenerateVideo,
            PoYoGenerateAudio,
            PoYoUploadMedia,
            PoYoSaveResultFile,
            PoYoChat,
        ]
        try:
            from .model_nodes import get_all_dedicated_node_classes

            return [*legacy_nodes, *get_all_dedicated_node_classes()]
        except Exception:
            logger.exception(
                "Failed to load dedicated PoYo model nodes; continuing with legacy nodes only."
            )
            return legacy_nodes


async def comfy_entrypoint() -> PoYoExtension:
    return PoYoExtension()
