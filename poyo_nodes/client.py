from __future__ import annotations

import asyncio
import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .config import PoYoConfig, load_config

WAITING_STATUSES = frozenset({"not_started", "running"})
TERMINAL_STATUSES = frozenset({"finished", "failed"})


class PoYoError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _error_message(payload: object, fallback: str) -> str:
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message") or payload.get("msg")
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("detail")
        if detail:
            return str(detail)
    return fallback


def _unwrap(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else payload


class PoYoClient:
    def __init__(
        self,
        config: PoYoConfig | None = None,
        *,
        timeout: float = 45,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.config = config or load_config()
        self.timeout = timeout
        self._opener = opener

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
        query: dict[str, Any] | None = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        if query:
            url = f"{url}?{urlencode({k: v for k, v in query.items() if v not in (None, '')})}"
        request_headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
            "X-PoYo-Source": "comfyui",
        }
        request_headers.update(headers or {})
        body = raw_body
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            request_headers["Content-Type"] = "application/json"

        last_error: PoYoError | None = None
        for attempt in range(max(1, retries)):
            try:
                request = Request(url, data=body, headers=request_headers, method=method)
                with self._opener(request, timeout=self.timeout) as response:
                    content = response.read()
                payload = json.loads(content.decode("utf-8")) if content else {}
                if not isinstance(payload, dict):
                    raise PoYoError("PoYo returned a non-object JSON response")
                return payload
            except HTTPError as exc:
                try:
                    payload = json.loads(exc.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = {}
                retry_after_value = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    retry_after = float(retry_after_value) if retry_after_value else None
                except ValueError:
                    retry_after = None
                last_error = PoYoError(
                    _error_message(payload, f"PoYo request failed with HTTP {exc.code}"),
                    status_code=exc.code,
                    retry_after=retry_after,
                )
                if attempt + 1 >= retries or (exc.code != 429 and exc.code < 500):
                    raise last_error from exc
                time.sleep(retry_after if retry_after is not None else 2**attempt)
            except (URLError, TimeoutError, OSError) as exc:
                last_error = PoYoError(f"Unable to reach PoYo: {exc}")
                if attempt + 1 >= retries:
                    raise last_error from exc
                time.sleep(2**attempt)
        raise last_error or PoYoError("PoYo request failed")

    def account(self) -> dict[str, Any]:
        return _unwrap(self._request("GET", "/api/user/balance"))

    def list_models(
        self,
        *,
        category: str = "",
        service_type: str = "",
        query: str = "",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        cursor = ""
        while len(items) < limit:
            payload = _unwrap(
                self._request(
                    "GET",
                    "/v1/catalog/models",
                    query={
                        "category": category,
                        "service_type": service_type,
                        "q": query,
                        "limit": min(100, limit - len(items)),
                        "cursor": cursor,
                    },
                )
            )
            page = payload.get("items")
            if isinstance(page, list):
                items.extend(item for item in page if isinstance(item, dict))
            cursor = str(payload.get("next_cursor") or "")
            if not cursor:
                break
        return items[:limit]

    def get_model(self, model_id: str) -> dict[str, Any]:
        encoded = "/".join(quote(part, safe="") for part in model_id.split("/"))
        return _unwrap(self._request("GET", f"/v1/catalog/models/{encoded}"))

    def submit(
        self,
        model: str,
        input_data: dict[str, Any],
        *,
        callback_url: str = "",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "input": input_data}
        if callback_url:
            body["callback_url"] = callback_url
        return _unwrap(
            self._request(
                "POST",
                "/api/generate/submit",
                json_body=body,
                headers={"Idempotency-Key": idempotency_key or str(uuid.uuid4())},
            )
        )

    def status(self, task_id: str) -> dict[str, Any]:
        return _unwrap(self._request("GET", f"/api/generate/status/{task_id}"))

    async def wait(
        self,
        task_id: str,
        *,
        poll_interval: float = 3,
        timeout: float = 3600,
        progress: Callable[[float, float], Any] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        while True:
            task = await asyncio.to_thread(self.status, task_id)
            status = str(task.get("status") or "")
            if status == "finished":
                return task
            if status == "failed":
                raise PoYoError(str(task.get("error_message") or f"PoYo task {task_id} failed"))
            if status not in WAITING_STATUSES:
                raise PoYoError(f"Unexpected PoYo task status: {status or '(empty)'}")
            elapsed = time.monotonic() - started_at
            if elapsed >= timeout:
                raise PoYoError(f"Timed out waiting for PoYo task {task_id}")
            if progress:
                maybe_awaitable = progress(min(elapsed, timeout), timeout)
                if hasattr(maybe_awaitable, "__await__"):
                    await maybe_awaitable
            await asyncio.sleep(max(1, poll_interval))

    def upload_bytes(
        self,
        content: bytes,
        *,
        file_name: str,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        mime = content_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
        boundary = f"----poyo-comfyui-{uuid.uuid4()}"
        safe_name = file_name.replace('"', "_").replace("\r", "_").replace("\n", "_")
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
        body = prefix + content + f"\r\n--{boundary}--\r\n".encode("ascii")
        return _unwrap(
            self._request(
                "POST",
                "/api/common/upload/stream",
                raw_body=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
        )

    def upload_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve()
        return self.upload_bytes(path.read_bytes(), file_name=path.name)

    def download(self, url: str) -> bytes:
        request = Request(
            url,
            headers={"Accept": "*/*", "User-Agent": "PoYo-ComfyUI/1.0"},
            method="GET",
        )
        with self._opener(request, timeout=self.timeout) as response:
            return response.read()

    def chat(self, model: str, protocol: str, input_data: dict[str, Any]) -> dict[str, Any]:
        body = dict(input_data)
        body["model"] = model
        body["stream"] = False
        paths = {
            "openai-chat": "/v1/chat/completions",
            "openai-responses": "/v1/responses",
            "anthropic": "/v1/messages",
            "gemini": f"/v1beta/models/{quote(model, safe='')}:generateContent",
        }
        if protocol not in paths:
            raise PoYoError(f"Unsupported chat protocol: {protocol}")
        return self._request(
            "POST",
            paths[protocol],
            json_body=body,
            headers={"Idempotency-Key": str(uuid.uuid4())},
        )
