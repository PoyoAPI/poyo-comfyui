from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import logging
import mimetypes
import re
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from .config import DEFAULT_BASE_URL, PoYoConfig, load_config

logger = logging.getLogger("poyo_nodes")

WAITING_STATUSES = frozenset({"not_started", "running"})
TERMINAL_STATUSES = frozenset({"finished", "failed"})
SUCCESS_BUSINESS_CODES = frozenset({0, 200, "0", "200"})
DEFAULT_MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_VIDEO_DOWNLOAD_BYTES = 500 * 1024 * 1024
MAX_DOWNLOAD_REDIRECTS = 5
RECENT_TASKS_PATH = Path.home() / ".poyo" / "comfyui-recent-tasks.jsonl"
MAX_RECENT_TASKS = 50

_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"',;]+", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SENSITIVE_KEYS = frozenset(
    {"api_key", "authorization", "token", "access_token", "secret", "email"}
)


class PoYoError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        task_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.task_id = task_id


def sanitize_text(text: str, *, api_key: str = "") -> str:
    cleaned = str(text)
    if api_key and len(api_key) >= 6:
        cleaned = cleaned.replace(api_key, "[redacted-key]")
    cleaned = _BEARER_RE.sub(r"\1[redacted-token]", cleaned)
    cleaned = _SK_KEY_RE.sub("[redacted-key]", cleaned)
    cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
    return cleaned


def sanitize_payload(value: Any, *, api_key: str = "") -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                continue
            sanitized[key] = sanitize_payload(item, api_key=api_key)
        return sanitized
    if isinstance(value, list):
        return [sanitize_payload(item, api_key=api_key) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, api_key=api_key)
    return value


def _error_message(payload: object, fallback: str) -> str:
    if isinstance(payload, dict):
        detail = (
            payload.get("detail")
            or payload.get("message")
            or payload.get("msg")
            or payload.get("error_message")
        )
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


def _check_business_code(payload: dict[str, Any], *, api_key: str = "") -> None:
    if "code" not in payload or payload["code"] is None:
        return
    code = payload["code"]
    if code in SUCCESS_BUSINESS_CODES:
        return
    message = sanitize_text(
        _error_message(payload, f"PoYo API returned error code {code}"),
        api_key=api_key,
    )
    status_code = code if isinstance(code, int) and 100 <= code <= 599 else None
    raise PoYoError(message, status_code=status_code)


_BLOCKED_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)
# RFC 2544 benchmarking range used by Clash/Mihomo/Sing-box/Surge TUN Fake-IP DNS resolvers.
_TUN_FAKE_IP_NETWORK = ipaddress.ip_network("198.18.0.0/15")


def _is_blocked_ip(ip_str: str, *, allow_tun_fake_ip: bool = False) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if any(ip in net for net in _BLOCKED_NETWORKS):
        return True
    if not allow_tun_fake_ip and isinstance(ip, ipaddress.IPv4Address):
        if ip in _TUN_FAKE_IP_NETWORK:
            return True
    return False


def _validate_download_url(
    url: str,
    *,
    allowed_http_host: str | None = None,
    resolve_dns: bool = False,
) -> str:
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if scheme == "https":
        pass
    elif scheme == "http" and allowed_http_host and host == allowed_http_host.lower():
        pass
    else:
        raise PoYoError(
            f"Blocked download URL scheme '{scheme or '(none)'}': only HTTPS is allowed."
        )
    if not host:
        raise PoYoError("Download URL must include a valid hostname.")

    allow_local_host = bool(allowed_http_host and host == allowed_http_host.lower())
    if not allow_local_host:
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            raise PoYoError(f"Blocked download target host: {host}")
        if _is_blocked_ip(host):
            raise PoYoError(f"Blocked download target IP: {host}")
        if resolve_dns:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80))
            except OSError as exc:
                raise PoYoError(f"Unable to resolve download host '{host}': {exc}") from exc
            for _family, _type, _proto, _canon, sockaddr in infos:
                addr = str(sockaddr[0]).split("%", 1)[0]
                if _is_blocked_ip(addr, allow_tun_fake_ip=True):
                    raise PoYoError(f"Blocked download target resolving to private IP: {host}")
    return url.strip()


def _read_limited(response: Any, max_bytes: int) -> bytes:
    read_fn = response.read
    supports_size = False
    try:
        params = list(inspect.signature(read_fn).parameters.values())
        supports_size = any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
            for p in params
        )
    except (TypeError, ValueError):
        supports_size = True

    if not supports_size:
        data = read_fn()
        if len(data) > max_bytes:
            raise PoYoError(f"Downloaded file exceeds limit of {max_bytes} bytes.")
        return data

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = read_fn(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PoYoError(f"Downloaded file exceeds limit of {max_bytes} bytes.")
        chunks.append(chunk)
    return b"".join(chunks)


class _SafeRedirectHandler(HTTPRedirectHandler):
    def __init__(self, *, allowed_http_host: str | None, resolve_dns: bool) -> None:
        super().__init__()
        self._allowed_http_host = allowed_http_host
        self._resolve_dns = resolve_dns
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._hops += 1
        if self._hops > MAX_DOWNLOAD_REDIRECTS:
            raise PoYoError("Too many redirects while downloading PoYo result.")
        resolved_url = urljoin(req.full_url, newurl)
        _validate_download_url(
            resolved_url,
            allowed_http_host=self._allowed_http_host,
            resolve_dns=self._resolve_dns,
        )
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def record_recent_task(
    task_id: str,
    *,
    model: str = "",
    status: str = "",
    file_urls: list[str] | None = None,
    base_url: str = "",
    journal_path: Path | None = None,
) -> None:
    """Persist minimal recovery metadata locally so users can recover paid tasks after errors."""
    if not task_id:
        return
    target = RECENT_TASKS_PATH if journal_path is None else journal_path
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_id": task_id,
        "model": model,
        "status": status,
        "file_urls": list(file_urls or []),
        "base_url": base_url,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, Any]] = []
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        existing.append(parsed)
                except json.JSONDecodeError:
                    continue
        updated = False
        for idx, item in enumerate(existing):
            if item.get("task_id") == task_id:
                merged = dict(item)
                merged["ts"] = entry["ts"]
                if model:
                    merged["model"] = model
                if status:
                    merged["status"] = status
                if file_urls:
                    merged["file_urls"] = list(file_urls)
                if base_url:
                    merged["base_url"] = base_url
                existing[idx] = merged
                updated = True
                break
        if not updated:
            existing.append(entry)
        trimmed = existing[-MAX_RECENT_TASKS:]
        target.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in trimmed) + "\n",
            encoding="utf-8",
        )
        try:
            target.chmod(0o600)
        except OSError:
            pass
    except OSError:
        # Never fail a task because the local home directory is read-only.
        pass


def format_recovery_message(
    reason: str,
    *,
    task_id: str,
    status: str = "",
    file_url: str = "",
) -> str:
    parts = [reason, f"task_id={task_id}"]
    if status:
        parts.append(f"status={status}")
    if file_url:
        parts.append(f"file_url={file_url}")
    parts.append(
        "Remote task may still be running or already billed. Do NOT re-run generation; "
        "paste task_id into PoYo Get Job Status / PoYo Await Job / PoYo Save Result File "
        "to recover your paid result."
    )
    return " | ".join(parts)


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
        include_auth: bool = True,
        non_idempotent_submit: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        if query:
            url = f"{url}?{urlencode({k: v for k, v in query.items() if v not in (None, '')})}"
        request_headers = {
            "Accept": "application/json",
            "User-Agent": "PoYo-ComfyUI/1.0",
            "X-PoYo-Source": "comfyui",
        }
        if include_auth and self.config.api_key:
            request_headers["Authorization"] = f"Bearer {self.config.api_key}"
        request_headers.update(headers or {})
        body = raw_body
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            request_headers["Content-Type"] = "application/json"

        api_key = self.config.api_key
        effective_retries = 1 if non_idempotent_submit else max(1, retries)
        last_error: PoYoError | None = None
        for attempt in range(effective_retries):
            try:
                request = Request(url, data=body, headers=request_headers, method=method)
                with self._opener(request, timeout=self.timeout) as response:
                    content = response.read()
                payload = json.loads(content.decode("utf-8")) if content else {}
                if not isinstance(payload, dict):
                    raise PoYoError("PoYo returned a non-object JSON response")
                _check_business_code(payload, api_key=api_key)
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
                raw_msg = sanitize_text(
                    _error_message(payload, f"PoYo request failed with HTTP {exc.code}"),
                    api_key=api_key,
                )
                if non_idempotent_submit:
                    if exc.code == 429:
                        wait_hint = (
                            f" Please retry after {int(retry_after)}s"
                            if retry_after is not None
                            else " Please wait before retrying"
                        )
                        raise PoYoError(
                            f"Rate limited by PoYo API ({raw_msg}).{wait_hint} "
                            "(no task was submitted).",
                            status_code=429,
                            retry_after=retry_after,
                        ) from exc
                    if exc.code >= 500:
                        raise PoYoError(
                            f"PoYo submit result is unknown due to server error HTTP {exc.code} "
                            f"({raw_msg}). Not retrying automatically to avoid duplicate billing; "
                            "please check your PoYo Dashboard History before retrying.",
                            status_code=exc.code,
                            retry_after=retry_after,
                        ) from exc
                last_error = PoYoError(raw_msg, status_code=exc.code, retry_after=retry_after)
                if attempt + 1 >= effective_retries or (exc.code != 429 and exc.code < 500):
                    raise last_error from exc
                time.sleep(retry_after if retry_after is not None else 2**attempt)
            except (URLError, TimeoutError, OSError) as exc:
                safe_exc = sanitize_text(str(exc), api_key=api_key)
                if non_idempotent_submit:
                    raise PoYoError(
                        f"PoYo submit result is unknown due to network/timeout error ({safe_exc}). "
                        "Not retrying automatically to avoid duplicate billing; please check your "
                        "PoYo Dashboard History before retrying."
                    ) from exc
                last_error = PoYoError(f"Unable to reach PoYo: {safe_exc}")
                if attempt + 1 >= effective_retries:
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
        include_auth: bool = True,
        retries: int = 3,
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
                    retries=retries,
                    include_auth=include_auth,
                )
            )
            page = payload.get("items")
            if isinstance(page, list):
                items.extend(item for item in page if isinstance(item, dict))
            cursor = str(payload.get("next_cursor") or "")
            if not cursor:
                break
        return items[:limit]

    @classmethod
    def list_public_models(
        cls,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 3.0,
        limit: int = 1000,
        retries: int = 1,
        opener: Callable[..., Any] = urlopen,
    ) -> list[dict[str, Any]]:
        client = cls(
            PoYoConfig(api_key="", base_url=base_url.rstrip("/")),
            timeout=timeout,
            opener=opener,
        )
        return client.list_models(limit=limit, include_auth=False, retries=retries)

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
        # /api/generate/submit does not deduplicate on Idempotency-Key server-side;
        # never auto-retry paid submissions on timeout/5xx/connection drops.
        response = _unwrap(
            self._request(
                "POST",
                "/api/generate/submit",
                json_body=body,
                headers={"Idempotency-Key": idempotency_key or str(uuid.uuid4())},
                retries=1,
                non_idempotent_submit=True,
            )
        )
        task_id = str(response.get("task_id") or "")
        if task_id:
            record_recent_task(
                task_id,
                model=model,
                status=str(response.get("status") or "not_started"),
                base_url=self.config.base_url,
            )
            logger.info("PoYo task submitted: task_id=%s model=%s", task_id, model)
        return response

    def status(self, task_id: str) -> dict[str, Any]:
        return _unwrap(self._request("GET", f"/api/generate/status/{task_id}"))

    async def wait(
        self,
        task_id: str,
        *,
        poll_interval: float = 3,
        timeout: float = 3600,
        progress: Callable[[float, float], Any] | None = None,
        on_status: Callable[[dict[str, Any], float], Any] | None = None,
        check_interrupted: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        while True:
            if check_interrupted:
                check_interrupted()
            task = await asyncio.to_thread(self.status, task_id)
            status = str(task.get("status") or "")
            elapsed = time.monotonic() - started_at
            if on_status:
                maybe = on_status(task, elapsed)
                if hasattr(maybe, "__await__"):
                    await maybe
            if status == "finished":
                return task
            if status == "failed":
                err_msg = sanitize_text(
                    str(task.get("error_message") or f"PoYo task {task_id} failed"),
                    api_key=self.config.api_key,
                )
                raise PoYoError(f"{err_msg} (task_id={task_id})", task_id=task_id)
            if status not in WAITING_STATUSES:
                raise PoYoError(
                    format_recovery_message(
                        f"Unexpected PoYo task status: {status or '(empty)'}",
                        task_id=task_id,
                        status=status,
                    ),
                    task_id=task_id,
                )
            if elapsed >= timeout:
                raise PoYoError(
                    format_recovery_message(
                        f"Timed out after {int(elapsed)}s waiting for PoYo task",
                        task_id=task_id,
                        status=status,
                    ),
                    task_id=task_id,
                )
            if progress:
                maybe_awaitable = progress(min(elapsed, timeout), timeout)
                if hasattr(maybe_awaitable, "__await__"):
                    await maybe_awaitable
            sleep_for = max(1.0, float(poll_interval))
            if check_interrupted:
                remaining = sleep_for
                while remaining > 0:
                    check_interrupted()
                    step = min(0.5, remaining)
                    await asyncio.sleep(step)
                    remaining -= step
            else:
                await asyncio.sleep(sleep_for)

    def upload_bytes(
        self,
        content: bytes,
        *,
        file_name: str,
        content_type: str | None = None,
        retries: int = 3,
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
                retries=retries,
            )
        )

    def upload_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve()
        return self.upload_bytes(path.read_bytes(), file_name=path.name)

    def download(
        self,
        url: str,
        *,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
        retries: int = 3,
    ) -> bytes:
        base_parsed = urlparse(self.config.base_url)
        allowed_http_host = base_parsed.hostname if base_parsed.scheme.lower() == "http" else None
        use_default_opener = self._opener is urlopen
        validated_url = _validate_download_url(
            url,
            allowed_http_host=allowed_http_host,
            resolve_dns=use_default_opener,
        )

        last_error: PoYoError | None = None
        for attempt in range(max(1, retries)):
            request = Request(
                validated_url,
                headers={"Accept": "*/*", "User-Agent": "PoYo-ComfyUI/1.0"},
                method="GET",
            )
            try:
                if use_default_opener:
                    opener = build_opener(
                        _SafeRedirectHandler(
                            allowed_http_host=allowed_http_host,
                            resolve_dns=True,
                        )
                    )
                    with opener.open(request, timeout=self.timeout) as response:
                        return _read_limited(response, max_bytes)
                with self._opener(request, timeout=self.timeout) as response:
                    return _read_limited(response, max_bytes)
            except PoYoError:
                raise
            except HTTPError as exc:
                last_error = PoYoError(
                    f"Failed to download PoYo result (HTTP {exc.code})",
                    status_code=exc.code,
                )
                if attempt + 1 >= max(1, retries) or (exc.code != 429 and exc.code < 500):
                    raise last_error from exc
                time.sleep(2**attempt)
            except (URLError, TimeoutError, OSError) as exc:
                last_error = PoYoError(
                    f"Network error downloading PoYo result: "
                    f"{sanitize_text(str(exc), api_key=self.config.api_key)}"
                )
                if attempt + 1 >= max(1, retries):
                    raise last_error from exc
                time.sleep(2**attempt)
        raise last_error or PoYoError("Failed to download PoYo result")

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
            retries=1,
            non_idempotent_submit=True,
        )
