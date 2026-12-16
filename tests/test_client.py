import asyncio
import io
import json
from urllib.error import HTTPError, URLError

import pytest

from poyo_nodes import client as client_mod
from poyo_nodes.client import (
    PoYoClient,
    PoYoError,
    format_recovery_message,
    record_recent_task,
    sanitize_payload,
    sanitize_text,
)
from poyo_nodes.config import PoYoConfig


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


class FakeStreamingResponse:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size: int = -1):
        return self._buf.read(size)


def test_submit_uses_existing_route_source_and_idempotency_header():
    seen = []

    def opener(request, timeout):
        seen.append((request, timeout))
        return FakeResponse({"code": 200, "data": {"task_id": "task-1", "status": "not_started"}})

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    result = client.submit("vendor/model", {"prompt": "hello"}, idempotency_key="fixed")

    request, _timeout = seen[0]
    assert request.full_url == "https://api.example/api/generate/submit"
    assert request.headers["Authorization"] == "Bearer secret"
    assert request.headers["X-poyo-source"] == "comfyui"
    assert request.headers["User-agent"] == "PoYo-ComfyUI/1.0"
    assert request.headers["Idempotency-key"] == "fixed"
    assert json.loads(request.data) == {
        "model": "vendor/model",
        "input": {"prompt": "hello"},
    }
    assert result["task_id"] == "task-1"


@pytest.mark.parametrize("failure_kind", ["timeout", "url_error", "http_502", "http_429"])
def test_submit_never_auto_retries_paid_requests(failure_kind, monkeypatch):
    calls = 0
    sleeps = []
    monkeypatch.setattr("poyo_nodes.client.time.sleep", sleeps.append)

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        if failure_kind == "timeout":
            raise TimeoutError("read timed out")
        if failure_kind == "url_error":
            raise URLError("connection reset")
        if failure_kind == "http_502":
            raise HTTPError(
                request.full_url,
                502,
                "bad gateway",
                {},
                io.BytesIO(b'{"detail":"upstream gateway error"}'),
            )
        raise HTTPError(
            request.full_url,
            429,
            "rate limited",
            {"Retry-After": "12"},
            io.BytesIO(b'{"detail":"too many requests"}'),
        )

    client = PoYoClient(PoYoConfig("sk-secret-key-1234", "https://api.example"), opener=opener)
    with pytest.raises(PoYoError) as exc_info:
        client.submit("nano-banana-3", {"prompt": "test prompt"})

    assert calls == 1
    assert sleeps == []
    msg = str(exc_info.value)
    assert "sk-secret-key-1234" not in msg
    if failure_kind == "http_429":
        assert "12s" in msg
        assert "no task was submitted" in msg
    else:
        assert "duplicate billing" in msg
        assert "Dashboard History" in msg


def test_http_200_business_error_code_raises_and_does_not_retry_submit():
    calls = 0

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        return FakeResponse(
            {"code": 500, "message": "Insufficient credits for sk-leak-99999999"}
        )

    client = PoYoClient(PoYoConfig("sk-leak-99999999", "https://api.example"), opener=opener)
    with pytest.raises(PoYoError) as exc_info:
        client.submit("nano-banana-3", {"prompt": "hello world"})

    assert calls == 1
    assert "Insufficient credits" in str(exc_info.value)
    assert "sk-leak-99999999" not in str(exc_info.value)


def test_chat_never_auto_retries_on_502():
    calls = 0

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        raise HTTPError(request.full_url, 502, "bad gateway", {}, io.BytesIO(b"{}"))

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    with pytest.raises(PoYoError, match="duplicate billing"):
        client.chat("gpt-4o", "openai-chat", {"messages": []})
    assert calls == 1


def test_get_model_encodes_each_path_segment():
    urls = []

    def opener(request, timeout):
        urls.append(request.full_url)
        return FakeResponse({"data": {"model_id": "vendor/a model"}})

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    client.get_model("vendor/a model")
    assert urls == ["https://api.example/v1/catalog/models/vendor/a%20model"]


def test_gemini_chat_encodes_model_as_one_route_parameter():
    urls = []

    def opener(request, timeout):
        urls.append(request.full_url)
        return FakeResponse({"candidates": []})

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    client.chat("vendor/model", "gemini", {"contents": []})
    assert urls == ["https://api.example/v1beta/models/vendor%2Fmodel:generateContent"]


def test_wait_uses_only_existing_public_status_values(monkeypatch):
    client = PoYoClient(PoYoConfig("secret", "https://api.example"))
    states = iter(
        [
            {"task_id": "task-1", "status": "not_started"},
            {"task_id": "task-1", "status": "running"},
            {"task_id": "task-1", "status": "finished", "files": []},
        ]
    )
    monkeypatch.setattr(client, "status", lambda _task_id: next(states))
    monkeypatch.setattr("poyo_nodes.client.asyncio.sleep", lambda _seconds: _no_wait())

    seen_statuses = []
    result = asyncio.run(
        client.wait(
            "task-1",
            poll_interval=1,
            timeout=30,
            on_status=lambda task, _elapsed: seen_statuses.append(task["status"]),
        )
    )
    assert result["status"] == "finished"
    assert seen_statuses == ["not_started", "running", "finished"]


async def _no_wait():
    return None


def test_wait_raises_backend_failure_message(monkeypatch):
    client = PoYoClient(PoYoConfig("secret", "https://api.example"))
    monkeypatch.setattr(
        client,
        "status",
        lambda _task_id: {"task_id": "task-1", "status": "failed", "error_message": "bad input"},
    )
    with pytest.raises(PoYoError, match="bad input") as exc_info:
        asyncio.run(client.wait("task-1"))
    assert exc_info.value.task_id == "task-1"


def test_wait_timeout_includes_recovery_message(monkeypatch):
    client = PoYoClient(PoYoConfig("secret", "https://api.example"))
    monkeypatch.setattr(
        client,
        "status",
        lambda _task_id: {"task_id": "task-timeout-1", "status": "running"},
    )
    with pytest.raises(PoYoError) as exc_info:
        asyncio.run(client.wait("task-timeout-1", poll_interval=1, timeout=0))
    msg = str(exc_info.value)
    assert "task_id=task-timeout-1" in msg
    assert "Do NOT re-run generation" in msg
    assert exc_info.value.task_id == "task-timeout-1"


def test_download_uses_integration_user_agent():
    seen = []

    def opener(request, timeout):
        seen.append((request, timeout))
        return FakeResponse({"ok": True})

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    client.download("https://cdn.example/result.png")

    request, _timeout = seen[0]
    assert request.headers["User-agent"] == "PoYo-ComfyUI/1.0"


@pytest.mark.parametrize(
    "blocked_url",
    [
        "file:///etc/passwd",
        "http://cdn.example/result.png",
        "https://localhost/secret.png",
        "https://127.0.0.1/secret.png",
        "https://10.0.0.5/internal.png",
        "https://192.168.1.10/internal.png",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/secret.png",
        "https://[::ffff:127.0.0.1]/secret.png",
        "https://198.18.1.74/literal-fake-ip.png",
    ],
)
def test_download_blocks_unsafe_schemes_and_private_hosts(blocked_url):
    called = False

    def opener(request, timeout):
        nonlocal called
        called = True
        return FakeStreamingResponse(b"ok")

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    with pytest.raises(PoYoError, match="Blocked"):
        client.download(blocked_url)
    assert called is False


def test_download_dns_allows_tun_fake_ip_but_blocks_private_dns_rebinding(monkeypatch):
    monkeypatch.setattr(
        client_mod.socket,
        "getaddrinfo",
        lambda host, port: [(2, 1, 6, "", ("198.18.1.74", port))],
    )
    validated = client_mod._validate_download_url(
        "https://cdn.tempfile.dev/images/out.png", resolve_dns=True
    )
    assert validated == "https://cdn.tempfile.dev/images/out.png"

    monkeypatch.setattr(
        client_mod.socket,
        "getaddrinfo",
        lambda host, port: [(2, 1, 6, "", ("169.254.169.254", port))],
    )
    with pytest.raises(PoYoError, match="resolving to private IP"):
        client_mod._validate_download_url(
            "https://rebind.example/secret.png", resolve_dns=True
        )


def test_download_allows_matching_local_http_base_url():
    client = PoYoClient(
        PoYoConfig("secret", "http://127.0.0.1:8000"),
        opener=lambda _req, timeout: FakeStreamingResponse(b"pngdata"),
    )
    assert client.download("http://127.0.0.1:8000/files/a.png") == b"pngdata"


def test_download_enforces_max_bytes_limit():
    big_bytes = b"x" * 1024
    client = PoYoClient(
        PoYoConfig("secret", "https://api.example"),
        opener=lambda _req, timeout: FakeStreamingResponse(big_bytes),
    )
    with pytest.raises(PoYoError, match="exceeds limit"):
        client.download("https://cdn.example/huge.png", max_bytes=512)


def test_retry_after_is_honored(monkeypatch):
    calls = 0
    sleeps = []

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HTTPError(
                request.full_url,
                429,
                "rate limited",
                {"Retry-After": "2"},
                io.BytesIO(b'{"detail":"slow down"}'),
            )
        return FakeResponse({"data": {"balance": 10}})

    monkeypatch.setattr("poyo_nodes.client.time.sleep", sleeps.append)
    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    assert client.account() == {"balance": 10}
    assert sleeps == [2.0]


def test_sanitize_redacts_keys_tokens_and_emails():
    raw = "Authorization: Bearer tok_abc123 key=sk-live1234567890 user=alice@example.com"
    cleaned = sanitize_text(raw, api_key="custom-secret-val")
    assert "tok_abc123" not in cleaned
    assert "sk-live1234567890" not in cleaned
    assert "alice@example.com" not in cleaned

    payload = {
        "task_id": "t1",
        "email": "alice@example.com",
        "api_key": "sk-live1234567890",
        "nested": {"note": "contact bob@company.io with Bearer xyz"},
    }
    clean_payload = sanitize_payload(payload, api_key="sk-live1234567890")
    assert "email" not in clean_payload
    assert "api_key" not in clean_payload
    assert "bob@company.io" not in clean_payload["nested"]["note"]
    assert "xyz" not in clean_payload["nested"]["note"]


def test_recent_tasks_journal_updates_and_caps_at_50(tmp_path):
    journal = tmp_path / "recent.jsonl"
    for idx in range(55):
        record_recent_task(
            f"task-{idx}",
            model="nano-banana-3",
            status="not_started",
            journal_path=journal,
        )
    record_recent_task(
        "task-54",
        status="finished",
        file_urls=["https://cdn.example/out.png"],
        journal_path=journal,
    )
    lines = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == client_mod.MAX_RECENT_TASKS
    assert lines[0]["task_id"] == "task-5"
    assert lines[-1]["task_id"] == "task-54"
    assert lines[-1]["status"] == "finished"
    assert lines[-1]["file_urls"] == ["https://cdn.example/out.png"]
    assert "api_key" not in lines[-1]


def test_format_recovery_message_contains_task_id_and_url():
    msg = format_recovery_message(
        "Download failed",
        task_id="t-recover",
        status="finished",
        file_url="https://cdn.example/img.png",
    )
    assert "task_id=t-recover" in msg
    assert "status=finished" in msg
    assert "file_url=https://cdn.example/img.png" in msg
    assert "PoYo Get Job Status" in msg
