import asyncio
import io
import json
from urllib.error import HTTPError

import pytest

from poyo_nodes.client import PoYoClient, PoYoError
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
    assert request.headers["Idempotency-key"] == "fixed"
    assert json.loads(request.data) == {
        "model": "vendor/model",
        "input": {"prompt": "hello"},
    }
    assert result["task_id"] == "task-1"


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
    assert urls == [
        "https://api.example/v1beta/models/vendor%2Fmodel:generateContent"
    ]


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

    result = asyncio.run(client.wait("task-1", poll_interval=1, timeout=30))
    assert result["status"] == "finished"


async def _no_wait():
    return None


def test_wait_raises_backend_failure_message(monkeypatch):
    client = PoYoClient(PoYoConfig("secret", "https://api.example"))
    monkeypatch.setattr(
        client,
        "status",
        lambda _task_id: {"task_id": "task-1", "status": "failed", "error_message": "bad input"},
    )
    with pytest.raises(PoYoError, match="bad input"):
        asyncio.run(client.wait("task-1"))


def test_download_uses_integration_user_agent():
    seen = []

    def opener(request, timeout):
        seen.append((request, timeout))
        return FakeResponse({"ok": True})

    client = PoYoClient(PoYoConfig("secret", "https://api.example"), opener=opener)
    client.download("https://cdn.example/result.png")

    request, _timeout = seen[0]
    assert request.headers["User-agent"] == "PoYo-ComfyUI/1.0"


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
