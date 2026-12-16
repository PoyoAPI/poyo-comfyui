from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

from poyo_nodes import catalog, client, media


class FakeTensor:
    """Lightweight numpy-backed tensor shim when PyTorch is not installed in CI."""

    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __getitem__(self, item: Any) -> FakeTensor:
        return FakeTensor(self._arr[item])


class _Definition:
    def __init__(self, *args: Any, io_type: str = "", **kwargs: Any) -> None:
        self.io_type = io_type
        self.args = args
        self.kwargs = kwargs


def _make_io_type(type_name: str) -> Any:
    class _IoType:
        @staticmethod
        def Input(*args: Any, **kwargs: Any) -> _Definition:
            return _Definition(*args, io_type=type_name, **kwargs)

        @staticmethod
        def Output(*args: Any, **kwargs: Any) -> _Definition:
            return _Definition(*args, io_type=type_name, **kwargs)

    return _IoType


class _Schema:
    def __init__(self, **kwargs: Any) -> None:
        self.is_api_node = False
        self.is_output_node = False
        self.not_idempotent = False
        self.is_input_list = False
        self.search_aliases: list[str] = []
        self.hidden: list[Any] = []
        self.__dict__.update(kwargs)


class _NodeOutput:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


class _Execution:
    def __init__(self) -> None:
        self.progress_calls: list[dict[str, Any]] = []

    async def set_progress(self, **kwargs: Any) -> None:
        self.progress_calls.append(kwargs)


class _ComfyApi:
    def __init__(self) -> None:
        self.execution = _Execution()


class _ComfyNode:
    hidden: Any = None


class _ComfyExtension:
    pass


class _Hidden:
    unique_id = "UNIQUE_ID"
    prompt = "PROMPT"
    extra_pnginfo = "EXTRA_PNGINFO"


def install_fake_comfy_api(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    io_ns = types.SimpleNamespace(
        ComfyNode=_ComfyNode,
        Schema=_Schema,
        NodeOutput=_NodeOutput,
        Hidden=_Hidden,
        String=_make_io_type("STRING"),
        Float=_make_io_type("FLOAT"),
        Int=_make_io_type("INT"),
        Boolean=_make_io_type("BOOLEAN"),
        Combo=_make_io_type("COMBO"),
        Image=_make_io_type("IMAGE"),
        Mask=_make_io_type("MASK"),
        Audio=_make_io_type("AUDIO"),
        Video=_make_io_type("VIDEO"),
    )
    ui_ns = types.SimpleNamespace(
        PreviewImage=lambda *args, **kwargs: ("PreviewImage", args, kwargs),
        PreviewAudio=lambda *args, **kwargs: ("PreviewAudio", args, kwargs),
        PreviewVideo=lambda *args, **kwargs: ("PreviewVideo", args, kwargs),
    )
    input_impl = types.SimpleNamespace(
        VideoFromFile=lambda path: ("VideoFromFile", str(path)),
    )
    package = types.ModuleType("comfy_api")
    version = types.ModuleType("comfy_api.v0_0_2")
    version.ComfyAPI = _ComfyApi
    version.ComfyExtension = _ComfyExtension
    version.InputImpl = input_impl
    version.io = io_ns
    version.ui = ui_ns
    monkeypatch.setitem(sys.modules, "comfy_api", package)
    monkeypatch.setitem(sys.modules, "comfy_api.v0_0_2", version)
    return types.SimpleNamespace(io=io_ns, ui=ui_ns, version=version)


def install_tensor_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real torch if available; otherwise fall back to FakeTensor for PIL/numpy tests."""
    try:
        import torch  # noqa: F401
    except ImportError:
        monkeypatch.setattr(media, "_tensor_from_numpy", FakeTensor)


@pytest.fixture(autouse=True)
def _isolate_home_files(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never read or write the user's real ~/.poyo/ files or share limiter state."""
    poyo_dir = tmp_path / ".poyo"
    monkeypatch.setattr(client, "RECENT_TASKS_PATH", poyo_dir / "comfyui-recent-tasks.jsonl")
    monkeypatch.setattr(catalog, "CATALOG_CACHE_PATH", poyo_dir / "comfyui-catalog.json")
    monkeypatch.setattr(media, "_SHARED_UPLOAD_LIMITER", media.UploadRateLimiter())
