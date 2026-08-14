import asyncio
import importlib
import sys
import types


class _Definition:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _IoType:
    Input = _Definition
    Output = _Definition


class _Schema:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _NodeOutput:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _Execution:
    async def set_progress(self, **_kwargs):
        return None


class _ComfyApi:
    def __init__(self):
        self.execution = _Execution()


class _ComfyNode:
    pass


class _ComfyExtension:
    pass


def _install_fake_comfy_api(monkeypatch):
    io = types.SimpleNamespace(
        ComfyNode=_ComfyNode,
        Schema=_Schema,
        NodeOutput=_NodeOutput,
        String=_IoType,
        Float=_IoType,
        Int=_IoType,
        Boolean=_IoType,
        Combo=_IoType,
        Image=_IoType,
        Audio=_IoType,
    )
    ui = types.SimpleNamespace(
        PreviewImage=lambda *args, **kwargs: (args, kwargs),
        PreviewAudio=lambda *args, **kwargs: (args, kwargs),
    )
    package = types.ModuleType("comfy_api")
    version = types.ModuleType("comfy_api.v0_0_2")
    version.ComfyAPI = _ComfyApi
    version.ComfyExtension = _ComfyExtension
    version.io = io
    version.ui = ui
    monkeypatch.setitem(sys.modules, "comfy_api", package)
    monkeypatch.setitem(sys.modules, "comfy_api.v0_0_2", version)


def test_v3_extension_registers_all_schemas(monkeypatch):
    _install_fake_comfy_api(monkeypatch)
    sys.modules.pop("poyo_nodes.nodes", None)
    nodes = importlib.import_module("poyo_nodes.nodes")
    monkeypatch.setattr(nodes, "model_options", lambda *_args, **_kwargs: ["vendor/model"])

    extension = asyncio.run(nodes.comfy_entrypoint())
    node_classes = asyncio.run(extension.get_node_list())
    schemas = [node_class.define_schema() for node_class in node_classes]

    assert len(node_classes) == 10
    assert len({schema.node_id for schema in schemas}) == 10
    assert all(schema.node_id.startswith("PoYo_") for schema in schemas)
    assert {"PoYo_RunModel", "PoYo_GenerateImage", "PoYo_GenerateVideo"}.issubset(
        {schema.node_id for schema in schemas}
    )
