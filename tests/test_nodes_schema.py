import asyncio
import importlib
import json
import sys
from pathlib import Path

from tests.conftest import install_fake_comfy_api

# Frozen v0.1.0 contract snapshot for all 10 legacy nodes.
# Any accidental change to node_id, display_name, category, flags, inputs, or outputs fails CI.
LEGACY_V010_SNAPSHOT = {
    "PoYo_SubmitJob": {
        "display_name": "PoYo Submit Job",
        "category": "PoYo AI/Jobs",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model_id", "STRING", False, False, ""),
            ("input_json", "STRING", False, False, "{}"),
            ("prompt", "STRING", True, False, ""),
            ("callback_url", "STRING", True, True, ""),
        ],
        "outputs": [
            ("task_id", "STRING"),
            ("status", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_GetJobStatus": {
        "display_name": "PoYo Get Job Status",
        "category": "PoYo AI/Jobs",
        "is_output_node": False,
        "not_idempotent": False,
        "inputs": [
            ("task_id", "STRING", False, False, ""),
        ],
        "outputs": [
            ("status", "STRING"),
            ("files_json", "STRING"),
            ("output_json", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_AwaitJob": {
        "display_name": "PoYo Await Job",
        "category": "PoYo AI/Jobs",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("task_id", "STRING", False, False, ""),
            ("poll_interval", "FLOAT", False, False, 3.0),
            ("timeout", "INT", False, False, 3600),
        ],
        "outputs": [
            ("status", "STRING"),
            ("files_json", "STRING"),
            ("output_json", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_RunModel": {
        "display_name": "PoYo Run Any Model",
        "category": "PoYo AI/Generate",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model_id", "STRING", False, False, ""),
            ("input_json", "STRING", False, False, "{}"),
            ("prompt", "STRING", True, False, ""),
            ("media_field", "STRING", False, True, "image_urls"),
            ("image", "IMAGE", True, False, None),
            ("audio", "AUDIO", True, False, None),
            ("wait_for_result", "BOOLEAN", False, False, True),
            ("poll_interval", "FLOAT", False, False, 3.0),
            ("timeout", "INT", False, False, 3600),
        ],
        "outputs": [
            ("task_id", "STRING"),
            ("status", "STRING"),
            ("files_json", "STRING"),
            ("output_json", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_GenerateImage": {
        "display_name": "PoYo Generate Image",
        "category": "PoYo AI/Generate",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model", "COMBO", False, False, None),
            ("prompt", "STRING", False, False, ""),
            ("image", "IMAGE", True, False, None),
            ("model_id_override", "STRING", True, True, ""),
            ("input_json", "STRING", False, True, "{}"),
            ("media_field", "STRING", False, True, "image_urls"),
            ("poll_interval", "FLOAT", False, False, 3.0),
            ("timeout", "INT", False, False, 3600),
        ],
        "outputs": [
            ("image", "IMAGE"),
            ("task_id", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_GenerateVideo": {
        "display_name": "PoYo Generate Video",
        "category": "PoYo AI/Generate",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model", "COMBO", False, False, None),
            ("prompt", "STRING", False, False, ""),
            ("image", "IMAGE", True, False, None),
            ("model_id_override", "STRING", True, True, ""),
            ("input_json", "STRING", False, True, "{}"),
            ("media_field", "STRING", False, True, "image_urls"),
            ("filename", "STRING", True, True, ""),
            ("poll_interval", "FLOAT", False, False, 3.0),
            ("timeout", "INT", False, False, 3600),
        ],
        "outputs": [
            ("file_url", "STRING"),
            ("local_path", "STRING"),
            ("task_id", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_GenerateAudio": {
        "display_name": "PoYo Generate Audio",
        "category": "PoYo AI/Generate",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model", "COMBO", False, False, None),
            ("prompt", "STRING", False, False, ""),
            ("audio", "AUDIO", True, False, None),
            ("model_id_override", "STRING", True, True, ""),
            ("input_json", "STRING", False, True, "{}"),
            ("media_field", "STRING", False, True, "audio_url"),
            ("poll_interval", "FLOAT", False, False, 3.0),
            ("timeout", "INT", False, False, 3600),
        ],
        "outputs": [
            ("audio", "AUDIO"),
            ("task_id", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_UploadMedia": {
        "display_name": "PoYo Upload Media",
        "category": "PoYo AI/Files",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("image", "IMAGE", True, False, None),
            ("audio", "AUDIO", True, False, None),
            ("file_path", "STRING", True, False, ""),
        ],
        "outputs": [
            ("file_url", "STRING"),
            ("response_json", "STRING"),
        ],
    },
    "PoYo_SaveResultFile": {
        "display_name": "PoYo Save Result File",
        "category": "PoYo AI/Files",
        "is_output_node": True,
        "not_idempotent": True,
        "inputs": [
            ("file_url", "STRING", False, False, ""),
            ("filename", "STRING", True, False, ""),
        ],
        "outputs": [
            ("local_path", "STRING"),
        ],
    },
    "PoYo_Chat": {
        "display_name": "PoYo Chat",
        "category": "PoYo AI/Chat",
        "is_output_node": False,
        "not_idempotent": True,
        "inputs": [
            ("model", "COMBO", False, False, None),
            ("protocol", "COMBO", False, False, None),
            ("request_json", "STRING", False, False, "{}"),
            ("model_id_override", "STRING", True, True, ""),
        ],
        "outputs": [
            ("response_json", "STRING"),
        ],
    },
}


def _load_nodes_module(monkeypatch):
    install_fake_comfy_api(monkeypatch)
    sys.modules.pop("poyo_nodes.nodes", None)
    sys.modules.pop("poyo_nodes.model_nodes", None)
    nodes = importlib.import_module("poyo_nodes.nodes")
    monkeypatch.setattr(nodes, "model_options", lambda *_args, **_kwargs: ["vendor/model"])
    return nodes


def test_v3_extension_registers_all_13_schemas_and_freezes_legacy_contracts(monkeypatch):
    nodes = _load_nodes_module(monkeypatch)
    extension = asyncio.run(nodes.comfy_entrypoint())
    node_classes = asyncio.run(extension.get_node_list())
    schemas = [node_class.define_schema() for node_class in node_classes]
    by_id = {schema.node_id: schema for schema in schemas}

    assert len(node_classes) == 13
    assert len(by_id) == 13
    assert all(schema.node_id.startswith("PoYo_") for schema in schemas)
    assert all(schema.is_api_node is False for schema in schemas)

    # Verify every legacy v0.1.0 node contract is frozen verbatim.
    for node_id, expected in LEGACY_V010_SNAPSHOT.items():
        schema = by_id[node_id]
        assert schema.display_name == expected["display_name"]
        assert schema.category == expected["category"]
        assert schema.is_output_node == expected["is_output_node"]
        assert schema.not_idempotent == expected["not_idempotent"]
        actual_inputs = [
            (
                inp.args[0],
                inp.io_type,
                bool(inp.kwargs.get("optional", False)),
                bool(inp.kwargs.get("advanced", False)),
                inp.kwargs.get("default"),
            )
            for inp in schema.inputs
        ]
        assert actual_inputs == expected["inputs"], f"Legacy input contract drifted for {node_id}"
        actual_outputs = [(out.kwargs.get("display_name"), out.io_type) for out in schema.outputs]
        assert actual_outputs == expected["outputs"], f"Legacy output drifted for {node_id}"

    # Verify the 3 new v0.2.0 dedicated nodes.
    expected_outputs = [
        ("image", "IMAGE"),
        ("mask", "MASK"),
        ("rgba_image", "IMAGE"),
        ("task_id", "STRING"),
        ("image_url", "STRING"),
        ("response_json", "STRING"),
    ]
    for new_id, expected_cat in (
        ("PoYo_NanoBanana3", "PoYo AI/Image"),
        ("PoYo_GptImage26", "PoYo AI/Image"),
        ("PoYo_BriaRmbg3", "PoYo AI/Image Tools"),
    ):
        schema = by_id[new_id]
        assert schema.category == expected_cat
        assert schema.is_api_node is False
        assert schema.is_output_node is False
        assert schema.not_idempotent is True
        assert schema.is_input_list is True
        assert len(schema.search_aliases) >= 5
        actual_new_outputs = [(o.kwargs.get("display_name"), o.io_type) for o in schema.outputs]
        assert actual_new_outputs == expected_outputs
        input_ids = [inp.args[0] for inp in schema.inputs]
        assert "extra_input_json" not in input_ids

    gpt_input_ids = [inp.args[0] for inp in by_id["PoYo_GptImage26"].inputs]
    assert "mask" not in gpt_input_ids
    assert "variant" in gpt_input_ids


def test_extension_isolates_legacy_nodes_if_model_nodes_fail(monkeypatch):
    nodes = _load_nodes_module(monkeypatch)
    sys.modules["poyo_nodes.model_nodes"] = None  # Force ImportError on import
    extension = asyncio.run(nodes.comfy_entrypoint())
    node_classes = asyncio.run(extension.get_node_list())
    assert len(node_classes) == 10


def test_v020_workflow_templates_align_with_node_schemas_and_have_sinks(monkeypatch):
    nodes = _load_nodes_module(monkeypatch)
    extension = asyncio.run(nodes.comfy_entrypoint())
    node_list = asyncio.run(extension.get_node_list())
    schemas = {cls.define_schema().node_id: cls.define_schema() for cls in node_list}

    workflows_dir = Path(__file__).resolve().parent.parent / "workflows"
    new_workflows = [
        ("poyo-nano-banana-3-transparent.json", "PoYo_NanoBanana3"),
        ("poyo-gpt-image-2-6-edit.json", "PoYo_GptImage26"),
        ("poyo-bria-rmbg-3-composite.json", "PoYo_BriaRmbg3"),
    ]
    widget_types = {"STRING", "COMBO", "BOOLEAN", "INT", "FLOAT"}

    for filename, expected_node_id in new_workflows:
        wf = json.loads((workflows_dir / filename).read_text(encoding="utf-8"))
        wf_nodes = wf["nodes"]
        types_present = {n["type"] for n in wf_nodes}
        assert expected_node_id in types_present
        assert "Note" in types_present
        assert types_present & {"SaveImage", "PreviewImage"}, f"{filename} missing output sink"

        target_node = next(n for n in wf_nodes if n["type"] == expected_node_id)
        schema = schemas[expected_node_id]
        # ComfyUI V3 orders required widgets first, then optional widgets.
        required_widgets = [
            inp for inp in schema.inputs
            if not inp.kwargs.get("optional", False) and inp.io_type in widget_types
        ]
        optional_widgets = [
            inp for inp in schema.inputs
            if inp.kwargs.get("optional", False) and inp.io_type in widget_types
        ]
        ordered_widgets = required_widgets + optional_widgets
        values = target_node["widgets_values"]
        assert len(values) == len(ordered_widgets), f"{filename} widget count mismatch"
        for inp, val in zip(ordered_widgets, values, strict=True):
            if inp.io_type == "COMBO":
                assert val in inp.kwargs["options"], (
                    f"{filename}: {inp.args[0]}={val!r} not in options"
                )

        # Validate every link references existing nodes and valid slot indices.
        by_nid = {n["id"]: n for n in wf_nodes}
        for link_id, src_id, src_slot, dst_id, dst_slot, _ltype in wf["links"]:
            assert src_id in by_nid and dst_id in by_nid, f"Broken link {link_id} in {filename}"
            assert 0 <= src_slot < len(by_nid[src_id]["outputs"])
            assert 0 <= dst_slot < len(by_nid[dst_id]["inputs"])
