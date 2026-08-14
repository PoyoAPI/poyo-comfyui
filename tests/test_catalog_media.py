import json
import time

import pytest

from poyo_nodes import catalog
from poyo_nodes.media import first_file_url, parse_json_object, safe_filename


def test_catalog_cache_round_trip(tmp_path):
    path = tmp_path / "catalog.json"
    items = [{"model_id": "image/a", "category": "image", "service_type": "generate"}]
    catalog._write_cache(path, items)
    assert catalog._read_cache(path, 60) == items
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["fetched_at"] <= time.time()


def test_model_options_filter_existing_catalog(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "get_catalog",
        lambda: [
            {"model_id": "image/b", "category": "image", "service_type": "generate"},
            {"model_id": "chat/a", "category": "text", "service_type": "chat"},
            {"model_id": "image/a", "category": "image", "service_type": "generate"},
        ],
    )
    assert catalog.model_options("image") == ["image/a", "image/b"]
    assert catalog.model_options(service_type="chat") == ["chat/a"]


def test_manual_model_override():
    assert (
        catalog.resolve_model(catalog.MANUAL_MODEL_OPTION, "vendor/new-model")
        == "vendor/new-model"
    )
    with pytest.raises(ValueError, match="model ID"):
        catalog.resolve_model(catalog.MANUAL_MODEL_OPTION)


def test_media_helpers_keep_response_untouched():
    response = {"files": [{"file_url": "https://cdn.example/result.png"}]}
    assert first_file_url(response) == "https://cdn.example/result.png"
    assert response == {"files": [{"file_url": "https://cdn.example/result.png"}]}
    assert parse_json_object('{"prompt":"hi"}') == {"prompt": "hi"}
    assert safe_filename("https://cdn.example/a%20b.mp4", "my result.mp4") == "my_result.mp4"


def test_json_input_must_be_an_object():
    with pytest.raises(ValueError, match="object"):
        parse_json_object("[]")
