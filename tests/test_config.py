import json

import pytest

from poyo_nodes.config import DEFAULT_BASE_URL, load_config, save_config


def test_environment_wins_over_local_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"api_key": "stored-key", "base_url": "https://stored.example"}),
        encoding="utf-8",
    )

    config = load_config(
        {"POYO_API_KEY": "env-key", "POYO_BASE_URL": "https://env.example/"}, path
    )

    assert config.api_key == "env-key"
    assert config.base_url == "https://env.example"


def test_local_config_and_default_url(tmp_path):
    path = save_config("stored-key", DEFAULT_BASE_URL, tmp_path / "poyo.json")
    config = load_config({}, path)
    assert config.api_key == "stored-key"
    assert config.base_url == DEFAULT_BASE_URL


def test_missing_key_has_actionable_error(tmp_path):
    with pytest.raises(RuntimeError, match="POYO_API_KEY"):
        load_config({}, tmp_path / "missing.json")
