from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://api.poyo.ai"
CONFIG_PATH = Path.home() / ".poyo" / "comfyui.json"


@dataclass(frozen=True)
class PoYoConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL


def load_config(
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> PoYoConfig:
    env = os.environ if environ is None else environ
    path = CONFIG_PATH if config_path is None else config_path
    stored: dict[str, object] = {}
    if path.exists():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                stored = value
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unable to read PoYo config: {path}") from exc

    api_key = str(env.get("POYO_API_KEY") or stored.get("api_key") or "").strip()
    base_url = str(
        env.get("POYO_BASE_URL") or stored.get("base_url") or DEFAULT_BASE_URL
    ).strip()
    if not api_key:
        raise RuntimeError(
            "PoYo API key is not configured. Set POYO_API_KEY or run "
            "python -m poyo_nodes.configure."
        )
    return PoYoConfig(api_key=api_key, base_url=base_url.rstrip("/"))


def save_config(api_key: str, base_url: str, config_path: Path | None = None) -> Path:
    path = CONFIG_PATH if config_path is None else config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"api_key": api_key.strip(), "base_url": base_url.strip().rstrip("/")}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return path
