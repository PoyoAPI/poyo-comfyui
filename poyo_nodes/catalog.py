from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .client import PoYoClient

CATALOG_CACHE_PATH = Path.home() / ".poyo" / "comfyui-catalog.json"
CATALOG_CACHE_SECONDS = 15 * 60
MANUAL_MODEL_OPTION = "(enter model ID below)"


def _read_cache(path: Path, max_age: float) -> list[dict[str, Any]] | None:
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict):
        return None
    fetched_at = cached.get("fetched_at")
    items = cached.get("items")
    if not isinstance(fetched_at, (int, float)) or not isinstance(items, list):
        return None
    if time.time() - fetched_at > max_age:
        return None
    return [item for item in items if isinstance(item, dict)]


def _write_cache(path: Path, items: list[dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"fetched_at": time.time(), "items": items}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        # A read-only home directory should not prevent ComfyUI from loading the nodes.
        pass


def get_catalog(
    *,
    force: bool = False,
    cache_path: Path = CATALOG_CACHE_PATH,
    max_age: float = CATALOG_CACHE_SECONDS,
) -> list[dict[str, Any]]:
    if not force:
        cached = _read_cache(cache_path, max_age)
        if cached is not None:
            return cached
    client = PoYoClient(timeout=5)
    items = client.list_models(limit=1000)
    _write_cache(cache_path, items)
    return items


def model_options(category: str = "", service_type: str = "generate") -> list[str]:
    try:
        items = get_catalog()
    except Exception:
        return [MANUAL_MODEL_OPTION]

    options: list[str] = []
    for item in items:
        if category and str(item.get("category") or "") != category:
            continue
        if service_type and str(item.get("service_type") or "") != service_type:
            continue
        model_id = str(item.get("model_id") or "").strip()
        if model_id:
            options.append(model_id)
    return sorted(set(options)) or [MANUAL_MODEL_OPTION]


def resolve_model(selected: str, override: str = "") -> str:
    model = override.strip() or selected.strip()
    if not model or model == MANUAL_MODEL_OPTION:
        raise ValueError("Enter a PoYo model ID in the advanced model_id_override field.")
    return model
