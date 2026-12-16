from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from .client import PoYoClient, PoYoError
from .config import CONFIG_PATH, DEFAULT_BASE_URL, load_config

CATALOG_CACHE_PATH = Path.home() / ".poyo" / "comfyui-catalog.json"
CATALOG_SNAPSHOT_PATH = Path(__file__).resolve().parent / "catalog_snapshot.json"
CATALOG_CACHE_SECONDS = 15 * 60
CATALOG_FETCH_TIMEOUT = 3.0
MANUAL_MODEL_OPTION = "(enter model ID below)"

# Audited subcategory aliases per legacy generator node (2026-12-16 catalog audit):
# - image: text2img (10) + img2img (11) + image_tools (4) accept prompt/image_urls -> images.
# - video: text2vid (1) + img2vid (9) accept image_urls -> videos; video2video (4) needs
#   video_url inputs and remains on PoYo_RunModel.
# - audio: text2audio/audio2audio contain non-audio/Suno workflow tools (lyrics, MIDI, MP4,
#   metadata, upload_url) and are intentionally NOT merged into PoYo_GenerateAudio.
CATEGORY_ALIASES: dict[str, frozenset[str]] = {
    "image": frozenset({"image", "text2img", "img2img", "image_tools"}),
    "video": frozenset({"video", "text2vid", "img2vid"}),
    "audio": frozenset({"audio"}),
    "3d": frozenset({"3d"}),
}


def _resolve_base_url(
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> str:
    env = os.environ if environ is None else environ
    env_url = str(env.get("POYO_BASE_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    path = CONFIG_PATH if config_path is None else config_path
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                stored_url = str(stored.get("base_url") or "").strip()
                if stored_url:
                    return stored_url.rstrip("/")
        except (OSError, json.JSONDecodeError):
            pass
    return DEFAULT_BASE_URL


def cache_path_for_base_url(base_url: str, *, base_dir: Path | None = None) -> Path:
    root = CATALOG_CACHE_PATH.parent if base_dir is None else base_dir
    digest = hashlib.sha256(base_url.rstrip("/").encode("utf-8")).hexdigest()[:12]
    return root / f"comfyui-catalog-{digest}.json"


def _read_cache(path: Path, max_age: float | None) -> list[dict[str, Any]] | None:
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
    if max_age is not None and time.time() - fetched_at > max_age:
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


def load_bundled_snapshot(snapshot_path: Path = CATALOG_SNAPSHOT_PATH) -> list[dict[str, Any]]:
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _fetch_live_catalog(
    base_url: str, *, timeout: float = CATALOG_FETCH_TIMEOUT
) -> list[dict[str, Any]]:
    try:
        config = load_config()
    except RuntimeError:
        # No API key configured yet: fall back to the public catalog endpoint.
        return PoYoClient.list_public_models(
            base_url=base_url, timeout=timeout, limit=1000, retries=1
        )
    client = PoYoClient(config, timeout=timeout)
    try:
        return client.list_models(limit=1000, retries=1)
    except PoYoError as exc:
        if exc.status_code in (401, 403):
            return PoYoClient.list_public_models(
                base_url=config.base_url, timeout=timeout, limit=1000, retries=1
            )
        raise


def get_catalog(
    *,
    force: bool = False,
    cache_path: Path | None = None,
    max_age: float = CATALOG_CACHE_SECONDS,
    snapshot_path: Path = CATALOG_SNAPSHOT_PATH,
) -> list[dict[str, Any]]:
    base_url = _resolve_base_url()
    resolved_cache = cache_path if cache_path is not None else cache_path_for_base_url(base_url)

    if not force:
        cached = _read_cache(resolved_cache, max_age)
        if cached is not None:
            return cached

    try:
        items = _fetch_live_catalog(base_url)
        if items:
            _write_cache(resolved_cache, items)
            return items
    except Exception:
        pass

    stale = _read_cache(resolved_cache, max_age=None)
    if stale:
        return stale

    return load_bundled_snapshot(snapshot_path)


def model_options(category: str = "", service_type: str = "generate") -> list[str]:
    try:
        items = get_catalog()
    except Exception:
        items = []

    allowed_categories = CATEGORY_ALIASES.get(category, frozenset({category})) if category else None
    primary_options: list[str] = []
    alias_options: list[str] = []

    for item in items:
        item_category = str(item.get("category") or "")
        if allowed_categories is not None and item_category not in allowed_categories:
            continue
        if service_type and str(item.get("service_type") or "") != service_type:
            continue
        model_id = str(item.get("model_id") or "").strip()
        if not model_id:
            continue
        if not category or item_category == category:
            primary_options.append(model_id)
        else:
            alias_options.append(model_id)

    # Keep primary-category models sorted first so newly merged alias categories
    # never displace v0.1.0's default first selection; always include MANUAL_MODEL_OPTION
    # so workflows using model_id_override never fail ComfyUI Combo validation.
    primary_sorted = sorted(set(primary_options))
    primary_set = set(primary_sorted)
    alias_sorted = sorted(m for m in set(alias_options) if m not in primary_set)
    combined = primary_sorted + alias_sorted
    if MANUAL_MODEL_OPTION not in combined:
        combined.append(MANUAL_MODEL_OPTION)
    return combined


def resolve_model(selected: str, override: str = "") -> str:
    model = override.strip() or selected.strip()
    if not model or model == MANUAL_MODEL_OPTION:
        raise ValueError("Enter a PoYo model ID in the advanced model_id_override field.")
    return model
