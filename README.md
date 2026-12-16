# PoYo AI nodes for ComfyUI

Official ComfyUI V3 nodes for the PoYo model catalog. The node pack calls PoYo's existing
REST endpoints directly; it does not introduce another job API or another task-state model.

## Install or upgrade

ComfyUI **0.32.0** or newer is required.

### Option 1: ComfyUI Manager or Comfy CLI (recommended)

Search for **PoYo AI** (`poyo-nodes`) in ComfyUI Manager, or install / update with Comfy CLI:

```bash
comfy node install poyo-nodes
```

### Option 2: Git clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/PoyoAPI/poyo-comfyui.git
```

> **Avoid dual installation**: If you previously installed via `git clone` into
> `ComfyUI/custom_nodes/poyo-comfyui` and switch to ComfyUI Manager or `comfy node install poyo-nodes`,
> remove the older cloned folder first so duplicate `PoYo_*` node IDs do not collide.

## Configure

The API key is deliberately kept outside workflow JSON. Environment variables take precedence:

```bash
set POYO_API_KEY=your_poyo_api_key
set POYO_BASE_URL=https://api.poyo.ai
```

On macOS/Linux, use `export` instead of `set`. You can also write the local user configuration:

```bash
python -m poyo_nodes.configure
```

This saves credentials to `~/.poyo/comfyui.json`. Do not commit that file or paste API keys into
node fields.

## Nodes

### Dedicated model nodes (v0.2.0)

Native ComfyUI dropdowns, sliders, multi-image reference sockets (`image_1`..`image_4`, plus
batch and `list[IMAGE]` support), pre-upload parameter validation, and 3-port transparency outputs.
Connected media is uploaded to PoYo temporary storage (72h TTL) before generation.

| Node | Menu path | Highlights & reference pricing (snapshot 2026-12-16) |
| --- | --- | --- |
| **PoYo Nano Banana 3** (`PoYo_NanoBanana3`) | `PoYo AI/Image` | 1K–8K, up to 14 reference images, native transparent PNG (`1K`/`2K`/`4K`), binary mask editing (`white=edit`, `black=keep`), web search toggle. Ref pricing: `1K=4 / 2K=6 / 4K=10 / 8K=30` PoYo credits. |
| **PoYo GPT Image 2.6** (`PoYo_GptImage26`) | `PoYo AI/Image` | `sunburst` / `flare` variants, up to 16 reference images, `match_reference` / `auto` / preset / custom `WxH` sizes, transparent `png`/`webp`, quality/moderation/complexity/compression controls. Token-settled; 1K/high ref cap: `10.58` credits + `2.5` per reference image. |
| **PoYo Remove Background (Bria 3.0)** (`PoYo_BriaRmbg3`) | `PoYo AI/Image Tools` | One-click transparent PNG cutout with optional subject prompt (`<=2000` chars). Processes exactly 1 image per call. Fixed price: `3.6` PoYo credits/image. |

### General-purpose & job nodes (v0.1.0, backwards-compatible)

All 10 original nodes keep their exact `node_id`, category, input/output slots, and defaults so
existing v0.1.0 workflows keep working without modification.

| Node | Purpose |
| --- | --- |
| **PoYo Generate Image** | Generic image generation/editing (includes `image`, `text2img`, `img2img`, `image_tools`) |
| **PoYo Generate Video** | Generic video generation (includes `video`, `text2vid`, `img2vid`) |
| **PoYo Generate Audio** | Generic audio generation/editing (`audio` category) |
| **PoYo Run Any Model** | Generic access to every current and future PoYo model via catalog ID + `input_json` |
| **PoYo Submit Job** | Submit without waiting |
| **PoYo Get Job Status** | Query a task once (useful for recovering results by `task_id`) |
| **PoYo Await Job** | Poll until the task finishes or fails |
| **PoYo Upload Media** | Upload IMAGE, AUDIO, or a local file |
| **PoYo Save Result File** | Download a public result URL directly under `ComfyUI/output/poyo` |
| **PoYo Chat** | OpenAI Chat/Responses, Anthropic, or Gemini-compatible chat |

Catalog dropdowns fetch from `GET /v1/catalog/models` (cached 15 minutes per `base_url`) with
offline fallback to stale cache and a bundled catalog snapshot. The `(enter model ID below)`
option is always preserved for workflows using `model_id_override`.

## Transparency & saving outputs

All dedicated image nodes expose three consistent image/mask ports regardless of parameters:

- **`image`** (`IMAGE`, `[1,H,W,3]` RGB) — compatible with standard RGB nodes.
- **`mask`** (`MASK`, `[1,H,W]`) — uses ComfyUI's native `M = 1 - alpha` convention (`1.0` = transparent, `0.0` = opaque), so it connects directly to `JoinImageWithAlpha` without `InvertMask`.
- **`rgba_image`** (`IMAGE`, `[1,H,W,4]` RGBA) — preserves the alpha channel for direct `SaveImage` / `PreviewImage`.

Where files are saved:
- Connecting `rgba_image` (or `image`) to ComfyUI's built-in **`SaveImage`** writes PNG files into `ComfyUI/output/`.
- Connecting `image_url` to **`PoYo Save Result File`** downloads the untouched server file into `ComfyUI/output/poyo/`.

## Billing safety & task recovery

- **No automatic double-submission**: `POST /api/generate/submit` does not auto-retry on network timeouts, connection drops, or 5xx responses, preventing duplicate charges. Read-only calls (`status`, `catalog`, `download`) and per-item media uploads still retry safely with `Retry-After` pacing (`10 uploads / 60s`).
- **Task recovery after timeouts, cancels, or download errors**: Once a task is submitted, its `task_id` is immediately shown on the node, included in any post-submit error message, and persisted to `~/.poyo/comfyui-recent-tasks.jsonl` (rolling last 50 tasks, no API key stored). Do **not** re-run generation; paste the `task_id` into **PoYo Get Job Status** or **PoYo Await Job**, then pass the resulting file URL into **PoYo Save Result File** to recover your paid output.

## Sample workflows

Ready-to-use workflows in [`workflows`](workflows):

- [`workflows/poyo-nano-banana-3-transparent.json`](workflows/poyo-nano-banana-3-transparent.json) — Nano Banana 3 transparent PNG generation wired to `SaveImage` (plus optional `PoYo Save Result File` branch).
- [`workflows/poyo-gpt-image-2-6-edit.json`](workflows/poyo-gpt-image-2-6-edit.json) — GPT Image 2.6 Sunburst multi-reference editing with `match_reference` sizing.
- [`workflows/poyo-bria-rmbg-3-composite.json`](workflows/poyo-bria-rmbg-3-composite.json) — Bria RMBG 3.0 background removal saved via `rgba_image` and composited via `JoinImageWithAlpha`.

Low-level reference samples (retained for existing links; require setting `model_id` and connecting an output node):
- [`workflows/poyo-generate-image.json`](workflows/poyo-generate-image.json)
- [`workflows/poyo-submit-and-await.json`](workflows/poyo-submit-and-await.json)

## Known limitations (v0.2.0)

- **GPT Image 2.6 mask input**: Intentionally omitted in v0.2.0 pending cross-channel mask orientation verification; use `PoYo Nano Banana 3` for binary mask editing or `PoYo Run Any Model` for advanced raw payloads.
- **GPT Image 2.6 `gif` output & `gpt-image-2.6-fixed`**: `PoYo GPT Image 2.6` targets static `sunburst`/`flare` images (`png`/`webp`/`jpeg`); use `PoYo Run Any Model` if you need `gif` or `gpt-image-2.6-fixed`.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
python -m compileall -q .
python scripts/check_catalog_drift.py --offline
```

To verify dedicated node contracts and pricing snapshots against the live PoYo catalog (read-only, no paid calls):

```bash
python scripts/check_catalog_drift.py --online
```
