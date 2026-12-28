# PoYo AI nodes for ComfyUI

Official ComfyUI V3 nodes for the PoYo model catalog — **45 nodes total** (**35 dedicated
nodes covering 97 live models** across Image, Image Tools, Video, Audio/Music/TTS, 3D, and Account,
plus **10 backwards-compatible general-purpose nodes** covering the entire PoYo catalog). The node
pack calls PoYo's existing REST endpoints directly; it does not introduce another job API or
another task-state model.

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

Version 0.2.3 bundles [313 catalog entries](https://api.poyo.ai/v1/catalog/models) as of
2026-12-27. The [API manuals](https://docs.poyo.ai/llms.txt) describe the media requirements
and mode-specific limits. Chat models use the general PoYo Chat node.

### Dedicated image & cutout nodes (13 nodes · 33 models)

Native ComfyUI dropdowns, sliders, multi-image reference sockets (`image_1`..`image_4` or
`reference_images`, plus batch and `list[IMAGE]` support), pre-upload parameter validation, and
uniform 6-port transparency outputs (`image`, `mask`, `rgba_image`, `task_id`, `image_url`,
`response_json`). Connected media is uploaded to PoYo temporary storage (72h TTL) before
generation.

| Node | Menu path | Models & highlights (pricing snapshot 2026-12-27) |
| --- | --- | --- |
| **PoYo Nano Banana 3** (`PoYo_NanoBanana3`) | `PoYo AI/Image` | `nano-banana-3`: 1K–8K, up to 14 refs, native transparent PNG (`1K`/`2K`/`4K`), binary mask editing (`white=edit`, `black=keep`), web search toggle. Ref pricing: `1K=4 / 2K=6 / 4K=9 / 8K=18` credits. |
| **PoYo Nano Banana 2 / Pro** (`PoYo_NanoBanana2`) | `PoYo AI/Image` | `nano-banana-2.1`, `2-official[-edit]`, `2-lite[-edit]`, `pro[-edit]`: auto `-edit` routing when refs connected, per-variant resolution/search/seed controls. |
| **PoYo GPT Image 2.6** (`PoYo_GptImage26`) | `PoYo AI/Image` | `gpt-image-2.6-sunburst` / `flare`: up to 16 refs, `match_reference` / `auto` / preset / custom `WxH`, transparent `png`/`webp`, quality/moderation/complexity/compression. |
| **PoYo GPT Image 2.5** (`PoYo_GptImage25`) | `PoYo AI/Image` | `gpt-image-2.5-sunburst` / `flare`: up to 16 refs, `match_reference` / `auto` / preset / custom `WxH`, transparent `png`/`webp`, quality & resolution controls. |
| **PoYo Kling 4.0 Image** (`PoYo_Kling4Image`) | `PoYo AI/Image` | `kling-4.0-image`: 2K–8K, multi-image batch (`n=1..9` single or `2..10` `enable_sequential` storyboard), up to 10 refs, 160M total batch pixel guard. |
| **PoYo Seedream 5.5** (`PoYo_Seedream55`) | `PoYo AI/Image` | `seedream-5.5`: 1K/1.5K/2K, up to 10 refs, native transparent PNG, safety filter toggle. |
| **PoYo Qwen Image 3** (`PoYo_QwenImage3`) | `PoYo AI/Image` | `qwen-image-3` / `qwen-image-3-pro`: 1K–2K, negative prompt, seed, `prompt_extend`, up to 3 refs. |
| **PoYo FLUX Image** (`PoYo_FluxImage`) | `PoYo AI/Image` | [FLUX 3.1 Image](https://docs.poyo.ai/api-manual/image-series/flux-3-1-image) and Fast use variants `3.1` and `3.1-fast` for generation and editing with up to 10 refs, 1K–4K, JPEG or PNG. `flux-3-klein[-edit]`, `flux-2-pro[-edit]`, `flux-2-flex[-edit]`: auto `-edit` routing, custom `WxH` + resolution tier on `3-klein` (`n=1..4` batch output), 10 refs on Klein and 8 on FLUX 2. |
| **PoYo Muse Image 2** (`PoYo_MuseImage2`) | `PoYo AI/Image` | [Muse Image 2](https://docs.poyo.ai/api-manual/image-series/muse-image-2) supports 1K or 2K, PNG/JPEG/WebP and up to 10 images in `reference_images`. |
| **PoYo Grok Imagine Image** (`PoYo_GrokImage`) | `PoYo AI/Image` | `grok-imagine-image-2.0` / `quality`: `aspect_ratio`, 1K–2K, `n=1..4` batch output, up to 3 refs. |
| **PoYo Recraft v4.1** (`PoYo_Recraft4`) | `PoYo AI/Image` | `recraft-v4.1` / `pro` / `flash`: design-oriented generation with hex brand palette (`colors`, `background_color`). |
| **PoYo Ideogram v4.6** (`PoYo_Ideogram`) | `PoYo AI/Image` | `ideogram-v4.6` / `ideogram-v4.6-edit`: auto `-edit` routing, `n=1..8` batch output, transparent background, binary mask (`black=edit`, `white=keep`), `edit_precision`, `context_window`, style refs. |
| **PoYo Remove Background (Bria 3.0)** (`PoYo_BriaRmbg3`) | `PoYo AI/Image Tools` | `bria-rmbg-3.0`: one-click transparent PNG cutout with optional subject prompt (`<=2000` chars). Fixed price: `3.6` credits/image. |

### Dedicated video nodes (11 nodes · 26 models)

All dedicated video nodes output ComfyUI's native **`VIDEO`** socket (plug directly into
`SaveVideo`), show playable on-node previews, save the untouched MP4 under `ComfyUI/output/poyo/`
(up to 500 MB download guard), and use full 3-layer `task_id` recovery.

| Node | Menu path | Models & highlights |
| --- | --- | --- |
| **PoYo Veo 3.1 Video** (`PoYo_Veo31`) | `PoYo AI/Video` | `veo3.1-fast-official` / `quality-official` / `lite-official`: 4/6/8s, 720p/1080p/4k, `first_frame` + `last_frame` + 3-image reference mode, native audio toggle. |
| **PoYo Kling Video (4.5 / 4.0)** (`PoYo_KlingVideo`) | `PoYo AI/Video` | `kling-4.5-preview` (3–45s, 480p/1080p, 1–9 reference images via `@Image1`..`@Image9`, plus 7-day `draft_task_id` 480p→1080p upgrade), `kling-4.0` (3–30s, 720p–4k, HDR, up to 10 refs), `kling-4.0-flash` (3–20s, 720p). |
| **PoYo Seedance 2.6** (`PoYo_Seedance26`) | `PoYo AI/Video` | [Standard](https://docs.poyo.ai/api-manual/video-series/seedance-2-6) and [Flash](https://docs.poyo.ai/api-manual/video-series/seedance-2-6-flash) generate 4–30s at 720p or 1080p, with 4k on standard. Use first/last frames or image/video/audio references (30/10/10 on standard, 10/5/5 on Flash). Audio needs a visual reference. |
| **PoYo Muse Video 2** (`PoYo_MuseVideo2`) | `PoYo AI/Video` | [Muse Video 2](https://docs.poyo.ai/api-manual/video-series/muse-video-2) generates 4–30s at 720p. Use `video_url` to continue one clip or `reference_video_urls` to edit up to five. |
| **PoYo PixVerse V7** (`PoYo_PixVerseV7`) | `PoYo AI/Video` | [PixVerse V7](https://docs.poyo.ai/api-manual/video-series/pixverse-v7) generates 3–60s at 480p/720p/1080p/2k. A prompt is optional with a starting frame and required otherwise. |
| **PoYo Seedance 2.5** (`PoYo_Seedance25`) | `PoYo AI/Video` | `seedance-2.5` / `seedance-2.5-flash`: 4–30s, 480p–4k, `first_frame`/`last_frame`, up to 30 ref images (10 on flash), optional ref video/audio URLs, `generate_audio`. |
| **PoYo FLUX 3.1 Video** (`PoYo_Flux3Video`) | `PoYo AI/Video` | `flux-3.1/text-to-video`, `image-to-video`, `reference-to-video`, `flux-3.1-fast/text-to-video`: automatic T2V / I2V / Ref2V routing from connected frames or refs. |
| **PoYo Wan 3.0 Video** (`PoYo_WanVideo`) | `PoYo AI/Video` | `wan3.0-*` & `wan3.0-prime-*` (`text`/`image`/`reference`-to-video): automatic mode routing, `adaptive` aspect ratio, native audio toggle, seed, up to 10 ref images. |
| **PoYo Hailuo Video** (`PoYo_HailuoVideo`) | `PoYo AI/Video` | `hailuo-03` (2K, 5–15s, start/end frames or up to 9 ref images) & `hailuo-2.3` (768p/1080p, 6/10s, `start_image_url`, `prompt_optimizer`). |
| **PoYo Grok Imagine Video 1.5** (`PoYo_GrokVideo`) | `PoYo AI/Video` | `grok-imagine-video-1.5`: 1–15s, 480p–1080p, T2V / I2V (`first_frame`) / R2V (up to 7 ref images at 480p/720p). |
| **PoYo Runway Gen-4.5** (`PoYo_RunwayGen45`) | `PoYo AI/Video` | `runway-gen-4.5`: 5s/10s, T2V & I2V (`first_frame`), `aspect_ratio`, deterministic `seed`. |

### Dedicated audio, speech & music nodes (5 nodes · 9 models)

All dedicated audio nodes output ComfyUI's native **`AUDIO`** socket (plug directly into
`SaveAudio` / `PreviewAudio`), show an inline audio player on the node, save the untouched audio
file under `ComfyUI/output/poyo/` before decoding, and use full 3-layer `task_id` recovery.

| Node | Menu path | Models & highlights |
| --- | --- | --- |
| **PoYo ElevenLabs TTS** (`PoYo_ElevenLabsTTS`) | `PoYo AI/Audio` | `elevenlabs-v4-tts`, `v4-turbo`, `v3`, `tts-turbo-2-5`: 21 voice presets + custom `voice_override`, stability/similarity/speed, 19 output formats, optional timestamps. |
| **PoYo ElevenLabs Music** (`PoYo_ElevenLabsMusic`) | `PoYo AI/Audio` | `elevenlabs-music`: text-to-music (`3–600s` or auto duration), instrumental toggle, 19 output formats. |
| **PoYo MiniMax Music 2.6** (`PoYo_MiniMaxMusic`) | `PoYo AI/Audio` | `minimax-music-2.6`: style prompt + lyrics (or `is_instrumental` / `lyrics_optimizer`), sample rate / bitrate / `mp3`/`wav`/`pcm` controls. |
| **PoYo Seed TTS 3.0** (`PoYo_SeedTTS3`) | `PoYo AI/Audio` | `seed-tts-3.0`: 520 preset voices, 119 languages/dialects + `auto`, speed/pitch/volume, `style_instructions`, `mp3`/`ogg_opus`. |
| **PoYo Gemini 3.8 TTS** (`PoYo_GeminiTTS`) | `PoYo AI/Audio` | `gemini-3.8-flash-tts` / `flash-lite-tts`: 30 prebuilt voices, `style_instructions`, safety filter toggle. |

### Dedicated 3D model nodes (5 nodes · 29 models)

Dedicated 3D nodes select the primary mesh or archive over preview thumbnails, save it to
`ComfyUI/output/poyo/` (500 MB limit), and return `(file_url, local_path, task_id, response_json)`
compatible with both ComfyUI `v0.32.0` and `v0.49.0+`.

| Node | Menu path | Models & highlights |
| --- | --- | --- |
| **PoYo Hunyuan 3D** (`PoYo_Hunyuan3D`) | `PoYo AI/3D` | `hunyuan-3d/v3.6/*`, `v3.1/pro/*`, `v3.1/rapid/*` (6 models): T23D / I23D auto-routing, optional `back`/`left`/`right`/`top`/`bottom` multi-view inputs, PBR, `face_count`, style & texture controls. |
| **PoYo Meshy 3D** (`PoYo_Meshy3D`) | `PoYo AI/3D` | `meshy-7.1-*` & `meshy-6-*` (6 models): 0 / 1 / 2–4 images auto-route T23D / I23D / Multi-Image-to-3D, quad/triangle topology, remesh, 2k/4k geometry, PBR, optional auto-rigging & animation. |
| **PoYo Tripo3D** (`PoYo_Tripo3D`) | `PoYo AI/3D` | H3.0, H3.1, H3.5, P1 and P2 (15 models). Use a prompt, one image or 2–4 views in front, left, back, right order. [H3.0](https://docs.poyo.ai/api-manual/3d-series/tripo-h30-3d) and [P2](https://docs.poyo.ai/api-manual/3d-series/tripo-p2-3d) face limits depend on topology, [H3.5](https://docs.poyo.ai/api-manual/3d-series/tripo-h35-3d) on geometry quality and [P1](https://docs.poyo.ai/api-manual/3d-series/tripo-p1-3d) on view count. |
| **PoYo Seed3D 3.0 Image to 3D** (`PoYo_Seed3D`) | `PoYo AI/3D` | [Seed3D](https://docs.poyo.ai/api-manual/3d-series/seed3d-3-0) requires a front image and accepts five extra views. Set `face_count` to 0 for the tier default. Turn texture off for STL. |
| **PoYo Seed3D 3.0 Texture** (`PoYo_Seed3DTexture`) | `PoYo AI/3D` | Supply an untextured GLB in `mesh_url` and a front image for 4k or 8k textures. Use `preserve_uv` to retain existing UVs. |

### Utility & account node (1 node)

| Node | Menu path | Highlights |
| --- | --- | --- |
| **PoYo Account Balance** (`PoYo_AccountBalance`) | `PoYo AI/Account` | Read-only live credit balance (`credits` float + `credits_text` + sanitized JSON with email stripped). Free. |

### General-purpose & job nodes (10 nodes · v0.1.0, backwards-compatible)

All 10 original nodes keep their exact `node_id`, category, input/output slots, and defaults so
existing workflows keep working without modification.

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

- **`image`** (`IMAGE`, `[B,H,W,3]` RGB) — compatible with standard RGB nodes.
- **`mask`** (`MASK`, `[B,H,W]`) — uses ComfyUI's native `M = 1 - alpha` convention (`1.0` = transparent, `0.0` = opaque), so it connects directly to `JoinImageWithAlpha` without `InvertMask`.
- **`rgba_image`** (`IMAGE`, `[B,H,W,4]` RGBA) — preserves the alpha channel for direct `SaveImage` / `PreviewImage`.

Where files are saved:
- Connecting `rgba_image` (or `image`) to **`SaveImage`**, `video` to **`SaveVideo`**, or `audio` to **`SaveAudio`** writes into `ComfyUI/output/`.
- **`PoYo Save Result File`** (and dedicated video/audio/3D nodes' `local_path`) saves untouched server files under `ComfyUI/output/poyo/`.

## Billing safety & task recovery

- **No automatic double-submission**: `POST /api/generate/submit` does not auto-retry on network timeouts, connection drops, or 5xx responses, preventing duplicate charges. Read-only calls (`status`, `catalog`, `download`) and per-item media uploads still retry safely with `Retry-After` pacing (`10 uploads / 60s`).
- **Task recovery after timeouts, cancels, or download errors**: Once a task is submitted, its `task_id` is immediately shown on the node, included in any post-submit error message, and persisted to `~/.poyo/comfyui-recent-tasks.jsonl` (rolling last 50 tasks, no API key stored). Do **not** re-run generation; paste the `task_id` into **PoYo Get Job Status** or **PoYo Await Job**, then pass the resulting file URL into **PoYo Save Result File** to recover your paid output.

## Sample workflows

Ready-to-use workflows in [`workflows`](workflows):

- [`workflows/poyo-nano-banana-3-transparent.json`](workflows/poyo-nano-banana-3-transparent.json) — Nano Banana 3 transparent PNG generation wired to `SaveImage` (plus optional `PoYo Save Result File` branch).
- [`workflows/poyo-gpt-image-2-6-edit.json`](workflows/poyo-gpt-image-2-6-edit.json) — GPT Image 2.6 Sunburst multi-reference editing with `match_reference` sizing.
- [`workflows/poyo-bria-rmbg-3-composite.json`](workflows/poyo-bria-rmbg-3-composite.json) — Bria RMBG 3.0 background removal saved via `rgba_image` and composited via `JoinImageWithAlpha`.
- [`workflows/poyo-kling-4-image-batch.json`](workflows/poyo-kling-4-image-batch.json) — Kling 4.0 Image sequential multi-image batch generation.
- [`workflows/poyo-seedream-5-5-transparent.json`](workflows/poyo-seedream-5-5-transparent.json) — Seedream 5.5 transparent PNG generation.
- [`workflows/poyo-veo-3-1-video.json`](workflows/poyo-veo-3-1-video.json) — Veo 3.1 image-to-video / text-to-video wired directly to ComfyUI's built-in `SaveVideo`.
- [`workflows/poyo-kling-4-5-reference-video.json`](workflows/poyo-kling-4-5-reference-video.json) — Kling 4.5 Preview reference-to-video (`@Image1` + `@Image2` via `ImageBatch`) wired directly to `SaveVideo`.
- [`workflows/poyo-seedance-2-6-video.json`](workflows/poyo-seedance-2-6-video.json) — Seedance 2.6 text-to-video wired to `SaveVideo`. Select Flash in the variant menu or connect frames for animation.
- [`workflows/poyo-seedance-2-5-video.json`](workflows/poyo-seedance-2-5-video.json) — Seedance 2.5 video generation with synchronized audio wired directly to `SaveVideo`.
- [`workflows/poyo-elevenlabs-tts.json`](workflows/poyo-elevenlabs-tts.json) — ElevenLabs v4 TTS wired directly to ComfyUI's built-in `SaveAudio`.
- [`workflows/poyo-hunyuan-3d.json`](workflows/poyo-hunyuan-3d.json) — Hunyuan 3D v3.6 image-to-3D / text-to-3D `.glb` generation.

Low-level reference samples (retained for existing links; require setting `model_id` and connecting an output node):
- [`workflows/poyo-generate-image.json`](workflows/poyo-generate-image.json)
- [`workflows/poyo-submit-and-await.json`](workflows/poyo-submit-and-await.json)

## Known limitations

- **GPT Image 2.5 / 2.6 mask input**: Intentionally omitted pending cross-channel mask orientation verification; use `PoYo Nano Banana 3` or `PoYo Ideogram v4.6` for binary mask editing, or `PoYo Run Any Model` for raw payloads.
- **GPT Image `gif` output & `*-fixed` models**: Dedicated GPT Image nodes target static `sunburst`/`flare` images (`png`/`webp`/`jpeg`); use `PoYo Run Any Model` for `gif` or `*-fixed` variants.
- **Raw headerless audio formats (`pcm_*`, `ulaw_8000`, `alaw_8000`)**: Saved directly to `ComfyUI/output/poyo/` before decoding; if ComfyUI's container audio decoder rejects raw PCM bytes, use `local_path` (or pick `mp3_*`/`wav`/`ogg_opus` for native `AUDIO` tensor preview).
- **Advanced video-to-video / Kling `kling_elements`**: Specialized video-editing endpoints remain accessible via `PoYo Run Any Model`.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
python -m compileall -q .
python scripts/check_catalog_drift.py --offline
```

To verify all **97 dedicated model contracts** and pricing snapshots against the live PoYo catalog (read-only, no paid calls):

```bash
python scripts/check_catalog_drift.py --online
```
