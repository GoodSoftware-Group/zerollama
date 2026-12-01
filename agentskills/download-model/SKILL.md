---
name: download-model
description: "Pull, register, list, and remove models on a zerollama server (GGUF chat models, image/video/audio backends)."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [macos, linux]
metadata:
  hermes:
    tags: [zerollama, ollama, pull, model-management, registry, comfyui, wan]
    category: mlops
    related_skills: [zerollama-integration, generate-image, generate-video, doctor-model, model-suggester, install-multimedia-model, remote-model-storage]
---

# Download Model Skill

Pull, register, inspect, and remove models on a [zerollama](https://github.com/GoodSoftware-Group/zerollama)
server. Most chat/embedding GGUF models are a normal `ollama`-style pull;
image (`comfy/*`) and video (Wan) models use **config-only manifests** that
point at weights living outside Ollama's blob store, so "downloading" them
is a two-step install + register instead of a single pull.

## Compatibility check

This skill targets zerollama **tip/dev**, not a specific pinned
release — not every server will have every endpoint/flag below yet.
Verify before relying on this in an unattended flow, especially
against a host you don't control:

```bash
zerollama --version                      # binary build
curl -s http://localhost:11434/api/version | jq   # server build (if reachable)
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://localhost:11434/api/pull -d '{}'   # 400/422 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/api/tags   # 200/400 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/api/show   # 200/400 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/api/can-load   # 200/400 = route exists; 404 = missing on this build
```

A **404** on an endpoint above (or an unrecognized flag/subcommand) means this build predates the feature this skill
describes — check [`CHANGELOG.md`](../CHANGELOG.md) for when it
landed, or upgrade (`git pull && ./scripts/build/build_zerollama_mac.sh`)
rather than assuming the request shape is wrong.

## When to Use

- The user asks to download, pull, or install a model for local inference
- Registering an image (ComfyUI) or video (Wan) model that isn't a plain
  GGUF pull
- Checking whether a model exists locally before running/generating with it
- Freeing disk space by removing an unused model

## GGUF chat / embedding models (standard pull)

```bash
# Pull (streams NDJSON progress by default)
curl -s http://localhost:11434/api/pull -d '{"model": "gemma3"}'

# Pull without streaming (single final JSON response)
curl -s http://localhost:11434/api/pull -d '{"model": "gemma3", "stream": false}'

# List installed models
curl -s http://localhost:11434/api/tags

# Inspect a model's manifest (add "verbose": true for full details)
curl -s http://localhost:11434/api/show -d '{"model": "gemma3"}'

# Pre-flight VRAM check before pulling something huge
curl -s -X POST http://localhost:11434/api/can-load \
  -H 'Content-Type: application/json' -d '{"model":"gemma3"}'

# Remove a model
curl -s -X DELETE http://localhost:11434/api/delete -d '{"model": "gemma3"}'
```

`insecure: true` in the pull/push body allows an insecure registry
connection; leave it unset unless the user explicitly needs it.

CLI equivalents work the same way: `zerollama pull gemma3`,
`zerollama list`, `zerollama rm gemma3`. `zerollama ls image_gen` (and
`image-gen`) filters the same set as `ls image` (capability wire value
stays `image`).

Gallery pulls send `User-Agent: ollama/<semver>` from `version.OllamaCompat`
(currently **0.40.14**). A git describe in that header is HTTP **412**.
Check `GET /api/version` fields `version`, `ollama_compat`, and `git`.

## Other weight sources

| Source | How |
|---|---|
| Ollama gallery | `zerollama pull gemma3` or `POST /api/pull` `{"model":"gemma3"}` |
| Hugging Face GGUF | `zerollama pull huggingface://org/repo/file.gguf` or `--source` / pull body `source` (local tag is `model`) |
| Pirate Face | `zerollama search QUERY` (no daemon). Then `zerollama pull pirateface://owner/repo[/file.gguf]` |

Pirate Face resolves the torrent file list + sha256, downloads one GGUF
(`uvx --from huggingface_hub --with pirateface`), copies the verified blob
into the local store, and seeds to ratio 1.0 with `aria2c` when a
`.torrent` layout exists. Search still works after a Hub **takedown**
(`hf:false` + seeders). A Hub **outage** fails the byte path. Do not
`pip install pirateface` into `runtime/.venv`. If the repo has several
GGUFs, pull lists them and stops before downloading.

## Image models (`comfy/*`)

ComfyUI-backed image models are **config-only** — weights live in ComfyUI's
own `models/` tree, not Ollama blobs. There is nothing to "pull" from the
registry; register the manifest instead:

```bash
# Register all shipped presets
./scripts/register_comfy_models.sh

# Or a single model
./scripts/register_comfy_models.sh comfy/qwen-image modelfiles/comfy-qwen-image/config.json
```

Then confirm it shows up: `curl -s http://localhost:11434/api/tags | grep comfy/`.
Actual model weights must be downloaded into ComfyUI's `models/` directory
separately (ComfyUI-GGUF for quantized weights on 16GB cards) — zerollama
does not manage or blob those files. See `docs/design/media/comfyui-image-backend.md`.

MLX-native image models (`z-image-turbo`, `flux2-klein-9b`) are regular
pulls like any chat model: `curl -s http://localhost:11434/api/pull -d '{"model":"z-image-turbo"}'`.

## Video models (Wan)

Also config-only; install the third-party checkpoint + register in one pass:

```bash
./scripts/video/install_wan_video.sh --profile all   # or 1.3b | 2.2
./scripts/video/register_wan_models.sh
```

This downloads Wan checkpoints into `~/.zerollama/third_party/wan/` and
registers `wan2.1-t2v-1.3b` / `wan2.2-ti2v-5b` manifests. Confirm with
`curl -s http://localhost:11434/api/tags | grep wan`.

## Choosing the right path

| Model type | "Download" mechanism |
|---|---|
| GGUF chat / embedding | `POST /api/pull` (registry blob download) |
| MLX image (`z-image-turbo`, `flux2-klein-9b`) | `POST /api/pull` |
| ComfyUI image (`comfy/*`) | `scripts/register_comfy_models.sh` + separate ComfyUI weight download |
| Wan video (`wan2.*`) | `scripts/video/install_wan_video.sh` + `register_wan_models.sh` |
| LTX MLX (Darwin) | `./scripts/video/install_ltx_mlx.sh` (`--13b-only` / default 2B) |
| HF / Pirate Face GGUF | `huggingface://` or `pirateface://` on `pull` (see above) |

## Pitfalls

- **Don't assume `/api/pull` works for `comfy/*` or `wan*` models** — these
  are config-only manifests; a plain pull will fail or no-op because there's
  no GGUF blob to fetch.
- **Disk/VRAM before pulling large models** — check `/api/can-load` first
  for chat models; for image/video, confirm host disk space since Wan/FLUX.2
  checkpoints are multi-GB.
- **Streaming vs. non-streaming pulls** — default `stream: true` emits
  NDJSON progress lines; set `stream: false` if the caller just wants a
  final success/failure JSON.
- **Name must include the tag** — `qwen3-coder-next:6bit`, not
  `qwen3-coder-next`. Confirm exact names against `GET /api/tags` before
  generating/chatting with a model.

## Related

- `zerollama-integration` — generic API contract, sizing, pitfalls
- `generate-image` — using an image model once it's registered
- `doctor-model` — verify a model's manifest/blob health after pulling
- `generate-video` — using a registered Wan, HunyuanVideo, or LTX video model
- `model-suggester` — deciding which model to pull in the first place
- `install-multimedia-model` — pick one music/TTS/STT/image/video option and install only that
- `remote-model-storage` — keep the canonical tree on another disk
