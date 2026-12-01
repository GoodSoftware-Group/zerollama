---
name: generate-video
description: "Generate video clips via a zerollama server's async OpenAI-compatible Videos API (Wan, HunyuanVideo 1.5, LTX)."
version: 1.1.0
author: Hermes Agent
license: MIT
platforms: [macos, linux]
metadata:
  hermes:
    tags: [zerollama, video, text-to-video, wan, hunyuan, ltx, async-job]
    category: mlops
    related_skills: [zerollama-integration, download-model, install-multimedia-model]
---

# Generate Video Skill

Generate video clips through a [zerollama](https://github.com/GoodSoftware-Group/zerollama)
server using the OpenAI-compatible, **async** Videos API. Generation runs as
a queued job on the embedded GPU worker (Wan, HunyuanVideo 1.5, or LTX), not as a
synchronous chat-style call — a single video can take 30–60+ minutes, so agents must
poll for completion.

## Compatibility check

This skill targets zerollama **tip/dev**, not a specific pinned
release — not every server will have every endpoint/flag below yet.
Verify before relying on this in an unattended flow, especially
against a host you don't control:

```bash
zerollama --version                      # binary build
curl -s http://localhost:11434/api/version | jq   # server build (if reachable)
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://localhost:11434/v1/videos -d '{}'   # 400/422 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/v1/media/{session}/{label}   # 200/400 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/v1/media/{session}   # 200/400 = route exists; 404 = missing on this build
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:11434/v1/videos/:id   # 200/400 = route exists; 404 = missing on this build
```

A **404** on an endpoint above (or an unrecognized flag/subcommand) means this build predates the feature this skill
describes — check [`CHANGELOG.md`](../CHANGELOG.md) for when it
landed, or upgrade (`git pull && ./scripts/build/build_zerollama_mac.sh`)
rather than assuming the request shape is wrong.

## When to Use

- The user asks to generate a video clip locally from a text prompt
- Polling/checking status of a previously submitted video job
- Debugging a `503` from `POST /v1/videos` or a stuck/deferred job

## Prerequisites

- zerollama server running with `OLLAMA_TRAINING=true` (default when the
  embedded PyTorch worker is available) — otherwise `POST /v1/videos`
  returns `503`
- GPU with ~16GB for the shipped T2V/TI2V presets (`wan2.1-t2v-1.3b`, `wan2.2-ti2v-5b`)
- CUDA GPU with ~24GB+ for `wan2.2-animate-14b` (Darwin returns 400)
- Animate-2 (`wan2.2-animate-2-14b`): published **8×A800 @720p** / **2×A800 @480p** (min 2 GPUs); not for 16 GB
- Wan-Dancer (`wan-dancer-14b`): published **8×A800 80GB** + ≥512 GiB host RAM; music + still; not a single-card tag
- Wan 2.2 A14B Q4 (`wan2.2-t2v-a14b` / `wan2.2-i2v-a14b`): **16 GB NVIDIA** + DiffSynth-Engine; Darwin returns 400
- Wan 2.2 A14B MLX (`wan2.2-t2v-a14b-mlx`): **128 GB Apple UMA** bf16; Linux returns 400; T2V only
- HunyuanVideo 1.5 CUDA (`hunyuanvideo-1.5-t2v` / `hunyuanvideo-1.5-i2v`): **16 GB NVIDIA** + official `generate.py` 480p CFG-distilled; Darwin returns 400; I2V needs gated SigLIP
- HunyuanVideo 1.5 MLX (`hunyuanvideo-1.5-t2v-mlx`): Apple UMA ≥48 GiB bf16; Linux returns 400; T2V only; Tencent license excludes EU/UK/South Korea
- Wan / Hunyuan repos + checkpoints installed and registered (see Install below)

## API Contract

| Endpoint | Method | Notes |
|---|---|---|
| `/v1/media/{session}/{label}` | `PUT` | Upload a keyframe (or future clip). Server content-indexes (SHA-256) for dedupe. |
| `/v1/media/{session}` | `GET` | List labels in the session before create. |
| `/v1/media/{session}/{label}` | `HEAD` | Cheap existence check. |
| `/v1/videos` | `POST` | Body: `{model, prompt, size?, seed?, options?}`. Returns a job id immediately (may be `defer-*` if busy). |
| `/v1/videos/:id` | `GET` | Poll job status/progress. |
| `/v1/videos/:id/content` | `GET` | Download the finished `video/mp4` when `status` is `completed`. |

`options` for Wan TI2V: `frames`, `steps`, and `media_session` + `keyframes` (label list).
For Animate-14B: `reference_image`, `driving_video`, `animate_mode`, `fps`, `max_seconds`, `refert_num`.
For Animate-2: `reference_image`, `driving_video`, `fps`, `max_seconds` (prompt = appearance caption).
For Wan-Dancer: `reference_image`, `music` (audio), `max_seconds` (default 60, cap 90), optional `dance_style` (`kpop`/`chinese`/`street`/`tap`/`latin`); prompt = dance caption.
For A14B I2V (`wan2.2-i2v-a14b`): `reference_image` or a single keyframe still. A14B T2V CUDA/MLX are text-only.
For HunyuanVideo 1.5 I2V (`hunyuanvideo-1.5-i2v`): `reference_image` or a single keyframe still, not both. Hunyuan T2V CUDA/MLX are text-only (`keyframes` is 400). `size` is only `832x480` or `480x832` (720p is 400). `options.frames` must be `4n+1` (CUDA default 121, MLX default 81).
`seconds` is accepted for OpenAI compatibility but frame count is driven by `options.frames`.

On missing/evicted media, POST returns **400** with `error.code=media_missing` and `error.missing_labels` — re-PUT those labels and retry.

**Why `/v1/media`:** keep create JSON small; server CAS-dedupes; no client digests; soft TTL state is not model `blobs/`. Full WHYs: [`docs/design/media/media-uploads.md`](../../docs/design/media/media-uploads.md).

## How to Run

### Text-only T2V

```bash
# 1. Submit a job
JOB=$(curl -s -X POST http://localhost:11434/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "wan2.2-ti2v-5b",
    "prompt": "a paper boat sailing down a rain-soaked street, cinematic",
    "size": "1280x704"
  }')
echo "$JOB"
ID=$(echo "$JOB" | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')

# 2. Poll until status == "completed" (can take tens of minutes)
watch -n 15 "curl -s http://localhost:11434/v1/videos/$ID"

# 3. Download the finished clip
curl -s http://localhost:11434/v1/videos/$ID/content -o out.mp4
```

### Keyframe inbetweens (TI2V)

```bash
SID=anim-$(uuidgen)
curl -X PUT "http://localhost:11434/v1/media/${SID}/kf0" -H 'Content-Type: image/png' --data-binary @f0.png
curl -X PUT "http://localhost:11434/v1/media/${SID}/kf1" -H 'Content-Type: image/png' --data-binary @f1.png
curl -X PUT "http://localhost:11434/v1/media/${SID}/final" -H 'Content-Type: image/png' --data-binary @final.png
curl -s "http://localhost:11434/v1/media/${SID}" | jq .

JOB=$(curl -s -X POST http://localhost:11434/v1/videos \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"wan2.2-ti2v-5b\",
    \"prompt\": \"smooth natural motion\",
    \"options\": {
      \"media_session\": \"${SID}\",
      \"keyframes\": [\"kf0\", \"kf1\", \"final\"],
      \"frames\": 49
    }
  }")
```

Wan runs start-conditioned segments between consecutive starts, then **appends a short still of the final keyframe** so the output ends on that image. True end-frame diffusion control lands with a later FLF backend.

**Why the still:** TI2V conditions on start frames only today; without the still the final label would be unused.

### Character animation (Animate-14B)

```bash
SID=anim-$(uuidgen)
curl -X PUT "http://localhost:11434/v1/media/${SID}/character" -H 'Content-Type: image/jpeg' --data-binary @character.jpg
curl -X PUT "http://localhost:11434/v1/media/${SID}/motion" -H 'Content-Type: video/mp4' --data-binary @drive.mp4
JOB=$(curl -s -X POST http://localhost:11434/v1/videos \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"wan2.2-animate-14b\",
    \"prompt\": \"character motion\",
    \"options\": {
      \"media_session\": \"${SID}\",
      \"reference_image\": \"character\",
      \"driving_video\": \"motion\",
      \"animate_mode\": \"animation\",
      \"max_seconds\": 5,
      \"refert_num\": 1
    }
  }")
```

Requires `./scripts/video/install_wan_video.sh --profile animate` and a CUDA host with ~24 GB VRAM.

### Character animation (Animate-2)

Same PUT image + video as Animate-14B. Use `model=wan2.2-animate-2-14b` and put the **appearance caption** in `prompt` (no `animate_mode` / `refert_num`). Default size `720x1280` needs 8×A800-class GPUs; on 2 GPUs stay at ≤832×480. A single GPU is refused.

```bash
./scripts/video/install_wan_video.sh --profile animate2
./scripts/video/register_wan_models.sh
```

### Music-to-dance (Wan-Dancer 14B)

```bash
SID=dancer-$(uuidgen)
curl -X PUT "http://localhost:11434/v1/media/${SID}/character" -H 'Content-Type: image/jpeg' --data-binary @character.jpg
curl -X PUT "http://localhost:11434/v1/media/${SID}/track" -H 'Content-Type: audio/wav' --data-binary @music.wav
JOB=$(curl -s -X POST http://localhost:11434/v1/videos \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"wan-dancer-14b\",
    \"prompt\": \"a dancer performing a rhythmic routine\",
    \"options\": {
      \"media_session\": \"${SID}\",
      \"reference_image\": \"character\",
      \"music\": \"track\",
      \"max_seconds\": 60,
      \"dance_style\": \"kpop\"
    }
  }")
```

Requires `./scripts/video/install_wan_video.sh --profile dancer` (Python 3.10 `venv-dancer`), **exactly 8** A800-class GPUs, and ≥512 GiB host RAM. Two torchrun stages (global then local). A single card is not this tag.

### HunyuanVideo 1.5 (Darwin MLX)

Text-only. `size` must be `832x480` or `480x832`. Short smoke uses `frames: 9` (`4n+1`); omit it for the 81-frame default.

```bash
JOB=$(curl -s -X POST http://localhost:11434/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hunyuanvideo-1.5-t2v-mlx",
    "prompt": "a paper boat on a rain-soaked street",
    "size": "832x480",
    "options": {"frames": 9, "steps": 10}
  }')
```

CUDA tags `hunyuanvideo-1.5-t2v` and `hunyuanvideo-1.5-i2v` are the same body on NVIDIA (I2V adds `options.reference_image`). Darwin returns 400 for those tags; Linux returns 400 for the MLX tag.

## Install (one-time, before first use)

```bash
./scripts/video/install_wan_video.sh --profile all   # or 1.3b | 2.2
./scripts/video/register_wan_models.sh
```

For keyframes you need the **2.2** profile (`wan2.2-ti2v-5b`):

```bash
./scripts/video/install_wan_video.sh --profile 2.2
./scripts/video/register_wan_models.sh
```

For character animation / replacement (`wan2.2-animate-14b`):

```bash
./scripts/video/install_wan_video.sh --profile animate
./scripts/video/register_wan_models.sh
```

For Animate-2 (`wan2.2-animate-2-14b`; separate venv):

```bash
./scripts/video/install_wan_video.sh --profile animate2
./scripts/video/register_wan_models.sh
```

For Wan-Dancer (`wan-dancer-14b`; separate Python 3.10 + cu124 venv):

```bash
./scripts/video/install_wan_video.sh --profile dancer
./scripts/video/register_wan_models.sh
```

For Wan 2.2 A14B Q4 on 16 GB NVIDIA (`wan2.2-t2v-a14b` / `wan2.2-i2v-a14b`):

```bash
./scripts/video/install_wan_video.sh --profile a14b
./scripts/video/register_wan_models.sh
```

For Wan 2.2 A14B MLX bf16 on 128 GB Apple UMA (`wan2.2-t2v-a14b-mlx`; Darwin only):

```bash
./scripts/video/install_wan_video.sh --profile a14b-mlx
./scripts/video/register_wan_models.sh
```

For HunyuanVideo 1.5 on 16 GB NVIDIA (`hunyuanvideo-1.5-t2v` / `hunyuanvideo-1.5-i2v`):

```bash
./scripts/video/install_hunyuan_video.sh --profile 1.5
./scripts/video/register_hunyuan_models.sh
```

For HunyuanVideo 1.5 MLX bf16 on Apple UMA (`hunyuanvideo-1.5-t2v-mlx`; Darwin only):

```bash
./scripts/video/install_hunyuan_video.sh --profile 1.5-mlx
./scripts/video/register_hunyuan_models.sh
```

Wan checkpoints live under `~/.zerollama/third_party/wan/`; Hunyuan under
`~/.zerollama/third_party/hunyuan/` — config-only manifests, not Ollama blobs.
`video-cli --family wan` stays on Wan 2.1 1.3B. See
[`docs/design/media/hunyuan-video.md`](../../docs/design/media/hunyuan-video.md).

**Darwin LTX (not Wan):** `./scripts/video/install_ltx_mlx.sh` registers
`ltxv-2b-mlx:lab` (fast, 4 steps) and `--13b-only` registers
`ltxv-13b-mlx:lab`. MLX jobs take `options.keyframes` as a **first-frame**
image. `last_frame_image` is HTTP 400. CUDA distilled tag is
`ltxv-2b-distilled:lab` (`--2b-only` on the Wan2GP installer).

## Pitfalls

- **Never poll synchronously in a blocking loop with short sleeps** — jobs
  run for tens of minutes; poll every 15–30s and yield between checks.
- **`503` on submit** — training isn't embedded (`OLLAMA_TRAINING=false` or
  PyTorch missing). This is a server config issue, not a request issue.
- **`defer-*` job ids** — when the fleet is busy with inference, the job is
  queued behind chat traffic instead of failing with `409`. Keep polling the
  **same** id after promotion; do not resubmit.
- **Content 404 before completion** — `GET /v1/videos/:id/content` only
  serves the file once `status` is `completed`; check status first.
- **16GB host RAM tight** — `WAN_UNLOAD_T5=1` (default on 16g presets)
  releases the T5 text encoder after encode to fit in 16GB RAM.
- **GPU contention with chat/training** — video generation shares the GPU
  with ggml/runtime inference and the training queue via the VRAM broker;
  expect chat models to be evicted while a video job runs.

## Related

- `zerollama-integration` — generic API contract, sizing, pitfalls
- `download-model` — installing/registering Wan video models
- `install-multimedia-model` — pick Wan/LTX/H3 option and install it
