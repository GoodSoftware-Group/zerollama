---
title: Video
description: Video understanding in chat and async video generation.
---

Video currently has **two separate capability families** in zerollama:

- **Video understanding** — give a model a clip in chat
- **Video generation** — create a clip asynchronously as a job

## Video understanding

**Status:** `beta`

### API surface

- OpenAI chat with `video_url` parts in `POST /v1/chat/completions`
- Native chat paths that carry video payloads through the multimodal stack

### What works today

- Native path expands video via **ffmpeg → PNG frames → image list**
- Capability checks require **vision + video** support
- Optional full-body proxy to **SGLang** when the deployment wants that path
- Session/global caches and preflight policy are part of the working surface

### Deep docs

- [video-understanding.md](../design/media/video-understanding.md)
- [multimodal-backends.md](../design/media/multimodal-backends.md)
- [upstream/sglang-multimodal-borrowings.md](../upstream/sglang-multimodal-borrowings.md)

## Video generation

**Status:** `beta` for the local async job surface, with some backends still `lab`-heavy

### API surface

- `POST /v1/videos`
- `GET /v1/videos/:id`
- `GET /v1/videos/:id/content`
- Companion media upload flow: `PUT/GET/DELETE /v1/media/...`

### What works today

- Local async video jobs through the embedded GPU-job / training queue
- Wan-style generation as the main local product path
- Keyframe / TI2V flows via `/v1/media`
- Wan2.2-Animate-14B (CUDA 24g+): character image + driving video via `/v1/media`
- Wan2.2-Animate-2-14B and Wan-Dancer-14B: multi-GPU CUDA (8×A800-class at published 720p / dancer); still + driving video, or still + music
- Wan 2.2 A14B: Q4 CUDA on 16 GB NVIDIA (`wan2.2-t2v-a14b`, `wan2.2-i2v-a14b`); MLX bf16 on 128 GB Apple UMA (`wan2.2-t2v-a14b-mlx`, T2V)
- HunyuanVideo 1.5: 480p CFG-distilled CUDA on 16 GB NVIDIA (`hunyuanvideo-1.5-t2v`, `hunyuanvideo-1.5-i2v`); PocketAI MLX bf16 on Apple UMA ≥48 GiB (`hunyuanvideo-1.5-t2v-mlx`, T2V). Canvas only 832×480 / 480×832
- Defer/queue behavior integrated with the main inference-first policy

### Deep docs

- [wan-t2v.md](../design/media/wan-t2v.md)
- [hunyuan-video.md](../design/media/hunyuan-video.md)
- [ltx-t2v.md](../design/media/ltx-t2v.md)
- [video-c.md](../design/media/video-c.md)
- [media-uploads.md](../design/media/media-uploads.md)
- [upstream/wangp-borrowings.md](../upstream/wangp-borrowings.md)

## Current guidance

- Treat **video understanding** as the multimodal chat surface.
- Treat **video generation** as a long-running async job surface, not a synchronous completion.
- Use the product docs above for behavior; use roadmap/upstream docs only for open work or research.

## Related docs

- Product backlog: [media roadmap](../roadmaps/media.md)
- Research backlog: [RESEARCH_ROADMAP.md](../RESEARCH_ROADMAP.md)
