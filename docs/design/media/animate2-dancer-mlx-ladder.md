# Animate-2 and Dancer on Apple Silicon (A2-0–A2-6, DN-0–DN-6)

**Host:** this Mac — Apple M5 Max, 128 GB unified memory.  
**Upstream:** [Wan-Animate-2](https://github.com/Wan-Video/Wan-Animate-2) and [Wan-Dancer](https://github.com/Wan-Video/Wan-Dancer).  
**In-tree today:** CUDA tags `wan2.2-animate-2-14b` and `wan-dancer-14b` return **400** on Darwin. Text-to-video MLX that already ran here is `wan2.2-t2v-a14b-mlx` ([wan-t2v.md](wan-t2v.md)).  
**Not this ladder:** Wan2.2-Animate-14B (pose / face / SAM). That model is Spielberg’s MLX port. Animate-2 consumes the driving video inside the DiT. Dancer is music → keyframes → dense frames.

**Status (2026-11-30):** inventory done. **A2-1..A2-6** done (`wan2.2-animate-2-mlx` API mp4; A2-4 peak MLX **33.5 GiB** @512×288). Dancer gate open (**DN-2** next). CUDA Animate-2 stays **400** on Darwin.

---

## Why this ladder exists

| Temptation | Why we do not |
|------------|----------------|
| Recompile the CUDA trees with CuMetal, cudametal, or chipStar | Those translate a subset of CUDA C++. Wan’s entrypoints call `torch.cuda` and `flash_attn` before any kernel runs |
| Run the published 2×A800 / 8×A800 `torchrun` recipes on one Mac | The GPU count is FSDP plus per-rank CPU copies, not a property of the math |
| Reuse Spielberg’s pose pipeline for Animate-2 | Animate-2 has no pose network and no SAM. Spielberg is Animate-14B |
| Vendor ComfyUI to load the Q4 GGUFs | Lab viewing only. The product path is an MLX child of `wan_video_generate.py`, same shape as `a14b-mlx` |
| Start at 720p or 60 s | First smoke measures activation memory. Duration and canvas go up only after that number exists |
| Bind **11434 / 8081** from an agent to “verify” | Operator restarts prod. Agents smoke the process they already left running |

**Product shape:** one DiT resident at a time, umT5 freed before the DiT loads, Darwin tag beside the CUDA tag. Linux keeps the official scripts.

---

## What is already on this machine

| Piece | Where | Use |
|-------|--------|-----|
| Animate-2 distilled DiT, Q4_K_M, 11 GB | `~/.zerollama/third_party/wan-comfy/diffusion/Distilled/Wan-Animate-2-14B-TURBO-Q4_K_M.gguf` | A2-1 convert source. 10 steps, guidance 1.0 |
| Dancer global Q4_K_M, 12 GB | `~/.zerollama/third_party/wan-comfy/diffusion/Wan-Dancer-14B-Global-Q4_K_M-native.gguf` | DN-2 |
| Dancer local Q4_K_M, 12 GB | `~/.zerollama/third_party/wan-comfy/diffusion/Wan-Dancer-14B-Local-Q4_K_M-native.gguf` | DN-4. Never resident with global |
| umT5 fp16, Wan 2.1 VAE, CLIP-H, LightX2V rank-64 LoRA | `~/.zerollama/third_party/wan-comfy/` | Companion files. Comfy layout; MLX convert may want the official `.pth` names |
| Wan 2.2 MLX that already decoded a clip | `wan2.2-t2v-a14b-mlx`, `pocketai-wan-video`, 512×320 / 5 frames / 1 step → `34c78aa0.mp4` | Substrate. Not the Animate-2 or Dancer graph |
| CUDA admission | `validateWanAnimate2Plan`, `validateWanDancerPlan` | Stay. Darwin **400** until the MLX tag exists |

---

## Rungs — Animate-2 (do these first)

| Rung | Goal | Exit | Status |
|------|------|------|--------|
| **A2-0** | Weights + host inventory | Distilled Q4 on disk; companions named; 128 GB UMA; CUDA tag **400** recorded | **Done (2026-11-30)** |
| **A2-1** | MLX weights, no server | Q4 GGUF dequantized, keys remapped onto Wan 2.2 MLX modules, saved as 4-bit safetensors. umT5 and VAE converted beside it. One DiT forward on zeros | **Done (2026-11-30)** — `~/.zerollama/third_party/wan/animate2-mlx/` (`engine/convert.py`); zeros forward `(16,5,16,16)` |
| **A2-2** | Reference cache, one segment | `Incontext_AttentionBlock.forward_ref` writes per-block K/V once; `forward_gen` denoises against that cache. `sp_size=1` (no context-parallel all-to-all). No segment loop yet | **Done (2026-11-30)** — `engine/incontext_attn.py`: ref frame `r` ↔ gen `r+1`, `log_scale` on gen KV `[hw,2hw)`; 40-block cache |
| **A2-3** | Segment loop | Each chunk decodes before the next starts. Next chunk is conditioned on the tail frames. CLIP + VAE reference image. umT5 freed before the DiT load | **Done (2026-11-30)** — `engine/pipeline.py` + `smoke_a2_3.py`; 2 segments @64², tail `first_num=1` |
| **A2-4** | CLI smoke | Image + short driving video + appearance caption → mp4. Canvas ≤ 832×480, a few seconds, distilled 10-step schedule. Record peak unified memory | **Done (2026-11-30)** — first smoke **512×288 / 17f / 10 UniPC**; peak MLX **33.53 GiB**, wall **137 s**. Product CLI is `engine/generate_cli.py` (`frames`=`clip_len`, `max_seconds` trims drive; omit size → fit aspect). Full-area rematch open |
| **A2-5** | Darwin runner | `wan2.2-animate-2-mlx` branch in `wan_video_generate.py`. Same `/v1/media` refs as the CUDA tag (`reference_image`, `driving_video`). CUDA tag still **400** on Darwin | **Done (2026-11-30)** — `server/video_wan_animate2_mlx.go` + `run_animate2_mlx_job` → `generate_cli`; fps **16** re-asserted after CUDA env helper; CUDA matcher excludes `-mlx` |
| **A2-6** | API smoke | `POST /v1/videos` on the operator’s already-running serve returns 202 and a real mp4. 720p stays closed until A2-4’s memory number is written here | **Done (2026-11-30)** — job `69f990f2` (pre-fix canvas). Re-register after rebuild for contract fixes |

**A2-1..A2-3 do not import `torch.cuda` or `flash_attn`.** Pose extraction from Spielberg is out of scope.

### A2-4 pass

| Knob | First value | Recorded |
|------|-------------|----------|
| Weights | Distilled Q4 → MLX 4-bit | `animate2-mlx/mlx/` |
| Canvas | ≤ 832×480 | **512×288** (area under ceiling; 480×832 rematch open) |
| Length | A few seconds, one or two segments | **17** frames (~1.1 s @16 fps), 1 segment |
| Steps | Distilled schedule (10, guidance 1.0) | UniPC 10, shift 5.0 |
| Record | Peak unified memory, wall time, output path | MLX peak **33.53 GiB**, wall **137.3 s**, `~/.zerollama/third_party/wan/animate2-mlx/smoke_out/a2_4_cli.mp4` |

---

## Rungs — Dancer (after A2-4 exists)

| Rung | Goal | Exit | Status |
|------|------|------|--------|
| **DN-0** | Weights inventory | Global and local Q4 on disk; audio is a wav the wrapper already trims with ffmpeg | **Done (2026-11-30)** |
| **DN-1** | Name the audio tower | Librosa 35-d feature, two-layer music encoder, inject at blocks 0/4/8/12/16/20/24/27. Written below | **Done (2026-11-30)** |
| **DN-2** | Global MLX load | Global Q4 → MLX. One forward. Local weights not mapped | Open |
| **DN-3** | Global stage | Still + ≤ 5 s wav + caption → keyframe mp4. Peak memory recorded. Weights dropped before DN-4 | Open |
| **DN-4** | Local stage | Local Q4 loads only after global is gone. Keyframe video + same wav → dense mp4 | Open |
| **DN-5** | Darwin runner | `wan-dancer-mlx`. Inputs stay `reference_image` + `music` + optional `dance_style`. CUDA tag still **400** and still requires 8 GPUs on Linux | Open |
| **DN-6** | API smoke | `POST /v1/videos` completes a 5 s clip. 720×1280 and 60 s stay closed until DN-3’s memory number is written here | Open |

The 512 GB host floor and `world_size == 8` stay on the CUDA tag. They are not copied onto the MLX tag.

---

## Order

A2-1 → A2-2 → A2-3 → A2-4 → A2-5 → A2-6, then DN-1 → DN-6.

A2-4 is the gate for Dancer. Both models share the Wan 2.2 MLX blocks, the umT5-then-free memory rule, and the one-resident-DiT rule. Dancer adds an audio tower and a second checkpoint. Starting Dancer before Animate-2 has produced a clip repeats that work inside a harder model.

---

## What the sources actually do

Read 2026-11-30 from `Wan-Video/Wan-Animate-2` `main` and `Wan-Video/Wan-Dancer` `main`. No CUDA binary was run.

### Animate-2

`WanAnimate2Transformer` is one DiT. Each block is an `Incontext_AttentionBlock` around a normal Wan attention block.

Per clip, `inference_core` in `pipelines/wan_animate_2_pipeline.py`:

1. `forward_ref` runs once, at the first timestep, on the driving-video latents. It stores that block’s K and V in `k_cache[index]` / `v_cache[index]`.
2. Every denoise step calls `forward_gen`. It RoPEs the new queries and keys, concatenates the cached reference K/V, and attends. The cache is not rebuilt per step.
3. Guidance above 1 runs `forward_gen` a second time with the negative prompt. The distilled schedule uses guidance 1.0, so that second pass is skipped.
4. The clip decodes, `start` advances, and the next clip overlaps `first_num` frames (`mask_reft_len`). That overlap is the tail conditioning.

`flash_attention` inside `forward_ref` / `forward_gen` is the CUDA call to replace with the MLX Wan attention we already run. Context-parallel `diff_all_to_all` is behind `use_context_parallel`. A single device sets `sp_size=1` and leaves that path off. There is no pose network and no SAM in this file.

### Dancer

There is no learned audio encoder. `get_music_base_feature` in both `gen_video_global.py` and `gen_video_local.py` builds a **35-d** librosa vector per frame:

| Slice | Dim | Source |
|-------|-----|--------|
| onset envelope | 1 | `librosa.onset.onset_strength` |
| MFCC | 20 | `librosa.feature.mfcc` |
| chroma CENS | 12 | `librosa.feature.chroma_cens` |
| onset one-hot | 1 | `onset_detect` |
| beat one-hot | 1 | `beat_track` |

`WanModel` (`diffsynth/models/wan_video_dit.py`) checks `music_feature_dim = 35`. It projects 35 → 256, runs **two** `MusicEncoderLayer`s (4 heads, feed-forward 1024, rotary), then an `Injector` whose default layers are **0, 4, 8, 12, 16, 20, 24, 27**. After each of those blocks, `after_transformer_block` adds a residual cross-attention from the video tokens to one audio token for that frame.

Global and local are the same DiT class with different checkpoints and flags (`enable_global` vs the local keyframe path). Global’s default length is **149** frames. Local’s comment and `process_global_video_firstlastframe` both say **149 cannot be changed**; the track is cut into 149-frame windows (`149 / FPS` ≈ 5 s at 30 fps), each refined, then concatenated. Local reads the global mp4; it does not share GPU memory with the global process.

DN-2 implements the 35-d feature, the two-layer encoder, and the eight injectors. It does not invent a new audio model.

---

## Standing rules

- No CUDA translation layer in this ladder.
- No Spielberg pose / face / SAM path on these tags.
- No ComfyUI in the runner.
- No second DiT mapped while the first is live.
- Agents do not start or stop `:11434` / `:8081`.
- 720p and long clips are closed until the short-run memory line in A2-4 or DN-3 is filled in.
