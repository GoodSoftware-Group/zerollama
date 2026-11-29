# HunyuanVideo 1.5 on `/v1/videos`

HunyuanVideo **1.5** (8.3B DiT), not the original 13B model. Two devices, one OpenAI-compatible create path. No ComfyUI. No `video-cli`. Text GGUF arches `hunyuan-dense` / `hunyuan-moe` / `hunyuan_vl` and Hunyuan3D are unrelated.

| Tag | Device | Runner |
|-----|--------|--------|
| `hunyuanvideo-1.5-t2v` | 16 GB NVIDIA | Official `generate.py`, 480p CFG-distilled, offload |
| `hunyuanvideo-1.5-i2v` | 16 GB NVIDIA | Same + still (`options.reference_image` or one keyframe) |
| `hunyuanvideo-1.5-t2v-mlx` | 128 GB Apple UMA (64 GB also admits) | PocketAI `pocketai-video`, bf16 pack |

Each CUDA tag is **400** on Darwin. The MLX tag is **400** on Linux.

## License

Operator accepts the **Tencent Hunyuan Community License**. That license **excludes the EU, UK, and South Korea**. Zerollama documents this; it does not geo-block in code.

I2V also needs gated **FLUX.1-Redux-dev** (SigLIP). Accept the Black Forest Labs license before downloading into `ckpts/vision_encoder/siglip`.

## 16 GB NVIDIA (CUDA)

`generate.py` calls `torch.cuda.set_device` at import. Use one process (`WORLD_SIZE=1`); do not torchrun. Pin `CUDA_VISIBLE_DEVICES` before the child starts (wrapper best-fit; `VIDEO_VRAM_NEED_MIB≈14000`).

### Weights

From `tencent/HunyuanVideo-1.5` download only:

- `vae/`, `scheduler/`
- `transformer/480p_t2v_distilled/`, `transformer/480p_i2v_distilled/`

Leave base, 720p, and SR trees. Also required:

- `Qwen/Qwen2.5-VL-7B-Instruct` → `ckpts/text_encoder/llm`
- `AI-ModelScope/Glyph-SDXL-v2` + `google/byt5-small` under `ckpts/text_encoder/` (`create_pipeline` always loads Glyph)
- Optional gated SigLIP for I2V (see above)

Install soft-missing patches (loader + `auto_offload_model`) so T2V can run without gated FLUX.1-Redux. I2V is refused in Go with a FLUX download hint when the SigLIP directory is absent.

### Recipe

- `--cfg_distilled true --resolution 480p --aspect_ratio 832:480` (or `480:832` for portrait). Upstream snaps `16:9` to **848×480**; we pass `W:H` so the crop list lands on the published buckets.
- `--offloading true --group_offloading true --overlap_group_offloading false`
- `--sr false --rewrite false --save_generation_config false --use_sageattn false --sparse_attn false`
- Defaults: **121** frames, **50** steps, `bf16`
- Canvas **only** **832×480** / **480×832** (720p and other sizes → **400**)
- Host: ≥**64 GiB** installed / ≥**40 GiB** free; largest GPU under ~**14 GiB** → **503**
- Separate venv `venv-hunyuan15` (no flash-attn build)
- Install patches `_load_vision_encoder` (missing SigLIP → `None`) **and** `auto_offload_model` (bare `None` no-op). Loader-only is not enough: T2V still wraps the encoder in `auto_offload_model` and would `TypeError` before diffusion.

```bash
./scripts/video/install_hunyuan_video.sh --profile 1.5
./scripts/video/register_hunyuan_models.sh
```

## 128 GB UMA (MLX)

PocketAI pack `PocketAiHub/HunyuanVideo-1.5-Distilled-MLX` revision **`v1.1.0-bf16`** (~31.6 GiB). CLI: `pocketai-video "<prompt>" --output out.mp4 --width --height --frames --steps`.

- Defaults: **832×480**, **81** frames (`4n+1`, ~3.4 s @ 24 fps), **10** steps (distilled pack; not CUDA 50)
- Cap frames at **121**
- T2V only (pack VAE is decoder-only). No Glyph in the pack; quoted on-screen text still runs without glyph conditioning
- Unified memory ≥**48 GiB** installed / ≥**36 GiB** free (**503** otherwise). Do not copy the Wan A14B 96 GiB gate
- Separate venv `venv-hunyuan15-mlx`. Do not download Q4/Q8

```bash
./scripts/video/install_hunyuan_video.sh --profile 1.5-mlx
./scripts/video/register_hunyuan_models.sh
```

Exclusive video hold is already **5 h** (covers the 4 h MLX timeout).

## `backend_paths`

| Key | Default |
|-----|---------|
| `hunyuan15_repo` | `~/.zerollama/third_party/hunyuan/HunyuanVideo-1.5` |
| `hunyuan15_ckpt` | `…/HunyuanVideo-1.5/ckpts` |
| `hunyuan15_venv` | `…/venv-hunyuan15` |
| `hunyuan15_mlx_dir` | `~/.zerollama/third_party/hunyuan/HunyuanVideo-1.5-MLX` |
| `hunyuan15_mlx_venv` | `…/venv-hunyuan15-mlx` |

## Tests (no download / no launch)

```bash
go test ./server/ -count=1 -run 'Hunyuan15|VideoBackendErrAllowsHunyuan'
python3 scripts/video/test_hunyuan_argv.py
```
