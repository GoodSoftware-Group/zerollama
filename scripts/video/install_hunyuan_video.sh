#!/usr/bin/env bash
# Install HunyuanVideo 1.5 for zerollama /v1/videos.
# Usage: ./scripts/video/install_hunyuan_video.sh --profile 1.5|1.5-mlx
#
# 1.5      Official CUDA generate.py + 480p CFG-distilled (16GB NVIDIA). Not flash-attn.
# 1.5-mlx  PocketAI MLX bf16 pack (Darwin UMA ≥48 GiB). Gated HF repo.
#
# Operator must accept the Tencent Hunyuan Community License (excludes EU/UK/South Korea).
# I2V also needs gated black-forest-labs/FLUX.1-Redux-dev (SigLIP); T2V runs without it
# after the install-time vision-encoder soft-missing patch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HV_ROOT="${HUNYUAN_ROOT:-$HOME/.zerollama/third_party/hunyuan}"
CUDA_VENV="${HUNYUAN15_VENV:-$HV_ROOT/venv-hunyuan15}"
MLX_VENV="${HUNYUAN15_MLX_VENV:-$HV_ROOT/venv-hunyuan15-mlx}"
PROFILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 --profile 1.5|1.5-mlx"
      echo ""
      echo "Profiles:"
      echo "  1.5      HunyuanVideo 1.5 CUDA 480p CFG-distilled (NVIDIA; venv-hunyuan15)"
      echo "  1.5-mlx  HunyuanVideo 1.5 PocketAI MLX bf16 (Darwin UMA; venv-hunyuan15-mlx)"
      echo ""
      echo "Optional env:"
      echo "  HUNYUAN_ROOT=DIR           install root (default ~/.zerollama/third_party/hunyuan)"
      echo "  HUNYUAN15_VENV=DIR         CUDA venv"
      echo "  HUNYUAN15_MLX_VENV=DIR     MLX venv"
      echo "  HUNYUAN_TORCH_INDEX=URL    PyTorch wheel index (default cu128)"
      echo "  HF_TOKEN=…                Hugging Face token (gated packs / FLUX Redux)"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$PROFILE" ]]; then
  echo "missing --profile 1.5|1.5-mlx" >&2
  exit 2
fi

mkdir -p "$HV_ROOT"

# Soft-missing SigLIP: see hunyuan_siglip_soft_missing.py (loader + auto_offload_model).
patch_vision_encoder_soft_missing() {
  local repo="$1"
  if [[ ! -f "$repo/hyvideo/pipelines/hunyuan_video_pipeline.py" ]]; then
    echo "warning: pipeline not found under $repo; skip SigLIP soft-missing patch" >&2
    return 0
  fi
  python3 "$REPO_ROOT/scripts/video/hunyuan_siglip_soft_missing.py" "$repo"
}

install_cuda_15() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "profile 1.5 is NVIDIA/CUDA only. On Darwin use: $0 --profile 1.5-mlx" >&2
    exit 1
  fi
  local repo="$HV_ROOT/HunyuanVideo-1.5"
  local ckpt="$repo/ckpts"
  mkdir -p "$HV_ROOT"

  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 --branch main https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5.git "$repo"
  fi

  local py="python3"
  for cand in "${HUNYUAN15_PYTHON:-}" python3.12 python3.11 python3.10 python3; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
        py="$(command -v "$cand")"
        break
      fi
    fi
  done
  echo "Hunyuan 1.5 CUDA: creating venv with $py at $CUDA_VENV"
  "$py" -m venv "$CUDA_VENV"
  # shellcheck source=/dev/null
  source "$CUDA_VENV/bin/activate"
  pip install -U pip wheel packaging huggingface_hub

  local torch_index="${HUNYUAN_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
  pip install torch torchvision torchaudio --index-url "$torch_index"
  # Skip flash-attn: SM120 (5080) builds abort; upstream falls back to torch attention.
  pip install -r "$repo/requirements.txt"
  # requirements may already have pulled torch; keep cu128.
  pip install --force-reinstall --no-deps torch torchvision torchaudio --index-url "$torch_index"
  pip install -U "huggingface_hub[cli]" modelscope

  mkdir -p "$ckpt"
  echo "Downloading tencent/HunyuanVideo-1.5 (vae/scheduler + 480p distilled transformers only)…"
  # Selective: leave base / 720p / SR trees undownloaded.
  if command -v hf >/dev/null 2>&1; then
    hf download tencent/HunyuanVideo-1.5 --local-dir "$ckpt" \
      --include "vae/*" \
      --include "scheduler/*" \
      --include "transformer/480p_t2v_distilled/*" \
      --include "transformer/480p_i2v_distilled/*"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download tencent/HunyuanVideo-1.5 --local-dir "$ckpt" \
      --include "vae/*" \
      --include "scheduler/*" \
      --include "transformer/480p_t2v_distilled/*" \
      --include "transformer/480p_i2v_distilled/*"
  else
    "$CUDA_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "tencent/HunyuanVideo-1.5",
    local_dir="$ckpt",
    allow_patterns=[
        "vae/*",
        "scheduler/*",
        "transformer/480p_t2v_distilled/*",
        "transformer/480p_i2v_distilled/*",
    ],
)
PY
  fi

  echo "Downloading Qwen2.5-VL-7B-Instruct → text_encoder/llm…"
  if command -v hf >/dev/null 2>&1; then
    hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$ckpt/text_encoder/llm"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$ckpt/text_encoder/llm"
  else
    "$CUDA_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", local_dir="$ckpt/text_encoder/llm")
PY
  fi

  echo "Downloading Glyph-SDXL-v2 + byt5-small (required by create_pipeline)…"
  if command -v hf >/dev/null 2>&1; then
    hf download google/byt5-small --local-dir "$ckpt/text_encoder/byt5-small"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download google/byt5-small --local-dir "$ckpt/text_encoder/byt5-small"
  else
    "$CUDA_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("google/byt5-small", local_dir="$ckpt/text_encoder/byt5-small")
PY
  fi
  if command -v modelscope >/dev/null 2>&1; then
    modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir "$ckpt/text_encoder/Glyph-SDXL-v2"
  else
    "$CUDA_VENV/bin/python3" - <<PY
try:
    from modelscope.hub.snapshot_download import snapshot_download as ms_download
    ms_download("AI-ModelScope/Glyph-SDXL-v2", local_dir="$ckpt/text_encoder/Glyph-SDXL-v2")
except Exception as exc:
    print("Glyph download via modelscope failed:", exc)
    print("Install modelscope and re-run, or place Glyph-SDXL-v2 under ckpts/text_encoder/")
    raise
PY
  fi

  if [[ -n "${HF_TOKEN:-}" ]] || [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    echo "HF token present: attempting gated FLUX.1-Redux SigLIP (needed for I2V)…"
    if command -v hf >/dev/null 2>&1; then
      hf download black-forest-labs/FLUX.1-Redux-dev --local-dir "$ckpt/vision_encoder/siglip" || \
        echo "SigLIP download skipped/failed — T2V still works after soft-missing patch; I2V needs this tree"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download black-forest-labs/FLUX.1-Redux-dev --local-dir "$ckpt/vision_encoder/siglip" || true
    else
      "$CUDA_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
try:
    snapshot_download("black-forest-labs/FLUX.1-Redux-dev", local_dir="$ckpt/vision_encoder/siglip")
except Exception as exc:
    print("SigLIP optional download failed:", exc)
PY
    fi
  else
    echo "No HF_TOKEN: skipping gated SigLIP. T2V works; I2V returns 400 until you download FLUX.1-Redux-dev into $ckpt/vision_encoder/siglip"
  fi

  patch_vision_encoder_soft_missing "$repo"

  for need in \
    "$ckpt/transformer/480p_t2v_distilled" \
    "$ckpt/transformer/480p_i2v_distilled" \
    "$ckpt/vae" \
    "$ckpt/text_encoder/llm" \
    "$ckpt/text_encoder/Glyph-SDXL-v2" \
    "$ckpt/text_encoder/byt5-small"
  do
    if [[ ! -d "$need" ]]; then
      echo "missing required tree: $need" >&2
      exit 1
    fi
  done

  echo "HunyuanVideo 1.5 CUDA install complete under $repo"
  echo "Python venv: $CUDA_VENV"
  echo "Register: ./scripts/video/register_hunyuan_models.sh"
  echo "License: Tencent Hunyuan Community License (EU/UK/South Korea excluded) — operator acceptance required."
}

install_mlx_15() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "profile 1.5-mlx is Darwin / Apple Silicon only. On NVIDIA use: $0 --profile 1.5" >&2
    exit 1
  fi
  local pack="$HV_ROOT/HunyuanVideo-1.5-MLX"
  mkdir -p "$HV_ROOT"

  local py="python3"
  for cand in "${HUNYUAN15_MLX_PYTHON:-}" python3.12 python3.11 python3.10 python3; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
        py="$(command -v "$cand")"
        break
      fi
    fi
  done
  echo "Hunyuan 1.5 MLX: creating venv with $py at $MLX_VENV"
  "$py" -m venv "$MLX_VENV"
  # shellcheck source=/dev/null
  source "$MLX_VENV/bin/activate"
  pip install -U pip wheel packaging huggingface_hub

  echo "Downloading PocketAiHub/HunyuanVideo-1.5-Distilled-MLX revision v1.1.0-bf16 (gated)…"
  echo "Accept the Tencent Hunyuan Community License on Hugging Face first (EU/UK/South Korea excluded)."
  if command -v hf >/dev/null 2>&1; then
    hf download PocketAiHub/HunyuanVideo-1.5-Distilled-MLX --revision v1.1.0-bf16 --local-dir "$pack"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download PocketAiHub/HunyuanVideo-1.5-Distilled-MLX --revision v1.1.0-bf16 --local-dir "$pack"
  else
    "$MLX_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "PocketAiHub/HunyuanVideo-1.5-Distilled-MLX",
    revision="v1.1.0-bf16",
    local_dir="$pack",
)
PY
  fi

  if [[ -f "$pack/pyproject.toml" || -f "$pack/setup.py" ]]; then
    pip install "$pack"
  else
    echo "warning: no pyproject in $pack — installing mlx + deps only" >&2
    pip install mlx pillow imageio imageio-ffmpeg
  fi

  if [[ ! -x "$MLX_VENV/bin/pocketai-video" ]]; then
    echo "warning: pocketai-video console script missing after pip install $pack" >&2
  fi

  "$MLX_VENV/bin/python3" - <<'PY'
import sys
print("hunyuan 1.5-mlx venv ok", sys.executable)
PY
  echo "HunyuanVideo 1.5 MLX bf16 install complete under $pack"
  echo "Python venv: $MLX_VENV"
  echo "Register: ./scripts/video/register_hunyuan_models.sh"
  echo "Do not download Q4/Q8 variants; this profile is bf16 only."
}

case "$PROFILE" in
  1.5)
    install_cuda_15
    ;;
  1.5-mlx)
    install_mlx_15
    ;;
  *)
    echo "unknown profile: $PROFILE (want 1.5 or 1.5-mlx)" >&2
    exit 2
    ;;
esac
