#!/usr/bin/env bash
# Install Wan2.1 / Wan2.2 text-to-video dependencies and download checkpoints.
# Usage: ./scripts/video/install_wan_video.sh --profile 1.3b|2.2|animate|animate2|dancer|a14b|a14b-mlx|all
# --profile all installs T2V/TI2V only; Animate / Animate-2 / Dancer / A14B are opt-in (large checkpoints).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WAN_ROOT="${WAN_ROOT:-$HOME/.zerollama/third_party/wan}"
VENV_DIR="${WAN_VENV:-$WAN_ROOT/venv}"
ANIMATE2_VENV="${WAN_ANIMATE2_VENV:-$WAN_ROOT/venv-animate2}"
DANCER_VENV="${WAN_DANCER_VENV:-$WAN_ROOT/venv-dancer}"
A14B_VENV="${WAN_A14B_VENV:-$WAN_ROOT/venv-a14b}"
A14B_MLX_VENV="${WAN_A14B_MLX_VENV:-$WAN_ROOT/venv-a14b-mlx}"
PROFILE="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-all}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--profile 1.3b|2.2|animate|animate2|dancer|a14b|a14b-mlx|all]"
      echo ""
      echo "Profiles:"
      echo "  1.3b      Wan2.1 T2V 1.3B"
      echo "  2.2       Wan2.2 TI2V 5B"
      echo "  animate   Wan2.2 Animate 14B (opt-in; not part of all)"
      echo "  animate2  Wan2.2 Animate-2 14B (separate venv; not part of all)"
      echo "  dancer    Wan-Dancer 14B (separate venv; Python 3.10 + cu124; not part of all)"
      echo "  a14b      Wan2.2 T2V/I2V A14B Q4 GGUF (DiffSynth-Engine; 16GB NVIDIA; not part of all)"
      echo "  a14b-mlx  Wan2.2 T2V A14B MLX bf16 (128GB Apple UMA; Darwin only; not part of all)"
      echo "  all       1.3b + 2.2"
      echo ""
      echo "Optional env:"
      echo "  WAN_INSTALL_FLASH_ATTN=1     compile flash_attn (off by default)"
      echo "  WAN_FLASH_ATTN_MAX_JOBS=N    export MAX_JOBS for ninja (default: 1)"
      echo "  WAN_NVCC_THREADS=N           sets NVCC_THREADS per nvcc job (default: 1)"
      echo "  FLASH_ATTN_CUDA_ARCHS=120    limit GPU arches built (default: auto from nvidia-smi)"
      echo "  WAN_TORCH_INDEX=URL          PyTorch wheel index (default: cu128 stable)"
      echo "  WAN_TORCH_PROBE=1            run SM120 cuDNN probe after install (default on)"
      echo "  WAN_DISABLE_CUDNN=0|1        override probe (auto when unset)"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$WAN_ROOT"

# Wan-Dancer: separate Python 3.10 + cu124 venv; flash_attn required; not part of --profile all.
install_dancer() {
  local repo="$WAN_ROOT/Wan-Dancer"
  local ckpt="$WAN_ROOT/Wan-Dancer-14B"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 --branch main https://github.com/Wan-Video/Wan-Dancer.git "$repo"
  fi

  local py=""
  for cand in "${WAN_DANCER_PYTHON:-}" python3.10; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      ver="$("$cand" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
      if [[ "$ver" == "3.10" ]]; then
        py="$(command -v "$cand")"
        break
      fi
    fi
  done
  if [[ -z "$py" ]]; then
    echo "Wan-Dancer requires Python 3.10 (published stack 3.10.14; flash_attn/torch cu124 wheels are cp310)." >&2
    exit 1
  fi
  echo "Dancer: creating venv with $py at $DANCER_VENV"
  "$py" -m venv "$DANCER_VENV"
  # shellcheck source=/dev/null
  source "$DANCER_VENV/bin/activate"
  pip install -U pip wheel packaging
  local torch_index="${WAN_DANCER_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
  # Prefer the public cu124 index over the README's Aliyun wheel URL.
  pip install "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" --index-url "$torch_index"
  # Editable install pulls requirements.txt (unpinned controlnet-aux etc.) which can
  # replace the cu124 torch with a PyPI CPU/CUDA build — reinstall torch after.
  pip install -e "$repo"
  pip install --force-reinstall --no-deps "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" --index-url "$torch_index"
  # librosa>=1 dropped librosa.beat.tempo (gen_video_global.py still calls it).
  # moviepy v2: local stage does `from moviepy import AudioFileClip`.
  pip install \
    "diffusers==0.34.0" \
    "transformers==4.46.2" \
    "yunchang==0.5.0" \
    "xfuser==0.4.0" \
    "moviepy>=2,<3" \
    "librosa>=0.10,<1" \
    loguru soundfile huggingface_hub
  # flash_attn is required (yunchang.LongContextAttention); failing install fails the profile.
  # (Defined inline — this profile exits before wan_flash_attn_cuda_archs is declared below.)
  if [[ -z "${CUDA_HOME:-}" ]]; then
    if [[ -d /usr/local/cuda-12.4/bin ]]; then
      export CUDA_HOME=/usr/local/cuda-12.4
    elif [[ -d /usr/local/cuda/bin ]]; then
      export CUDA_HOME=/usr/local/cuda
    fi
  fi
  if [[ -z "${FLASH_ATTN_CUDA_ARCHS:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')"
    if [[ -n "$cap" ]]; then
      export FLASH_ATTN_CUDA_ARCHS="$cap"
    fi
  fi
  export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-${WAN_FLASH_ATTN_CUDA_ARCHS:-90}}"
  export MAX_JOBS="${WAN_FLASH_ATTN_MAX_JOBS:-${MAX_JOBS:-1}}"
  export NVCC_THREADS="${WAN_NVCC_THREADS:-${NVCC_THREADS:-1}}"
  echo "Dancer: building flash_attn==2.6.3 (required; FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS})..."
  pip install -v "flash_attn==2.6.3" --no-build-isolation

  echo "Dancer: downloading Wan-AI/Wan-Dancer-14B..."
  if command -v hf >/dev/null 2>&1; then
    hf download Wan-AI/Wan-Dancer-14B --local-dir "$ckpt"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Wan-AI/Wan-Dancer-14B --local-dir "$ckpt"
  else
    "$DANCER_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Wan-AI/Wan-Dancer-14B", local_dir="$ckpt")
PY
  fi

  # Pipeline resolves ./models/Wan-AI/Wan-Dancer-14B from the repo root (skip_download=True).
  mkdir -p "$repo/models/Wan-AI"
  ln -sfn "$ckpt" "$repo/models/Wan-AI/Wan-Dancer-14B"
  echo "Dancer: symlinked $repo/models/Wan-AI/Wan-Dancer-14B -> $ckpt"

  "$DANCER_VENV/bin/python3" "$REPO_ROOT/scripts/video/patch_wan_dancer_local_concat.py" "$repo/gen_video/gen_video_local.py"

  "$DANCER_VENV/bin/python3" - <<'PY'
import sys
import torch
import flash_attn  # noqa: F401
print("dancer venv ok", sys.executable, "torch", torch.__version__, "cuda", torch.cuda.is_available(), "flash_attn ok")
PY
  echo "Wan-Dancer install complete under $WAN_ROOT"
  echo "Python venv: $DANCER_VENV (backend_paths.wan_dancer_venv)"
  echo "Register: ./scripts/video/register_wan_models.sh"
}

# Animate-2 uses a separate venv (torch==2.7.1+cu126, numpy 2.x) and must not touch TI2V.
install_animate2() {
  local repo="$WAN_ROOT/Wan-Animate-2"
  local ckpt="$WAN_ROOT/Wan2.2-Animate-2-14B"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 --branch main https://github.com/Wan-Video/Wan-Animate-2.git "$repo"
  fi

  local py="python3"
  for cand in "${WAN_ANIMATE2_PYTHON:-}" python3.12 python3.11 python3.10 python3; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      py="$(command -v "$cand")"
      break
    fi
  done
  echo "Animate-2: creating venv with $py at $ANIMATE2_VENV"
  "$py" -m venv "$ANIMATE2_VENV"
  # shellcheck source=/dev/null
  source "$ANIMATE2_VENV/bin/activate"
  pip install -U pip wheel packaging
  # Upstream pins torch==2.7.1+cu126 — resolve via cu126 index; do not reuse TI2V cu128 venv.
  local torch_index="${WAN_ANIMATE2_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
  if [[ -f "$repo/requirements.txt" ]]; then
    pip install -r "$repo/requirements.txt" --extra-index-url "$torch_index"
  else
    pip install "torch==2.7.1+cu126" --extra-index-url "$torch_index"
  fi
  pip install huggingface_hub

  echo "Animate-2: downloading Wan-AI/Wan2.2-Animate-2-14B (excluding distillation twin)..."
  local exclude="wan_animate_2/wan_animate_2_bf16_distillation.safetensors"
  if command -v hf >/dev/null 2>&1; then
    hf download Wan-AI/Wan2.2-Animate-2-14B --local-dir "$ckpt" \
      --exclude "$exclude"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Wan-AI/Wan2.2-Animate-2-14B --local-dir "$ckpt" \
      --exclude "$exclude"
  else
    "$ANIMATE2_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "Wan-AI/Wan2.2-Animate-2-14B",
    local_dir="$ckpt",
    ignore_patterns=["**/wan_animate_2_bf16_distillation.safetensors"],
)
PY
  fi

  # YAML relative paths expect Wan-Animate-2/ckpts → snapshot root.
  ln -sfn "$ckpt" "$repo/ckpts"
  echo "Animate-2: symlinked $repo/ckpts -> $ckpt"

  "$ANIMATE2_VENV/bin/python3" - <<'PY'
import sys
import torch
print("animate2 venv ok", sys.executable, "torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
  echo "Wan Animate-2 install complete under $WAN_ROOT"
  echo "Python venv: $ANIMATE2_VENV (backend_paths.wan_animate2_venv)"
  echo "Register: ./scripts/video/register_wan_models.sh"
}

# A14B Q4 (DiffSynth-Engine): separate venv; not part of --profile all.
install_a14b() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "a14b Q4 is NVIDIA/CUDA only. On Darwin use: $0 --profile a14b-mlx" >&2
    exit 1
  fi
  local ckpt="$WAN_ROOT/Wan2.2-A14B-GGUF"
  mkdir -p "$ckpt/t2v/high_noise_model" "$ckpt/t2v/low_noise_model" \
    "$ckpt/i2v/high_noise_model" "$ckpt/i2v/low_noise_model"

  local py="python3"
  for cand in "${WAN_A14B_PYTHON:-}" python3.12 python3.11 python3.10 python3; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      py="$(command -v "$cand")"
      break
    fi
  done
  echo "A14B Q4: creating venv with $py at $A14B_VENV"
  "$py" -m venv "$A14B_VENV"
  # shellcheck source=/dev/null
  source "$A14B_VENV/bin/activate"
  pip install -U pip wheel packaging
  local torch_index="${WAN_A14B_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
  pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url "$torch_index"
  # Pin DiffSynth-Engine 0.7.0 (WanPipelineConfig + GGUF high/low noise).
  pip install "diffsynth-engine==0.7.0" huggingface_hub pillow imageio imageio-ffmpeg

  echo "A14B Q4: downloading QuantStack T2V/I2V Q4_K_M experts + T5 + Wan2.1 VAE..."
  local t2v_tmp i2v_tmp
  t2v_tmp="$(mktemp -d "$WAN_ROOT/t2v-gguf.XXXXXX")"
  i2v_tmp="$(mktemp -d "$WAN_ROOT/i2v-gguf.XXXXXX")"
  if command -v hf >/dev/null 2>&1; then
    hf download QuantStack/Wan2.2-T2V-A14B-GGUF --include "*Q4_K_M.gguf" --local-dir "$t2v_tmp"
    hf download QuantStack/Wan2.2-I2V-A14B-GGUF --include "*Q4_K_M.gguf" --local-dir "$i2v_tmp"
    hf download city96/umt5-xxl-encoder-gguf --include "umt5-xxl-encoder-Q4_K_M.gguf" --local-dir "$ckpt"
    hf download QuantStack/Wan2.2-T2V-A14B-GGUF --include "VAE/Wan2.1_VAE.safetensors" --local-dir "$ckpt"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download QuantStack/Wan2.2-T2V-A14B-GGUF --include "*Q4_K_M.gguf" --local-dir "$t2v_tmp"
    huggingface-cli download QuantStack/Wan2.2-I2V-A14B-GGUF --include "*Q4_K_M.gguf" --local-dir "$i2v_tmp"
    huggingface-cli download city96/umt5-xxl-encoder-gguf --include "umt5-xxl-encoder-Q4_K_M.gguf" --local-dir "$ckpt"
    huggingface-cli download QuantStack/Wan2.2-T2V-A14B-GGUF --include "VAE/Wan2.1_VAE.safetensors" --local-dir "$ckpt"
  else
    "$A14B_VENV/bin/python3" - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("QuantStack/Wan2.2-T2V-A14B-GGUF", local_dir="$t2v_tmp", allow_patterns=["*Q4_K_M.gguf"])
snapshot_download("QuantStack/Wan2.2-I2V-A14B-GGUF", local_dir="$i2v_tmp", allow_patterns=["*Q4_K_M.gguf"])
hf_hub_download("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf", local_dir="$ckpt")
hf_hub_download("QuantStack/Wan2.2-T2V-A14B-GGUF", "VAE/Wan2.1_VAE.safetensors", local_dir="$ckpt")
PY
  fi

  # DiffSynth hard-codes path substrings high_noise / low_noise (published names are HighNoise/LowNoise).
  place_expert() {
    local src_root="$1" dest_variant="$2" needle="$3" dest_subdir="$4"
    local f
    f="$(find "$src_root" -type f -iname "*${needle}*Q4_K_M.gguf" | head -1 || true)"
    if [[ -z "$f" ]]; then
      echo "missing ${needle} Q4_K_M under $src_root" >&2
      exit 1
    fi
    cp -f "$f" "$ckpt/$dest_variant/$dest_subdir/$(basename "$f")"
    echo "placed $dest_variant/$dest_subdir/$(basename "$f")"
  }
  place_expert "$t2v_tmp" t2v HighNoise high_noise_model
  place_expert "$t2v_tmp" t2v LowNoise low_noise_model
  place_expert "$i2v_tmp" i2v HighNoise high_noise_model
  place_expert "$i2v_tmp" i2v LowNoise low_noise_model
  rm -rf "$t2v_tmp" "$i2v_tmp"

  # Flatten VAE if downloaded under VAE/
  if [[ -f "$ckpt/VAE/Wan2.1_VAE.safetensors" && ! -f "$ckpt/Wan2.1_VAE.safetensors" ]]; then
    mv "$ckpt/VAE/Wan2.1_VAE.safetensors" "$ckpt/Wan2.1_VAE.safetensors"
    rmdir "$ckpt/VAE" 2>/dev/null || true
  fi

  "$A14B_VENV/bin/python3" - <<'PY'
import sys
import torch
import diffsynth_engine
print("a14b venv ok", sys.executable, "torch", torch.__version__, "cuda", torch.cuda.is_available(), "diffsynth", getattr(diffsynth_engine, "__version__", "?"))
PY
  echo "Wan A14B Q4 install complete under $ckpt"
  echo "Python venv: $A14B_VENV (backend_paths.wan_a14b_venv)"
  echo "Register: ./scripts/video/register_wan_models.sh"
}

# A14B MLX bf16 (PocketAI pack): Darwin UMA only; separate venv; not part of --profile all.
install_a14b_mlx() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "a14b-mlx is Darwin / Apple Silicon only. On NVIDIA use: $0 --profile a14b" >&2
    exit 1
  fi
  local pack="$WAN_ROOT/Wan2.2-T2V-A14B-MLX"
  mkdir -p "$WAN_ROOT"

  local py="python3"
  for cand in "${WAN_A14B_MLX_PYTHON:-}" python3.12 python3.11 python3.10 python3; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
        py="$(command -v "$cand")"
        break
      fi
    fi
  done
  echo "A14B MLX: creating venv with $py at $A14B_MLX_VENV"
  "$py" -m venv "$A14B_MLX_VENV"
  # shellcheck source=/dev/null
  source "$A14B_MLX_VENV/bin/activate"
  pip install -U pip wheel packaging huggingface_hub

  echo "A14B MLX: downloading PocketAiHub/Wan2.2-T2V-A14B-MLX revision bf16..."
  if command -v hf >/dev/null 2>&1; then
    hf download PocketAiHub/Wan2.2-T2V-A14B-MLX --revision bf16 --local-dir "$pack"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download PocketAiHub/Wan2.2-T2V-A14B-MLX --revision bf16 --local-dir "$pack"
  else
    "$A14B_MLX_VENV/bin/python3" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("PocketAiHub/Wan2.2-T2V-A14B-MLX", revision="bf16", local_dir="$pack")
PY
  fi

  # Pack ships pyproject; pip install . provides pocketai-wan-video (mlx-video runtime).
  if [[ -f "$pack/pyproject.toml" || -f "$pack/setup.py" ]]; then
    pip install "$pack"
  else
    echo "warning: no pyproject in $pack — installing mlx + deps only" >&2
    pip install mlx pillow imageio imageio-ffmpeg
  fi

  if [[ ! -d "$pack/bf16" ]]; then
    echo "expected bf16/ under $pack after download" >&2
    exit 1
  fi

  "$A14B_MLX_VENV/bin/python3" - <<'PY'
import sys
print("a14b-mlx venv ok", sys.executable)
PY
  echo "Wan A14B MLX bf16 install complete under $pack"
  echo "Python venv: $A14B_MLX_VENV (backend_paths.wan_a14b_mlx_venv)"
  echo "Register: ./scripts/video/register_wan_models.sh"
}

if [[ "$PROFILE" == "animate2" ]]; then
  install_animate2
  exit 0
fi
if [[ "$PROFILE" == "dancer" ]]; then
  install_dancer
  exit 0
fi
if [[ "$PROFILE" == "a14b" ]]; then
  install_a14b
  exit 0
fi
if [[ "$PROFILE" == "a14b-mlx" ]]; then
  install_a14b_mlx
  exit 0
fi
if [[ ! -d "$WAN_ROOT/Wan2.1/.git" ]]; then
  git clone --depth 1 --branch main https://github.com/Wan-Video/Wan2.1.git "$WAN_ROOT/Wan2.1"
fi

# Prefer Python ≥3.10 on Darwin: system 3.9.6 + recent torch wheels SIGSEGV on import;
# gradio≥5 (Wan requirements) also needs ≥3.10. Prefer python3.11/3.12 when creating the venv.
WAN_VENV_PYTHON="python3"
if [[ "$(uname -s)" == "Darwin" ]]; then
  for cand in "${WAN_PYTHON:-}" python3.12 python3.11 python3.10; do
    [[ -z "$cand" ]] && continue
    if command -v "$cand" >/dev/null 2>&1; then
      ver="$("$cand" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
      case "$ver" in
        3.1[0-9]|3.[2-9][0-9])
          WAN_VENV_PYTHON="$(command -v "$cand")"
          break
          ;;
      esac
    fi
  done
  if [[ "$WAN_VENV_PYTHON" == "python3" ]]; then
    echo "warning: no Python ≥3.10 found — system python3 may crash importing torch; install python3.11+" >&2
  else
    echo "Darwin: creating Wan venv with $WAN_VENV_PYTHON"
  fi
fi
"$WAN_VENV_PYTHON" -m venv "$VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
pip install -U pip wheel packaging ninja
# torch 2.11 pins setuptools<82; do not blindly upgrade setuptools here.
pip install "setuptools>=70,<82"

# flash_attn setup imports torch; pip build isolation hides torch. Install torch first.
# flash_attn reads MAX_JOBS + NVCC_THREADS (not WAN_*). If MAX_JOBS is unset, setup.py
# auto-sets it from os.cpu_count()//2 (container cores). Wan uses torch SDPA if skipped.
pip install "numpy>=1.23.5,<2"
if [[ "$(uname -s)" == "Darwin" ]]; then
  # Apple Silicon: default PyTorch wheels include MPS (no CUDA index).
  echo "Darwin detected — installing PyTorch with MPS (skip CUDA cu128 / flash_attn)."
  pip install "torch" "torchvision"
  export WAN_INSTALL_FLASH_ATTN=0
  export WAN_TORCH_PROBE=0
else
  TORCH_INDEX="${WAN_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
  pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url "$TORCH_INDEX"
fi

install_wan_requirements() {
  local req="$1"
  [[ -f "$req" ]] || return 0
  # flash_attn: optional CUDA compile. gradio: Wan demo UI only — generate.py does not need it
  # and gradio≥5 requires Python ≥3.10 (breaks system 3.9 venvs on macOS).
  grep -vE '^[[:space:]]*(flash_attn|gradio)([[:space:]]|$)' "$req" | pip install -r /dev/stdin
  # Wan modules import einops; some requirement pins omit it on Darwin wheels.
  pip install -q einops || true
}

install_wan_requirements "$WAN_ROOT/Wan2.1/requirements.txt"
pip install huggingface_hub
# mmgp: WanGP's layer/budget VRAM offload for 16g TI2V (see docs/wangp-borrowings.md).
# Pin matches Wan2GP requirements.txt — not Gradio / multi-model zoo.
pip install "mmgp==3.7.12"

patch_wan_attention() {
  # WHY both trees: Wan2.2 TI2V uses its own modules/attention.py; patching only Wan2.1
  # left 5080 jobs asserting FLASH_ATTN_2_AVAILABLE mid-sample under WAN_FORCE_SDPA=1.
  local attn
  for attn in \
    "$WAN_ROOT/Wan2.1/wan/modules/attention.py" \
    "$WAN_ROOT/Wan2.2/wan/modules/attention.py"; do
    if [[ -f "$attn" ]]; then
      python3 "$REPO_ROOT/scripts/video/patch_wan_attention_sdpa.py" "$attn"
    fi
  done
}
patch_wan_attention
# Apply Apple Silicon / import-time CUDA default patches (idempotent).
if [[ "$(uname -s)" == "Darwin" ]]; then
  "$VENV_DIR/bin/python3" "$REPO_ROOT/scripts/video/wan_mps_compat.py" 2>/dev/null || \
    "$VENV_DIR/bin/python3" -c "from pathlib import Path; import sys; sys.path.insert(0, '$REPO_ROOT/scripts/video'); from wan_mps_compat import patch_wan_sources; patch_wan_sources(Path('$WAN_ROOT/Wan2.1'))"
fi

run_wan_torch_probe() {
  if [[ "${WAN_TORCH_PROBE:-1}" == "0" ]]; then
    return 0
  fi
  echo "Probing cuDNN conv on SM120 (5080 class)..."
  if ! "$VENV_DIR/bin/python3" "$REPO_ROOT/scripts/video/wan_torch_compat.py"; then
    echo "note: cuDNN conv failed probe — Wan entry disables cuDNN automatically (native CUDA conv on GPU)." >&2
    echo "      Override: WAN_DISABLE_CUDNN=0 to retry after a torch/cuDNN upgrade." >&2
  fi
}
run_wan_torch_probe

wan_flash_attn_cuda_archs() {
  if [[ -n "${FLASH_ATTN_CUDA_ARCHS:-}" ]]; then
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')"
    if [[ -n "$cap" ]]; then
      export FLASH_ATTN_CUDA_ARCHS="$cap"
      return 0
    fi
  fi
  export FLASH_ATTN_CUDA_ARCHS="${WAN_FLASH_ATTN_CUDA_ARCHS:-120}"
}

maybe_install_flash_attn() {
  if [[ "${WAN_INSTALL_FLASH_ATTN:-0}" != "1" ]]; then
    echo "Skipping flash_attn (WAN_INSTALL_FLASH_ATTN=1 to compile; Wan uses torch SDPA)."
    return 0
  fi
  if [[ -z "${CUDA_HOME:-}" ]]; then
    if [[ -d /usr/local/cuda-12.8/bin ]]; then
      export CUDA_HOME=/usr/local/cuda-12.8
    elif [[ -d /usr/local/cuda/bin ]]; then
      export CUDA_HOME=/usr/local/cuda
    fi
  fi
  wan_flash_attn_cuda_archs
  # flash_attn setup.py + torch cpp_extension only honor MAX_JOBS / NVCC_THREADS in the environment.
  export MAX_JOBS="${WAN_FLASH_ATTN_MAX_JOBS:-${MAX_JOBS:-1}}"
  export NVCC_THREADS="${WAN_NVCC_THREADS:-${NVCC_THREADS:-1}}"
  echo "Building flash_attn (MAX_JOBS=${MAX_JOBS}, NVCC_THREADS=${NVCC_THREADS}, FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS})..."
  if ! pip install -v flash_attn --no-build-isolation; then
    echo "warning: flash_attn build failed; continuing without it" >&2
  fi
}
maybe_install_flash_attn

wan_hf_download() {
  local repo="$1" dest="$2"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  else
    "$VENV_DIR/bin/python3" -m huggingface_hub.cli download "$repo" --local-dir "$dest"
  fi
}

install_13b() {
  wan_hf_download Wan-AI/Wan2.1-T2V-1.3B "$WAN_ROOT/Wan2.1-T2V-1.3B"
}

ensure_wan22_repo() {
  if [[ ! -d "$WAN_ROOT/Wan2.2/.git" ]]; then
    git clone --depth 1 --branch main https://github.com/Wan-Video/Wan2.2.git "$WAN_ROOT/Wan2.2"
  fi
  install_wan_requirements "$WAN_ROOT/Wan2.2/requirements.txt"
  # Wan2.2 package __init__ imports S2V/animate which need extras not listed in requirements.txt.
  pip install -q decord librosa soundfile peft || true
}

install_22() {
  ensure_wan22_repo
  wan_hf_download Wan-AI/Wan2.2-TI2V-5B "$WAN_ROOT/Wan2.2-TI2V-5B"
}

install_animate() {
  ensure_wan22_repo
  # Animate preprocess needs requirements_animate.txt + moviepy (upstream issue #209).
  # SAM2 editable install is required for replacement mode; animation can proceed without it.
  if [[ -f "$WAN_ROOT/Wan2.2/requirements_animate.txt" ]]; then
    if ! pip install -r "$WAN_ROOT/Wan2.2/requirements_animate.txt"; then
      echo "warning: requirements_animate.txt failed (SAM2 editable often needs git/network); retrying without -e SAM-2" >&2
      grep -v 'facebookresearch/sam2' "$WAN_ROOT/Wan2.2/requirements_animate.txt" \
        | pip install -r /dev/stdin || true
    fi
  fi
  pip install -q moviepy || true
  wan_hf_download Wan-AI/Wan2.2-Animate-14B "$WAN_ROOT/Wan2.2-Animate-14B"
}

case "$PROFILE" in
  1.3b) install_13b ;;
  2.2) install_22 ;;
  animate) install_animate ;;
  animate2)
    echo "internal error: animate2 should have exited early" >&2
    exit 1
    ;;
  dancer)
    echo "internal error: dancer should have exited early" >&2
    exit 1
    ;;
  a14b|a14b-mlx)
    echo "internal error: $PROFILE should have exited early" >&2
    exit 1
    ;;
  all) install_13b; install_22 ;;
  *) echo "invalid --profile $PROFILE (use 1.3b, 2.2, animate, animate2, dancer, a14b, a14b-mlx, or all)" >&2; exit 1 ;;
esac

"$VENV_DIR/bin/python3" - <<'PY'
import sys
import torch
print("wan venv ok", sys.executable, "torch", torch.__version__, "cuda", torch.cuda.is_available())
if hasattr(torch.backends, "mps"):
    print("mps", torch.backends.mps.is_available())
try:
    import flash_attn  # noqa: F401
    print("flash_attn: installed")
except ImportError:
    print("flash_attn: not installed (Wan will use torch SDPA)")
PY

echo "Wan install complete under $WAN_ROOT"
echo "Python venv: $VENV_DIR (set backend_paths.wan_venv or WAN_VENV when running jobs)"
echo "Register models: ./scripts/video/register_wan_models.sh"
