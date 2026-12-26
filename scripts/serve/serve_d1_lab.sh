#!/usr/bin/env bash
# Liquid d1 via mlx-vlm + Go proxy. Apple Silicon. NEVER binds :11434 / :8081 / :8080.
# WHY those ports: 11434 and 8081 are the user's production stack; 8080 is the
# CT 1564 default and mlx-vlm's own default. Lab is 18099 + 11441.
# WHY Darwin only: mlx-vlm's d1 path is Metal. Linux decisions stay on Laya/CLM/OpenJev.
#
# Usage:
#   ./scripts/serve/serve_d1_lab.sh
#   D1_MODEL=LiquidAI/d1-2B-MLX-8bit ./scripts/serve/serve_d1_lab.sh
#
# Sidecar :18099. Go :11441. First start downloads ~2.2 GB.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=refuse_pve_host.sh
source "${ROOT}/scripts/serve/refuse_pve_host.sh"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: d1 sidecar is Apple Silicon mlx-vlm" >&2
  exit 1
fi

export PATH="/usr/local/go/bin:${PATH:-}"
D1_PORT="${D1_PORT:-18099}"
GO_HOST="${ZEROLLAMA_D1_HOST:-127.0.0.1:11441}"
MODEL="${D1_MODEL:-LiquidAI/d1-2B-MLX-8bit}"
PY="${D1_PYTHON:-python3}"
ZL="${ROOT}/zerollama"

[[ -x "${ZL}" ]] || { echo "error: missing ${ZL} (build with ./scripts/build/build_zerollama_mac.sh)" >&2; exit 1; }
if ! "${PY}" -c 'import mlx_vlm' >/dev/null 2>&1; then
  echo "error: ${PY} cannot import mlx_vlm. Install mlx-vlm>=0.7.11 or set D1_PYTHON." >&2
  exit 1
fi

GO_PORT="${GO_HOST##*:}"
case "${D1_PORT}" in 11434|8081|8080) echo "error: d1 port reserved" >&2; exit 1 ;; esac
case "${GO_PORT}" in 11434|8081|8080) echo "error: Go port reserved" >&2; exit 1 ;; esac

D1_PID="" GO_PID=""
cleanup() {
  [[ -n "${GO_PID}" ]] && kill "${GO_PID}" 2>/dev/null || true
  [[ -n "${D1_PID}" ]] && kill "${D1_PID}" 2>/dev/null || true
}
trap cleanup EXIT

if ! curl -sf "http://127.0.0.1:${D1_PORT}/health" >/dev/null 2>&1; then
  echo ">>> mlx-vlm decision server :${D1_PORT} model=${MODEL}"
  "${PY}" -m mlx_vlm server --host 127.0.0.1 --port "${D1_PORT}" --decision-model "${MODEL}" \
    > /tmp/d1-lab-server.log 2>&1 &
  D1_PID=$!
  for _ in $(seq 1 600); do
    curl -sf "http://127.0.0.1:${D1_PORT}/health" >/dev/null 2>&1 && break
    kill -0 "${D1_PID}" 2>/dev/null || { tail -40 /tmp/d1-lab-server.log >&2; exit 1; }
    sleep 1
  done
else
  echo ">>> reusing mlx-vlm :${D1_PORT}"
fi

echo ">>> zerollama d1 proxy ${GO_HOST}"
OLLAMA_HOST="${GO_HOST}" \
  ZEROLLAMA_D1_URL="http://127.0.0.1:${D1_PORT}" \
  OLLAMA_NO_CLOUD=true OLLAMA_TRAINING=false ZEROLLAMA_RUNTIME_EMBED=0 \
  "${ZL}" serve > /tmp/d1-lab-go.log 2>&1 &
GO_PID=$!
for _ in $(seq 1 60); do
  curl -sf "http://${GO_HOST}/api/version" >/dev/null 2>&1 && break
  kill -0 "${GO_PID}" 2>/dev/null || { tail -40 /tmp/d1-lab-go.log >&2; exit 1; }
  sleep 1
done

echo "d1 ready:"
echo "  http://${GO_HOST}/v1/decisions"
echo "  sidecar http://127.0.0.1:${D1_PORT}/v1/decisions"
echo "Ctrl+C stops both."
wait
