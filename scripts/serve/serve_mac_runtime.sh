#!/usr/bin/env bash
# Apple Silicon: uv sidecar runtime + zerollama Go proxy (CI / sign-off; daily use: zerollama serve).
#
// Why sidecar not embed: macOS system Python is often 3.9; runtime requires 3.10+.
// Why log files not stdout: CI/sign-off scripts need clean terminals; script prints paths + tail hint.
# apple_silicon.yaml sets llama_backend: inprocess when autoconfig picks darwin.
#
# Prerequisite:
#   ./scripts/build/build_llama_server.sh   # writes vendor/llama-cpp-<pin>/build/bin/
#
# Usage:
#   export M3_LLAMA_MODEL=/path/to/text-only.gguf   # optional
#   ./scripts/serve/serve_mac_runtime.sh
#
# Env:
#   ZEROLLAMA_RUNTIME_URL  — sidecar URL (default :8081); disables Go embed
#   OLLAMA_HOST            — Go API (default :8080)
#   ZEROLLAMA_BIN          — override zerollama binary (repo ./zerollama, then PATH)
#   MACOS_RT_LOG           — Python runtime log (default /tmp/macos-runtime.log)
#   MACOS_GO_LOG           — zerollama serve log (default /tmp/macos-go.log)
#   LLAMA_CPP_ROOT / LLAMA_SERVER_BIN — optional overrides; default is vendor pin
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/runtime/macos_runtime_serve_lib.sh
source "${ROOT}/scripts/runtime/macos_runtime_serve_lib.sh"

# Prefer vendor/llama-cpp-<pin> (same order as Go UnifiedLlamaCppRoot). Do not require
# operators to export LLAMA_SERVER_BIN when the pin build is present.
macos_export_llama_cpp_paths
export ZEROLLAMA_RUNTIME="${ZEROLLAMA_RUNTIME:-1}"
export ZEROLLAMA_AUTO_CONFIG="${ZEROLLAMA_AUTO_CONFIG:-1}"
export OLLAMA_NO_CLOUD="${OLLAMA_NO_CLOUD:-true}"
unset ZEROLLAMA_RUNTIME_LLAMA_BACKEND
unset ZEROLLAMA_RUNTIME_EMBED

if [[ -z "${LLAMA_CPP_LIB:-}" || ! -f "${LLAMA_CPP_LIB}" ]]; then
  echo "Missing libllama under ${LLAMA_CPP_ROOT:-unknown}; run: ./scripts/build/build_llama_server.sh" >&2
  exit 1
fi
if [[ -z "${LLAMA_SERVER_BIN:-}" || ! -x "${LLAMA_SERVER_BIN}" ]]; then
  echo "Missing llama-server under ${LLAMA_CPP_ROOT:-unknown}; run: ./scripts/build/build_llama_server.sh" >&2
  exit 1
fi
echo ">>> LLAMA_CPP_ROOT=${LLAMA_CPP_ROOT}" >&2
echo ">>> LLAMA_SERVER_BIN=${LLAMA_SERVER_BIN}" >&2

macos_runtime_urls
_model="${M3_LLAMA_MODEL:-${LLAMA_MODEL:-}}"

_wait_pids=()
_cleanup() {
  macos_runtime_sidecar_cleanup
}
trap _cleanup EXIT INT TERM

if curl -sf -m 2 "${ZEROLLAMA_RUNTIME_URL%/}/health" >/dev/null 2>&1; then
  echo "runtime already on ${ZEROLLAMA_RUNTIME_URL}"
else
  macos_runtime_start_sidecar "${_model}" "" 1
  [[ -n "${_MACOS_RT_PID}" ]] && _wait_pids+=("${_MACOS_RT_PID}")
fi

if curl -sf -m 2 "${OLLAMA_HOST%/}/api/tags" >/dev/null 2>&1; then
  echo "zerollama already on ${OLLAMA_HOST}"
else
  macos_runtime_start_go
  [[ -n "${_MACOS_GO_PID}" ]] && _wait_pids+=("${_MACOS_GO_PID}")
fi

if ((${#_wait_pids[@]} == 0)); then
  echo "runtime and zerollama already running (${ZEROLLAMA_RUNTIME_URL}, ${OLLAMA_HOST})"
  macos_runtime_print_ready
  exit 0
fi

macos_runtime_print_ready
wait "${_wait_pids[@]}"
