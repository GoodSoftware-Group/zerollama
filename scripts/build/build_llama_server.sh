#!/usr/bin/env bash
# Build llama-server from pinned llama.cpp (see runtime/LLAMA_CPP_PIN.md).
#
# Unified source: vendor/llama-cpp-<pin> (elizaOS + Ollama patches). Falls back to
# ../llama.cpp sibling when LLAMA_CPP_ROOT is unset and vendor is missing.
#
# LLAMA_CPP_ROOT overrides both. Why vendor default: patches (kv-ext, compat hooks,
# GPU discovery) must match in-process ggml — bare eliza sibling is not sufficient.
#
# Why validate nvcc: CMAKE may find headers under cuda-12.8 while CUDACXX points at a
# missing cuda-13/bin/nvcc. RTX 5080: CMAKE_CUDA_ARCHITECTURES=120-real (see docs/runbooks/testing-smoke.md).
# macOS (M3): GGML_METAL=ON, GGML_CUDA=OFF — produces libllama.dylib + llama-server.
# Darwin UMA (M22): BUILD_UMA=auto|1 links libuma_llama.a; BUILD_UMA=0 disables.
# Runtime escape hatch (no rebuild): ZEROLLAMA_UMA_SCHED=off
set -euo pipefail

_ZEROLLAMA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
_FETCH_HEAD="$(grep '^FETCH_HEAD=' "${_ZEROLLAMA_ROOT}/Makefile.sync" 2>/dev/null | cut -d= -f2 || echo c84b3020)"
_VENDOR_ROOT="${_ZEROLLAMA_ROOT}/vendor/llama-cpp-${_FETCH_HEAD}"
_SIBLING_ROOT="${_ZEROLLAMA_ROOT}/../llama.cpp"

_resolve_llama_cpp_root() {
  if [[ -n "${LLAMA_CPP_ROOT:-}" ]]; then
    echo "${LLAMA_CPP_ROOT}"
    return 0
  fi
  if [[ -f "${_VENDOR_ROOT}/CMakeLists.txt" ]]; then
    echo "${_VENDOR_ROOT}"
    return 0
  fi
  echo "${_SIBLING_ROOT}"
}

_canonical_path() {
  readlink -f "$1" 2>/dev/null || realpath "$1" 2>/dev/null || (cd "$1" && pwd)
}

# Container mounts vendor at /llama.cpp while _VENDOR_ROOT is /zerollama/vendor/... — same tree.
_is_vendor_root() {
  local root="$1"
  [[ -f "${root}/CMakeLists.txt" ]] || return 1
  local a b
  a="$(_canonical_path "${root}")"
  b="$(_canonical_path "${_VENDOR_ROOT}")"
  [[ "${a}" == "${b}" ]] && return 0
  # Podman bind-mount alias: same inode, different path.
  if [[ -f "${_VENDOR_ROOT}/CMakeLists.txt" ]]; then
    local ia ib
    ia="$(stat -c '%d:%i' "${root}/CMakeLists.txt" 2>/dev/null || stat -f '%d:%i' "${root}/CMakeLists.txt")"
    ib="$(stat -c '%d:%i' "${_VENDOR_ROOT}/CMakeLists.txt" 2>/dev/null || stat -f '%d:%i' "${_VENDOR_ROOT}/CMakeLists.txt")"
    [[ "${ia}" == "${ib}" ]] && return 0
  fi
  return 1
}

ROOT="$(_resolve_llama_cpp_root)"
BUILD="${ZEROLLAMA_BUILD_DIR:-${ROOT}/build}"
BUILD_LOCK="${BUILD}/.zerollama_llama_server_build.lock.d"

# Clef joint head (L6): sources at llama/clef/; server CMake links when this path exists.
_ZEROLLAMA_CLEF_DIR="${ZEROLLAMA_CLEF_DIR:-${_ZEROLLAMA_ROOT}/llama/clef}"
_clef_cmake_args() {
  if [[ -f "${_ZEROLLAMA_CLEF_DIR}/clef.cpp" && -f "${_ZEROLLAMA_CLEF_DIR}/clef.h" ]]; then
    printf '%s\n' "-DZEROLLAMA_CLEF_DIR=${_ZEROLLAMA_CLEF_DIR}"
  fi
}
_ZEROLLAMA_STRANDS_DIR="${ZEROLLAMA_STRANDS_DIR:-${_ZEROLLAMA_ROOT}/llama/strands}"
_strands_cmake_args() {
  if [[ -f "${_ZEROLLAMA_STRANDS_DIR}/strands.cpp" && -f "${_ZEROLLAMA_STRANDS_DIR}/strands.h" ]]; then
    printf '%s\n' "-DZEROLLAMA_STRANDS_DIR=${_ZEROLLAMA_STRANDS_DIR}"
  fi
}

if [[ "${BUILD}" != "${ROOT}/build" ]]; then
  BUILD_LOCK="${ROOT}/.zerollama_llama_server_build.lock.d"
fi

_acquire_llama_server_build_lock() {
  if pgrep -f "cmake --build ${BUILD}" >/dev/null 2>&1; then
    echo "error: llama-server build still running for ${ROOT}" >&2
    echo "  wait for it to finish, or: pkill -f 'cmake --build ${BUILD}'" >&2
    exit 1
  fi
  # Parent must exist: a failed prior build may have rm -rf'd ${BUILD}, and mkdir
  # without -p then fails with the same errno as a held lock.
  mkdir -p "$(dirname "${BUILD_LOCK}")"
  if ! mkdir "${BUILD_LOCK}" 2>/dev/null; then
    echo "error: llama-server build lock held for ${ROOT}" >&2
    echo "  wait for the other build, or if stale: rm -rf ${BUILD_LOCK}" >&2
    exit 1
  fi
  trap '_release_llama_server_build_lock' EXIT
}

_release_llama_server_build_lock() {
  # Undo Linux ANE stub + absolute compat staging (see patch_vendor_linux_ane_hook).
  if declare -F _restore_vendor_git_clean >/dev/null 2>&1; then
    _restore_vendor_git_clean || true
  fi
  rmdir "${BUILD_LOCK}" 2>/dev/null || true
}

_build_jobs() {
  local n="${LLAMA_BUILD_JOBS:-}"
  if [[ -n "${n}" ]]; then
    echo "${n}"
    return 0
  fi
  n="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
  # High -j races rm -rf + link on the same tree (missing bin/*.dylib, *.o.d).
  if [[ "${n}" -gt 8 ]]; then
    n=8
  fi
  echo "${n}"
}

# shellcheck source=scripts/vendor/ensure_llama_cpp_sibling.sh
source "${_ZEROLLAMA_ROOT}/scripts/vendor/ensure_llama_cpp_sibling.sh"

if [[ ! -f "${ROOT}/CMakeLists.txt" ]]; then
  if [[ "${ROOT}" == "${_VENDOR_ROOT}" ]]; then
    echo "patched vendor missing at ${ROOT}; run ./scripts/vendor/rebase_vendor_unified.sh --sync" >&2
    exit 1
  fi
  ensure_llama_cpp_sibling || {
    echo "llama.cpp not found at ${ROOT}" >&2
    exit 1
  }
  ROOT="$(_resolve_llama_cpp_root)"
  BUILD="${ZEROLLAMA_BUILD_DIR:-${ROOT}/build}"
fi
if [[ -d "${ROOT}/.git" ]] && ! _is_vendor_root "${ROOT}" \
    && [[ "${ZEROLLAMA_SKIP_PIN_CHECKOUT:-0}" != "1" ]]; then
  ensure_llama_cpp_at_pin "${ROOT}"
fi

# Patched vendor: ensure Ollama + CUDA fork patches (skip when ZEROLLAMA_SKIP_VENDOR_APPLY=1).
if _is_vendor_root "${ROOT}"; then
  if [[ "${ZEROLLAMA_SKIP_VENDOR_APPLY:-0}" != "1" ]]; then
    "${_ZEROLLAMA_ROOT}/scripts/vendor/apply_llama_vendor_patches.sh" "${ROOT}"
  fi
  # Re-stage compat links (absolute when vendor is out-of-tree via symlink).
  "${_ZEROLLAMA_ROOT}/scripts/vendor/stage_llama_compat_for_vendor.sh" "${ROOT}"
fi

# Darwin sibling fallback: re-apply ANE hook after pin checkout (vendor gets 0018 via git am).
if [[ "$(uname -s)" == Darwin && "${ZEROLLAMA_SKIP_ANE_HOOK_SYNC:-0}" != "1" ]]; then
  if ! _is_vendor_root "${ROOT}"; then
    if [[ -f "${_ZEROLLAMA_ROOT}/scripts/vendor/sync_ane_hook_to_llama_cpp.sh" ]]; then
      echo ">>> sync ANE draft hook → ${ROOT}" >&2
      LLAMA_CPP_ROOT="${ROOT}" "${_ZEROLLAMA_ROOT}/scripts/vendor/sync_ane_hook_to_llama_cpp.sh"
    fi
  fi
fi

_probe_ollama_compat_loader() {
  local vendor_root="$1"
  if ! _is_vendor_root "${vendor_root}"; then
    return 0
  fi
  if grep -q 'llama_ollama_compat::translate_metadata' "${vendor_root}/src/llama-model-loader.cpp"; then
    echo "OK: vendor loader calls llama_ollama_compat::translate_metadata"
  else
    echo "error: vendor loader missing Ollama compat hooks — run ./scripts/vendor/ensure_llama_vendor_patches.sh" >&2
    exit 1
  fi
}

_restore_linux_ane_hooks() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    return 0
  fi
  if [[ -f "${ROOT}/common/ane_draft_hook.cpp" ]]; then
    bash "${_ZEROLLAMA_ROOT}/scripts/vendor/restore_vendor_linux_ane_hook.sh" "${ROOT}" || true
  fi
  if [[ -f "${_ZEROLLAMA_ROOT}/llama/llama.cpp/common/ane_draft_hook.cpp" ]]; then
    bash "${_ZEROLLAMA_ROOT}/scripts/vendor/restore_vendor_linux_ane_hook.sh" "${_ZEROLLAMA_ROOT}/llama/llama.cpp" || true
  fi
}

# Undo absolute compat staging / Linux ANE stub so vendor HEAD stays git-clean.
_restore_vendor_git_clean() {
  _restore_linux_ane_hooks || true
  if _is_vendor_root "${ROOT}" && [[ -d "${ROOT}/.git" ]]; then
    git -C "${ROOT}" checkout -- src/ollama-compat/ 2>/dev/null || true
  fi
}

if [[ "$(uname -s)" != "Darwin" ]]; then
  if [[ -f "${ROOT}/common/ane_draft_hook.cpp" ]]; then
    bash "${_ZEROLLAMA_ROOT}/scripts/vendor/patch_vendor_linux_ane_hook.sh" "${ROOT}"
  fi
  if [[ -f "${_ZEROLLAMA_ROOT}/llama/llama.cpp/common/ane_draft_hook.cpp" ]]; then
    bash "${_ZEROLLAMA_ROOT}/scripts/vendor/patch_vendor_linux_ane_hook.sh" "${_ZEROLLAMA_ROOT}/llama/llama.cpp"
  fi
fi

_probe_llama_server_capabilities() {
  local bin="$1"
  local help_text
  local libdir
  libdir="$(dirname "${bin}")"
  help_text="$(LD_LIBRARY_PATH="${libdir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" "${bin}" --help 2>&1 || true)"
  if echo "${help_text}" | grep -qE 'qjl1_256|q4_polar|tbq3_0|tbq4_0'; then
    echo "OK: ${bin} advertises eliza KV cache types"
  else
    echo "warn: ${bin} missing fork KV types in --help (wrong ref?)" >&2
  fi
  if echo "${help_text}" | grep -q 'checkpoint-every-n-tokens'; then
    echo "OK: ${bin} advertises --checkpoint-every-n-tokens"
  else
    echo "warn: ${bin} missing --checkpoint-every-n-tokens" >&2
  fi
  if echo "${help_text}" | grep -qE 'ctx-checkpoints|swa-checkpoints'; then
    echo "OK: ${bin} advertises ctx/swa checkpoints"
  fi
}

_probe_cuda_fork_cuda_symbols() {
  local bindir="$1"
  local cuda_lib=""
  for cand in \
    "${bindir}/libggml-cuda.so.0.12.0" \
    "${bindir}/libggml-cuda.so.0.21.0" \
    "${bindir}/libggml-cuda.so.0" \
    "${bindir}/libggml-cuda.so"; do
    if [[ -e "${cand}" ]]; then
      cuda_lib="$(readlink -f "${cand}")"
      break
    fi
  done
  if [[ -z "${cuda_lib}" || ! -f "${cuda_lib}" ]]; then
    # Newest soname (0.18 / 0.21 / …) — pick any libggml-cuda.so*
    cuda_lib="$(ls -1 "${bindir}"/libggml-cuda.so* 2>/dev/null | head -1 || true)"
    [[ -n "${cuda_lib}" ]] && cuda_lib="$(readlink -f "${cuda_lib}")"
  fi
  if [[ -z "${cuda_lib}" || ! -f "${cuda_lib}" ]]; then
    echo "error: libggml-cuda not found under ${bindir}" >&2
    return 1
  fi
  _cuda_lib_has_symbol() {
    local sym="$1"
    # WHY not grep -q: with set -o pipefail, early close SIGPIPEs nm → false miss.
    nm -D --demangle "${cuda_lib}" 2>/dev/null | grep -F "${sym}" >/dev/null && return 0
    nm --demangle "${cuda_lib}" 2>/dev/null | grep -F "${sym}" >/dev/null && return 0
    strings "${cuda_lib}" 2>/dev/null | grep -F "${sym}" >/dev/null && return 0
    return 1
  }
  if ! _cuda_lib_has_symbol 'ggml_cuda_op_set_rows'; then
    echo "error: ${cuda_lib} missing ggml_cuda_op_set_rows (fork KV load will abort)" >&2
    return 1
  fi
  echo "OK: libggml-cuda SET_ROWS dispatch present"
  if _cuda_lib_has_symbol 'fused_attn_qjl_polar_cuda'; then
    echo "OK: libggml-cuda fused QJL attn symbols present"
  else
    echo "error: ${cuda_lib} missing fused QJL attn (build with -DGGML_CUDA_FUSED_ATTN_QJL=ON)" >&2
    return 1
  fi
  _probe_cuda_lib_arch_matches_gpu "${cuda_lib}"
}

# Fail hard when the host GPU is Blackwell (sm_120) but libggml-cuda only has
# older cubins (e.g. default 89-real). Symptom: "no kernel image is available".
_probe_cuda_lib_arch_matches_gpu() {
  local cuda_lib="$1"
  local cc arches
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]' || true)"
  [[ -n "${cc}" ]] || return 0
  case "${cc}" in
    12.*) ;;
    *) return 0 ;;
  esac
  if command -v cuobjdump >/dev/null 2>&1; then
    arches="$(cuobjdump -lelf "${cuda_lib}" 2>/dev/null | grep -oE 'sm_[0-9]+a?' | sort -u | tr '\n' ' ')"
  else
    arches="$(strings "${cuda_lib}" 2>/dev/null | grep -oE 'sm_12[0-9]a?' | sort -u | tr '\n' ' ')"
  fi
  if echo " ${arches} " | grep -qE ' sm_120a? '; then
    echo "OK: ${cuda_lib} has sm_120 for GPU compute ${cc} (${arches})"
    return 0
  fi
  echo "error: ${cuda_lib} missing sm_120* but GPU compute_cap=${cc} (arches=${arches:-none})" >&2
  echo "  rebuild: CMAKE_CUDA_ARCHITECTURES=120-real ./scripts/build/build_llama_server.sh" >&2
  return 1
}

_probe_seq_copy_route() {
  local bin="$1"
  local root="$2"
  local has_route=0
  # WHY grep -a (not `strings | grep -q`): under `set -o pipefail`, grep -q
  # closes the pipe as soon as it finds a match, which can make an earlier
  # `strings` in the pipeline die from SIGPIPE (exit 141) — pipefail then
  # reports the whole pipeline as failed even though the match was found.
  # grep -a scans the binary directly with no pipe, so this can't happen.
  if grep -aqF 'kv/seq-copy' "${bin}" 2>/dev/null; then
    has_route=1
  elif strings "${bin}" 2>/dev/null | grep -qF 'kv/seq-copy'; then
    has_route=1
  else
    # WHY: ggml-org thin llama-server wrapper; routes live in libllama-server-impl.
    local impl
    for impl in "$(dirname "${bin}")"/libllama-server-impl*; do
      if [[ -f "${impl}" ]] && { grep -aqF 'kv/seq-copy' "${impl}" 2>/dev/null \
          || strings "${impl}" 2>/dev/null | grep -qF 'kv/seq-copy'; }; then
        has_route=1
        break
      fi
    done
  fi
  # WHY: Radix cross-slot seed requires patch 0017 on vendor tree only.
  if ! _is_vendor_root "${root}"; then
    if [[ "${has_route}" -eq 1 ]]; then
      echo "OK: ${bin} embeds /kv/seq-copy (non-vendor build)"
    else
      echo "warn: ${bin} missing /kv/seq-copy (expected for bare sibling builds)" >&2
    fi
    return 0
  fi
  if [[ "${has_route}" -eq 1 ]]; then
    echo "OK: ${bin} embeds POST /kv/seq-copy (patch 0017)"
  else
    echo "error: ${bin} missing /kv/seq-copy — rebuild from patched vendor" >&2
    echo "  ./scripts/vendor/rebase_vendor_unified.sh --apply --sync && ./scripts/build/build_llama_server.sh" >&2
    exit 1
  fi
}

# OmniVoice / libelizainference stay out of the zerollama binary.
# Kokoro subtree is first-class via patches 0100–0101 (unify); default build still
# passes -DLLAMA_BUILD_KOKORO=OFF unless LLAMA_BUILD_KOKORO=ON (5080 TTS / prism).
_zerollama_refuse_eliza_voice() {
  if [[ "${ZEROLLAMA_ALLOW_ELIZA_VOICE:-0}" == "1" ]]; then
    return 0
  fi
  if [[ -d "${ROOT}/tools/omnivoice" ]]; then
    echo "error: ${ROOT}/tools/omnivoice present — OmniVoice is not part of the zerollama llama-server binary." >&2
    echo "  Remove it, or set ZEROLLAMA_ALLOW_ELIZA_VOICE=1 only for an explicit Eliza-fused experiment." >&2
    exit 1
  fi
}

_zerollama_kokoro_cmake() {
  # Default OFF (chat/Metal/CUDA without TTS). Unify TTS: LLAMA_BUILD_KOKORO=ON.
  local v="${LLAMA_BUILD_KOKORO:-OFF}"
  case "${v}" in
    1|on|ON|true|TRUE|yes|YES) echo ON ;;
    *) echo OFF ;;
  esac
}

if [[ "$(uname -s)" == "Darwin" ]]; then
  ZEROLLAMA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
  # shellcheck source=scripts/runtime/mac_cgo_env.sh
  source "${ZEROLLAMA_ROOT}/scripts/runtime/mac_cgo_env.sh"
  mac_cgo_env
  export CC="${CC:-$(xcrun --find clang)}"
  export CXX="${CXX:-$(xcrun --find clang++)}"
  if [[ "${CXX##*/}" == "clang" ]]; then
    export CXX="$(xcrun --find clang++)"
  fi
  echo "Building llama-server in ${ROOT} (Metal) CC=${CC} CXX=${CXX}"
  _zerollama_refuse_eliza_voice
  _acquire_llama_server_build_lock
  rm -rf "${BUILD}"

  # Optional UMA broker admission (M22). Default auto when toolkit + glue present.
  _UMA_CMAKE=()
  _BUILD_UMA="${BUILD_UMA:-auto}"
  _UMA_DIR="${ZEROLLAMA_ROOT}/x/uma"
  _UMA_TOOLKIT="${BMTL_UMA_TOOLKIT:-${ZEROLLAMA_ROOT}/../bmtl/hardware_lab/lanes/m4/uma_toolkit}"
  # shellcheck source=scripts/build/uma_toolkit.sh
  source "${ZEROLLAMA_ROOT}/scripts/build/uma_toolkit.sh"
  if [[ "${_BUILD_UMA}" == "1" || "${_BUILD_UMA}" == "on" || "${_BUILD_UMA}" == "true" ]]; then
    _do_uma=1
  elif [[ "${_BUILD_UMA}" == "0" || "${_BUILD_UMA}" == "off" || "${_BUILD_UMA}" == "false" ]]; then
    _do_uma=0
  else
    # auto — src/uma_client.c is current bmtl layout; root uma_client.c is legacy
    if BMTL_UMA_TOOLKIT="${_UMA_TOOLKIT}" uma_toolkit_present && [[ -f "${_UMA_DIR}/Makefile" ]]; then
      _do_uma=1
    else
      _do_uma=0
    fi
  fi
  if [[ "${_do_uma}" == "1" ]]; then
    echo "Building libuma_llama.a for llama-server (BUILD_UMA=${_BUILD_UMA})"
    make -C "${_UMA_DIR}" llama
    _UMA_CMAKE=(
      -DZEROLLAMA_UMA=ON
      -DZEROLLAMA_UMA_INCLUDE="${_UMA_DIR}"
      -DZEROLLAMA_UMA_LIB="${_UMA_DIR}/libuma_llama.a"
    )
  else
    echo "UMA for llama-server disabled (BUILD_UMA=${_BUILD_UMA})"
  fi

  # Force Eliza voice options OFF when CMake defines them (no-op on stock pin).
  cmake -S "${ROOT}" -B "${BUILD}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC}" \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DGGML_METAL=ON \
    -DGGML_CUDA=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_WEBUI="${LLAMA_BUILD_WEBUI:-OFF}" \
    -DLLAMA_BUILD_UI="${LLAMA_BUILD_UI:-${LLAMA_BUILD_WEBUI:-OFF}}" \
    -DLLAMA_BUILD_KOKORO="$(_zerollama_kokoro_cmake)" \
    -DLLAMA_BUILD_OMNIVOICE=OFF \
    ${_UMA_CMAKE[@]+"${_UMA_CMAKE[@]}"} \
    $(_clef_cmake_args) \
    $(_strands_cmake_args)
  cmake --build "${BUILD}" --target llama-server -j"$(_build_jobs)" || {
    if [[ "${ZEROLLAMA_KEEP_LLAMA_BUILD:-}" == "1" ]]; then
      echo "error: llama-server build failed; keeping ${BUILD} (ZEROLLAMA_KEEP_LLAMA_BUILD=1)" >&2
    else
      echo "error: llama-server build failed; cleaning ${BUILD}" >&2
      rm -rf "${BUILD}"
    fi
    exit 1
  }
  BIN="${BUILD}/bin/llama-server"
  LIB="${BUILD}/bin/libllama.dylib"
  if [[ "${_do_uma}" == "1" ]]; then
    if ! nm -gU "${LIB}" 2>/dev/null | grep -q 'uma_mlx_lease_begin'; then
      # dylib may hide static archive symbols — check server binary
      if ! nm -gU "${BIN}" 2>/dev/null | grep -q 'uma_mlx_acquire'; then
        echo "WARN: uma symbols not visible in nm (may still be linked statically)" >&2
      fi
    fi
    echo "OK: llama-server built with ZEROLLAMA_UMA"
  fi
  ANE_REPO="${ANE_REPO:-${HOME}/Sites/inference/ane}"
  ANE_BRIDGE="${ANE_REPO}/bridge/libane_bridge.dylib"
  if [[ -f "${ANE_BRIDGE}" ]]; then
    cp -f "${ANE_BRIDGE}" "${BUILD}/bin/"
    # Why libllama-common: ane_draft_session links ane_bridge; dyld loads bridge from common.dylib.
    for _ane_fix in "${BUILD}/bin/libllama-common"*.dylib "${BIN}"; do
      if [[ -f "${_ane_fix}" ]]; then
        install_name_tool -change libane_bridge.dylib @loader_path/libane_bridge.dylib "${_ane_fix}" 2>/dev/null || true
      fi
    done
    echo "OK: copied libane_bridge.dylib to ${BUILD}/bin/"
  fi
  if [[ -x "${BIN}" && -f "${LIB}" ]]; then
    echo "OK: ${BIN}"
    echo "OK: ${LIB}"
    "${BIN}" --version 2>/dev/null || true
    _probe_llama_server_capabilities "${BIN}"
    _probe_ollama_compat_loader "${ROOT}"
    _probe_seq_copy_route "${BIN}" "${ROOT}"
    git -C "${ROOT}" rev-parse HEAD > "${BUILD}/.zerollama_vendor_rev" 2>/dev/null || true
  else
    echo "Build finished but ${BIN} or ${LIB} missing" >&2
    exit 1
  fi
  exit 0
fi

export LLAMA_BUILD_WEBUI="${LLAMA_BUILD_WEBUI:-OFF}"

if [[ "${GGML_VULKAN:-}" == "ON" || "${GGML_VULKAN:-}" == "1" ]]; then
  echo "Building llama-server in ${ROOT} (Vulkan)"
  _zerollama_refuse_eliza_voice
  rm -rf "${BUILD}"
  cmake -S "${ROOT}" -B "${BUILD}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_CUDA=OFF \
    -DGGML_METAL=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_WEBUI="${LLAMA_BUILD_WEBUI}" \
    -DLLAMA_BUILD_KOKORO="$(_zerollama_kokoro_cmake)" \
    -DLLAMA_BUILD_OMNIVOICE=OFF \
    $(_clef_cmake_args) \
    $(_strands_cmake_args)
  cmake --build "${BUILD}" --target llama-server -j"$(nproc)"
  BIN="${BUILD}/bin/llama-server"
  if [[ -x "${BIN}" ]]; then
    echo "OK: ${BIN}"
    "${BIN}" --version 2>/dev/null || true
    _probe_llama_server_capabilities "${BIN}"
    if _is_vendor_root "${ROOT}"; then
      _probe_seq_copy_route "${BIN}" "${ROOT}"
    fi
  else
    echo "Build finished but ${BIN} missing" >&2
    exit 1
  fi
  exit 0
fi

echo "Building llama-server in ${ROOT} (CUDA=${GGML_CUDA:-ON})"
if [[ "${GGML_CUDA:-ON}" == "ON" ]]; then
  cuda_bins=()
  if [[ -n "${CUDA_HOME:-}" ]]; then
    cuda_bins+=("${CUDA_HOME}/bin")
  fi
  cuda_bins+=(
    /usr/local/cuda/bin
    /usr/bin
    /usr/local/cuda-13/bin
    /usr/local/cuda-13.1/bin
    /usr/local/cuda-12.8/bin
    /usr/local/cuda-12/bin
    /usr/local/cuda-12.3/bin
  )
  CUDACXX=""
  for d in "${cuda_bins[@]}"; do
    [[ -x "${d}/nvcc" ]] || continue
    export PATH="${d}:${PATH}"
    CUDACXX="${d}/nvcc"
    export CUDACXX
    export CUDA_HOME="${d%/bin}"
    break
  done
  if [[ -z "${CUDACXX}" ]]; then
    echo "nvcc not found; install the NVIDIA CUDA toolkit or set CUDA_HOME to a tree that contains bin/nvcc" >&2
    echo "  tried: ${cuda_bins[*]}/nvcc" >&2
    echo "  on this host, check: ls /usr/local/cuda*/bin/nvcc" >&2
    exit 1
  fi
  echo "Using CUDACXX=${CUDACXX} (CUDA_HOME=${CUDA_HOME})"
fi
# Default CUDA arch: auto from nvidia-smi when unset.
# WHY not hardcode 89: build_zerollama_cuda.sh used to call this without
# CMAKE_CUDA_ARCHITECTURES → sm_89 cubins on a 5080 → "no kernel image".
_default_cuda_arch() {
  if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
    echo "${CMAKE_CUDA_ARCHITECTURES}"
    return
  fi
  local name cc
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]' || true)"
  case "${cc}" in
    12.*)
      echo "120-real"
      return
      ;;
  esac
  if echo "${name}" | grep -qiE '5080|5090|Blackwell'; then
    echo "120-real"
    return
  fi
  # Default sm_89 (RTX 4090 / Ada).
  echo "89-real"
}
CUDA_ARCH="$(_default_cuda_arch)"
echo "Using CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"

_acquire_llama_server_build_lock
# WHY KEEP_BUILD: failed CUDA builds wipe hours of objects; rebases iterate on late CXX errors.
if [[ "${ZEROLLAMA_KEEP_BUILD:-0}" != "1" ]]; then
  rm -rf "${BUILD}"
fi
# WHY stubs: link llama-server in devel containers / CI without libcuda.so.1 on LD path.
CUDA_STUBS=""
for _stub in /usr/local/cuda/lib64/stubs /usr/local/cuda/targets/x86_64-linux/lib/stubs; do
  if [[ -f "${_stub}/libcuda.so" ]]; then
    CUDA_STUBS="${_stub}"
    break
  fi
done
CMAKE_EXTRA=()
if [[ -n "${CUDA_STUBS}" ]]; then
  CMAKE_EXTRA+=("-DCMAKE_EXE_LINKER_FLAGS=-L${CUDA_STUBS} -Wl,-rpath-link,${CUDA_STUBS} -lcuda")
fi
# Installed layout: libs in $ORIGIN, CUDA backend in $ORIGIN/cuda_v12 (see install_cuda_llama_server.sh).
CMAKE_EXTRA+=(
  "-DCMAKE_BUILD_RPATH=\$ORIGIN:\$ORIGIN/cuda_v12"
  "-DCMAKE_INSTALL_RPATH=\$ORIGIN:\$ORIGIN/cuda_v12"
  "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
)
# WHY LLAMA_BUILD_UI/WEBUI: ggml-org 8f114a9b+ uses LLAMA_BUILD_UI (WEBUI deprecated);
# headless Linux builds fail without HF UI assets when left ON.
# WHY LLAMA_USE_PREBUILT_UI=OFF with UI off: partial HF dist (missing loading.html)
# makes llama-ui-embed abort; empty stub embed is fine for llama-server API use.
# WHY GGML_CUDA_GRAPHS: L3 prefix cache clears KV slots; zerollama calls
# llama_context_cuda_graph_invalidate (in-process) or POST /cuda-graph/invalidate
# (subprocess llama-server) to drop stale captured graphs on CUDA.
_LLAMA_UI="${LLAMA_BUILD_UI:-${LLAMA_BUILD_WEBUI:-OFF}}"
_LLAMA_PREBUILT_UI="${LLAMA_USE_PREBUILT_UI:-}"
if [[ -z "${_LLAMA_PREBUILT_UI}" ]]; then
  if [[ "${_LLAMA_UI}" == "ON" || "${_LLAMA_UI}" == "1" ]]; then
    _LLAMA_PREBUILT_UI=ON
  else
    _LLAMA_PREBUILT_UI=OFF
  fi
fi
_zerollama_refuse_eliza_voice
cmake -S "${ROOT}" -B "${BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA="${GGML_CUDA:-ON}" \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FUSED_ATTN_QJL=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLAMA_CURL=ON \
  -DLLAMA_BUILD_UI="${_LLAMA_UI}" \
  -DLLAMA_BUILD_WEBUI="${_LLAMA_UI}" \
  -DLLAMA_USE_PREBUILT_UI="${_LLAMA_PREBUILT_UI}" \
  -DLLAMA_USE_PREBUILT_WEBUI="${_LLAMA_PREBUILT_UI}" \
  -DLLAMA_BUILD_KOKORO="$(_zerollama_kokoro_cmake)" \
  -DLLAMA_BUILD_OMNIVOICE=OFF \
  $(_clef_cmake_args) \
    $(_strands_cmake_args) \
  "${CMAKE_EXTRA[@]}"

cmake --build "${BUILD}" --target llama-server -j"$(_build_jobs)" || {
  echo "error: llama-server build failed${ZEROLLAMA_KEEP_BUILD:+; keeping ${BUILD} (ZEROLLAMA_KEEP_BUILD=1)}" >&2
  if [[ "${ZEROLLAMA_KEEP_BUILD:-0}" != "1" ]]; then
    echo "error: cleaning ${BUILD}" >&2
    rm -rf "${BUILD}"
  fi
  exit 1
}

BIN="${BUILD}/bin/llama-server"
if [[ -x "${BIN}" ]]; then
  echo "OK: ${BIN}"
  "${BIN}" --version 2>/dev/null || true
  _probe_llama_server_capabilities "${BIN}"
  if [[ "${ZEROLLAMA_SKIP_BUILD_PROBES:-0}" != "1" ]]; then
    _probe_cuda_fork_cuda_symbols "$(dirname "${BIN}")"
    _probe_ollama_compat_loader "${ROOT}"
    _probe_seq_copy_route "${BIN}" "${ROOT}"
  fi
  _restore_vendor_git_clean || true
else
  echo "Build finished but ${BIN} missing" >&2
  _restore_vendor_git_clean || true
  exit 1
fi
