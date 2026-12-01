#!/usr/bin/env bash
# Register Wan config-only manifests (no GGUF weights in Ollama blobs).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
GO="${GO:-go}"
register() {
  local name="$1"
  local cfg="$2"
  # vendor/ is often stale vs go.mod on this Mac lab; match register_sd/ov_models.sh
  "$GO" run -mod=mod ./scripts/register_wan_manifest "$name" "$cfg"
}
register wan2.1-t2v:1.3b modelfiles/wan2.1-t2v/config.json
register wan2.2-ti2v-5b modelfiles/wan2.2-ti2v-5b/config.json
# Darwin Pure-C path (video-cli --family wan). Python tags stay the default on Linux.
register wan2.1-t2v-c:lab modelfiles/wan2.1-t2v-c/config.json
# Opt-in packs (not part of install --profile all).
register wan2.2-t2v-a14b-mlx modelfiles/wan2.2-t2v-a14b-mlx/config.json
register wan2.2-animate-2-mlx modelfiles/wan2.2-animate-2-mlx/config.json
register wan2.2-animate-14b modelfiles/wan2.2-animate-14b/config.json
register wan2.2-animate-2-14b modelfiles/wan2.2-animate-2-14b/config.json
register wan-dancer-14b modelfiles/wan-dancer-14b/config.json
