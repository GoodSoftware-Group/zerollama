#!/usr/bin/env bash
# Register HunyuanVideo 1.5 config-only manifests (no GGUF weights in Ollama blobs).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
GO="${GO:-go}"
register() {
  local name="$1"
  local cfg="$2"
  "$GO" run ./scripts/register_wan_manifest "$name" "$cfg"
}
register hunyuanvideo-1.5-t2v modelfiles/hunyuanvideo-1.5-t2v/config.json
register hunyuanvideo-1.5-i2v modelfiles/hunyuanvideo-1.5-i2v/config.json
register hunyuanvideo-1.5-t2v-mlx modelfiles/hunyuanvideo-1.5-t2v-mlx/config.json
