# Loyal `explicit-post` Hadamard

Source: `LoyalAI/loyal-6gb` `runtime/llama-cpp-explicit-post.patch` (CUDA hunks dropped for Darwin).

GGUF metadata: `prism.hadamard.sign_mode=explicit-post`. Without this, ggml either refuses the load or (older binaries) runs the wrong sign order → garbage tokens.

## In-tree / vendor (prod ggml path)

`0001-explicit-post-hadamard-src.patch` is applied to:

- `llama/llama.cpp` (CGO / Metal ggml runner)
- `vendor/llama-cpp-b13665` (runtime llama-server / inprocess)

Rebuild:

```bash
BUILD_MLX=0 BUILD_LLAMA_SERVER=1 ./scripts/build/build_zerollama_mac.sh
```

Mac **ggml / ollama-engine** still garbles this GGUF — serve with the patched vendor binary:

```bash
ZEROLLAMA_LLAMA_SERVER=1 \
LLAMA_SERVER_BIN=$PWD/vendor/llama-cpp-b13665/build/bin/llama-server \
  ./zerollama serve
```

Lab smoke (`:11435`): `loyal-6gb:latest` → `OK` with `think=false`.

## Tip lab tree (Relic / Clef-2 / Quasar / NemoChonk / Loyal)

Vendor `b12847` has **clef** (v1) only — **clef2** / **aion** / **nemochonk** / **qwen4exp** need tip `llama-server`. Tip also carries the Loyal `explicit-post` patch:

```bash
git -C tmp/llama-cpp-tip apply llama/patches.loyal/0001-explicit-post-hadamard.patch
LLAMA_CPP_ROOT=$PWD/tmp/llama-cpp-tip ZEROLLAMA_SKIP_PIN_CHECKOUT=1 \
  ZEROLLAMA_SKIP_ANE_HOOK_SYNC=1 ./scripts/build/build_llama_server.sh

ZEROLLAMA_LLAMA_SERVER=1 \
LLAMA_SERVER_BIN=$PWD/tmp/llama-cpp-tip/build/bin/llama-server \
  ./zerollama serve
```

Clef-2 smoke: `POST /v1/decisions` (not `/api/chat`) — joint head via tip `/v1/systemone`.
