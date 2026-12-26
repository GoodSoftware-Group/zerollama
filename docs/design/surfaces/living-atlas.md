# Living Model Atlas (Phase 0 — weight index)

**Related:** [neuron-steer.md](neuron-steer.md) · plan Living atlas roadmap

## Words

| Word | Meaning here |
|------|----------------|
| **index** | Offline weight snapshot of a pulled GGUF (`zerollama neurons index`) |
| **map** | Causal calibration job (`zerollama neurons map`, `options.neurons`) |
| **living** | Starts with the default-off post-gate observer (`ZEROLLAMA_NEURON_OBSERVE`) |

Indexing a blob does not make it steerable. Dense `qwen3` / `qwen35` on the Go engine and dense Llama / dense Qwen2 on the llama.cpp graph accept residual pushes.

## Phase 0 contract

`zerollama neurons index MODEL` opens the local weight blob in the CLI process (no serve, no scheduler lock) and writes:

```text
$OLLAMA_MODELS/atlases/<digest>.json
```

| Field | Rule |
|-------|------|
| Snapshot id | Model-layer digest for one shard; sha256 of ordered shard digests when split |
| Fingerprint | `architecture`, `block_count`, `embedding_length`, `feed_forward_length` (KV, or dense `ffn_down` channel count when KV is absent — `feed_forward_from: tensor`) |
| Dense norms | Only when `blk.{L}.ffn_down.weight` is 2D with `ne[0]` = channels and `ne[1]` = `embedding_length` |
| Experts | `ffn_down_exps` / `ffn_down_shexp` listed; no channel index |
| Vocab | `tokenizer.ggml.tokens` from a full GGUF decode (metadata-only open skips arrays) |
| MLX / no GGUF | Refused |

Weight rows are provenance `weight`, status `unexplored`.

### Catalog link

Evaluated when a snapshot is read:

- **Causal** — catalog row `blob_digest` equals the snapshot digest
- **Related** — same fingerprint with a different digest, or no digest (seed rows)

`neurons map` stamps `blob_digest` from the **serve** that answered column-norms (the blob that was measured), not from the CLI’s local models directory. The atlas does not rewrite peaks.

### Token rank

Against the stored vocab, query `q` after trim:

1. Exact token string
2. Leading space marker: ` `, `▁`, or `Ġ` plus `q`
3. Token that starts with `q` or a space marker plus `q`
4. Stop — a token that only *contains* `q` (`bowl` for `owl`) is not a hit

Cosine uses the longest token in the best non-empty rank and names that token id. Streams `token_embd` one row at a time. Bare `GET .../tokens` skips cosine when the embedding tensor is over 64MiB unless `scan=1`.

## Routes

| Method | Path | Behavior |
|--------|------|----------|
| `GET` | `/api/atlas/:model` | Digest, fingerprint, coverage, `steer`, `attn_proj`, causal/related catalog rows. **404** if no snapshot (hint: `neurons index`) |
| `GET` | `/api/atlas/:model/layers/:layer` | Block tensors, stored norms, and catalog links for that layer |
| `GET` | `/api/atlas/:model/tokens?q=&k=&scan=` | Lexical hits; optional cosine (`k` capped at 100) |
| `GET` | `/api/atlas/:model/observe` | Live observer summaries (Phase 1); optional `channels=1&layer=` |
| `GET` | `/api/atlas/:model/discover` | Spike-like channel leaderboard from those summaries (Phase 2); optional `layer=` |

GET routes read the snapshot. They do not dequant `ffn_down`.

## Phase 1 — observer

`ZEROLLAMA_NEURON_OBSERVE` defaults off. `1` rotates one dense Qwen3 / Qwen3.5 layer per step; a comma list (`9,10`) rotates inside that list. The Go engine copies at most 8 post-gate rows into the host, updates Welford + a signed log histogram per channel (prefill and decode separate), and discards the rows. Status is `warming` until 64 rows. Prefill vs decode follows the runner’s sample split (more prompt remains → prefill). Multi-sequence batches, unsupported (non-dense) models, and oversized feed-forwards drop the sample. No prompts, token ids, or position rings.

```bash
ZEROLLAMA_NEURON_OBSERVE=1 # on the serve / runner
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/observe"
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/observe?channels=1&layer=9"
```

`channels=1` requires `layer=` (full mean/var/hist for one layer only). The route proxies the loaded runner’s `GET /observe`. It does not load a model. Unloaded, flag-off, or non-dense model → **404**.

## Phase 2 — widest spike-like channels

A live leaderboard over the observer’s Welford stats. It does not name a neuron’s meaning, write the atlas JSON, or mint a catalog `switch`.

```bash
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/discover"
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/discover?layer=9"
```

Per warm layer and phase (≥64 rows): keep channels with `std > 0`, `|mean| < 0.5·std` (duty cycle), and `std ≥ 4×` the layer median std (or rank by `std` when the median is 0). Return the top 16 as `outliers`, plus `matched` and `capped`. When the median is 0, `std_ratio` is 0 (not a disguised `std`). Histogram bins only label per-channel `shape` (`quiet_tail`, `mixed`, `saturated`); they do not decide membership, and the quiet bulk of a layer cannot force every row to `saturated`. `?layer=` filters groups only; coverage still counts every layer. Prefill and decode stay separate lists. Post-gate scale changes by layer; the last prompt chunk sits in `decode`; prefill always samples the first and last row of a chunk. A full list of 16 is the top of this process’s sample, not sixteen discovered concepts.

## Phase 3 — residual-push eligibility

Map and steer already run ([neuron-steer.md](neuron-steer.md)). The atlas lists their rows as `causal` or `related`. Phase 3 adds whether this blob’s family accepts `options.neurons`:

```json
"steer": { "residual_push": true, "expert_push": false, "architecture": "qwen3" }
```

on `GET /api/atlas/:model` and `GET /api/atlas/:model/layers/:layer`. Model-level `residual_push` is true for architectures `qwen2`, `qwen3`, `qwen35`, `gemma`, `gemma2`, `gemma3`, `gemma3n`, `apertus`, `lfm3`, `ricursive`, `graniteswitch`, `falcon-h1`, `nanbeige`, `hunyuan-dense`, `hunyuan_vl`, `hrm_text`, `maion-coder`, `rwkv7`, `rwkv6`, `mamba`, `mamba2`, `dream`, `llada`, `chameleon`, `cogvlm`, `paddleocr`, `t5`, `t5encoder`, `bert`, `nomic-bert`, `jina-bert-v2`, `jina-bert-v3`, `modern-bert`, `neo-bert`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `pangu-embedded`, `kokoro`, `pockettts`, `tiny-voca`, `qwen3tts`, `eagle3`, `dflash`, `dflash-draft`, `clef`, and `laya` when `feed_forward_from` is `kv`, or when an older snapshot stored a positive `feed_forward_length` with `feed_forward_from` omitted (chat still reads the KV). Dense `llama` and `llama-embed` are true under the same feed-forward rule when no layer lists expert tensors (`ffn_gate_exps`, `ffn_down_exps`, `ffn_gate.0`, …). `feed_forward_from: tensor` stays false for those dense families. MoE families keep `residual_push` false and set `expert_push` when an expert down tensor is present (`qwen2moe`, `qwen3moe`, `qwen3vlmoe`, `qwen35moe`, `qwen3next`, expert llama, gpt-oss, `olmoe`, `phimoe`, `dbrx`, `maple`, `smallthinker`, `minimax-m2`, `minimax-01`, `mellum`, `grovemoe`, `inkling2`, `zaya1`, `llada-moe`, `rnd1`, `hunyuan-moe`, `clover_moe`, `granitemoe`, `bailingmoe`, `deepseek4`, `deepseek41`, `qwen4exp`, `kolibri1`). Mixed **gemma4** can set both: `residual_push` when dense `ffn_down` is present, `expert_push` when `ffn_down_exps` is present. Mixed **jamba**, **arctic**, **beam**, **mimo2**, and **grok** do the same. Mixed **deepseek**, **dots1**, **flint**, **ernie4_5-moe**, **afmoe**, **granite_swa**, **granitehybrid**, **bailingmoe2**, **bailingmoe3**, **cohere2moe**, **glm5-next**, **glm-dsa**, **xing4_0**, **laguna**, **k2-horizon**, **kimi-linear**, **dots3note**, **minimax-m3**, **mistral-large4**, **step35**, **hy_v3**, **hy_v4**, and **deepseek32** set `residual_push` when a dense down is present and `expert_push` when a routed or shared down is present. `qwen` / `qwen2vl` / `qwen25vl` / `qwen3vl` / `glm4` / `glmocr` / `command-r` / `exaone` / `exaone4` / `xverse` / `orion` / `chatglm` / `bloom` / `codeshell` / `jais` / `starcoder` / `mpt` / `refact` / `openelm` / `arcee` / `gptneox` / `jais2` / `plamo` / `seed_oss` / `gpt2` / `maincoder` / `spark2_5` / `plm` / `ernie4_5` / `sensenova_u1` / `rwkv6qwen2` / `arwkv7` / `minicpm3` / `muse-glimmer` / `limite` / `talkie` / `bitnet` / `plamo2` / `plamo3` / `deci` / `internlm2` / `olmo` / `olmo2` / `olmo3` / `phi2` / `phi3` / `smollm3` / `stablelm` / `cohere2` / `falcon` / `baichuan` / `starcoder2` / `mistral3` / `mllama` / `lfm2` / `nemotron` / `nemotron_h` set `residual_push` on the same dense feed-forward rule. `nemotron_h_moe` sets `expert_push` when `ffn_down_exps` or `ffn_down_shexp` is present. `lfm2moe` sets `residual_push` from dense `ffn_down` coverage and `expert_push` when `ffn_down_exps` is present. `mistral3` sets `residual_push` on the dense feed-forward rule and `expert_push` when `ffn_down_exps` is present. A shared down is not an address. `dflash` sets `residual_push` on the dense feed-forward rule and `expert_push` when `ffn_down_exps` or `ffn_down_shexp` is present. `deepseekocr` sets `residual_push` from dense `ffn_down` coverage and `expert_push` when `ffn_down_exps` or `ffn_down_shexp` is present. `glm4moe` sets `residual_push` from dense `ffn_down` coverage and `expert_push` when `ffn_down_exps` or `ffn_down_shexp` is present. `exaone-moe` sets `residual_push` from dense `ffn_down` coverage and `expert_push` when `ffn_down_exps` or `ffn_down_shexp` is present. `kimi-k3` and `kimi-k31` set `residual_push` when dense `ffn_down` coverage is present and `expert_push` only when `ffn_down_shexp` is present. On the layer route, a skipped or missing dense `ffn_down` clears `residual_push` even when the model family is eligible. The flag does not load a runner and does not mean a switch was measured.

Discover outliers stay a leaderboard with no catalog fields. A matching catalog address is coincidence; read `GET /api/atlas/:model` for causal and related rows. There is no map-from-outliers command.

## Phase 4 — projection names, not patterns

`GET /api/atlas/:model` adds `attn_proj`, computed at read from stored layer tensor names. It is true when any block kind is a projection: `attn_q`, `attn_k`, `attn_v`, `attn_output`, aliases `attn_out` / `attn_o`, or fused `attn_qkv`. RMSNorms (`attn_norm`, `attn_q_norm`) stay false. The bit is not written into the atlas JSON, so existing snapshots need no re-index. No norms, no dequant, no attention pattern. One matching name is enough; it does not mean every layer has a full Q/K/V/output set.

Attention patterns need token positions. An SAE is a second model. The serve binary has no explorer. Those stay out of the API. A MoE file can have `attn_proj` true and `steer.residual_push` false. The layer route already lists the tensor names and shapes.

## Later

1. Token associations need a separate opt-in sample (summaries have no token ids)

## Non-goals

Second database, bundled sentence-embedder, default tap on `:11434`, stored prompts or activation histories, automatic weight edits, one meaning per neuron.
