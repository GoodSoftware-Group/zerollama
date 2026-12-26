# Inference speed lab

**Why this lab:** A faster tok/s number is easy to invent. [inference-optimisation-borrowings.md](../upstream/inference-optimisation-borrowings.md) is the measurement loop from [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill): write the bandwidth ceiling first, change one thing, and keep the change only when it beats the control on both sides.

**Status:** procedure and ceiling arithmetic are in tree. No 5080, 4090, or M-series sheet has been filled in yet. The Ornith rows in `scripts/phase/inference_ceiling_ornith.json` check the arithmetic. They are an Arc EXL3 example, not a score for this stack.

CUDA-graph on versus off stays in [megakernel-cuda-lab.md](megakernel-cuda-lab.md). This lab does not start a second graph experiment.

---

## Safety

- A hill-climb that restarts a server binds **127.0.0.1:18082** (`llama-server`) or **127.0.0.1:11435** (`OLLAMA_HOST`). Never **11434**, **8080**, **8081**, or **2083**.
- `llama-bench` does not listen. Prefer it when the question is plain decode or prefill and speculative timings are not required.
- `zerollama bench` against a server the operator already started is a read. It does not restart that server and it does not sweep draft depth.
- On a one-GPU host, production may already occupy the card. `nvidia-smi` first. If the only GPU is busy, stop and ask. Do not kill the listener.
- Leave the power profile alone. If the machine is on battery, void the run.
- Stop a lab server by its PID after requests drain. Do not `pkill` a pattern.

---

## 1. Ceiling

Bytes come from the GGUF tensor sizes (load log model size, or a dump of tensor bytes). Dense models can put the whole file in `dense_gb` and set `lm_head_gb` to 0 until the head is split out. Split the head when the vocabulary is large: on the donor's 248k-vocab model the head was about a quarter of the short-context bytes. MoE models set `experts_gb` to the routed-expert tensors only, plus `top_k` and `n_experts`. `bandwidth_gbs` is a measured device copy. The 5080 and 4090 copy procedure is MK-B in the megakernel lab. A brochure GB/s (960, 1008) is not an input.

```bash
python3 scripts/phase/inference_ceiling.py path/to/model.json
./scripts/phase/inference_ceiling_unit.sh   # arithmetic only, no GPU
```

Read the printed tok/s as a ceiling, then as a percentage of that ceiling once a real run exists. If the ask is above the ceiling, say so before changing flags.

KV bytes per token are `n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem`, plus the draft layer's own KV when a draft is loaded. Hybrid models add `recurrent_state_gb` (the script counts a read and a write).

---

## 2. One change, two controls

Run-to-run noise is about ±5–10%. An hour of drift can be larger than the effect under test.

1. Pick one flag or one kernel change. Write the previous config down.
2. Take at least six decode samples. Use the median.
3. Order them control, candidate, control. Same prompt panel, same temperature, same seed.
4. Keep the candidate when its median beats both neighboring controls on the target metric, and no other reported metric drops by more than about 3%.
5. Repeat a result that won once and looks larger than the noise.
6. Write the failures down next to the wins. Three levers in a row that land inside the noise is a plateau: record the best number, the ceiling, and what the gap is.

`zerollama bench` already shifts the prompt each epoch so a prefix hit is not the timed decode. A prefill number uses a cold prompt: `prompt_eval_count` minus `cached_prompt_tokens`, divided by `prompt_eval_duration`. Report a cache-hit prefill on its own line.

Count tokens from server usage (`eval_count`, llama-server `predicted_n`). Stream chunks under-count speculative decode, because one chunk can hold several accepted tokens.

Discard a sample whose output is a repeated loop, whose request failed, or whose GPU sat idle. A very high tok/s with that shape is a broken run.

---

## 3. Draft depth

Do this on a lab `llama-server` (`127.0.0.1:18082`). Depth is `--spec-draft-n-max`. Depth 0 is the same model with speculative decode off.

Sweep depths 0, 1, 2, and 3 at a short context and again at the longest context that fits. Code prompts and prose prompts are separate panels. Acceptance moves with the text.

From the response `timings` object:

| Field | Use |
|-------|-----|
| `predicted_n`, `predicted_ms`, `predicted_per_second` | Decode tok/s. Median across the six samples. |
| `draft_n`, `draft_n_accepted`, `accept_rate` | Draft tokens offered and kept. |
| `accept_by_pos` | Per-depth accept fraction. Kind is `verified`. |

Mean accepted length is `1 + sum(accept_by_pos)`. Milliseconds per verify step is `predicted_ms × mean_accepted_length / predicted_n`. Tok/s is that length divided by the step time. A deeper draft that accepts more and loses tok/s is a more expensive step. Keep the depth that wins the interleaved test, not the depth with the highest accept rate.

On MLX, a depth that survives this sweep is the kind of width `round_cost.go` already stores per context bucket. This lab does not add a second file for it.

Record whether the lab process argv contains `--spec-draft-backend-sampling`. The flag is added only when that binary's `--help` lists it.

The donor's M4 note was 6.35 tok/s with speculative decode off and 3.25 tok/s with three MTP drafts, on a bandwidth-poor chip. Treat that as a reason to run the sweep. It is not a measurement of an M4 Max.

---

## 4. Before calling a config best

- Temperature 0. Plant three short exact strings, one near the middle of the prompt and one near the end. The reply has to contain each string. A faster config that misses is rejected.
- If the KV pool is sized for N users, run N full-length requests together and require each needle back.
- A change that claims to be lossless still has to match greedy output against the control, or the logit pair at the first divergence has to be a tie.
- Pinned weights, the engine commit, and the command line go in the same note as the numbers. A gate run (thinking on, first 30 seconds) and a hill-climb median (thinking off) stay in separate columns.

---

## 5. Levers that already have an answer

| Idea | What to do |
|------|------------|
| Turn CUDA graphs on for a 2× | Run MK-G. If graphs-off is within about 5% of graphs-on, stop. |
| Prefix cache | Kinetic prompt reuse. Score a repeated prefix, not a cold `zerollama bench`. |
| `q8_0` KV to save memory | M4 Max already measured about 0.91× f16 on Llama-3.2-3B Q4_K_M. Few-KV-layer models can lose more. Leave the shipped default. |
| Persist a JIT cache | llama.cpp does not have a Triton compile cache. Skip. |
| Int8 prefill GEMM | Only after the prefill ceiling says the long prompt is compute-bound. Label the quality trade. M4 decode is the wrong target for that kernel. |
| Draft-head vocabulary prune | No GGUF flag. Open only when the ceiling sheet shows the draft head as a large share of the step. |

`--ubatch-size` is an open sweep for a concurrent workload: smaller chunks shorten the stall other requests see, and they can cost a little prefill throughput. Record both numbers. Do not change the shipped default from an unread sweep.

For a GDN or SSM hybrid, state how many requests were actually resident. The KV token capacity is the wrong concurrency cap when the state slots fill first.
