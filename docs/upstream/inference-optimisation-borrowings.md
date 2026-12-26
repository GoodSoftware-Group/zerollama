# Inference optimisation skill (procedure only)

**Why this doc:** [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT, tree `fda968e7`, 2026-11-27) is an agent skill for hill-climbing a local model server. The published speedups are EXL3 on Intel Arc and vLLM/SGLang. Zerollama does not vendor the skill, the harness, or those engines. The measurement loop fits GGUF runs we already do.

**Related:** [inference-speed-lab.md](../research/inference-speed-lab.md), [megakernel-cuda-lab.md](../research/megakernel-cuda-lab.md), [kinetic-prompt-reuse.md](../design/serving/kinetic-prompt-reuse.md), [mlx-serve-borrowings.md](mlx-serve-borrowings.md) (round-cost per context bucket).

**Last checked:** 2026-11-27 — README, `SKILL.md`, `references/ceilings.md`, `levers.md`, `methodology.md`, `gotchas.md`, `scripts/ceiling.py`. No local clone.

---

## Brought

| Piece | Where it landed | What it does |
|-------|-----------------|--------------|
| **Ceiling arithmetic** | `scripts/phase/inference_ceiling.py` | Decode tok/s = measured GB/s × accepted length × concurrency / bytes read in one step. Dense weights and the LM head are read once per step. Routed experts use the union of the rows. KV and the draft head scale with concurrency. Prefill uses MFU × measured peak FLOPs. |
| **Accept / reject rules** | [inference-speed-lab.md](../research/inference-speed-lab.md) | One change. Median of at least six samples. The candidate has to beat the control run on both sides, and no other reported metric may drop by more than about 3%. A kept config still has to pass an exact needle at about half context and at full context. |
| **Draft depth is a sweep** | same lab | Report accepted length and milliseconds per verify step. `timings.accept_by_pos` is already on llama-server. Mean accepted length is `1 + sum(accept_by_pos)`. The best depth changes with context. |

`zerollama bench` already counts `eval_count` / `eval_duration` on the done event, and it shifts the prompt each epoch so a prefix hit is not the decode sample. That matches the donor's token-counting rule. The bench command stays the decode measurement. The ceiling script answers whether that tok/s is close to the machine.

The donor's own `ceiling.py` multiplies concurrency in twice. The unit check locks the prose formula and rejects that extra factor. On their published Ornith components the 256K prefill ceiling is 680 tok/s, inside the 670–684 band they reported. Host check: `./scripts/phase/inference_ceiling_unit.sh`.

---

## Already answered here

These donor levers already have a home. The lab points at them. They are not a second implementation.

| Donor lever | Where we already stand |
|-------------|------------------------|
| CUDA graphs as the first decode win | [megakernel-cuda-lab.md](../research/megakernel-cuda-lab.md) MK-G. Graphs are the normal ggml decode path. A 2× from turning graphs on was an XPU/vLLM result. |
| Prefix cache | Kinetic prompt reuse, patches 0162–0186. A cold unique generate is the wrong score for that series. |
| Quantized KV | M4 Max Llama-3.2-3B Q4_K_M measured `q8_0` at about 0.91× f16. Sliding-window rings stay f16. The donor saw `q8_0` KV drop 45.4 → 27.0 tok/s when few layers have KV. |
| Draft sampling on device | `--spec-draft-backend-sampling` is probed from `llama-server --help` and passed when the binary advertises it. |
| Spec width remembered per context | MLX `round_cost.go` stores cost and acceptance per context bucket. |
| Looping output | MLX `loop_stop.go` ends a repeated cycle. The lab still discards a fast sample whose text is a loop. |

---

## Watch

| Signal | Action |
|--------|--------|
| **Draft-head vocabulary prune** | The donor cut the draft LM head to the frequent blocks (+14–27% there) while the target still scored the full vocabulary. There is no GGUF flag for that. Open it only when a ceiling sheet shows the draft head as a large fraction of the step. MLX already quantizes a dense draft companion to 4-bit (`quantizeDraftCompanion`); that is a dtype change, not a vocabulary prune. |
| **Verify row on the decode kernel** | The donor lost when a k-token verify went through the prefill kernel (step time grew about 3.5 ms per 1K of context). Confirm on a llama-server log before treating a long-context MTP regression as "the head is weak". |
| **`ubatch` versus stall** | Their prefill chunk of 8192 stalled other users for 7.1 s; 2048 cut that to about 2 s and cost about 4% decode. Sweep `--ubatch-size` on a lab server when a concurrent agent workload is the target. Leave the shipped default until that sweep is written down. |
| **Hybrid state slots** | On GDN / SSM models the donor's concurrency cap was the state slots, not the KV token count. A concurrency claim for those models needs N requests resident together. |

---

## Skip

| Item | Why it stays out |
|------|------------------|
| `bench.py`, `queue.sh`, `mem.sh` | The harness starts and kills whatever server it is given, and it memory-watches a container. Production listeners on 11434 and 8081 stay untouched. `zerollama bench` and `llama-bench` already count tokens. |
| EXL3, oneDNN, SYCL graphs, safetensors eager load, Xe kernel fences | Different weight format and a different runtime. On their Arc card, llama.cpp Q4_K_M was 25 tok/s beside a 91 tok/s EXL3 recipe. |
| Int8 prefill GEMM as a default | Kinetic burst-int8 stayed out because it does not change M4 decode. Revisit only when a prefill ceiling says a long prompt on the 5080 is compute-bound, and label it as a quality trade. |
| Their tok/s tables as a target | Arc iGPU, RTX 3090 EXL3, and 4× H200 vLLM numbers are not a GGUF score for the 5080, the 4090, or an M-series chip. |
