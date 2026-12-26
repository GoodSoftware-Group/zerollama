# TTF borrowings (ternary update only)

**Why this doc:** [oguzeldereli/ttf-home](https://github.com/oguzeldereli/ttf-home) is a home runtime for ternary language and speech models. The part that changes training is [ttf-ternary](https://github.com/oguzeldereli/ttf-ternary) (DOI [10.5281/zenodo.23394608](https://doi.org/10.5281/zenodo.23394608)): weights stay in {-1, 0, +1}, and a low-rank accumulator replaces the fp32 master and its Adam state. Both repositories are PolyForm Noncommercial 1.0.0. Zerollama does **not** vendor the trainer, the llama.cpp patches, the `.ttf` runtime, or the kernels.

**Related:** [ttf-ternary.md](../design/training/ttf-ternary.md), [prism-ternary.md](../design/serving/prism-ternary.md), [distill-and-train](../../skills/distill-and-train/SKILL.md).

**Last checked:** 2026-11-27 — ttf-home README, ttf-ternary README, and `docs/FORMULAS.md` (the current `--mode ttf` rule). No local clone.

---

## Brought

| Piece | Where it landed | What it does |
|--------|-----------------|--------------|
| **Threshold-flip update** | `scripts/qat/ttf_update.py` | Factored second moment, no momentum, one subspace step of a leaky rank-r accumulator, fire one trit level at theta, spend that threshold from the accumulator. Trits are the weight. There is no `[N, K]` master parameter. |
| **Batch step** | `ttf_step_from_batch` | `moments="exact"` tiles `dL/dT` and matches the dense step. `moments="sketch"` estimates the mean squares with a width-256 Gaussian sketch and applies the products as GEMMs on the activations. Layers past 1024² take the sketch. Autograd does not allocate the weight gradient. |
| **Toy score against STE** | `scripts/qat/compare_ttf_ste.py` | Same ±1 teacher and the same initial signs. Reports validation loss, sign match, and bytes per weight for TTF and for `ternary_ste.TernaryLinear`. |
| **Float affine and adapter** | `TTFLinear(scales=True, adapter_rank=R)` | Column scale, input center, row scale, and `β = 1/sqrt(K ρ)` around the trits. Optional `x B A^T` on the raw input. Adam owns those floats. Off unless requested. |
| **Next-token score** | `compare_ttf_ste.py --next-token` | Same counting-sequence tokens, shared embedding and head. Reports NLL for a TTF hidden and an STE hidden. |
| **Packed checkpoint** | `pack_trits`, `round_fp12`, `store="fp12"` | Five trits per byte. U and V round to 12-bit floats (sign, 5 exponent, 6 mantissa). A 1024×4096 rank-512 checkpoint is 1.14 bytes/weight. The step still runs on the int8 working copy. |
| **Local recovery** | `scripts/qat/recover_ttf_ste.py` | Body linears of a causal LM, same tokens, TTF against `TernaryLinear`. Pythia-410M / WikiText-2, 20 steps: held-out NLL 10.168→8.843 (TTF, 415,387 flips) and 10.016→8.693 (STE). |

The dense step is the rule, checked on small layers. The sketch denominator is `s_i * t_j` (scales clamped off zero). The dense and exact paths use `s_i * t_j + eps`. The working set counts int8 trits. `stored_bytes("fp12")` is the packed checkpoint.

CPU smoke, 32×32, rank 4, theta 16, 1000 steps (2026-11-27):

| seed | TTF loss | TTF match | STE loss | STE match | TTF bytes/weight | STE bytes/weight |
|------|----------|-----------|----------|-----------|------------------|------------------|
| 0 | 67.32 → 0.037 | 0.482 → 0.999 | 66.43 → 0.0001 | 0.482 → 1.000 | 2.25 | 12.00 |
| 1 | 58.99 → 0.050 | 0.535 → 0.998 | 57.94 → 0.0001 | 0.535 → 1.000 | 2.25 | 12.00 |

STE's 12 bytes are the fp32 shadow plus two Adam moments. The paper's 16-byte master figure also counts the gradient buffer. On this shape the int8 trit is 1 of the 2.25 working-set bytes. A 1024×4096 layer at rank 512 stores 1.14 bytes/weight in the fp12 checkpoint (0.20 packed trits, 0.94 of 12-bit accumulator factors, fp32 second moment). The working set of that layer is 3.50 bytes/weight. A 1×4 layer at theta 2 recovers the teacher trits in 40 steps, including `store="fp12"` (`test_ttf_update.py`).

`--next-token --steps 60 --theta 2` on a vocab-16 counting sequence (width 16, same tokens, shared embedding and head): NLL starts at `ln(16)` = 2.773 and ends under 0.001 for both students (seed 0: TTF 0.00023 with 266 flips, STE 0.000007). The sequence is deterministic, so this checks the harness, not a language model.

---

## Watch

| Signal | Action |
|--------|--------|
| **0.8B Qwen3.5 recovery** | The comparison that matters. Same tokens as a straight-through run, next-token loss in our runtime. Not started. |
| **TQ1_P and K padding** | 160 trits in 32 bytes, K padded to that tile, side tensors fused into the matvec. CUDA bandwidth lab on the 5080 after the recovery loss is real. Their kernels were timed on Ada and Ampere. |
| **Device-side greedy** | Argmax stays on the GPU; sampling copies back only the top 256. Measure whether our pin still ships full logits before writing a kernel. |
| **Fitted context on the wire** | llama.cpp can shrink a 262k model to the slot that fits and leave the client holding the trained length. Check `/api/show` against the live slot before changing the API. |
| **VoxCPM2 pack** | Ternary LM, Q8 diffusion transformer, Q8 VAE in a side file, reference clip with no transcript. Serve through the speech path we have if we take the model. |

---

## Skip

| Item | Why it stays out |
|------|------------------|
| `.ttf` graph runtime, second llama.cpp build, chat page | One `llama-server`. Metal already runs `TQ2_0`; their Metal and Vulkan builds fall back to the CPU for ternary matmul. |
| Upstream source, patches, Triton kernels | PolyForm Noncommercial. Reimplement from the paper. |
| From-scratch size table (15M–670M) | Not a serve target. |
| Replacing Prism `Q2_g64` | Different recipe. Their converted 27B holds GSM8K on the first 200 problems and spends TriviaQA. |
