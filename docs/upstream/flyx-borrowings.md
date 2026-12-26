# Flyx borrowings (policy only)

**Why this doc:** [enwove/flyx](https://github.com/enwove/flyx) **v0.2.1** (2026-11-26, Apache-2.0) is a from-scratch C++/CUDA engine for Qwen3 / 3.5 / 3.8, Inkling-2-Mini, and Llama loaded from `.flyx`. Its speculative path (MTP, DFlash2, a Markov DSpark, DSpine) and its StrataFlux KV sketch are CUDA kernels tied to that engine. Zerollama does **not** vendor the engine, the kernels, or the snapshot store. Three policies fit stacks we already run.

**Related:** [flare-borrowings.md](flare-borrowings.md) (FL1), [gpu-profiles-l3.md](../design/serving/gpu-profiles-l3.md), [mlx-agent-prompts.md](../design/apple/mlx-agent-prompts.md), [deepinfer-ladder.md](deepinfer-ladder.md) (DI2 — a different DSpark), [siblings.md](siblings.md).

**Last checked:** 2026-11-27 — v0.2.1 README, architecture, prior-art, and tree-verification. No local clone required.

---

## Brought

| Policy | Where it landed | What it does |
|--------|-----------------|--------------|
| **Turn-boundary checkpoints** | `runtime/runtime/kv/turn_boundary.py`, SWA store mask | Sliding-window and hybrid models keep the prompt end and the blocks that hold the last two message ends. `options.zerollama.turn_ends` wins. Otherwise the mask scans chat-end markers and drops any BPE prefix that is not `full_ids[:n]`. Standard models still store every block. A shared prefix already lives in the hash-addressed block pool, so there is no second sibling-eviction pass. Flyx's 256-byte sibling test is `SIBLING_PREFIX_TOKENS = 64`. |
| **Seeded speculative identity** | MLX `CoupledGumbel`; llama.cpp patch **0266** | A fixed seed has to emit the same tokens as plain decode. MLX draws Gumbel-max noise keyed by `(seed, position, token)` and accepts on equality, so the draft and the target share the noise. Temperature 0 stays on the existing greedy equality path. An unseeded temperature stays on rejection sampling. On llama.cpp, a seed other than `LLAMA_DEFAULT_SEED` skips rejection and uses sample-and-match, which emits the target's own samples in order. The C++ draft is not coupled, so the accept rate can drop. An unset seed stays on rejection. |
| **KV tier plan** | `runtime/runtime/kv/kv_tier.py` `plan_kv_tier` | FP16 KV when at least 32 GiB remains after weights, otherwise FP8 (half the FP16 bytes per token). `strata` is true only when positions spill to host RAM. Nothing in admission reads the plan. The 2-bit Walsh–Hadamard sketch and the refine kernels stay in Flyx. Needle-in-a-haystack is not the quality bar. |

---

## Watch

| Signal | Action |
|--------|--------|
| **Inkling-2** (`inkling2_loop`) | Wait. No loop port until a GGUF or llama.cpp graph exists. |
| **Markov DSpark / DSpine** | Wait for a llama.cpp pin. This is Thinking Machines' block drafter. It is not DeepInfer's confidence-scheduled MTP ([DI2](deepinfer-ladder.md)). |
| **Hybrid tree verification past 2 tokens** | Contract only. Flyx's own cost model says chains win on 27B. |

Self-reported Flyx benches are short greedy runs (128–384 tokens). They are not a serve target.

---

## Skip

| Item | Why it stays out |
|------|------------------|
| CUDA engine, kernels, VMM KV, per-GPU bit-identical tables | Product path is GGUF + llama.cpp / MLX |
| SnapshotStore of KV + GDN | L3 already resumes prefix KV; a second disk format does not |
| Dashboard, one-click Claude/Codex, `.flyx` loader, DV canvas, V-LoRA | Not the serve wire |
| NVFP4 W4A4 TMA (basalt / Infernix) | Kernel family we do not ship |
