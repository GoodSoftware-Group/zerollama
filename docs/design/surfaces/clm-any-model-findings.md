# Any-text-model Decider — findings & learnings

**Audience:** anyone extending `POST /v1/decisions` for plain chat GGUFs, `zerollama decisions compile`, or the CLM heads path.  
**Related:** [clm.md](clm.md) · [laya-llama-cpp-findings.md](laya-llama-cpp-findings.md) · skill `typed-decisions` · ROADMAP typed-decisions **CLM6**.  
**Status:** Shipped Nov 2026 (raw cosine + closed-set compile). Audit fixes same day (holdout gate, L2 grad, cache mtime, draft-off, MXFP4 refuse).

---

## Why this doc exists

Operators asked: pass any text model, build what decisions need, use `/v1/decisions`. The naive answers (reuse chat runner embeddings, train InfoNCE like CLM-8B on a few hundred rows, stack Laya’s decision Transformer on Qwen) are wrong in different ways. These findings record **why** the shipped path looks like last-token + optional narrow head.

---

## Finding 1 — A chat GGUF is not an embedder until you say so

**What:** Causal chat GGUFs have no `pooling_type`. llama-server then defaults pooling to `none`, and `/v1/embeddings` rejects that. Calling `Embedding()` on the ordinary chat runner does not yield one vector per string.

**Why that fails:** CLM-style scoring needs one last-token vector per state and per candidate. Pooling `none` is per-token states for Clef/score fields, not a Decider.

**Learning:** Decisions and compile mark `WithDecisionsEmbedLoad` → `ForceEmbeddingLastPool` → `--embeddings --pooling last` + `embd_normalize=-1`, then L2 in Go. Chat of the same tag is a **different** runner (scheduler reloads on `decisionsEmbed` mismatch).

**Non-goal:** Turning `--embeddings` on for every chat load.

---

## Finding 2 — Scale 100 on raw chat vectors is fake confidence

**What:** CLM’s served `clm-raw` uses scale 100 (clamped `exp(logit_scale)`). Chat last-token cosines already sit close together.

**Why that fails:** Multiplying near-ties by 100 turns a soft ranking into a peaky softmax that looks calibrated and is not.

**Learning:** Raw any-model path uses **scale 1**. A compiled head may learn its own scale (init 0 → scale 1, clamp 100), the way CLM does after training. The released CLM-8B head keeps its own scale on the Qwen3-8B path only.

---

## Finding 3 — Closed-set CE, not 60M InfoNCE, for a few thousand labels

**What:** Published CLM pretrains dual heads with bidirectional in-batch InfoNCE on ~60M pairs, then hard negatives, then agent traces. Their scaling law puts useful head size near ~310 tokens per parameter. The released tower is ~18.9M params on 4096-d Qwen3-8B.

**Why that fails on a ticket file:** A few hundred labeled decisions do not justify that tower. In-batch negatives are other *rows*, not the other *criteria on this question*. The endpoint asks closed-set softmax over the candidates you sent.

**Learning:** Compile packs each line with `clmStateText` / `clmCandidates` (same as serve). Loss is cross-entropy over that question’s own options. Default head is hidden→128→128, act none, LN off. Keep the GGUF only when **holdout** top-1 beats raw cosine. Fewer than two examples → stay on raw.

**Non-goal:** Replaying the 60M recipe, or stacking Laya’s decision Transformer on an arbitrary backbone.

---

## Finding 4 — Holdout must be real, or you keep an overfit head

**What:** Early compile scored an empty holdout by falling back to the training set. A head that memorized the file beat “holdout” raw cosine and was saved.

**Why that fails:** The gate’s job is generalization on later questions of the same shape, not train accuracy.

**Learning:** Require ≥1 train and ≥1 holdout. Never use train rows for the keep decision. Message and metrics always refer to the holdout set.

---

## Finding 5 — L2-normalize backprop needs `1/‖pre‖`

**What:** Forward does `z = pre / ‖pre‖`. First backprop only applied `(I − zzᵀ)` and dropped the `1/‖pre‖` factor. Chat last-token `‖pre‖` is large; LR 0.05 then blew up weights, so the gate usually refused the head.

**Why that matters:** A refused head looks like “compile does nothing” when the bug is the trainer.

**Learning:** `dz/d(pre) = (I − zzᵀ) / ‖pre‖`. Default LR 0.01. Cache `preNorm` alongside the unit vector.

---

## Finding 6 — Heads cache must track mtime

**What:** `LoadCLMHeads` cached by path only. Recompile wrote the same path; serve kept old weights until restart.

**Why that fails:** Operators expect `decisions compile` then `/v1/decisions` to use the new file.

**Learning:** Cache entry = `{heads, mtime}`. `WriteCLMHeadsGGUF` calls `InvalidateCLMHeads`. Next load rereads disk.

---

## Finding 7 — Draft/MTP and MXFP4 break the embed geometry

**What:** Decisions embed reused `llamaServerConfigForModel`, which can attach a draft model / MTP. Ollama-raw MXFP4 (GGUF type 4) falls through to the ggml runner when llama-server cannot remap it.

**Why that fails:** Embeddings do not use draft. A ggml `/embedding` path is not last-token + raw vectors matching compile. Train and serve then disagree.

**Learning:** On `ForceEmbeddingLastPool`, clear `DraftModelPath` / `SpecType` / `EnableMTP`. If type-4 MXFP4, **error** — do not silently fall back to ggml.

---

## Finding 8 — Compile is not a LoRA; prompt ≠ embed rank

**What:** Users ask whether compiling Gemma 4 matches a text prompt to Gemma 4.

**Why they diverge:** Prompt = chat template + decoder. Decider = last-token vectors + cosine (or head). They agree on near wording matches. They diverge on negation, instruction-following, and options that are not the nearest sentence.

**Learning:** Document prompt agreement honestly. To pull the head toward the prompt, train on labels the prompted model produced, on the same criteria the endpoint will see. Chat weights stay frozen; the head file is `backend_paths.decisions_heads` only.

---

## Operator checklist

```bash
# Lab serve (never :11434 / :8081 from agents)
OLLAMA_HOST=127.0.0.1:11435 ./zerollama serve

# Immediate path — any text GGUF tag
curl -s http://127.0.0.1:11435/v1/decisions -H 'content-type: application/json' -d '{
  "model": "qwen2.5:1.5b",
  "state": "Customer charged twice",
  "questions": {"dept": {"type":"choice","instructions":"Which team?",
    "criteria":{"billing":"Charges and refunds","technical":"Bugs"}}}
}'

# Compile only when you have ≥2 labeled decisions
zerollama decisions compile qwen2.5:1.5b --data decisions.jsonl
```

If compile prints “kept raw cosine”, that is often the correct outcome — not a silent failure.
