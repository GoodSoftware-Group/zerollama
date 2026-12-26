# Liquid d1 — operator notes

**Upstream engine:** [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) `python -m mlx_vlm server --decision-model` (`mlx-vlm>=0.7.11`).  
**Checkpoint:** [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) · MLX 8-bit [LiquidAI/d1-2B-MLX-8bit](https://huggingface.co/LiquidAI/d1-2B-MLX-8bit).  
**Demo we did not vendor:** [ivanfioravanti/mlx-d1-gestures](https://github.com/ivanfioravanti/mlx-d1-gestures).  
**Findings:** [d1-mlx-findings.md](d1-mlx-findings.md).

## Why this exists

d1 answers typed questions in one forward pass and generates **0 tokens**. A picture can be the whole state: a count, a span in the text, or a box. Laya, CLM, any-text, OpenJev, and GLiNER-Decide already share `POST /v1/decisions` / `/v1/systemone`. d1 joins that wire so a client that already sends `questions` can point at a hand without a second API.

**Why mlx-vlm, on a Mac:** Liquid's typed reads (number, text, date, box, boxes) ship in Transformers and in mlx-vlm `system_one`. llama.cpp's d1 readout is choice / score / noul. A GGUF box would be a new head, and this tree does not have one.

**Why the gestures repo stays upstream:** [mlx-d1-gestures](https://github.com/ivanfioravanti/mlx-d1-gestures) is a webcam page (`POST /run`), a question set stored in the browser, mactop charts, a Core AI `.aimodel`, and an iOS sample. The page is a client. The export is macOS 27 and one 640×360 shape. Vendoring either would fork the decisions clients we already have.

**Why `calibrated` is false:** d1 ships `calibration.json`, and mlx-vlm's own card matches Transformers on the published examples. We have not run an in-repo holdout or ECE gate. The flag stays false until that gate exists, same rule as GLiNER-Decide and OpenJev before DG8. Gate a choice on `probabilities`, a yes/no on `noul`, a box on `found`.

**Why the alias `d1` is not the checkpoint id:** mlx-vlm treats `model` as a Hugging Face id or a path, and uses `--decision-model` when `model` is omitted. Forwarding `"d1"` looks up a repo named `d1`. Aliases and modality tags stay on the preloaded checkpoint. A request whose `model` contains `/` (for example `LiquidAI/d1-2B-MLX-8bit`) is forwarded.

**Why one image for a box:** the engine reads a box from exactly one picture. Zero pictures and two pictures both fail inside mlx-vlm. Go returns that as 400 before the sidecar. The frame is a pose. A wave or a nod needs a clip, which this sidecar does not accept.

**Why 8-bit:** mlx-vlm's parity notes keep the card answers at 8-bit. 4-bit moves probabilities by up to about 0.25 and flips close estimates and scores. The lab default is `LiquidAI/d1-2B-MLX-8bit`.

Choice, score, and noul come back in the Jev shape (`choice`, `noul`, `score`, `probabilities`). mlx-vlm's HTTP helper rewrites those to `bool` / `value` / `metadata`; Go maps them back. Number, text, date, box, boxes, and a multi-label choice stay in d1's own shape. WHYs for each of those: [d1-mlx-findings.md](d1-mlx-findings.md).

## Question types

| Type | Extra fields | Answer |
|------|----------------|--------|
| `noul` (`bool` is accepted and returned as `noul`) | optional criteria | `noul` = P(yes), `confidence` |
| `choice` | `criteria` object or list of labels (≥2) | `choice`, `probabilities`, `confidence` |
| `choice` + `"multiple": true` | same criteria | `choices`, `probabilities` (each option's P(yes)) |
| `score` | `criteria` list, 2–10 levels, lowest first | `score`, `legend`, `probabilities` |
| `number` | optional `"range": [low, high]`, `"step"` | with a range: `number` (median), `interval` [p10, p90]. Without a range: a value read from the text state |
| `text`, `date` | optional `unit` | the value, `span`, `found` |
| `box` | instructions | `box` `{top, bottom, left, right}` as fractions of the picture, `found`, `confidence`. `box` is null when `found` is under 0.5 |
| `boxes` | optional `"max"` 1–16 | `boxes`, `count` |

A `box` or `boxes` question needs **exactly one** image. `state` may be `null` when images are the whole state. **Why null is allowed only here:** other deciders pack a text state and 400 when it is missing. A picture-only d1 request has nothing to pack.

The gestures page asks four questions (hand choice, face choice, hand box, face box) and draws a box when `found` is at least 70%. d1 itself clears a box when `found` is under 0.5. **Why we do not bake in 70%:** that cut is the page's, for a mirrored video. Policy stays with the client. Send the questions on each request. **Why there is no sticky question set:** the demo's `POST /questions` remembers a set in one process. Every other decider takes the questions on the request, so a second client cannot observe a set it did not send.

## Ensure + serve (Mac lab)

Apple Silicon. Never `:11434` / `:8081` / `:8080`.

```bash
# mlx-vlm>=0.7.11 on this Mac, then:
./scripts/serve/serve_d1_lab.sh
```

| Var | Role |
|-----|------|
| `ZEROLLAMA_D1_URL` | Go → mlx-vlm base (lab default `http://127.0.0.1:18099`) |
| `D1_MODEL` | HF id (default `LiquidAI/d1-2B-MLX-8bit`) |
| `D1_PYTHON` | Interpreter that can `import mlx_vlm` |
| `D1_PORT` | Sidecar port (default `18099`) |
| `ZEROLLAMA_D1_HOST` | Go lab listen (default `127.0.0.1:11441`) |

First start downloads about 2.2 GB and compiles Metal kernels. The Go client waits up to 10 minutes for that cold start. **Why 10 minutes:** the CLM/Laya sidecar client is 120s and would report a false failure while the weights are still downloading.

Routing: `modality_backends.decisions=d1`, or a name `d1`, `d1:tag`, `d1-*`, `liquidai/d1*`. **Why those names and not a bare `d1` prefix:** `d3` and `d10` are other families.

`model: auto` does not invent a d1 sidecar. **Why:** the router only sees local tags. A box or a number filters to a tag whose name matches d1 or whose `modality_backends.decisions` is `d1`. A picture that is only choice / noul / score can still land on Clef, because that path is allowed to say it is calibrated and d1 is not. Call `model: d1` when the sidecar is the decider you want.

## Example

```bash
ZEROLLAMA_D1_URL=http://127.0.0.1:18099 OLLAMA_HOST=127.0.0.1:11441 ./zerollama serve

curl -s http://127.0.0.1:11441/v1/decisions -H 'content-type: application/json' -d '{
  "model": "d1",
  "state": null,
  "images": ["<base64 jpeg>"],
  "questions": {
    "hand": {
      "type": "choice",
      "instructions": "What gesture is the person making with their hand?",
      "criteria": {
        "thumbs_up": "A fist with the thumb pointing up",
        "none": "No hand gesture, or no hand visible"
      }
    },
    "hand_box": {"type": "box", "instructions": "Where is the hand making the gesture?"}
  }
}'
```

`output_tokens` is 0. Gate a box on `found`, and a choice on `probabilities`.

**PVE:** run inside CT 1564 only if that CT is the Mac — this path is Apple Silicon. Do not bind it on the hypervisor.
