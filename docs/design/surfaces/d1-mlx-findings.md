# Liquid d1 — findings (WHYs)

Lab notes for the Mac d1 sidecar. The gestures demo is the occasion; mlx-vlm is the engine.

## Finding 1 — The demo is not the product

**What:** [mlx-d1-gestures](https://github.com/ivanfioravanti/mlx-d1-gestures) is a webcam page (`POST /run`), a sticky question set, mactop charts, a Core AI GPU/ANE export, and an iOS sample.

**Why:** Zerollama already has `POST /v1/decisions`. A second frame API, and a macOS 27 fixed-shape `.aimodel`, would fork clients.

**Learning:** Proxy mlx-vlm's `/v1/decisions`. Leave the page, the Swift worker, and the iOS app upstream. The hand/face question set is an example in the operator doc, sent per request.

## Finding 2 — mlx-vlm's HTTP answers are not the Jev wire

**What:** `model.system_one` returns `{type:noul, noul}` and `{type:choice, choice, probabilities, confidence}`. The HTTP `predict()` path rewrites those to `{type:bool, value, probability}` and `{type:choice, value, metadata.confidence}`. Number, box, boxes, text, date, and multi-label choice stay in the system_one shape.

**Why:** Blind passthrough would make every existing decisions client miss `noul` / `choice` / `score`.

**Learning:** Go maps bool/value/metadata back onto the Jev fields. Typed reads pass through. `calibrated` is false until we run a fixture gate. Liquid's `calibration.json` is the model's table, not that gate.

## Finding 3 — Do not forward the alias `d1` as the checkpoint

**What:** mlx-vlm treats `model` as a Hugging Face id or a local path. A missing `model` uses `--decision-model`.

**Why:** Sending `"model": "d1"` makes the sidecar look up a repo named `d1` and 400.

**Learning:** Forward `model` only when it contains `/` or is a filesystem path. `d1`, `d1:latest`, and a modality tag stay on the preloaded checkpoint.

## Finding 4 — Boxes are one still picture

**What:** A `box` or `boxes` question errors unless the request has exactly one image. The model looks at one frame. `found` under 0.5 clears the box.

**Why:** The gestures page can look like it tracks a wave. It does not. Motion needs a clip, which this sidecar does not accept yet.

**Learning:** Document the still-frame limit. Do not add a webcam loop in Go.

## Finding 5 — 8-bit, not 4-bit, and not Core AI

**What:** mlx-vlm's own parity notes: 8-bit keeps the card answers; 4-bit moves probabilities by up to ~0.25 and flips close estimates. Core AI on an M5 Max is a separate export (fp16, one 640×360 shape, ANE slower and cooler).

**Why:** Shipping the export would pin macOS 27 and a 16-answer-slot pad. 4-bit would look calibrated and be wrong on ties.

**Learning:** Default `LiquidAI/d1-2B-MLX-8bit`. Core AI stays a link in the findings, not a backend.

## Finding 6 — A d1 score starts at two levels

**What:** Jev validation allows a score with one level. d1's checker wants 2 to 10, lowest first.

**Why:** mlx-vlm `predict()` rejects a score under two criteria. Applying that floor to Laya would 400 requests that pack today.

**Learning:** The floor runs only on the d1 path (`validateD1Question`). `ValidateDecisionBatch` is unchanged.

## Finding 7 — `apiDecisionsToLLM` cannot see a box

**What:** That converter accepts `choice`, `score`, and `noul`, and it runs while the body is parsed, before the model tag is loaded.

**Why:** A box would 400 as "type must be choice|score|noul" and never reach the proxy. The Laya packer would then try to embed a type it has no row for.

**Learning:** d1 names, and any question that needs d1, skip that converter. `call.LLM` stays empty on that path. A box sent as `model: laya` is 400 ("need a d1 decider") before "model not found", because the type is the mistake.

## Finding 8 — Image bytes are not a path

**What:** `ImageData` is raw bytes. JSON sends them as base64. mlx-vlm `load_image` accepts a URL, a filesystem path, or a `data:image/` URI.

**Why:** The base64 string is not a path. Opening it as a file 400s inside the sidecar with a message about a missing file.

**Learning:** The proxy rewrites each image to `data:image/<sniffed>;base64,...`. Unknown magic still uses `image/jpeg` so the prefix matches; Pillow then sniffs the bytes.

## Finding 9 — `model: auto` will not find the sidecar by URL alone

**What:** `ZEROLLAMA_D1_URL` routes a request whose model name is `d1` (or a tag with `modality_backends.decisions=d1`). The auto-router inventories local tags.

**Why:** A URL is not a candidate. Preferring d1 for every picture would also put calibrated Clef work on a backend whose `calibrated` flag is false.

**Learning:** A box, number, text, date, multi-label choice, `range`, `step`, `max`, or `unit` filters the inventory to a d1 tag. A picture that is only choice / score / noul may still select Clef. Call `model: d1` to hit the sidecar. d1 gets no calibrated bonus.

## Finding 10 — The cold start is the long part

**What:** The first mlx-vlm start downloads about 2.2 GB and compiles Metal kernels. Steady decisions on an M5 Max are on the order of 60–70 ms in the gestures notes, and `output_tokens` is 0.

**Why:** The shared decisions HTTP client is 120s, which is enough for a warm CLM or Laya sidecar and short for a first d1 pull.

**Learning:** The d1 client waits 10 minutes. Lab ports are `:18099` (mlx-vlm) and `:11441` (Go). Production `:11434` / `:8081` / `:8080` stay untouched. Linux has no mlx-vlm path; the lab script exits there.
