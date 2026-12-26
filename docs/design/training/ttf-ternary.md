# TTF ternary update

Train {-1, 0, +1} weights without an fp32 master. The optimizer state is a rank-r accumulator and a factored second moment. This sits beside the straight-through modules in `scripts/qat/ternary_ste.py`. It is not a `/api/train` job kind.

Upstream write-up: [ttf-ternary](https://github.com/oguzeldereli/ttf-ternary), DOI [10.5281/zenodo.23394608](https://doi.org/10.5281/zenodo.23394608). License there is PolyForm Noncommercial. The code here is a clean-room step of the published rule. Borrow map: [ttf-borrowings.md](../../upstream/ttf-borrowings.md).

## The step

Per layer, from `dL/dT`:

1. Row and column EMAs of the squared gradient, bias-corrected. `v_ij = R_i * C_j / mean(R)`.
2. Step `u = -rho * g / (sqrt(v) + eps)`. No momentum. `rho = theta0 / theta(t)` when a schedule is on; the firing bar stays at `theta0`.
3. Leak the accumulator by `1 - 1/tau`, then one subspace iteration so `A ≈ U V^T` stays rank r.
4. Where `|A| >= theta` and the trit can move, add `sign(A)`. Then `U <- U - theta * (D V)`.

`TTFLinear` has no parameter of shape `[out, in]`. Backward keeps the activations and `grad_out`. It does not allocate a weight gradient.

- Up to 1024², `apply_update` rebuilds `dL/dT` and takes the dense step.
- Above that, and for `moments="sketch"`, a Gaussian sketch (width 256) estimates the row and column mean squares, and the accumulator products are GEMMs against `x` and `grad_out`. The denominator on that path is `s_i * t_j` with the scales clamped off zero.
- `moments="exact"` tiles the same product the dense step uses (`s_i * t_j + eps`) and matches its trits. That is the check that the rewrite is the same rule.

`ttf_step` still raises past 1024². A 1025×1025 layer takes one sketched step in `test_wide_layer_uses_the_sketch_and_stays_ternary`.

`scales=True` adds the float affine from the published layer: column scale and a center on the input, row scale and `β = 1/sqrt(K ρ)` on the output, bias after that. `adapter_rank` adds `x B A^T` on the raw input. Those tensors are ordinary Adam parameters. Trits stay out of the optimizer. Both are off unless asked for, so the matrix fit below is still the bare trit rule.

`store="fp12"` writes the checkpoint the published width describes. Trits pack base-3, five per byte (`3**5 = 243`). U and V round to 1 sign, 5 exponent bits, and 6 mantissa bits. The factored second moment stays fp32. The matmul and the step still use the int8 working copy, then the factors snap back onto that grid. Default `store="fp32"` leaves the step bitwise as before. This codec is not a reader for an upstream checkpoint.

## What a run shows

```bash
python3 scripts/qat/compare_ttf_ste.py
python3 scripts/qat/compare_ttf_ste.py --next-token --steps 60 --theta 2
python3 -m pytest scripts/qat/test_ttf_update.py -q
```

`compare_ttf_ste.py` fits a fixed ±1 matrix. Both students start from the same wrong signs. Default is 32×32, rank 4, theta 16, 1000 steps.

| seed | TTF loss | TTF sign match | STE loss | STE sign match | TTF B/weight | STE B/weight |
|------|----------|----------------|----------|----------------|--------------|--------------|
| 0 | 67.32 → 0.037 | 0.482 → 0.999 | 66.43 → 0.0001 | 0.482 → 1.000 | 2.25 | 12.00 |
| 1 | 58.99 → 0.050 | 0.535 → 0.998 | 57.94 → 0.0001 | 0.535 → 1.000 | 2.25 | 12.00 |

STE reaches a slightly lower loss because its shadow still carries a scale. One missed trit keeps a visible MSE on the TTF side. The state gap is the point of the rule: 2.25 bytes per weight against 12 for the shadow plus Adam. The paper's 16-byte figure also counts the gradient. These 2.25 bytes are the int8 working set plus fp32 factors on a tiny matrix.

The packed checkpoint is smaller. On a 1024×4096 layer at rank 512, `stored_bytes("fp12")` is 1.14 bytes/weight: 0.20 of packed trits, 0.94 of 12-bit U and V, and the fp32 second moment. The same layer's working set is 3.50 bytes/weight. Quote 1.14 for that checkpoint. The 32×32 toy stays 2.25 because that is the working set.

A 1×4 recovery at theta 2 matches the teacher trits in 40 steps. That check is `test_controlled_recovery_flips_toward_the_teacher`.

Next-token NLL on a counting sequence (vocab 16, width 16, theta 2, 60 steps, same tokens, shared embedding and head init). `ln(16)` is 2.773. Both hiddens start at zero. This sequence is deterministic, so both methods fit it. It checks the comparison shape, not a language model.

| seed | TTF NLL | TTF flips | STE NLL |
|------|---------|-----------|---------|
| 0 | 2.773 → 0.00023 | 266 | 2.773 → 0.000007 |
| 1 | 2.773 → 0.000067 | 247 | 2.773 → 0.000012 |

`scripts/qat/recover_ttf_ste.py` is the same comparison on a causal LM. Body linears start from the group codes `train_ternary_qat.py` would install. Embeddings and the output head stay float. On local Pythia-410M, WikiText-2, MPS, rank 16, theta 16, tau 1000, 20 steps of 64 tokens, held-out NLL:

| student | NLL | trit flips |
|---------|-----|------------|
| TTF | 10.168 → 8.843 | 415,387 |
| STE | 10.016 → 8.693 | shadow steps |

Both fell by about 1.3, and the gap between them stayed about 0.15. The float embedding, head, norms, and scales took Adam steps in both runs. Trits stayed in {-1, 0, +1}. Theta 2 on this width is the wrong bar: the same 4 steps flipped 37,051,977 trits and NLL rose from 10.168 to 16.747. The script defaults to theta 16.

## Open

- Qwen3.5-0.8B recovery on the paper's token budget. No local Qwen3.5 checkpoint is cached. The Pythia-410M run above is 20 steps, not that budget.
- `TQ1_P` and fused side tensors. CUDA lab, after a longer recovery says the update is worth a kernel. Measure on the 5080. Their timings are Ada and Ampere.

## Out of this module

The `.ttf` runtime, a second llama.cpp, VoxCPM2, and serving their GGUF. Those stay on the watch list in the borrowings doc. Prism `Q2_g64` remains the ternary GGUF we serve.
