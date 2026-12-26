#!/usr/bin/env python3
"""Decode, prefill, and KV ceilings from measured bandwidth and checkpoint bytes.

The arithmetic is the one written down in sybil-solutions/inference-optimisation-skill
references/ceilings.md (MIT). Their ceiling.py multiplies concurrency in twice
(bandwidth * accept * n * n / step_bytes). This script follows the prose:

    aggregate tok/s = bandwidth * (accepted_length * concurrency) / bytes_per_step

Bytes per step read the dense weights and the LM head once. Routed experts use
the union of the rows in the step. KV and the draft head scale with concurrency.

    python3 scripts/phase/inference_ceiling.py scripts/phase/inference_ceiling_ornith.json
    python3 scripts/phase/inference_ceiling.py --check

Fill sizes from the GGUF tensor bytes. Parameter count times bits is the wrong input.
bandwidth_gbs is a measured device copy, not the brochure number.
Doc: docs/research/inference-speed-lab.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent / "inference_ceiling_ornith.json"


def expert_fraction(top_k: float, n_experts: float, rows: int) -> float:
    if rows <= 0 or not n_experts or not top_k:
        return 0.0
    p = top_k / n_experts
    if p >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p) ** rows


def draft_head_gb(model: dict, spec: dict) -> float:
    if "draft_head_gb" in spec:
        return float(spec["draft_head_gb"])
    if "draft_head_gb" in model:
        return float(model["draft_head_gb"])
    return float(model["lm_head_gb"])


def step_bytes_gb(model: dict, drafts: int, ctx: int, n: int, head_gb: float) -> float:
    """Bytes moved in one verify step, in GB, for n concurrent streams."""
    if n <= 0:
        raise ValueError("concurrency must be positive")
    if drafts < 0:
        raise ValueError("drafts must be >= 0")
    rows = (drafts + 1) * n
    union = expert_fraction(model.get("top_k") or 0, model.get("n_experts") or 0, rows)
    kv_rows = (drafts + 1) if model.get("kv_per_verify_row") else 1
    kv_gb = n * (float(model.get("kv_bytes_per_token") or 0) * ctx / 1e9) * kv_rows
    # Recurrent state is read and written once per stream per step.
    recurrent = n * float(model.get("recurrent_state_gb") or 0) * 2.0
    verify = (
        float(model["dense_gb"])
        + float(model["lm_head_gb"])
        + float(model.get("experts_gb") or 0) * union
        + kv_gb
        + recurrent
    )
    draft = drafts * n * (float(model.get("draft_layer_gb") or 0) + head_gb)
    return verify + draft


def aggregate_toks(model: dict, drafts: int, accept: float, ctx: int, n: int, head_gb: float) -> float:
    if accept <= 0:
        raise ValueError("accept length must be positive")
    step = step_bytes_gb(model, drafts, ctx, n, head_gb)
    if step <= 0:
        raise ValueError("bytes per step are zero")
    return float(model["bandwidth_gbs"]) * (accept * n) / step


def bytes_per_emitted(model: dict, drafts: int, accept: float, ctx: int, n: int, head_gb: float) -> float:
    return step_bytes_gb(model, drafts, ctx, n, head_gb) / (accept * n)


def prefill_toks(model: dict, length: int) -> float | None:
    if "peak_tflops" not in model or "active_params_b" not in model:
        return None
    mfu = float(model.get("mfu", 0.5))
    linear = 2.0 * float(model["active_params_b"]) * 1e9
    attn = (
        4.0
        * float(model.get("attn_layers") or 0)
        * float(model.get("attn_heads") or 0)
        * float(model.get("head_dim") or 0)
        * (length / 2.0)
    )
    flops = linear + attn + float(model.get("extra_flops_per_token") or 0)
    if flops <= 0:
        raise ValueError("prefill flops are zero")
    return mfu * float(model["peak_tflops"]) * 1e12 / flops


def kv_stream_gb(model: dict, ctx: int) -> float:
    return float(model.get("kv_bytes_per_token") or 0) * ctx / 1e9


def report(model: dict) -> None:
    print(
        "bandwidth {bw:g} GB/s".format(bw=float(model["bandwidth_gbs"])),
        end="",
    )
    if "peak_tflops" in model:
        print(
            ", peak {peak:g} TFLOPS, MFU {mfu:g}".format(
                peak=float(model["peak_tflops"]),
                mfu=float(model.get("mfu", 0.5)),
            )
        )
    else:
        print()
    note = model.get("note")
    if note:
        print(note)
    contexts = [int(c) for c in model.get("contexts") or [0]]
    specs = model.get("spec") or [{"drafts": 0, "accept": 1.0}]
    for n in [int(n) for n in model.get("concurrency") or [1]]:
        print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):")
        print(" drafts accept head_gb" + "".join(f"{_ctx_label(c):>8}" for c in contexts))
        for spec in specs:
            drafts = int(spec["drafts"])
            accept = float(spec["accept"])
            head = draft_head_gb(model, spec)
            row = "".join(
                f"{aggregate_toks(model, drafts, accept, ctx, n, head):8.0f}"
                for ctx in contexts
            )
            print(f"{drafts:7d} {accept:6.2f} {head:7.3f}{row}")
    showed_prefill = False
    for length in contexts:
        rate = prefill_toks(model, length) if length else None
        if rate is None:
            continue
        if not showed_prefill:
            print("\nPrefill ceiling (tok/s, practical = MFU * measured peak):")
            showed_prefill = True
        print(f" {_ctx_label(length):>6} {rate:8.0f}")
    if model.get("kv_bytes_per_token"):
        print(f"\nKV: {kv_stream_gb(model, 262144):.2f} GB per 256K-token stream")


def _ctx_label(ctx: int) -> str:
    if ctx <= 0:
        return "0K"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _near(got: float, want: float, tol: float, label: str) -> None:
    if abs(got - want) > tol:
        raise SystemExit(f"{label}: got {got:.6f} want {want:.6f}")


def run_check() -> None:
    model = json.loads(EXAMPLE.read_text())
    # Published Ornith-1.5 components. Short context, so KV is left at 0.
    # Donor table rounded no-spec to 1.68 GB and 68 tok/s. The components sum to 1.648125 GB.
    _near(bytes_per_emitted(model, 0, 1.0, 0, 1, 0.0), 1.648125, 1e-9, "no-spec bytes")
    _near(aggregate_toks(model, 0, 1.0, 0, 1, 0.0), 115 / 1.648125, 1e-6, "no-spec tok/s")
    full = 0.382
    _near(aggregate_toks(model, 1, 1.85, 0, 1, full), 83.354, 0.02, "1 draft full head")
    pruned = 0.382 / 8
    _near(aggregate_toks(model, 1, 1.85, 0, 1, pruned), 95.914, 0.02, "1 draft pruned head")
    _near(aggregate_toks(model, 2, 2.5, 0, 1, pruned), 103.688, 0.02, "2 drafts pruned head")
    _near(kv_stream_gb(model, 262144), 2.68435456, 1e-6, "kv 256k")
    # Concurrency reads dense weights once. The donor script's extra * n is rejected.
    n4 = aggregate_toks(model, 0, 1.0, 0, 4, 0.0)
    step = step_bytes_gb(model, 0, 0, 4, 0.0)
    doubled = float(model["bandwidth_gbs"]) * 4 * 4 / step
    _near(n4, 149.390, 0.02, "c4 aggregate")
    if abs(n4 - doubled) < 1.0:
        raise SystemExit("concurrency was multiplied twice")
    # KV at 256K, one stream, no speculation.
    with_kv = aggregate_toks(model, 0, 1.0, 262144, 1, 0.0)
    _near(with_kv, 115 / (1.648125 + 2.68435456), 1e-4, "no-spec 256k")
    pre = prefill_toks(model, 4096)
    if pre is None:
        raise SystemExit("prefill missing")
    _near(pre, 3445.3, 0.2, "prefill 4k")
    # Donor's published 256K prefill ceiling was about 670–684 tok/s.
    _near(prefill_toks(model, 262144), 679.708, 0.02, "prefill 256k")
    # Dense GGUF: no expert union.
    dense = {
        "bandwidth_gbs": 100,
        "dense_gb": 4.0,
        "lm_head_gb": 0.5,
        "experts_gb": 0,
    }
    _near(aggregate_toks(dense, 0, 1.0, 0, 1, 0.0), 100 / 4.5, 1e-9, "dense")
    print("PASS: inference_ceiling")


def main(argv: list[str]) -> None:
    if argv == ["--check"]:
        run_check()
        return
    if len(argv) != 1:
        raise SystemExit(__doc__)
    report(json.loads(Path(argv[0]).read_text()))


if __name__ == "__main__":
    main(sys.argv[1:])
