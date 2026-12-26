"""KV placement plan from free memory.

Flyx sizes context from what is left after the weights: FP8 KV when less
than 32 GiB remains, FP16 otherwise, GPU for the leading positions, host
RAM for the rest. When host positions exist, their attention reads a
2-bit sketch and refines the top pairs. That sketch is not a serve
default here. Needle retrieval is not the quality bar, and the kernels
stay in Flyx. Callers can read the plan. Nothing in admission applies it.
"""

from __future__ import annotations

from dataclasses import dataclass

# Free device bytes after text weights, before FP16 KV is chosen.
FP16_FREE_AFTER_WEIGHTS = 32 << 30


@dataclass(frozen=True)
class KVTierPlan:
    kv_dtype: str
    gpu_tokens: int
    host_tokens: int
    ctx_tokens: int
    strata: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kv_dtype": self.kv_dtype,
            "gpu_tokens": self.gpu_tokens,
            "host_tokens": self.host_tokens,
            "ctx_tokens": self.ctx_tokens,
            "strata": self.strata,
            "reason": self.reason,
        }


def plan_kv_tier(
    *,
    free_after_weights: int,
    kv_bytes_per_token_f16: int,
    ctx: int,
    host_budget: int,
) -> KVTierPlan:
    """How many tokens fit, and whether a 2-bit host sketch would be required.

    ``free_after_weights`` is device bytes left after weights and the
    reserve. ``kv_bytes_per_token_f16`` is one token of FP16 K and V.
    FP8 is half of that. ``host_budget`` caps the spilled positions.
    """
    ctx_n = max(0, int(ctx))
    per_f16 = max(1, int(kv_bytes_per_token_f16))
    free = int(free_after_weights)
    if free >= FP16_FREE_AFTER_WEIGHTS:
        dtype = "f16"
        per = per_f16
        reason = "fp16_kv"
    else:
        dtype = "fp8"
        per = max(1, per_f16 // 2)
        reason = "fp8_kv"
    gpu = 0
    if free > 0 and ctx_n > 0:
        gpu = min(ctx_n, free // per)
    host = max(0, ctx_n - gpu)
    host_cap = max(0, int(host_budget)) // per
    if host > host_cap:
        host = host_cap
        reason = reason + "_host_capped"
    ctx_fit = gpu + host
    strata = host > 0
    if strata:
        reason = reason + "_strata_sketch"
    return KVTierPlan(
        kv_dtype=dtype,
        gpu_tokens=gpu,
        host_tokens=host,
        ctx_tokens=ctx_fit,
        strata=strata,
        reason=reason,
    )
