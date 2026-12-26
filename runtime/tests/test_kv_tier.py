"""KV tier plan. The sketch is reported, not installed."""

from __future__ import annotations

from runtime.kv.kv_tier import FP16_FREE_AFTER_WEIGHTS, plan_kv_tier


def test_fp16_when_32gib_remains_and_the_context_fits():
    plan = plan_kv_tier(
        free_after_weights=FP16_FREE_AFTER_WEIGHTS,
        kv_bytes_per_token_f16=1024,
        ctx=1024,
        host_budget=0,
    )
    assert plan.kv_dtype == "f16"
    assert plan.gpu_tokens == 1024
    assert plan.host_tokens == 0
    assert plan.strata is False


def test_fp8_and_host_spill_marks_a_sketch():
    # 1 MiB free, 1024 bytes per FP16 token -> 512 bytes FP8 -> 2048 GPU tokens.
    plan = plan_kv_tier(
        free_after_weights=1 << 20,
        kv_bytes_per_token_f16=1024,
        ctx=4096,
        host_budget=1 << 20,
    )
    assert plan.kv_dtype == "fp8"
    assert plan.gpu_tokens == 2048
    assert plan.host_tokens == 2048
    assert plan.ctx_tokens == 4096
    assert plan.strata is True
    assert "strata_sketch" in plan.reason


def test_host_budget_shrinks_the_context():
    plan = plan_kv_tier(
        free_after_weights=0,
        kv_bytes_per_token_f16=1024,
        ctx=1000,
        host_budget=512 * 10,
    )
    assert plan.gpu_tokens == 0
    assert plan.host_tokens == 10
    assert plan.ctx_tokens == 10
    assert plan.strata is True
