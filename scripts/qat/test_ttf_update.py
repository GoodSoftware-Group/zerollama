"""CPU checks for the clean-room TTF update. No GPU and no upstream source."""

from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_ttf_ste import run_next_token, run_pair  # noqa: E402
from ternary_ste import TernaryLinear, ternary_quantize  # noqa: E402
from ttf_update import (  # noqa: E402
    MAX_DENSE_WEIGHTS,
    TTFLinear,
    empty_factors,
    factored_second_moment,
    fire_and_spend,
    master_reference_bytes,
    orth_columns,
    pack_trits,
    round_fp12,
    step_scale,
    subspace_step,
    theta_at,
    ttf_step,
    ttf_step_from_batch,
    unpack_trits,
)


def test_schedule_endpoints_match_the_published_step():
    # 4*theta -> theta across warmup, then theta -> 5*theta. Step 0.25, 1, 0.2.
    start = theta_at(0.0, theta0=16, theta_start=64, theta_end=80, warmup=0.1)
    mid = theta_at(0.1, theta0=16, theta_start=64, theta_end=80, warmup=0.1)
    end = theta_at(1.0, theta0=16, theta_start=64, theta_end=80, warmup=0.1)
    assert abs(start - 64) < 1e-6
    assert abs(mid - 16) < 1e-6
    assert abs(end - 80) < 1e-6
    assert abs(step_scale(16, start) - 0.25) < 1e-6
    assert abs(step_scale(16, mid) - 1.0) < 1e-6
    assert abs(step_scale(16, end) - 0.2) < 1e-6


def test_constant_theta_leaves_the_step_at_one():
    for progress in (0.0, 0.3, 1.0):
        assert abs(theta_at(progress, theta0=16, warmup=0.2) - 16) < 1e-6


def test_factored_second_moment_on_a_known_gradient():
    g = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    row, col, variance = factored_second_moment(
        torch.zeros(2), torch.zeros(2), g, beta2=0.95, t=1
    )
    # First EMA stores (1-beta2) * mean(g_row^2). Bias correction rebuilds v.
    assert torch.allclose(row, torch.tensor([0.025, 0.0]))
    assert torch.allclose(variance[0, 0], torch.tensor(1.0), atol=1e-5)
    assert float(variance[0, 1]) == 0.0
    assert float(variance[1, 0]) == 0.0


def test_fire_spends_the_threshold_and_stops_at_the_bound():
    # A = [[20, 0], [0, 0]]. One flip, leftover 4. The +1 trit does not move.
    u_factor = torch.tensor([[20.0], [0.0]])
    v_factor = torch.tensor([[1.0], [0.0]])
    trits = torch.tensor([[0, 0], [1, 0]], dtype=torch.int8)
    out, u_spent, flips = fire_and_spend(trits, u_factor, v_factor, theta=16, spend=1)
    assert flips == 1
    assert torch.equal(out, torch.tensor([[1, 0], [1, 0]], dtype=torch.int8))
    assert torch.allclose(u_spent, torch.tensor([[4.0], [0.0]]))

    blocked, u_blocked, blocked_flips = fire_and_spend(
        torch.tensor([[1, 0], [-1, 0]], dtype=torch.int8),
        torch.tensor([[20.0], [-20.0]]),
        torch.tensor([[1.0], [0.0]]),
        theta=16,
        spend=1,
    )
    assert blocked_flips == 0
    assert torch.equal(blocked, torch.tensor([[1, 0], [-1, 0]], dtype=torch.int8))
    assert torch.allclose(u_blocked, torch.tensor([[20.0], [-20.0]]))


def test_zero_step_only_leaks_a_full_rank_accumulator():
    generator = torch.Generator().manual_seed(3)
    u_factor = torch.randn(4, 2, generator=generator)
    v_factor = orth_columns(torch.randn(5, 2, generator=generator))
    before = u_factor @ v_factor.t()
    u_new, v_new = subspace_step(u_factor, v_factor, torch.zeros(4, 5), leak=0.5)
    after = u_new @ v_new.t()
    assert torch.allclose(after, 0.5 * before, atol=1e-4)
    gram = v_new.t() @ v_new
    assert torch.allclose(gram, torch.eye(2), atol=1e-4)


def test_empty_basis_recovers_a_rank1_step():
    left = torch.tensor([0.0, 2.0, -1.0])
    right = torch.tensor([0.5, -0.25, 0.0, 1.0])
    step = left.unsqueeze(1) * right.unsqueeze(0)
    u_new, v_new = subspace_step(torch.zeros(3, 2), torch.eye(4, 2), step, leak=1.0)
    recovered = u_new @ v_new.t()
    assert torch.allclose(recovered, step, atol=1e-4)
    assert torch.allclose(v_new.t() @ v_new, torch.eye(2), atol=1e-4)


def test_step_keeps_trits_ternary_and_has_no_master_parameter():
    factors = empty_factors(3, 4, rank=2)
    grad = torch.randn(3, 4)
    updated, _flips = ttf_step(factors, grad, theta=0.5, tau=10.0, rho=1.0)
    values = set(updated.trits.unique().tolist())
    assert values <= {-1, 0, 1}
    assert updated.t == 1
    assert updated.optimizer_bytes() < master_reference_bytes(12)

    layer = TTFLinear(4, 3, rank=2, bias=False, theta=0.5, tau=10.0, seed=1)
    assert list(layer.parameters()) == []
    x = torch.randn(8, 4)
    loss = layer(x).square().mean()
    loss.backward()
    layer.apply_update(rho=1.0)
    assert set(layer.trits.unique().tolist()) <= {-1, 0, 1}


def test_controlled_recovery_flips_toward_the_teacher():
    teacher = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    layer = TTFLinear(4, 1, rank=1, bias=False, theta=2.0, tau=100.0, seed=0)
    gen = torch.Generator().manual_seed(7)
    for _ in range(40):
        x = torch.randn(32, 4, generator=gen)
        y = x @ teacher.t()
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        layer.apply_update(rho=1.0)
    assert torch.equal(layer.trits, teacher.to(torch.int8))


def test_toy_pair_uses_less_state_and_ttf_loss_drops():
    report = run_pair(steps=80, seed=0, n=16, k=16, rank=4, theta=4.0, batch=32)
    ttf = report["ttf"]
    ste = report["ste"]
    assert ttf["parameters"] == []
    assert ttf["bytes_per_weight"] < 4
    assert ttf["bytes_per_weight"] * 2 < ste["bytes_per_weight"]
    assert ttf["loss_end"] < ttf["loss_start"]
    assert ttf["match_end"] > ttf["match_start"]
    assert ste["loss_end"] < ste["loss_start"]


def test_scales_and_adapter_train_as_floats():
    torch.manual_seed(5)
    layer = TTFLinear(4, 3, rank=2, scales=True, adapter_rank=2, theta=0.5, tau=10.0, seed=5)
    with torch.no_grad():
        layer.trits.copy_(torch.tensor([[1, 0, -1, 1], [0, 1, 0, -1], [-1, 1, 1, 0]], dtype=torch.int8))
    x = torch.randn(6, 4)
    layer(x).square().sum().backward()
    assert float(layer.row_scale.grad.abs().sum()) > 0
    assert float(layer.col_scale.grad.abs().sum()) > 0
    assert float(layer.center.grad.abs().sum()) > 0
    assert float(layer.adapter_b.grad.abs().sum()) > 0
    assert torch.allclose(layer._x, (x - layer.center) * layer.col_scale)
    names = {name for name, _ in layer.named_parameters()}
    assert "trits" not in names
    assert "row_scale" in names and "adapter_a" in names
    before = layer.col_scale.detach().clone()
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-1)
    layer.apply_update()
    opt.step()
    assert not torch.allclose(layer.col_scale, before)
    assert set(layer.trits.unique().tolist()) <= {-1, 0, 1}


def test_packed_trits_round_trip_and_fp12_grid():
    gen = torch.Generator().manual_seed(3)
    raw = torch.randint(-1, 2, (5, 7), dtype=torch.int8, generator=gen)
    packed = pack_trits(raw)
    assert packed.dtype == torch.uint8
    assert packed.shape == (5, 2)
    assert int(packed.max()) <= 242
    assert torch.equal(unpack_trits(packed, 7), raw)
    wide = torch.randint(-1, 2, (2, 5), dtype=torch.int8, generator=gen)
    assert torch.equal(unpack_trits(pack_trits(wide), 5), wide)

    grid = torch.tensor([-16.0, -1.0, 0.0, 1.0, 16.0])
    assert torch.equal(round_fp12(grid), grid)
    assert abs(float(round_fp12(torch.tensor(0.025))) - 0.025) < 1e-4
    sample = torch.linspace(-50, 50, 401)
    sample = sample[sample != 0]
    rel = (round_fp12(sample) - sample).abs() / sample.abs()
    assert float(rel.max()) < 0.02

    factors = empty_factors(1024, 4096, rank=512, generator=torch.Generator().manual_seed(1))
    per = factors.stored_bytes_per_weight("fp12")
    assert factors.stored_bytes("fp12") < factors.optimizer_bytes()
    assert 1.0 < per < 1.3
    assert factors.stored_bytes("fp32") < factors.optimizer_bytes()


def test_fp12_store_stays_on_grid_and_still_recovers():
    teacher = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    layer = TTFLinear(4, 1, rank=1, bias=False, theta=2.0, tau=100.0, seed=0, store="fp12")
    assert layer.packed_trits.shape == (1, 1)
    assert torch.equal(unpack_trits(layer.packed_trits, 4), layer.trits)
    gen = torch.Generator().manual_seed(7)
    for _ in range(40):
        x = torch.randn(32, 4, generator=gen)
        loss = torch.nn.functional.mse_loss(layer(x), x @ teacher.t())
        loss.backward()
        layer.apply_update(rho=1.0)
    assert torch.equal(layer.u_factor, round_fp12(layer.u_factor))
    assert torch.equal(layer.v_factor, round_fp12(layer.v_factor))
    assert torch.equal(unpack_trits(layer.packed_trits, 4), layer.trits)
    assert torch.equal(layer.trits, teacher.to(torch.int8))


def test_from_linear_matches_ste_codes():
    torch.manual_seed(0)
    linear = nn.Linear(32, 8, bias=True)
    nn.init.normal_(linear.weight, std=0.02)
    layer = TTFLinear.from_linear(linear, rank=4, theta=2.0, tau=50.0)
    eff, _scales = ternary_quantize(linear.weight.detach())
    assert torch.equal(layer.trits.cpu(), eff.sign().to(torch.int8))
    x = torch.randn(16, 32)
    ste = TernaryLinear.from_linear(linear)
    y_ttf = layer(x).detach()
    y_ste = ste(x).detach()
    ratio = float(y_ttf.std() / y_ste.std().clamp_min(1e-6))
    assert 0.1 < ratio < 10.0
    layer(x).square().mean().backward()
    layer.apply_update(rho=1.0)
    assert set(int(v) for v in layer.trits.unique().tolist()) <= {-1, 0, 1}


def test_orth_columns_runs_on_mps():
    if not torch.backends.mps.is_available():
        return
    q = orth_columns(torch.randn(20, 4, device="mps"))
    assert q.device.type == "mps"
    eye = q.detach().to("cpu").transpose(0, 1) @ q.detach().to("cpu")
    assert torch.allclose(eye, torch.eye(4), atol=1e-4)


def test_next_token_loss_drops():
    report = run_next_token(steps=60, seed=0, vocab=16, width=16, theta=2.0)
    assert report["ttf"]["nll_end"] < report["ttf"]["nll_start"]
    assert report["ste"]["nll_end"] < report["ste"]["nll_start"]
    assert report["ttf"]["flips"] > 0


def _factors_close(left, right) -> None:
    assert torch.equal(left.trits, right.trits)
    assert torch.allclose(left.u_factor, right.u_factor, atol=1e-4)
    assert torch.allclose(left.v_factor, right.v_factor, atol=1e-4)
    assert torch.allclose(left.row_v, right.row_v, atol=1e-5)
    assert torch.allclose(left.col_v, right.col_v, atol=1e-5)
    assert left.t == right.t


def test_exact_batch_step_matches_the_dense_step():
    generator = torch.Generator().manual_seed(4)
    factors = empty_factors(6, 9, rank=3, generator=generator)
    factors.u_factor = torch.randn(6, 3, generator=generator)
    factors.v_factor = orth_columns(torch.randn(9, 3, generator=generator))
    x = torch.randn(5, 9, generator=generator)
    grad_out = torch.randn(5, 6, generator=generator)
    dense, dense_flips = ttf_step(factors, grad_out.T @ x, theta=0.2, tau=12.0, rho=0.5)
    exact, exact_flips = ttf_step_from_batch(
        factors, x, grad_out, theta=0.2, tau=12.0, rho=0.5, moments="exact", tile_k=4
    )
    assert dense_flips == exact_flips
    _factors_close(dense, exact)

    fresh = empty_factors(6, 9, rank=3, generator=torch.Generator().manual_seed(4))
    dense_empty, _ = ttf_step(fresh, grad_out.T @ x, theta=0.2, tau=12.0, rho=0.5)
    exact_empty, _ = ttf_step_from_batch(
        fresh, x, grad_out, theta=0.2, tau=12.0, rho=0.5, moments="exact", tile_k=3
    )
    _factors_close(dense_empty, exact_empty)


def test_module_backward_matches_the_dense_gradient():
    layer = TTFLinear(6, 5, rank=2, theta=0.4, tau=15.0, seed=3)
    x = torch.randn(4, 6)
    layer(x).square().sum().backward()
    factors = layer.factors()
    grad_out = layer._bucket["grad_out"]
    expected, _ = ttf_step(
        factors,
        grad_out.reshape(-1, 5).transpose(0, 1) @ x,
        theta=layer.theta,
        tau=layer.tau,
        beta2=layer.beta2,
        spend=layer.spend,
    )
    layer.apply_update()
    assert torch.equal(layer.trits, expected.trits)
    assert torch.allclose(layer.u_factor, expected.u_factor, atol=1e-4)
    assert torch.allclose(layer.v_factor, expected.v_factor, atol=1e-4)


def test_wide_layer_uses_the_sketch_and_stays_ternary():
    width = 1025
    layer = TTFLinear(width, width, rank=4, theta=1.0, tau=20.0, seed=1)
    assert layer.trits.numel() > MAX_DENSE_WEIGHTS
    x = torch.randn(2, width)
    target = torch.randn(2, width)
    (layer(x) - target).square().mean().backward()
    flat_go = layer._bucket["grad_out"]
    try:
        ttf_step(layer.factors(), flat_go.reshape(-1, width).transpose(0, 1) @ x, theta=1.0, tau=20.0)
    except RuntimeError as exc:
        assert "dense TTF step refuses" in str(exc)
    else:
        raise AssertionError("dense step accepted a matrix past the limit")
    layer.apply_update()
    assert set(layer.trits.unique().tolist()) <= {-1, 0, 1}
    assert int(layer.n_updates.item()) == 1
    assert float(layer.u_factor.abs().sum()) > 0
    assert math.isfinite(float(layer.u_factor.abs().sum()))
