"""Two-timescale threshold flips for ternary weights, written from the published rule.

Weights stay in {-1, 0, +1}. The per-weight state is the trit. The optimizer
state is a rank-r accumulator plus a factored second moment: no full-precision
master weight, and no Adam moments on the trits.

The step is the current trainer rule (Güzeldereli, 2026,
https://doi.org/10.5281/zenodo.23394608): bias-corrected factored second
moment, no momentum, one subspace iteration of a leaky accumulator, fire one
level when |A| crosses theta, then spend that threshold from the accumulator.
The upstream trainer is PolyForm Noncommercial. This file does not copy it.
The step still runs on an int8 working copy and fp32 factors. The checkpoint
codec packs five trits per byte and rounds the accumulator to 12 bits.

The dense step materializes dL/dT. It is the check of the rule on small
layers, and it raises past MAX_DENSE_WEIGHTS. Wider layers use
ttf_step_from_batch: the second moment comes from a Gaussian sketch, and the
accumulator products are GEMMs against the activations and grad_out, so the
[N, K] gradient is never formed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# 1024^2. Past this, forming the dense step is the wrong implementation.
MAX_DENSE_WEIGHTS = 1_048_576

DEFAULT_THETA = 16.0
DEFAULT_TAU = 1000.0
DEFAULT_BETA2 = 0.95
DEFAULT_SPEND = 1.0
DEFAULT_EPS = 1e-8
DEFAULT_SKETCH = 256
DEFAULT_TILE_K = 128


def theta_at(
    progress: float,
    theta0: float = DEFAULT_THETA,
    theta_start: float | None = None,
    theta_end: float | None = None,
    warmup: float = 0.0,
) -> float:
    """Threshold whose reciprocal follows the published cosine schedule.

    The firing bar stays at theta0. Callers scale the step by theta0 / theta_at
    so an accumulator entry keeps its position A/theta when the schedule moves.
    With the published defaults (start 4*theta0, end 5*theta0) the step goes
    0.25 -> 1 across warmup, then down to 0.2 at the end. Equal endpoints
    leave the step at 1.
    """
    if theta0 <= 0:
        raise ValueError("theta0 must be positive")
    start = theta0 if theta_start is None else theta_start
    end = theta0 if theta_end is None else theta_end
    if start <= 0 or end <= 0:
        raise ValueError("theta endpoints must be positive")
    s = min(1.0, max(0.0, float(progress)))
    w = min(0.999, max(0.0, float(warmup)))
    inv0 = 1.0 / theta0
    if w > 0 and s < w:
        mix = 0.5 * (1.0 + math.cos(math.pi * s / w))
        inv = inv0 + (1.0 / start - inv0) * mix
    else:
        mix = 0.5 * (1.0 - math.cos(math.pi * (s - w) / (1.0 - w)))
        inv = inv0 + (1.0 / end - inv0) * mix
    return 1.0 / inv


def step_scale(theta0: float, theta: float) -> float:
    """rho = theta0 / theta(t). The firing bar does not move."""
    if theta0 <= 0 or theta <= 0:
        raise ValueError("theta must be positive")
    return theta0 / theta


def orth_columns(m: torch.Tensor) -> torch.Tensor:
    """Orthonormal columns. A zero matrix becomes the leading identity."""
    if m.ndim != 2:
        raise ValueError("expected a matrix")
    n, r = m.shape
    if r == 0:
        return m
    if n < r:
        raise ValueError(f"need at least {r} rows to orthonormalize, got {n}")
    if (not torch.isfinite(m).all()) or float(m.abs().sum()) == 0.0:
        eye = torch.zeros_like(m)
        idx = torch.arange(r, device=m.device)
        eye[idx, idx] = 1
        return eye
    # linalg.qr has no MPS kernel. The factor is [K, r], so the CPU QR is small.
    work = m if m.device.type == "cpu" else m.detach().to(device="cpu")
    q, r_factor = torch.linalg.qr(work, mode="reduced")
    diag = torch.diagonal(r_factor)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    out = q * signs.unsqueeze(0)
    if m.device.type != "cpu":
        out = out.to(device=m.device, dtype=m.dtype)
    return out


def _project_dense(u: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-r factors of a dense step when the accumulator basis is empty.

    Probes with the rows of largest energy so a rank-1 update is recovered
    exactly when that row is nonzero. An all-zero step keeps a canonical V.
    """
    n, k = u.shape
    r = min(rank, n, k)
    if float(u.abs().sum()) == 0.0:
        v = torch.zeros(k, r, dtype=u.dtype, device=u.device)
        idx = torch.arange(r, device=u.device)
        v[idx, idx] = 1
        return torch.zeros(n, r, dtype=u.dtype, device=u.device), v
    energy = u.square().sum(dim=1)
    chosen = torch.topk(energy, k=r, largest=True).indices
    probe = torch.zeros(n, r, dtype=u.dtype, device=u.device)
    probe[chosen, torch.arange(r, device=u.device)] = 1
    v_new = orth_columns(u.transpose(0, 1) @ probe)
    return u @ v_new, v_new


def subspace_step(u_factor: torch.Tensor, v_factor: torch.Tensor, step: torch.Tensor, leak: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One subspace iteration of leak * U V^T + step.

    U is [N, r], V is [K, r] with orthonormal columns, step is [N, K].
    V' = orth(V (U^T U) + step^T U) with U already leaked, then
    U' = U (V^T V') + step V'. An empty basis projects the step itself.
    """
    if leak < 0:
        raise ValueError("leak must be non-negative")
    leaked = leak * u_factor
    if float(leaked.abs().sum()) == 0.0:
        return _project_dense(step, v_factor.shape[1])
    gram = leaked.transpose(0, 1) @ leaked
    right = v_factor @ gram + step.transpose(0, 1) @ leaked
    v_new = orth_columns(right)
    u_new = leaked @ (v_factor.transpose(0, 1) @ v_new) + step @ v_new
    return u_new, v_new


def factored_second_moment(
    row_v: torch.Tensor,
    col_v: torch.Tensor,
    grad: torch.Tensor,
    beta2: float,
    t: int,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adafactor-style second moment. v_ij = R_i * C_j / mean(R), bias-corrected.

    R and C store the raw EMA. t is the 1-based update index.
    """
    if t < 1:
        raise ValueError("t starts at 1")
    if not 0.0 <= beta2 < 1.0:
        raise ValueError("beta2 must lie in [0, 1)")
    row_stat = grad.square().mean(dim=1)
    col_stat = grad.square().mean(dim=0)
    row_v = beta2 * row_v + (1.0 - beta2) * row_stat
    col_v = beta2 * col_v + (1.0 - beta2) * col_stat
    correct = 1.0 - beta2**t
    row_hat = row_v / correct
    col_hat = col_v / correct
    mean_r = row_hat.mean().clamp_min(eps)
    variance = (row_hat.unsqueeze(1) * col_hat.unsqueeze(0)) / mean_r
    return row_v, col_v, variance.clamp_min(0)


def fire_and_spend(
    trits: torch.Tensor,
    u_factor: torch.Tensor,
    v_factor: torch.Tensor,
    theta: float,
    spend: float = DEFAULT_SPEND,
    tile_rows: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Move a trit one level where |U V^T| >= theta, then spend c*theta from U.

    A trit already at +1 does not move positive, and a trit at -1 does not
    move negative. The spend is U <- U - c*theta*(D V), D the trit changes,
    so the evidence that caused the flip leaves the accumulator and the
    overshoot stays.
    """
    if theta <= 0:
        raise ValueError("theta must be positive")
    if tile_rows < 1:
        raise ValueError("tile_rows must be positive")
    u_factor = u_factor.to(torch.float32)
    v_factor = v_factor.to(torch.float32)
    out = trits.clone()
    spend_u = torch.zeros_like(u_factor)
    flips = 0
    n = out.shape[0]
    for i0 in range(0, n, tile_rows):
        i1 = min(n, i0 + tile_rows)
        acc = u_factor[i0:i1] @ v_factor.transpose(0, 1)
        current = out[i0:i1].to(torch.float32)
        direction = acc.sign()
        proposed = current + direction
        move = (acc.abs() >= theta) & (proposed >= -1) & (proposed <= 1) & (direction != 0)
        delta = torch.where(move, direction, torch.zeros_like(direction))
        out[i0:i1] = (current + delta).to(dtype=out.dtype)
        spend_u[i0:i1] = delta @ v_factor
        flips += int(move.sum().item())
    return out, u_factor - spend * theta * spend_u, flips


@dataclass
class TTFFactors:
    """Trits plus the optimizer state that replaces a master weight."""

    trits: torch.Tensor  # int8 [N, K] in {-1, 0, +1}
    u_factor: torch.Tensor  # fp32 [N, r]
    v_factor: torch.Tensor  # fp32 [K, r], orthonormal columns
    row_v: torch.Tensor  # fp32 [N]
    col_v: torch.Tensor  # fp32 [K]
    t: int = 0

    def accumulator(self) -> torch.Tensor:
        return self.u_factor @ self.v_factor.transpose(0, 1)

    def optimizer_bytes(self) -> int:
        """Trit storage plus accumulator and factored second moment.

        Trits are int8 here (one byte each). stored_bytes is the checkpoint:
        five trits per byte, and 12-bit accumulator factors when store="fp12".
        Master-weight Adam is 16 bytes per weight (fp32 weight, two moments,
        and the gradient).
        """
        acc = self.u_factor.numel() + self.v_factor.numel() + self.row_v.numel() + self.col_v.numel()
        return self.trits.numel() * self.trits.element_size() + acc * 4

    def stored_bytes(self, store: str = "fp32") -> int:
        """Checkpoint size. Trits are packed. store selects the accumulator width.

        fp32 and fp12 both pack trits (5 per byte, base 3). fp12 stores U and V
        at 12 bits and leaves the factored second moment in fp32. This is not
        a reader for an upstream checkpoint.
        """
        if store not in ("fp32", "fp12"):
            raise ValueError("store must be fp32 or fp12")
        n, k = self.trits.shape
        trit_bytes = n * ((k + 4) // 5)
        moments = self.row_v.numel() + self.col_v.numel()
        acc = self.u_factor.numel() + self.v_factor.numel()
        if store == "fp32":
            return trit_bytes + (acc + moments) * 4
        return trit_bytes + (acc * 12 + 7) // 8 + moments * 4

    def bytes_per_weight(self) -> float:
        n = self.trits.numel()
        if n == 0:
            return 0.0
        return self.optimizer_bytes() / n

    def stored_bytes_per_weight(self, store: str = "fp32") -> float:
        n = self.trits.numel()
        if n == 0:
            return 0.0
        return self.stored_bytes(store) / n


def master_reference_bytes(n_weights: int) -> int:
    """fp32 latent + two Adam moments + the gradient, per the published accounting."""
    return 16 * n_weights


def pack_trits(trits: torch.Tensor) -> torch.Tensor:
    """Pack int8 trits {-1, 0, +1} as base 3, five per byte.

    Columns are grouped left to right. A short tail is padded with zeros,
    which the unpack drops. 3**5 = 243, so each group fits in one byte.
    """
    if trits.ndim != 2:
        raise ValueError("trits must be [N, K]")
    if trits.dtype != torch.int8:
        trits = trits.to(dtype=torch.int8)
    _n, k = trits.shape
    pad = (5 - k % 5) % 5
    grouped = trits if pad == 0 else F.pad(trits, (0, pad))
    codes = grouped.reshape(grouped.shape[0], -1, 5).to(dtype=torch.int16) + 1
    if int(codes.min()) < 0 or int(codes.max()) > 2:
        raise ValueError("trits must be in {-1, 0, +1}")
    packed = codes[..., 0]
    base = 3
    for i in range(1, 5):
        packed = packed + codes[..., i] * base
        base *= 3
    return packed.to(dtype=torch.uint8)


def unpack_trits(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_trits. k is the unpacked column count."""
    if packed.ndim != 2:
        raise ValueError("packed trits must be [N, groups]")
    if k < 0 or packed.shape[1] < (k + 4) // 5:
        raise ValueError("packed buffer is shorter than k")
    value = packed.to(dtype=torch.int16)
    digits = []
    for _ in range(5):
        digits.append(value.remainder(3))
        value = value.div(3, rounding_mode="floor")
    codes = torch.stack(digits, dim=-1)
    flat = codes.reshape(packed.shape[0], -1)[:, :k]
    return (flat - 1).to(dtype=torch.int8)


def round_fp12(values: torch.Tensor) -> torch.Tensor:
    """Round onto a 12-bit float: 1 sign, 5 exponent bits, 6 mantissa bits.

    Same exponent range as fp16. The low 4 mantissa bits are rounded away
    from zero. The returned tensor is fp32 on that grid. This is the width
    the accumulator tolerates, not an upstream codec.
    """
    if values.dtype != torch.float32:
        values = values.to(dtype=torch.float32)
    finite = torch.isfinite(values)
    bits = values.to(dtype=torch.float16).contiguous().view(torch.int16).to(dtype=torch.int32) & 0xFFFF
    rounded = (bits + 0x8) & 0xFFF0
    out = (rounded & 0xFFFF).to(dtype=torch.int16).view(torch.float16).to(dtype=torch.float32)
    return torch.where(finite, out, values)


def ttf_step(
    factors: TTFFactors,
    grad: torch.Tensor,
    *,
    theta: float = DEFAULT_THETA,
    tau: float = DEFAULT_TAU,
    beta2: float = DEFAULT_BETA2,
    spend: float = DEFAULT_SPEND,
    rho: float = 1.0,
    eps: float = DEFAULT_EPS,
) -> tuple[TTFFactors, int]:
    """One TTF update from dL/dT. rho is the schedule scale, not a learning rate on a master."""
    if grad.shape != factors.trits.shape:
        raise ValueError(f"grad shape {tuple(grad.shape)} != trits {tuple(factors.trits.shape)}")
    if grad.numel() > MAX_DENSE_WEIGHTS:
        raise RuntimeError(
            f"dense TTF step refuses {grad.numel()} weights (limit {MAX_DENSE_WEIGHTS}). "
            "ttf_step_from_batch updates this shape without forming the matrix."
        )
    if tau <= 1.0:
        raise ValueError("tau must be greater than 1")
    if rho < 0:
        raise ValueError("rho must be non-negative")
    g = grad.detach().to(torch.float32)
    t = factors.t + 1
    row_v, col_v, variance = factored_second_moment(factors.row_v, factors.col_v, g, beta2, t, eps)
    direction = -rho * g / (variance.sqrt() + eps)
    leak = 1.0 - 1.0 / tau
    u_new, v_new = subspace_step(factors.u_factor.to(torch.float32), factors.v_factor.to(torch.float32), direction, leak)
    trits, u_new, flips = fire_and_spend(factors.trits, u_new, v_new, theta, spend)
    return TTFFactors(trits, u_new, v_new, row_v, col_v, t), flips


def _flatten_pair(x: torch.Tensor, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim < 2 or grad_out.ndim < 2:
        raise ValueError("x and grad_out need a batch dimension and a feature dimension")
    if x.shape[:-1] != grad_out.shape[:-1]:
        raise ValueError(f"batch shape {tuple(x.shape[:-1])} != grad_out {tuple(grad_out.shape[:-1])}")
    if x.shape[0] == 0 or math.prod(x.shape[:-1]) == 0:
        raise ValueError("batch is empty")
    return x.reshape(-1, x.shape[-1]).float(), grad_out.reshape(-1, grad_out.shape[-1]).float()


def _check_update_args(tau: float, rho: float, beta2: float) -> None:
    if tau <= 1.0:
        raise ValueError("tau must be greater than 1")
    if rho < 0:
        raise ValueError("rho must be non-negative")
    if not 0.0 <= beta2 < 1.0:
        raise ValueError("beta2 must lie in [0, 1)")


def _ema(row_v: torch.Tensor, col_v: torch.Tensor, row_stat: torch.Tensor, col_stat: torch.Tensor, beta2: float, t: int):
    row_v = beta2 * row_v + (1.0 - beta2) * row_stat
    col_v = beta2 * col_v + (1.0 - beta2) * col_stat
    correct = 1.0 - beta2**t
    return row_v, col_v, row_v / correct, col_v / correct


def _moment_axes(row_hat: torch.Tensor, col_hat: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """sqrt(R_i / mean R) and sqrt(C_j), so sqrt(v_ij) = s_i * t_j."""
    mean_r = row_hat.mean().clamp_min(eps)
    s = (row_hat / mean_r).clamp_min(0).sqrt()
    tcol = col_hat.clamp_min(0).sqrt()
    return s, tcol


def _mean_squares(x: torch.Tensor, grad_out: torch.Tensor, tile_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column mean of g^2 for g = grad_out^T @ x, one K-tile at a time."""
    n = grad_out.shape[1]
    k = x.shape[1]
    row_sumsq = torch.zeros(n, dtype=torch.float32, device=x.device)
    col_sumsq = torch.zeros(k, dtype=torch.float32, device=x.device)
    for j0 in range(0, k, tile_k):
        j1 = min(k, j0 + tile_k)
        tile = grad_out.transpose(0, 1) @ x[:, j0:j1]
        row_sumsq += tile.square().sum(dim=1)
        col_sumsq[j0:j1] = tile.square().sum(dim=0)
    return row_sumsq / k, col_sumsq / n


def _sketch_mean_squares(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    sketch: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased sketch of the same mean squares. Width min(sketch, N, K).

    Ω is [K, s] with E[Ω Ω^T] = I, so ||(g Ω)_i||^2 estimates ||g_i||^2.
    A second draw on the rows estimates each column the same way.
    """
    n = grad_out.shape[1]
    k = x.shape[1]
    width = min(int(sketch), n, k)
    if width < 1:
        raise ValueError("sketch width must be at least 1")
    omega = torch.randn(k, width, generator=generator, dtype=torch.float32) / math.sqrt(width)
    omega = omega.to(device=x.device)
    sketched_rows = grad_out.transpose(0, 1) @ (x @ omega)
    row_stat = sketched_rows.square().sum(dim=1) / k
    psi = torch.randn(n, width, generator=generator, dtype=torch.float32) / math.sqrt(width)
    psi = psi.to(device=x.device)
    sketched_cols = (grad_out @ psi).transpose(0, 1) @ x
    col_stat = sketched_cols.square().sum(dim=0) / n
    return row_stat, col_stat


def _iter_direction(x, grad_out, s, tcol, rho, eps, tile_k):
    k = x.shape[1]
    for j0 in range(0, k, tile_k):
        j1 = min(k, j0 + tile_k)
        tile = grad_out.transpose(0, 1) @ x[:, j0:j1]
        denom = s.unsqueeze(1) * tcol[j0:j1].unsqueeze(0) + eps
        yield j0, j1, -rho * tile / denom


def _subspace_from_tiles(u_factor, v_factor, tiles, leak: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Same subspace step as subspace_step, reading the direction one K-tile at a time."""
    leaked = leak * u_factor
    n, rank = u_factor.shape
    k = v_factor.shape[0]
    if float(leaked.abs().sum()) == 0.0:
        energy = torch.zeros(n, dtype=torch.float32, device=u_factor.device)
        for _j0, _j1, direction in tiles():
            energy += direction.square().sum(dim=1)
        chosen = torch.topk(energy, k=min(rank, n), largest=True).indices
        rows = torch.zeros(rank, k, dtype=torch.float32, device=u_factor.device)
        for j0, j1, direction in tiles():
            rows[:, j0:j1] = direction[chosen, :]
        # topk returns `rank` indices; rows has one row per factor. A short matrix
        # (n < rank) cannot happen: rank is already min(N, K).
        v_new = orth_columns(rows.transpose(0, 1))
        u_new = torch.zeros_like(u_factor)
        for j0, j1, direction in tiles():
            u_new += direction @ v_new[j0:j1]
        return u_new, v_new
    gram = leaked.transpose(0, 1) @ leaked
    ut_left = torch.zeros(k, rank, dtype=torch.float32, device=u_factor.device)
    for j0, j1, direction in tiles():
        ut_left[j0:j1] = direction.transpose(0, 1) @ leaked
    v_new = orth_columns(v_factor @ gram + ut_left)
    mixed = leaked @ (v_factor.transpose(0, 1) @ v_new)
    for j0, j1, direction in tiles():
        mixed += direction @ v_new[j0:j1]
    return mixed, v_new


def _gem_ut(x, grad_out, left, s, tcol, rho):
    """u^T @ left, with u_ij = -rho * g_ij / (s_i * t_j). left is [N, r]."""
    mid = grad_out @ (left / s.unsqueeze(1))
    return -rho * (x.transpose(0, 1) @ mid) / tcol.unsqueeze(1)


def _gem_u(x, grad_out, right, s, tcol, rho):
    """u @ right, right is [K, r]."""
    mid = x @ (right / tcol.unsqueeze(1))
    return -rho * (grad_out.transpose(0, 1) @ mid) / s.unsqueeze(1)


def _subspace_separable(u_factor, v_factor, x, grad_out, s, tcol, rho, leak, generator: torch.Generator):
    """Subspace step whose direction products never form g. Denominator is s_i * t_j."""
    leaked = leak * u_factor
    rank = u_factor.shape[1]
    if float(leaked.abs().sum()) == 0.0:
        probe = orth_columns(torch.randn(u_factor.shape[0], rank, generator=generator, dtype=torch.float32))
        probe = probe.to(device=u_factor.device)
        v_new = orth_columns(_gem_ut(x, grad_out, probe, s, tcol, rho))
        return _gem_u(x, grad_out, v_new, s, tcol, rho), v_new
    ut_left = _gem_ut(x, grad_out, leaked, s, tcol, rho)
    gram = leaked.transpose(0, 1) @ leaked
    v_new = orth_columns(v_factor @ gram + ut_left)
    u_new = leaked @ (v_factor.transpose(0, 1) @ v_new) + _gem_u(x, grad_out, v_new, s, tcol, rho)
    return u_new, v_new


def ttf_step_from_batch(
    factors: TTFFactors,
    x: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    theta: float = DEFAULT_THETA,
    tau: float = DEFAULT_TAU,
    beta2: float = DEFAULT_BETA2,
    spend: float = DEFAULT_SPEND,
    rho: float = 1.0,
    eps: float = DEFAULT_EPS,
    moments: str = "exact",
    sketch: int = DEFAULT_SKETCH,
    tile_k: int = DEFAULT_TILE_K,
    generator: torch.Generator | None = None,
) -> tuple[TTFFactors, int]:
    """One TTF update from activations and grad_out. g = grad_out^T @ x is not stored.

    moments="exact" tiles that product and uses the same denominator as ttf_step
    (s_i * t_j + eps), so the trits match the dense step. moments="sketch" estimates
    the mean squares with a Gaussian sketch and applies u through GEMMs with
    denominator s_i * t_j (scales clamped away from zero). The sketch is the wide-layer path.
    """
    if moments not in ("exact", "sketch"):
        raise ValueError("moments must be 'exact' or 'sketch'")
    if tile_k < 1:
        raise ValueError("tile_k must be positive")
    _check_update_args(tau, rho, beta2)
    flat_x, flat_go = _flatten_pair(x, grad_out)
    n, k = factors.trits.shape
    if flat_go.shape[1] != n or flat_x.shape[1] != k:
        raise ValueError(
            f"batch features {(flat_go.shape[1], flat_x.shape[1])} != trits {(n, k)}"
        )
    if generator is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0)
    t = factors.t + 1
    if moments == "exact":
        row_stat, col_stat = _mean_squares(flat_x, flat_go, tile_k)
    else:
        row_stat, col_stat = _sketch_mean_squares(flat_x, flat_go, sketch, generator)
    row_v, col_v, row_hat, col_hat = _ema(
        factors.row_v.float(), factors.col_v.float(), row_stat, col_stat, beta2, t
    )
    s, tcol = _moment_axes(row_hat, col_hat, eps)
    leak = 1.0 - 1.0 / tau
    u_factor = factors.u_factor.float()
    v_factor = factors.v_factor.float()
    if moments == "exact":
        def tiles():
            return _iter_direction(flat_x, flat_go, s, tcol, rho, eps, tile_k)

        u_new, v_new = _subspace_from_tiles(u_factor, v_factor, tiles, leak)
    else:
        s = s.clamp_min(math.sqrt(eps))
        tcol = tcol.clamp_min(math.sqrt(eps))
        u_new, v_new = _subspace_separable(
            u_factor, v_factor, flat_x, flat_go, s, tcol, rho, leak, generator
        )
    trits, u_new, flips = fire_and_spend(factors.trits, u_new, v_new, theta, spend)
    return TTFFactors(trits, u_new, v_new, row_v, col_v, t), flips


def empty_factors(n: int, k: int, rank: int, *, device=None, dtype=torch.float32, generator: torch.Generator | None = None) -> TTFFactors:
    """Zero trits, empty accumulator, canonical right basis."""
    rank = min(int(rank), int(n), int(k))
    if rank < 1:
        raise ValueError("rank must be at least 1")
    trits = torch.zeros(n, k, dtype=torch.int8, device=device)
    u_factor = torch.zeros(n, rank, dtype=dtype, device=device)
    v_factor = torch.randn(k, rank, dtype=dtype, device=device, generator=generator)
    v_factor = orth_columns(v_factor)
    row_v = torch.zeros(n, dtype=dtype, device=device)
    col_v = torch.zeros(k, dtype=dtype, device=device)
    return TTFFactors(trits, u_factor, v_factor, row_v, col_v, 0)


def _ternary_forward(x: torch.Tensor, trits: torch.Tensor, bias: torch.Tensor | None, bucket: dict) -> torch.Tensor:
    """y = x @ trits^T + bias, without a weight gradient.

    A scalar token that requires grad keeps the output in the graph when x
    and bias do not. Backward stashes grad_out and rebuilds grad_x from the
    trits, so autograd never allocates [N, K] for dL/dT.
    """
    weight = trits.detach().to(dtype=x.dtype)
    token = torch.zeros((), device=x.device, dtype=x.dtype, requires_grad=True)
    mark_bias = bias is not None

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, w, b, mark):
            ctx.bucket = bucket
            ctx.trits = trits
            ctx.mark_bias = mark_bias
            y = F.linear(inp, w, b if mark_bias else None)
            return y + mark * 0

        @staticmethod
        def backward(ctx, grad_out):
            if grad_out is None:
                return None, None, None, None
            ctx.bucket["grad_out"] = grad_out.detach()
            w = ctx.trits.detach().to(dtype=grad_out.dtype)
            grad_x = grad_out @ w
            grad_b = None
            if ctx.mark_bias:
                grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0)
            grad_mark = torch.zeros((), device=grad_out.device, dtype=grad_out.dtype)
            return grad_x, None, grad_b, grad_mark

    bias_in = bias if bias is not None else weight.new_zeros(weight.shape[0])
    return _Fn.apply(x, weight, bias_in, token)


class TTFLinear(nn.Module):
    """Linear layer whose weight is ternary and whose update is TTF.

    Forward uses the trits as the matrix. Backward keeps grad_out and the
    activations; it does not build a weight gradient. There is no shadow
    parameter of shape [N, K]. Bias, when present, is an ordinary parameter
    and is not ternarized. scales=True adds the published float affine
    (row scale, column scale, input center, and the variance scale β).
    adapter_rank adds an additive float low-rank term on the raw input.
    Those floats are Adam parameters. apply_update takes the dense step up
    to 1024² and the sketched batch step above that. store="fp12" snaps the
    accumulator onto the 12-bit grid after each step and keeps a packed trit
    buffer. The matmul still reads the int8 working copy.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = False,
        theta: float = DEFAULT_THETA,
        tau: float = DEFAULT_TAU,
        beta2: float = DEFAULT_BETA2,
        spend: float = DEFAULT_SPEND,
        eps: float = DEFAULT_EPS,
        moments: str = "auto",
        sketch: int = DEFAULT_SKETCH,
        scales: bool = False,
        adapter_rank: int = 0,
        store: str = "fp32",
        device=None,
        seed: int = 0,
    ):
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("features must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = min(int(rank), self.in_features, self.out_features)
        if self.rank < 1:
            raise ValueError("rank must be at least 1")
        if moments not in ("auto", "dense", "exact", "sketch"):
            raise ValueError("moments must be auto, dense, exact, or sketch")
        self.moments = moments
        self.sketch = int(sketch)
        self.theta = float(theta)
        self.tau = float(tau)
        self.beta2 = float(beta2)
        self.spend = float(spend)
        self.eps = float(eps)
        if store not in ("fp32", "fp12"):
            raise ValueError("store must be fp32 or fp12")
        self.store = store
        self.scales = bool(scales)
        self.last_flips = 0
        self._sketch_gen = torch.Generator(device="cpu")
        self._sketch_gen.manual_seed(seed)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        factors = empty_factors(self.out_features, self.in_features, self.rank, generator=generator)
        self.register_buffer("trits", factors.trits)
        self.register_buffer("u_factor", factors.u_factor)
        self.register_buffer("v_factor", factors.v_factor)
        self.register_buffer("row_v", factors.row_v)
        self.register_buffer("col_v", factors.col_v)
        self.register_buffer("n_updates", torch.zeros((), dtype=torch.long))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, device=device))
        else:
            self.register_parameter("bias", None)
        if self.scales:
            self.row_scale = nn.Parameter(torch.ones(self.out_features, device=device))
            self.col_scale = nn.Parameter(torch.ones(self.in_features, device=device))
            self.center = nn.Parameter(torch.zeros(self.in_features, device=device))
        else:
            self.register_parameter("row_scale", None)
            self.register_parameter("col_scale", None)
            self.register_parameter("center", None)
        adapter = int(adapter_rank)
        if adapter < 0:
            raise ValueError("adapter_rank must be non-negative")
        self.adapter_rank = min(adapter, self.in_features, self.out_features)
        if self.adapter_rank:
            bound = 1.0 / math.sqrt(self.in_features)
            self.adapter_a = nn.Parameter(torch.empty(self.out_features, self.adapter_rank, device=device).uniform_(-bound, bound))
            self.adapter_b = nn.Parameter(torch.zeros(self.in_features, self.adapter_rank, device=device))
        else:
            self.register_parameter("adapter_a", None)
            self.register_parameter("adapter_b", None)
        groups = (self.in_features + 4) // 5
        if self.store == "fp12":
            self.register_buffer("packed_trits", torch.zeros(self.out_features, groups, dtype=torch.uint8, device=device))
            self._snap_store()
        else:
            self.register_buffer("packed_trits", None)
        if device is not None:
            self.to(device)
        self._x: torch.Tensor | None = None
        self._bucket: dict | None = None

    def factors(self) -> TTFFactors:
        return TTFFactors(
            self.trits,
            self.u_factor,
            self.v_factor,
            self.row_v,
            self.col_v,
            int(self.n_updates.item()),
        )

    def optimizer_bytes(self) -> int:
        return self.factors().optimizer_bytes()

    def bytes_per_weight(self) -> float:
        return self.factors().bytes_per_weight()

    def stored_bytes(self, store: str | None = None) -> int:
        return self.factors().stored_bytes(self.store if store is None else store)

    def _snap_store(self) -> None:
        """Put the accumulator on the 12-bit grid and refresh the packed trits."""
        if self.store != "fp12":
            return
        self.u_factor.copy_(round_fp12(self.u_factor))
        self.v_factor.copy_(round_fp12(self.v_factor))
        self.packed_trits.copy_(pack_trits(self.trits))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int,
        *,
        theta: float = DEFAULT_THETA,
        tau: float = DEFAULT_TAU,
        beta2: float = DEFAULT_BETA2,
        group_size: int = 128,
        dead_zone: float = 0.5,
        scales: bool = True,
        store: str = "fp32",
        seed: int = 0,
    ) -> "TTFLinear":
        """Trits from the same group codes TernaryLinear would use on this weight.

        With scales, each row scale is that row's mean absolute value divided
        by β, so the matmul starts near the pretrained magnitude. The
        accumulator still starts empty.
        """
        from ternary_ste import ternary_quantize

        layer = cls(
            linear.in_features,
            linear.out_features,
            rank,
            bias=linear.bias is not None,
            theta=theta,
            tau=tau,
            beta2=beta2,
            scales=scales,
            store=store,
            seed=seed,
        )
        eff, _scales = ternary_quantize(linear.weight.detach().float().cpu(), group_size, dead_zone)
        with torch.no_grad():
            layer.trits.copy_(eff.sign().to(dtype=torch.int8))
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.detach().float())
            if scales and layer.row_scale is not None:
                magnitude = linear.weight.detach().float().abs().mean(dim=1).clamp_min(1e-8)
                layer.row_scale.copy_(magnitude / layer.beta())
            if layer.store == "fp12":
                layer._snap_store()
        return layer.to(device=linear.weight.device)

    def beta(self) -> float:
        """Variance scale 1/sqrt(K ρ). Detached from the trit values.

        ρ is the share of nonzero trits. The published layer multiplies the
        matmul by this so a sparse trit matrix does not shrink the activation.
        """
        nonzero = int((self.trits != 0).sum().item())
        share = max(nonzero / float(self.trits.numel()), 1e-6)
        return 1.0 / math.sqrt(self.in_features * share)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        if self.center is not None:
            z = z - self.center
        if self.col_scale is not None:
            z = z * self.col_scale
        self._x = z.detach()
        self._bucket = {}
        # With scales, bias is added after the row scale. Without them it stays
        # inside the matmul, which is the path the dense checks were written for.
        inner_bias = None if self.scales else self.bias
        hidden = _ternary_forward(z, self.trits, inner_bias, self._bucket)
        y = hidden
        if self.scales:
            y = hidden * (self.beta() * self.row_scale)
            if self.bias is not None:
                y = y + self.bias
        if self.adapter_a is not None:
            y = y + (x @ self.adapter_b) @ self.adapter_a.transpose(0, 1)
        return y

    def _resolved_moments(self) -> str:
        if self.moments == "auto":
            if self.trits.numel() <= MAX_DENSE_WEIGHTS:
                return "dense"
            return "sketch"
        return self.moments

    def apply_update(self, rho: float = 1.0) -> int:
        """Flip trits from the latest forward/backward.

        Small layers rebuild dL/dT and take the dense step. Wider layers, and
        moments="sketch", never build that matrix. moments="exact" tiles it and
        matches the dense step.
        """
        bucket = self._bucket
        if self._x is None or bucket is None or "grad_out" not in bucket:
            raise RuntimeError("apply_update requires backward() on this layer's latest forward")
        grad_out = bucket["grad_out"]
        x = self._x
        self._bucket = None
        mode = self._resolved_moments()
        if mode == "dense":
            flat_x, flat_go = _flatten_pair(x, grad_out)
            grad = flat_go.transpose(0, 1) @ flat_x
            updated, flips = ttf_step(
                self.factors(),
                grad,
                theta=self.theta,
                tau=self.tau,
                beta2=self.beta2,
                spend=self.spend,
                rho=rho,
                eps=self.eps,
            )
        else:
            updated, flips = ttf_step_from_batch(
                self.factors(),
                x,
                grad_out,
                theta=self.theta,
                tau=self.tau,
                beta2=self.beta2,
                spend=self.spend,
                rho=rho,
                eps=self.eps,
                moments="exact" if mode == "exact" else "sketch",
                sketch=self.sketch,
                generator=self._sketch_gen,
            )
        self.trits.copy_(updated.trits)
        self.u_factor.copy_(updated.u_factor)
        self.v_factor.copy_(updated.v_factor)
        self.row_v.copy_(updated.row_v)
        self.col_v.copy_(updated.col_v)
        self.n_updates.fill_(updated.t)
        self._snap_store()
        self.last_flips = flips
        return flips
