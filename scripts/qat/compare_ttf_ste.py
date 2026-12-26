#!/usr/bin/env python3
"""Toy comparison of TTF against the in-tree straight-through ternary linear.

Same regression, same ±1 teacher, same initial signs. TTF stores trits and a
low-rank accumulator. STE stores an fp32 shadow and Adam moments. This is a
CPU check that the update moves toward the teacher and that the state is
smaller. It is not the 0.8B recovery run.

    python3 scripts/qat/compare_ttf_ste.py
    python3 scripts/qat/compare_ttf_ste.py --steps 200 --theta 16 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ternary_ste import TernaryLinear  # noqa: E402
from ttf_update import TTFLinear, master_reference_bytes  # noqa: E402


def _signs(n: int, k: int, generator: torch.Generator) -> torch.Tensor:
    bits = torch.randint(0, 2, (n, k), generator=generator)
    return bits.mul(2).sub(1).to(torch.int8)


def _batch(teacher: torch.Tensor, batch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch, teacher.shape[1], generator=generator)
    y = x @ teacher.t().float()
    return x, y


@torch.no_grad()
def _eval_mse(predict, teacher: torch.Tensor, generator: torch.Generator, batches: int = 4, batch: int = 64) -> float:
    total = 0.0
    for _ in range(batches):
        x, y = _batch(teacher, batch, generator)
        total += float(F.mse_loss(predict(x), y))
    return total / batches


def _match_rate(weight: torch.Tensor, teacher: torch.Tensor) -> float:
    pred = weight.detach().sign().to(torch.int8)
    return float((pred == teacher).float().mean())


def _ste_bytes(layer: TernaryLinear, opt: torch.optim.Optimizer) -> int:
    n = layer.weight.numel() * layer.weight.element_size()
    for state in opt.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                n += value.numel() * value.element_size()
    return n


def run_pair(
    *,
    steps: int = 1000,
    seed: int = 0,
    n: int = 32,
    k: int = 32,
    rank: int = 4,
    theta: float = 16.0,
    batch: int = 64,
    ste_lr: float = 3e-2,
) -> dict:
    """Train one TTF linear and one STE linear on a fixed ±1 teacher."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    teacher = _signs(n, k, gen).float()
    start = _signs(n, k, gen)

    ttf = TTFLinear(k, n, rank=rank, bias=False, theta=theta, seed=seed)
    with torch.no_grad():
        ttf.trits.copy_(start)

    ste = TernaryLinear(k, n, bias=False)
    with torch.no_grad():
        ste.weight.copy_(start.float())
    opt = torch.optim.AdamW(ste.parameters(), lr=ste_lr)

    val_gen = torch.Generator()
    val_gen.manual_seed(seed + 10_000)
    train_gen = torch.Generator()
    train_gen.manual_seed(seed + 20_000)

    def ttf_predict(x, layer=ttf):
        return layer(x)

    def ste_predict(x, layer=ste):
        return layer(x)

    ttf_loss_0 = _eval_mse(ttf_predict, teacher, val_gen)
    ste_loss_0 = _eval_mse(ste_predict, teacher, val_gen)
    ttf_match_0 = _match_rate(ttf.trits, teacher.to(torch.int8))
    ste_match_0 = _match_rate(ste.effective_weight(), teacher)

    flips = 0
    for _ in range(steps):
        x, y = _batch(teacher, batch, train_gen)
        loss = F.mse_loss(ttf(x), y)
        loss.backward()
        flips += ttf.apply_update(rho=1.0)

        opt.zero_grad(set_to_none=True)
        ste_loss = F.mse_loss(ste(x), y)
        ste_loss.backward()
        opt.step()

    val_gen.manual_seed(seed + 10_000)
    ttf_loss_1 = _eval_mse(ttf_predict, teacher, val_gen)
    ste_loss_1 = _eval_mse(ste_predict, teacher, val_gen)
    weights = n * k
    ste_bytes = _ste_bytes(ste, opt)
    return {
        "steps": steps,
        "seed": seed,
        "shape": [n, k],
        "rank": rank,
        "theta": theta,
        "weights": weights,
        "master_reference_bytes": master_reference_bytes(weights),
        "ttf": {
            "loss_start": ttf_loss_0,
            "loss_end": ttf_loss_1,
            "match_start": ttf_match_0,
            "match_end": _match_rate(ttf.trits, teacher.to(torch.int8)),
            "flips": flips,
            "optimizer_bytes": ttf.optimizer_bytes(),
            "bytes_per_weight": ttf.bytes_per_weight(),
            "parameters": [name for name, _ in ttf.named_parameters()],
        },
        "ste": {
            "loss_start": ste_loss_0,
            "loss_end": ste_loss_1,
            "match_start": ste_match_0,
            "match_end": _match_rate(ste.effective_weight(), teacher),
            "optimizer_bytes": ste_bytes,
            "bytes_per_weight": ste_bytes / weights,
        },
    }


def _print_report(report: dict) -> None:
    ttf = report["ttf"]
    ste = report["ste"]
    print(
        f"shape {report['shape']} rank {report['rank']} theta {report['theta']} "
        f"steps {report['steps']} seed {report['seed']}"
    )
    print(
        f"TTF  loss {ttf['loss_start']:.4f} -> {ttf['loss_end']:.4f}  "
        f"match {ttf['match_start']:.3f} -> {ttf['match_end']:.3f}  "
        f"flips {ttf['flips']}  {ttf['bytes_per_weight']:.2f} B/weight"
    )
    print(
        f"STE  loss {ste['loss_start']:.4f} -> {ste['loss_end']:.4f}  "
        f"match {ste['match_start']:.3f} -> {ste['match_end']:.3f}  "
        f"{ste['bytes_per_weight']:.2f} B/weight"
    )
    print(
        f"master-weight reference {report['master_reference_bytes']} B "
        f"({report['master_reference_bytes'] / report['weights']:.0f} B/weight)"
    )


def _cycle_batch(vocab: int, length: int, batch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens that count upward mod vocab. The next token is determined."""
    start = torch.randint(0, vocab, (batch,), generator=generator)
    index = start[:, None] + torch.arange(length + 1)
    tokens = index.remainder(vocab)
    return tokens[:, :-1], tokens[:, 1:]


class _NextLM(nn.Module):
    """Embedding, one ternary hidden, float head. The hidden is the only difference."""

    def __init__(self, vocab: int, width: int, kind: str, seed: int, theta: float):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, width)
        nn.init.normal_(self.emb.weight, std=0.02)
        if kind == "ttf":
            self.hidden = TTFLinear(
                width, width, rank=min(4, width), bias=False, theta=theta, tau=100.0, seed=seed
            )
        else:
            self.hidden = TernaryLinear(width, width, bias=False)
            nn.init.zeros_(self.hidden.weight)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(self.emb(tokens)))


def _next_nll(model: nn.Module, vocab: int, length: int, batches: int, batch: int, generator: torch.Generator) -> float:
    total = 0.0
    with torch.no_grad():
        for _ in range(batches):
            src, tgt = _cycle_batch(vocab, length, batch, generator)
            logits = model(src)
            total += float(F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1)))
    return total / batches


def run_next_token(
    *,
    steps: int = 80,
    seed: int = 0,
    vocab: int = 16,
    width: int = 16,
    length: int = 8,
    batch: int = 32,
    theta: float = 2.0,
    lr: float = 3e-2,
) -> dict:
    """Next-token loss on a counting sequence. Same tokens for TTF and STE.

    Both hiddens start at zero. Embeddings and heads start equal. This is the
    shape of the recovery comparison at a size that fits a CPU test. It is not
    the 0.8B Qwen run.
    """
    torch.manual_seed(seed)
    ttf = _NextLM(vocab, width, "ttf", seed, theta)
    ste = _NextLM(vocab, width, "ste", seed, theta)
    with torch.no_grad():
        ste.emb.weight.copy_(ttf.emb.weight)
        ste.head.weight.copy_(ttf.head.weight)
    ttf_opt = torch.optim.AdamW(ttf.parameters(), lr=lr)
    ste_opt = torch.optim.AdamW(ste.parameters(), lr=lr)
    val = torch.Generator().manual_seed(seed + 1)
    train = torch.Generator().manual_seed(seed + 2)
    ttf_0 = _next_nll(ttf, vocab, length, 4, batch, val)
    val.manual_seed(seed + 1)
    ste_0 = _next_nll(ste, vocab, length, 4, batch, val)
    flips = 0
    for _ in range(steps):
        src, tgt = _cycle_batch(vocab, length, batch, train)
        flat_tgt = tgt.reshape(-1)
        ttf_loss = F.cross_entropy(ttf(src).reshape(-1, vocab), flat_tgt)
        ttf_loss.backward()
        flips += ttf.hidden.apply_update(rho=1.0)
        ttf_opt.step()
        ttf_opt.zero_grad(set_to_none=True)

        ste_opt.zero_grad(set_to_none=True)
        ste_loss = F.cross_entropy(ste(src).reshape(-1, vocab), flat_tgt)
        ste_loss.backward()
        ste_opt.step()
    val.manual_seed(seed + 1)
    ttf_1 = _next_nll(ttf, vocab, length, 4, batch, val)
    val.manual_seed(seed + 1)
    ste_1 = _next_nll(ste, vocab, length, 4, batch, val)
    return {
        "steps": steps,
        "seed": seed,
        "vocab": vocab,
        "width": width,
        "theta": theta,
        "ttf": {"nll_start": ttf_0, "nll_end": ttf_1, "flips": flips},
        "ste": {"nll_start": ste_0, "nll_end": ste_1},
    }


def _print_next(report: dict) -> None:
    ttf = report["ttf"]
    ste = report["ste"]
    print(
        f"next-token vocab {report['vocab']} width {report['width']} "
        f"theta {report['theta']} steps {report['steps']} seed {report['seed']}"
    )
    print(f"TTF  nll {ttf['nll_start']:.4f} -> {ttf['nll_end']:.4f}  flips {ttf['flips']}")
    print(f"STE  nll {ste['nll_start']:.4f} -> {ste['nll_end']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Toy TTF vs STE ternary update")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--theta", type=float, default=16.0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--ste-lr", type=float, default=3e-2)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--next-token", action="store_true", help="score next-token NLL instead of the matrix fit")
    args = parser.parse_args()
    if args.next_token:
        report = run_next_token(steps=args.steps, seed=args.seed, theta=args.theta, batch=args.batch, lr=args.ste_lr)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_next(report)
        return
    report = run_pair(
        steps=args.steps,
        seed=args.seed,
        n=args.n,
        k=args.k,
        rank=args.rank,
        theta=args.theta,
        batch=args.batch,
        ste_lr=args.ste_lr,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()
