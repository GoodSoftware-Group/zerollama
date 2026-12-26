#!/usr/bin/env python3
"""Next-token recovery of a local causal LM: TTF body against STE body.

Same tokens, same frozen embeddings and output head. Body linears start from
the group ternary codes in ternary_ste.py, which is what train_ternary_qat.py
installs. TTF then flips trits. STE Adam-steps the shadow.

The published target is Qwen3.5-0.8B. This script runs whatever checkpoint
you pass. The default is the local Pythia-410M snapshot plus WikiText-2,
which is the pair already on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ternary_ste import TernaryLinear  # noqa: E402
from ttf_update import TTFLinear  # noqa: E402

# Output projection stays float so the loss is not dominated by a vocab-sized ternary.
_SKIP = frozenset({"lm_head", "embed_out"})


def _snapshot(root: Path) -> Path | None:
    snaps = sorted(p for p in root.glob("snapshots/*") if p.is_dir())
    return snaps[-1] if snaps else None


def default_model() -> str:
    root = Path.home() / ".cache/huggingface/hub/models--EleutherAI--pythia-410m"
    snap = _snapshot(root)
    if snap is None or not (snap / "config.json").is_file():
        raise SystemExit("no local Pythia-410M snapshot; pass --model")
    return str(snap)


def default_wikitext(split: str) -> Path:
    root = Path.home() / ".cache/huggingface/hub/datasets--Salesforce--wikitext"
    hits = sorted(root.glob(f"snapshots/*/wikitext-2-raw-v1/{split}-*.parquet"))
    if not hits:
        raise SystemExit(f"no local WikiText-2 {split} parquet; pass --train and --valid")
    return hits[-1]


def replace_body(model: nn.Module, kind: str, *, rank: int, theta: float, tau: float) -> int:
    """Swap every body Linear. kind is ttf or ste."""
    replaced = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in _SKIP or not isinstance(child, nn.Linear):
                continue
            if kind == "ttf":
                module = TTFLinear.from_linear(child, rank=rank, theta=theta, tau=tau, scales=True)
            elif kind == "ste":
                module = TernaryLinear.from_linear(child)
            else:
                raise ValueError("kind must be ttf or ste")
            setattr(parent, name, module)
            replaced += 1
    return replaced


def _read_text(path: Path, limit: int) -> str:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["text"])
    parts = []
    for text in table.column("text").to_pylist():
        if text and text.strip():
            parts.append(text.strip())
        if len(parts) >= limit:
            break
    return "\n".join(parts)


def token_windows(tokenizer, text: str, seq: int, count: int) -> list[torch.Tensor]:
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    windows = []
    start = 0
    for _ in range(count):
        if start + seq > int(ids.numel()):
            break
        windows.append(ids[start : start + seq].unsqueeze(0))
        start += seq
    if not windows:
        raise SystemExit(f"tokenized text is shorter than seq={seq}")
    return windows


def _nll(model: nn.Module, batch: torch.Tensor, device: torch.device) -> float:
    model.eval()
    batch = batch.to(device)
    with torch.no_grad():
        loss = model(input_ids=batch, labels=batch).loss
    return float(loss)


def _ttf_layers(model: nn.Module) -> list[TTFLinear]:
    return [module for module in model.modules() if isinstance(module, TTFLinear)]


def train_student(
    model: nn.Module,
    kind: str,
    train: list[torch.Tensor],
    valid: torch.Tensor,
    *,
    device: torch.device,
    lr: float,
) -> dict:
    model.to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    before = _nll(model, valid, device)
    flips = 0
    model.train()
    for batch in train:
        batch = batch.to(device)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        if kind == "ttf":
            for layer in _ttf_layers(model):
                flips += layer.apply_update(rho=1.0)
        opt.step()
    after = _nll(model, valid, device)
    ternary = True
    if kind == "ttf":
        for layer in _ttf_layers(model):
            values = set(layer.trits.unique().tolist())
            ternary = ternary and values <= {-1, 0, 1}
    return {"nll_before": before, "nll_after": after, "flips": flips, "trits_ternary": ternary}


def run(args: argparse.Namespace) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train_text = _read_text(Path(args.train), limit=400)
    valid_text = _read_text(Path(args.valid), limit=80)
    train = token_windows(tokenizer, train_text, args.seq, args.steps)
    valid = token_windows(tokenizer, valid_text, args.seq, 1)[0]
    report = {
        "model": args.model,
        "device": str(device),
        "steps": len(train),
        "seq": args.seq,
        "rank": args.rank,
        "theta": args.theta,
        "tau": args.tau,
        "lr": args.lr,
    }
    for kind in ("ttf", "ste"):
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.float32)
        replaced = replace_body(model, kind, rank=args.rank, theta=args.theta, tau=args.tau)
        print(f"{kind}: replaced {replaced} body linears", flush=True)
        stats = train_student(model, kind, train, valid, device=device, lr=args.lr)
        stats["linears"] = replaced
        report[kind] = stats
        print(
            f"{kind}: nll {stats['nll_before']:.4f} -> {stats['nll_after']:.4f} flips {stats['flips']}",
            flush=True,
        )
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TTF vs STE next-token recovery on a local causal LM")
    parser.add_argument("--model", default="")
    parser.add_argument("--train", default="")
    parser.add_argument("--valid", default="")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--theta", type=float, default=16.0)
    parser.add_argument("--tau", type=float, default=1000.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    args.model = args.model or default_model()
    args.train = args.train or str(default_wikitext("train"))
    args.valid = args.valid or str(default_wikitext("validation"))
    report = run(args)
    if args.json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
