#!/usr/bin/env python3
"""DiffSynth-Engine WanPipelineConfig runner for Wan2.2 A14B Q4 GGUF.

Invoked by wan_video_generate.run_a14b_gguf_job inside venv-a14b.
Builds WanPipelineConfig directly so t5_path / vae_path are local files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--high-noise", required=True)
    ap.add_argument("--low-noise", required=True)
    ap.add_argument("--t5", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=832)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", choices=("t2v", "i2v"), default="t2v")
    ap.add_argument("--image", default="")
    args = ap.parse_args()

    high = args.high_noise
    low = args.low_noise
    if "high_noise" not in high.lower():
        print(f"high-noise path must contain 'high_noise': {high}", file=sys.stderr)
        return 1
    if "low_noise" not in low.lower():
        print(f"low-noise path must contain 'low_noise': {low}", file=sys.stderr)
        return 1

    from diffsynth_engine import AttnImpl, WanPipelineConfig
    from diffsynth_engine.pipelines import WanVideoPipeline
    from diffsynth_engine.utils.video import save_video

    print(f"PROGRESS:5.0:loading DiffSynth WanPipelineConfig ({args.variant})", flush=True)
    # SDPA: AttnImpl.AUTO can pick flash-attn and abort on SM120 (5080).
    config = WanPipelineConfig(
        model_path=[high, low],
        t5_path=args.t5,
        vae_path=args.vae,
        device="cuda:0",
        offload_mode="cpu_offload",
        parallelism=1,
        dit_attn_impl=AttnImpl.SDPA,
    )
    pipe = WanVideoPipeline.from_pretrained(config)
    print("PROGRESS:25.0:pipeline ready", flush=True)

    # Engine default is 40 steps (T2V cfg 3/4, I2V cfg 3.5). Pass steps when >0.
    kwargs = {
        "prompt": args.prompt,
        "negative_prompt": "",
        "num_frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
    }
    if args.steps > 0:
        kwargs["num_inference_steps"] = args.steps
    if args.variant == "i2v":
        if not args.image:
            print("i2v requires --image", file=sys.stderr)
            return 1
        from PIL import Image

        kwargs["input_image"] = Image.open(args.image).convert("RGB")
        print(f"PROGRESS:28.0:loaded input image {args.image}", flush=True)

    print("PROGRESS:30.0:starting diffusion", flush=True)
    video = pipe(**kwargs)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("PROGRESS:92.0:writing mp4", flush=True)
    save_video(video, str(out), fps=pipe.get_default_fps())
    del pipe
    print("PROGRESS:100.0:done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
