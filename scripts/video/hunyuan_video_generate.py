#!/usr/bin/env python3
"""HunyuanVideo 1.5 wrapper for zerollama run_script jobs.

Two branches (Go picks via HUNYUAN_VARIANT / HUNYUAN_PROFILE):
  - CUDA: official generate.py (WORLD_SIZE=1). Must set CUDA_VISIBLE_DEVICES before
    the child starts — generate.py calls torch.cuda.set_device at import.
  - MLX: pocketai-video CLI from PocketAiHub/HunyuanVideo-1.5-Distilled-MLX (bf16).

Contract:
  - Env from server/video_hunyuan.go; output at HUNYUAN_OUTPUT_PATH / VIDEO_OUTPUT_PATH.
  - PROGRESS: lines + TRAINING_COMPLETE for the training worker protocol.
  - No stale-mp4 fallback.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def progress(pct: float, msg: str) -> None:
    print(f"PROGRESS:{pct:.1f}:{msg}", flush=True)


def env_str(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


_LOAD_LOG_PROGRESS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"Creating.*[Pp]ipeline|create_pipeline", re.I), 8, "creating pipeline"),
    (re.compile(r"loading.*text.?encoder|Qwen", re.I), 14, "loading text encoder"),
    (re.compile(r"loading.*vae|VAE", re.I), 20, "loading VAE"),
    (re.compile(r"loading.*transformer|DiT", re.I), 26, "loading transformer"),
    (re.compile(r"Generating|inference|Sampling", re.I), 30, "starting diffusion"),
    (re.compile(r"Saving|Writing|imageio", re.I), 94, "writing mp4"),
]


def progress_from_log_line(line: str, last_pct: float) -> float | None:
    for pattern, pct, msg in _LOAD_LOG_PROGRESS:
        if pattern.search(line):
            if pct > last_pct:
                progress(pct, msg)
                return pct
            return None
    return None


def map_diffusion_progress(tqdm_pct: float) -> float:
    return 30.0 + max(0.0, min(100.0, tqdm_pct)) * 0.60


_TQDM_RE = re.compile(r"(\d+)%\|")


def kill_process_group(proc: subprocess.Popen[str]) -> None:
    """SIGKILL the child and its descendants, leaving this wrapper alive.

    The child stays in the wrapper session so a worker timeout killpg reaps it too.
    """
    import signal

    def descendants(pid: int) -> list[int]:
        try:
            out = subprocess.check_output(
                ["pgrep", "-P", str(pid)],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return []
        kids: list[int] = []
        for line in out.split():
            try:
                child = int(line)
            except ValueError:
                continue
            kids.append(child)
            kids.extend(descendants(child))
        return kids

    for pid in reversed(descendants(proc.pid)):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def drain_subprocess(proc: subprocess.Popen[str], wait_timeout: float) -> int:
    last_pct = 0.0
    deadline = time.monotonic() + wait_timeout
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stderr.write(line)
            sys.stderr.flush()
            got = progress_from_log_line(line, last_pct)
            if got is not None:
                last_pct = got
            m = _TQDM_RE.search(line)
            if m:
                mapped = map_diffusion_progress(float(m.group(1)))
                if mapped > last_pct:
                    progress(mapped, "diffusion")
                    last_pct = mapped
            if time.monotonic() > deadline:
                eprint(f"subprocess timed out after {wait_timeout}s")
                kill_process_group(proc)
                return 124
        code = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
        return int(code)
    except subprocess.TimeoutExpired:
        kill_process_group(proc)
        return 124


def prepare_cuda_env(python_bin: str) -> dict[str, str]:
    """Best-fit single GPU pin before generate.py imports torch.cuda."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("WORLD_SIZE", "1")
    env.setdefault("RANK", "0")
    env.setdefault("LOCAL_RANK", "0")
    # Prefer the Hunyuan venv site-packages.
    env.pop("PYTHONPATH", None)
    if not env.get("CUDA_VISIBLE_DEVICES", "").strip():
        try:
            scripts_dir = Path(__file__).resolve().parent
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            from cuda_device import pick_cuda_device

            device = pick_cuda_device(override_env="HUNYUAN_CUDA_DEVICE")
            if device is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(device)
                eprint(f"Hunyuan CUDA pin: CUDA_VISIBLE_DEVICES={device}")
        except Exception as exc:  # noqa: BLE001 — placement is best-effort
            eprint(f"warning: CUDA pin failed ({exc}); leaving all devices visible")
    return env


def build_cuda_cmd(
    *,
    python_bin: str,
    generate_py: Path,
    prompt: str,
    out: Path,
    model_path: str,
    resolution: str,
    aspect_ratio: str,
    frames: int,
    steps: int,
    dtype: str,
    seed: int,
    image_path: str | None,
) -> list[str]:
    cmd = [
        python_bin,
        str(generate_py),
        "--prompt",
        prompt,
        "--resolution",
        resolution,
        "--model_path",
        model_path,
        "--aspect_ratio",
        aspect_ratio,
        "--video_length",
        str(frames),
        "--num_inference_steps",
        str(steps),
        "--dtype",
        dtype,
        "--seed",
        str(seed),
        "--output_path",
        str(out),
        "--cfg_distilled",
        "true",
        "--offloading",
        "true",
        "--group_offloading",
        "true",
        "--overlap_group_offloading",
        "false",
        "--sr",
        "false",
        "--rewrite",
        "false",
        "--save_generation_config",
        "false",
        "--use_sageattn",
        "false",
        "--sparse_attn",
        "false",
    ]
    if image_path:
        cmd.extend(["--image_path", image_path])
    return cmd


def run_cuda_job() -> int:
    prompt = env_str("HUNYUAN_PROMPT")
    out_path = env_str("HUNYUAN_OUTPUT_PATH") or env_str("VIDEO_OUTPUT_PATH")
    repo = env_str("HUNYUAN_REPO")
    ckpt = env_str("HUNYUAN_CKPT_DIR")
    generate_py = env_str("HUNYUAN_GENERATE_PY")
    python_bin = env_str("HUNYUAN_PYTHON") or sys.executable
    if not prompt or not out_path or not repo or not ckpt:
        eprint("HUNYUAN_PROMPT, HUNYUAN_OUTPUT_PATH, HUNYUAN_REPO, HUNYUAN_CKPT_DIR required")
        return 1
    gen = Path(generate_py).expanduser() if generate_py else Path(repo).expanduser() / "generate.py"
    if not gen.is_file():
        eprint(f"generate.py missing: {gen}")
        return 1
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    frames = int(env_str("HUNYUAN_FRAMES") or env_str("VIDEO_FRAMES") or "121")
    steps = int(env_str("HUNYUAN_STEPS") or "50")
    resolution = env_str("HUNYUAN_RESOLUTION") or "480p"
    aspect = env_str("HUNYUAN_ASPECT_RATIO") or "16:9"
    dtype = env_str("HUNYUAN_DTYPE") or "bf16"
    seed_s = env_str("HUNYUAN_SEED") or env_str("VIDEO_SEED") or "123"
    seed = int(seed_s) if seed_s else 123
    image = env_str("HUNYUAN_IMAGE") or env_str("VIDEO_IMAGE") or ""
    wait_timeout = float(env_str("HUNYUAN_SUBPROCESS_TIMEOUT") or "7200")

    cmd = build_cuda_cmd(
        python_bin=python_bin,
        generate_py=gen,
        prompt=prompt,
        out=out,
        model_path=str(Path(ckpt).expanduser()),
        resolution=resolution,
        aspect_ratio=aspect,
        frames=frames,
        steps=steps,
        dtype=dtype,
        seed=seed,
        image_path=image or None,
    )
    progress(0, "starting HunyuanVideo 1.5 CUDA")
    eprint(f"Hunyuan CUDA: {' '.join(cmd[:6])}… frames={frames} steps={steps} aspect={aspect}")
    sub_env = prepare_cuda_env(python_bin)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path(repo).expanduser()),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        eprint(f"failed to launch generate.py: {exc}")
        return 1
    code = drain_subprocess(proc, wait_timeout)
    if code != 0:
        return code
    if not out.is_file() or out.stat().st_size < 1024:
        eprint(f"Hunyuan output missing or too small: {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def probe_mlx_cli_help(cli: str) -> str:
    """Return --help text (best-effort). Used to pick flag aliases on gated packs."""
    try:
        proc = subprocess.run(
            [cli, "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def mlx_flag(help_text: str, *candidates: str, default: str) -> str:
    """Pick the first flag name that appears in --help; else default."""
    for name in candidates:
        # Match whole flag tokens so --output does not match --output-path alone incorrectly;
        # prefer longer exact names first by caller order. Help often wraps flags in [...].
        if re.search(rf"(?:^|[\s\[\|]){re.escape(name)}(?=[\s\]\|,=/]|$)", help_text):
            return name
    return default


def build_mlx_cmd(
    *,
    cli: str,
    prompt: str,
    out: Path,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int | None,
    help_text: str = "",
) -> list[str]:
    """PocketAI pocketai-video CLI (positional prompt).

    Plan default: pocketai-video "<prompt>" --output --width --height --frames --steps.
    If --help shows Wan-style aliases (--output-path / --num-frames), use those instead.
    """
    out_flag = mlx_flag(help_text, "--output-path", "--output", default="--output")
    frames_flag = mlx_flag(help_text, "--num-frames", "--frames", default="--frames")
    steps_flag = mlx_flag(help_text, "--num-inference-steps", "--steps", default="--steps")
    cmd = [
        cli,
        prompt,
        out_flag,
        str(out),
        "--width",
        str(width),
        "--height",
        str(height),
        frames_flag,
        str(frames),
        steps_flag,
        str(steps),
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    return cmd


def run_mlx_job() -> int:
    prompt = env_str("HUNYUAN_PROMPT")
    out_path = env_str("HUNYUAN_OUTPUT_PATH") or env_str("VIDEO_OUTPUT_PATH")
    pack = env_str("HUNYUAN_MLX_DIR")
    python_bin = env_str("HUNYUAN_PYTHON") or sys.executable
    cli = env_str("HUNYUAN_MLX_CLI")
    if not prompt or not out_path:
        eprint("HUNYUAN_PROMPT and HUNYUAN_OUTPUT_PATH are required")
        return 1
    if not pack:
        eprint("HUNYUAN_MLX_DIR is required")
        return 1
    pack_path = Path(pack).expanduser()
    if not pack_path.is_dir():
        eprint(f"MLX pack missing: {pack_path}")
        return 1
    if not cli:
        cand = Path(python_bin).parent / "pocketai-video"
        if cand.is_file():
            cli = str(cand)
    if not cli or not Path(cli).is_file() or cli.endswith("python") or cli.endswith("python3"):
        eprint("pocketai-video CLI missing in venv-hunyuan15-mlx")
        return 1

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    width = int(env_str("HUNYUAN_WIDTH") or "832")
    height = int(env_str("HUNYUAN_HEIGHT") or "480")
    frames = int(env_str("HUNYUAN_FRAMES") or env_str("VIDEO_FRAMES") or "81")
    steps = int(env_str("HUNYUAN_STEPS") or "10")
    seed_s = env_str("HUNYUAN_SEED") or env_str("VIDEO_SEED")
    seed = int(seed_s) if seed_s else None
    wait_timeout = float(env_str("HUNYUAN_SUBPROCESS_TIMEOUT") or "14400")
    help_text = probe_mlx_cli_help(cli)

    cmd = build_mlx_cmd(
        cli=cli,
        prompt=prompt,
        out=out,
        width=width,
        height=height,
        frames=frames,
        steps=steps,
        seed=seed,
        help_text=help_text,
    )
    progress(0, "starting HunyuanVideo 1.5 MLX bf16")
    eprint(f"Hunyuan MLX: {width}x{height} frames={frames} steps={steps} cwd={pack_path}")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(pack_path),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        eprint(f"failed to launch pocketai-video: {exc}")
        return 1
    code = drain_subprocess(proc, wait_timeout)
    if code != 0:
        return code
    if not out.is_file() or out.stat().st_size < 1024:
        eprint(f"Hunyuan MLX output missing or too small: {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def is_mlx_profile(profile: str, variant: str) -> bool:
    """PocketAI path. An explicit CUDA variant wins over a name that merely contains mlx."""
    p = profile.strip().lower()
    v = variant.strip().lower()
    if v in ("t2v", "i2v"):
        return False
    if v in ("t2v-mlx", "mlx"):
        return True
    return p == "hunyuanvideo-1.5-t2v-mlx" or p.endswith("/hunyuanvideo-1.5-t2v-mlx")


def main() -> int:
    profile = env_str("HUNYUAN_PROFILE")
    variant = env_str("HUNYUAN_VARIANT")
    if is_mlx_profile(profile, variant):
        return run_mlx_job()
    return run_cuda_job()


if __name__ == "__main__":
    raise SystemExit(main())
