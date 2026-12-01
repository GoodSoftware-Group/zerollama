#!/usr/bin/env python3
"""Wan text-to-video wrapper for zerollama run_script jobs.

Why a wrapper instead of calling generate.py from Go:
  - Upstream CLI flags differ by Wan version (e.g. Wan2.2 --convert_model_dtype).
  - We need PROGRESS: lines and TRAINING_COMPLETE for the existing training worker protocol.
  - The Wan venv must run generate.py; the embedded training interpreter does not ship PyTorch/Wan.

Contract:
  - Env from server/video_generate.go (WAN_*); output at WAN_OUTPUT_PATH (--save_file).
  - No "find latest mp4" fallback—serving a stale file from an old run would be a security/UX bug.
  - Inner wait bounded by WAN_SUBPROCESS_TIMEOUT (aligned with job timeout).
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


# Upstream log lines → progress before tqdm diffusion (5–30%).
_LOAD_LOG_PROGRESS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"Creating WanT2V pipeline", re.I), 8, "creating pipeline"),
    (re.compile(r"loading .*t5", re.I), 12, "loading T5 encoder"),
    (re.compile(r"loading .*VAE", re.I), 18, "loading VAE"),
    (re.compile(r"Creating WanModel", re.I), 22, "loading diffusion model"),
    (re.compile(r"Generating video", re.I), 26, "starting diffusion"),
    (re.compile(r"released T5 encoder", re.I), 28, "prompt encoded"),
    (re.compile(r"VAE decode on CPU", re.I), 91, "decoding video"),
    (re.compile(r"Saving generated video", re.I), 94, "writing mp4"),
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
    """Map Wan 0–100% diffusion bar into wrapper band 30–90%."""
    return 30.0 + max(0.0, min(100.0, tqdm_pct)) * 0.60


def wan_size(size: str, task: str | None = None) -> str:
    """Wan CLI uses WxH with asterisk, e.g. 832*480.

    WHY remap for ti2v-5B: upstream only allows 1280*704 / 704*1280 (720P TI2V).
    Our older 16g default 832x480 is valid for Wan2.1 T2V but rejected by TI2V.

    Animate: generate.py SUPPORTED_SIZES is only 1280*720 / 720*1280 (orientation flag).
    The real pixels come from preprocess --resolution_area (may be smaller).
    """
    out = size.replace("x", "*").replace("X", "*")
    if task and "ti2v" in task.lower():
        allowed = {"1280*704", "704*1280"}
        if out not in allowed:
            eprint(f"TI2V size {out} unsupported; remapping to 1280*704")
            return "1280*704"
    if task and "animate" in task.lower():
        return animate_generate_size(out)
    return out


def animate_generate_size(size_star: str) -> str:
    """Legal generate.py --size from orientation only (do not force smaller areas up)."""
    parts = size_star.replace("x", "*").split("*")
    try:
        w, h = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return "1280*720"
    if w >= h:
        return "1280*720"
    return "720*1280"


def animate_resolution_area(size: str) -> tuple[int, int]:
    """Preprocess --resolution_area width height from WAN_SIZE."""
    s = size.lower().replace("*", "x")
    parts = s.split("x")
    if len(parts) != 2:
        return 1280, 720
    try:
        w, h = int(parts[0]), int(parts[1])
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    return 1280, 720


def profile_task(profile: str) -> str:
    p = profile.strip().lower()
    if p in ("wan2.1-t2v-1.3b", "wan2.1-t2v", "t2v-1.3b"):
        return "t2v-1.3B"
    if p in ("wan2.2-ti2v-5b", "wan2.2-ti2v", "ti2v-5b"):
        return "ti2v-5B"
    if p in ("wan-dancer-14b", "wan-dancer", "dancer-14b", "dancer"):
        return "dancer-14B"
    if p in ("wan2.2-animate-2-mlx", "animate-2-mlx", "animate2-mlx"):
        return "animate-2-mlx"
    if p in ("wan2.2-animate-2-14b", "wan2.2-animate-2", "animate-2-14b", "animate2"):
        return "animate-2-14B"
    if p in ("wan2.2-animate-14b", "wan2.2-animate", "animate-14b", "animate"):
        return "animate-14B"
    if p in ("wan2.2-t2v-a14b", "wan2.2-i2v-a14b", "t2v-a14b", "i2v-a14b"):
        return "a14b-gguf"
    if p in ("wan2.2-t2v-a14b-mlx", "t2v-a14b-mlx", "a14b-mlx"):
        return "a14b-mlx"
    raise ValueError(f"unsupported WAN_PROFILE: {profile}")


def wan_python() -> str:
    """Return the Python interpreter to use for generate.py.

    Priority (highest first):
    1. WAN_PYTHON env var — operator-specified interpreter or venv path
    2. WAN_VENV env var — directory of a venv; uses <venv>/bin/python3
    3. <WAN_REPO>/../venv/bin/python3 — convention from install_wan_video.sh
    4. sys.executable — fallback (likely wrong if running from embedded Python)
    """
    if p := os.environ.get("WAN_PYTHON", "").strip():
        return p
    if venv := os.environ.get("WAN_VENV", "").strip():
        return str(Path(venv) / "bin" / "python3")
    wan_repo = os.environ.get("WAN_REPO", "").strip()
    if wan_repo:
        default_venv = Path(wan_repo).parent / "venv" / "bin" / "python3"
        if default_venv.is_file():
            return str(default_venv)
    return sys.executable


def wan_subprocess_env() -> dict[str, str]:
    """Env for generate.py: Wan venv torch only, not embed training PYTHONPATH."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if venv := os.environ.get("WAN_VENV", "").strip():
        env["VIRTUAL_ENV"] = str(Path(venv).expanduser())
    repo = os.environ.get("WAN_REPO", "").strip()
    if repo:
        env["PYTHONPATH"] = str(Path(repo).expanduser())
    # SM120 flash_attn builds often SIGABRT; SDPA is stable (see scripts/video/patch_wan_attention_sdpa.py).
    if env.get("WAN_FORCE_SDPA", "").lower() not in ("1", "true", "yes"):
        if os.environ.get("ZEROLLAMA_WAN_FORCE_SDPA", "1").lower() not in ("0", "false", "no"):
            env["WAN_FORCE_SDPA"] = "1"
    # SM120 cuDNN conv workaround: see scripts/video/wan_torch_compat.py (probe at install).
    if v := os.environ.get("WAN_DISABLE_CUDNN", "").strip():
        env["WAN_DISABLE_CUDNN"] = v
    elif os.environ.get("ZEROLLAMA_WAN_DISABLE_CUDNN", "").strip():
        env["WAN_DISABLE_CUDNN"] = os.environ["ZEROLLAMA_WAN_DISABLE_CUDNN"].strip()
    if os.environ.get("ZEROLLAMA_WAN_VAE_CPU", "").lower() in ("0", "false", "no"):
        if v := os.environ.get("WAN_VAE_CPU", "").strip():
            env["WAN_VAE_CPU"] = v
        else:
            env["WAN_VAE_CPU"] = "0"
    elif v := os.environ.get("WAN_VAE_CPU", "").strip():
        env["WAN_VAE_CPU"] = v
    else:
        # Default on without Go/mmgp policy: GPU VAE needs ~15G contiguous with full DiT.
        env["WAN_VAE_CPU"] = "1"
    # mmgp flags first — VAE force depends on whether DiT is budget-paged.
    for key in ("WAN_MMGP", "WAN_MMGP_PROFILE", "WAN_MMGP_QUANTIZE"):
        if v := os.environ.get(key, "").strip():
            env[key] = v
    if "WAN_MMGP" not in env:
        if v := os.environ.get("ZEROLLAMA_WAN_MMGP", "").strip():
            env["WAN_MMGP"] = v
    if "WAN_MMGP_PROFILE" not in env:
        if v := os.environ.get("ZEROLLAMA_WAN_MMGP_PROFILE", "").strip():
            env["WAN_MMGP_PROFILE"] = v
    if "WAN_MMGP_QUANTIZE" not in env:
        if v := os.environ.get("ZEROLLAMA_WAN_MMGP_QUANTIZE", "").strip():
            env["WAN_MMGP_QUANTIZE"] = v
    # WHY: stock TI2V DiT+VAE OOMs on 16GB when DiT is fully resident. Under mmgp the DiT
    # is budget-paged — CPU VAE then fights mmgp for host RAM and can OOM-kill serve.
    # Honor Go's WAN_ALLOW_GPU_VAE / WAN_VAE_CPU=0 when mmgp is on; only force CPU VAE
    # for TI2V when mmgp is off and GPU VAE was not explicitly allowed.
    profile = os.environ.get("WAN_PROFILE", "").strip().lower()
    mmgp_on = env.get("WAN_MMGP", "").lower() in ("1", "true", "yes")
    allow_gpu = (
        os.environ.get("WAN_ALLOW_GPU_VAE", "").lower() in ("1", "true", "yes")
        or env.get("WAN_ALLOW_GPU_VAE", "").lower() in ("1", "true", "yes")
    )
    if allow_gpu:
        env["WAN_ALLOW_GPU_VAE"] = "1"
    # Stock TI2V without mmgp keeps the VAE on CPU (DiT + GPU VAE OOMs a 16GB card).
    # Do not apply that to every wan2.2 name, and do not override an explicit WAN_VAE_CPU=0.
    explicit_vae = os.environ.get("WAN_VAE_CPU", "").strip().lower()
    if (
        "ti2v" in profile
        and not mmgp_on
        and not allow_gpu
        and explicit_vae not in ("0", "false", "no")
    ):
        env["WAN_VAE_CPU"] = "1"
    # Thread caps — leave cores for zerollama serve (Go sets WAN_OMP_NUM_THREADS).
    omp = (os.environ.get("WAN_OMP_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS") or "2").strip() or "2"
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "WAN_OMP_NUM_THREADS",
    ):
        env.setdefault(k, omp)
    if v := os.environ.get("WAN_RLIMIT_AS_GIB", "").strip():
        env["WAN_RLIMIT_AS_GIB"] = v
    if v := os.environ.get("WAN_UNLOAD_T5", "").strip():
        env["WAN_UNLOAD_T5"] = v
    elif os.environ.get("ZEROLLAMA_WAN_UNLOAD_T5", "1").lower() not in ("0", "false", "no"):
        env.setdefault("WAN_UNLOAD_T5", "1")
    return env


def prepare_wan_subprocess_env(python_bin: str, *, pin_cuda_device: bool = True) -> dict[str, str]:
    """Build env for wan_generate_entry; sanitize LD so torch uses bundled cuDNN.

    pin_cuda_device: best-fit single GPU (default). Animate-2 / Wan-Dancer must pass
    False so torchrun/NCCL sees the full visible set (world_size == device_count()).
    """
    env = wan_subprocess_env()
    # Best-fit (+ migrate irodori only under solvable contention). See cuda_device.py.
    if pin_cuda_device and not env.get("CUDA_VISIBLE_DEVICES", "").strip():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from cuda_device import pick_cuda_device

        device = pick_cuda_device(override_env="WAN_CUDA_DEVICE")
        env["CUDA_VISIBLE_DEVICES"] = device
        eprint(f"Wan using CUDA_VISIBLE_DEVICES={device}")
    from wan_torch_compat import sanitize_ld_library_path_for_pytorch

    return sanitize_ld_library_path_for_pytorch(env, python=python_bin)


def list_keyframe_images(keyframe_dir: Path) -> list[Path]:
    if not keyframe_dir.is_dir():
        return []
    files = [
        p
        for p in sorted(keyframe_dir.iterdir())
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    ]
    return files


def build_generate_cmd(
    *,
    python_bin: str,
    entry_py: Path,
    task: str,
    size: str,
    ckpt_path: Path,
    prompt: str,
    frames: str,
    steps: str,
    out: Path,
    seed: str,
    offload: bool,
    t5_cpu: bool,
    convert_dtype: bool,
    profile: str,
    image: Path | None,
    src_root_path: Path | None = None,
    refert_num: str | None = None,
    replace_flag: bool = False,
    use_relighting_lora: bool = False,
) -> list[str]:
    cmd = [
        python_bin,
        str(entry_py),
        "--task",
        task,
        "--size",
        wan_size(size, task=task),
        "--ckpt_dir",
        str(ckpt_path),
        "--prompt",
        prompt,
        "--frame_num",
        str(frames),
        "--sample_steps",
        str(steps),
        "--save_file",
        str(out),
    ]
    if seed:
        cmd.extend(["--base_seed", seed])
    cmd.extend(["--offload_model", "True" if offload else "False"])
    if t5_cpu:
        cmd.append("--t5_cpu")
    if convert_dtype and profile.strip().lower().startswith("wan2.2"):
        cmd.append("--convert_model_dtype")
    if image is not None:
        cmd.extend(["--image", str(image)])
    if src_root_path is not None:
        cmd.extend(["--src_root_path", str(src_root_path)])
    if refert_num:
        cmd.extend(["--refert_num", str(refert_num)])
    if replace_flag:
        cmd.append("--replace_flag")
    if use_relighting_lora:
        cmd.append("--use_relighting_lora")
    return cmd


def build_animate_preprocess_cmd(
    *,
    python_bin: str,
    preprocess_py: Path,
    process_ckpt: Path,
    video_path: Path,
    refer_path: Path,
    save_path: Path,
    resolution_area: tuple[int, int],
    fps: int,
    replace: bool,
) -> list[str]:
    cmd = [
        python_bin,
        str(preprocess_py),
        "--ckpt_path",
        str(process_ckpt),
        "--video_path",
        str(video_path),
        "--refer_path",
        str(refer_path),
        "--save_path",
        str(save_path),
        "--resolution_area",
        str(resolution_area[0]),
        str(resolution_area[1]),
        "--fps",
        str(fps),
    ]
    if replace:
        cmd.append("--replace_flag")
    else:
        # Basic retarget without FLUX.1-Kontext-dev (not shipped with the HF snapshot).
        cmd.append("--retarget_flag")
    return cmd


def ffmpeg_trim_driving(src: Path, dst: Path, max_seconds: float) -> int:
    """Trim driving video to max_seconds and rewrite as H.264 yuv420p for decord."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-t",
        str(max_seconds),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dst),
    ]
    eprint("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        eprint(proc.stderr[-2000:] if proc.stderr else "ffmpeg trim failed")
        return proc.returncode
    if not output_mp4_ok(dst):
        eprint(f"ffmpeg trim produced no video at {dst}")
        return 1
    return 0


def ffmpeg_trim_driving_keep_audio(src: Path, dst: Path, max_seconds: float) -> int:
    """Trim driving video for Animate-2; keep audio when present (pipeline muxes tpl_audio).

    Use -t only (no -shortest): a shorter audio track must not cut the driving video.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-t",
        str(max_seconds),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(dst),
    ]
    eprint("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Source may have no audio track; retry video-only without dropping success.
        eprint("ffmpeg keep-audio trim failed; retrying without audio")
        cmd_no_a = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-t",
            str(max_seconds),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ]
        eprint("running: " + " ".join(cmd_no_a))
        proc = subprocess.run(cmd_no_a, capture_output=True, text=True)
        if proc.returncode != 0:
            eprint(proc.stderr[-2000:] if proc.stderr else "ffmpeg trim failed")
            return proc.returncode
    if not output_mp4_ok(dst):
        eprint(f"ffmpeg trim produced no video at {dst}")
        return 1
    return 0


def build_animate2_demo_cmd(
    *,
    python_bin: str,
    demo_py: Path,
    config_py: Path,
    prompt: str,
    refer_img: Path,
    refer_video: Path,
    width: int,
    height: int,
    fps: int,
    clip_len: int,
    steps: int,
    guide_scale: float,
    seed: str,
    output_dir: Path,
) -> list[str]:
    """Argv for infer/wan_animate_2_demo.py (appearance caption + image + driving video)."""
    cmd = [
        python_bin,
        str(demo_py),
        "--prompt",
        prompt,
        "--refer-img-file",
        str(refer_img),
        "--refer-video-file",
        str(refer_video),
        "--config",
        str(config_py),
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        str(fps),
        "--clip_len",
        str(clip_len),
        "--step",
        str(steps),
        "--sample_guide_scale",
        str(guide_scale),
        "--output-dir",
        str(output_dir),
    ]
    if seed.strip():
        cmd.extend(["--seed", seed.strip()])
    return cmd


def find_animate2_results_mp4(output_dir: Path, *, not_before: float | None = None) -> Path | None:
    """Demo writes session_*/results.mp4. A file from an earlier attempt is not this run."""
    if not output_dir.is_dir():
        return None
    candidates: list[Path] = []
    for path in output_dir.glob("session_*/results.mp4"):
        if not path.is_file():
            continue
        if not_before is not None and path.stat().st_mtime < not_before:
            continue
        candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def animate2_result_accepted(code: int, results: Path | None) -> bool:
    """Exit 0 alone is not success, and a leftover mp4 does not excuse a failed demo."""
    return code == 0 and results is not None and results.is_file()


def run_animate2_job(
    *,
    python_bin: str,
    repo_path: Path,
    ckpt_path: Path,
    prompt: str,
    out: Path,
    seed: str,
    sub_env: dict[str, str],
) -> int:
    """Run Wan-Animate-2 demo; leave all GPUs visible (NCCL/FSDP world = device_count)."""
    refer = Path(os.environ.get("WAN_REFER_IMAGE") or os.environ.get("VIDEO_REFER_IMAGE") or "").expanduser()
    driving = Path(
        os.environ.get("WAN_DRIVING_VIDEO") or os.environ.get("VIDEO_DRIVING_VIDEO") or ""
    ).expanduser()
    if not refer.is_file():
        eprint(f"WAN_REFER_IMAGE not found: {refer}")
        return 1
    if not driving.is_file():
        eprint(f"WAN_DRIVING_VIDEO not found: {driving}")
        return 1

    demo_py = repo_path / "infer" / "wan_animate_2_demo.py"
    config_py = repo_path / "infer" / "wan_animate_2.yaml"
    if not demo_py.is_file():
        eprint(f"Animate-2 demo not found at {demo_py}")
        return 1
    if not config_py.is_file():
        eprint(f"Animate-2 config not found at {config_py}")
        return 1

    ckpts_link = repo_path / "ckpts"
    if not ckpts_link.exists():
        eprint(
            f"Animate-2 ckpts missing at {ckpts_link} — "
            "install with ./scripts/video/install_wan_video.sh --profile animate2 "
            f"(expected symlink to {ckpt_path})"
        )
        return 1

    width = int(os.environ.get("WAN_WIDTH") or "720")
    height = int(os.environ.get("WAN_HEIGHT") or "1280")
    fps = int(os.environ.get("WAN_FPS") or "24")
    clip_len = int(os.environ.get("WAN_CLIP_LEN") or os.environ.get("WAN_FRAMES") or "81")
    steps = int(os.environ.get("WAN_STEPS") or "40")
    guide = float(os.environ.get("WAN_SAMPLE_GUIDE_SCALE") or "3.0")
    max_seconds = float(os.environ.get("WAN_MAX_SECONDS") or "5")

    work = out.parent / f"{out.stem}_animate2_work"
    work.mkdir(parents=True, exist_ok=True)
    trimmed = work / "driving_trim.mp4"
    demo_out = work / "demo_out"
    demo_out.mkdir(parents=True, exist_ok=True)

    progress(2, f"trimming driving video to {max_seconds:.0f}s (keep audio)")
    if code := ffmpeg_trim_driving_keep_audio(driving, trimmed, max_seconds):
        return code

    # Do not pin CUDA_VISIBLE_DEVICES — demo sets world_size = WORLD_SIZE * device_count().
    sub_env = dict(sub_env)
    sub_env["WAN_VAE_CPU"] = "0"
    sub_env["WAN_MMGP"] = "0"
    sub_env["PYTHONPATH"] = str(repo_path) + (
        os.pathsep + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else ""
    )

    cmd = build_animate2_demo_cmd(
        python_bin=python_bin,
        demo_py=demo_py,
        config_py=config_py,
        prompt=prompt,
        refer_img=refer,
        refer_video=trimmed,
        width=width,
        height=height,
        fps=fps,
        clip_len=clip_len,
        steps=steps,
        guide_scale=guide,
        seed=seed,
        output_dir=demo_out,
    )
    progress(10, "launching wan_animate_2_demo.py")
    eprint("running: " + " ".join(cmd))
    eprint(f"cwd={repo_path / 'infer'} PYTHONPATH={repo_path}")

    timeout_raw = os.environ.get("WAN_SUBPROCESS_TIMEOUT", "").strip()
    wait_timeout: float | None = None
    if timeout_raw:
        try:
            wait_timeout = max(1.0, float(timeout_raw))
        except ValueError:
            pass

    started = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_path / "infer"),
        env={**os.environ, **sub_env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    last_pct = 10.0
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(line, flush=True)
        if bumped := progress_from_log_line(line, last_pct):
            last_pct = max(last_pct, bumped)

    try:
        code = proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        eprint("wan_animate_2_demo.py timed out")
        _kill_process_group(proc)
        return 1

    results = find_animate2_results_mp4(demo_out, not_before=started)
    if not animate2_result_accepted(code, results):
        eprint(
            f"Animate-2 results.mp4 missing under {demo_out}/session_*/ "
            f"(demo exit code {code}; a leftover mp4 is not this run)"
        )
        return 1 if code == 0 else code

    progress(96, "collecting Animate-2 output")
    import shutil

    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(results, out)
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


DANCER_STYLE_PROMPTS = {
    "chinese": ("古典舞_global.txt", "古典舞_local.txt"),
    "kpop": ("kpop_global.txt", "kpop_local.txt"),
    "street": ("街舞_global.txt", "街舞_local.txt"),
    "tap": ("踢踏舞_global.txt", "踢踏舞_local.txt"),
    "latin": ("拉丁舞_global.txt", "拉丁舞_local.txt"),
}


def output_mp4_ok(path: Path) -> bool:
    """A finished clip is a real file, not a 0-byte path generate.py or ffmpeg left behind."""
    return path.is_file() and path.stat().st_size >= 1024


def dancer_stage_accepted(code: int, mp4: Path) -> bool:
    """Torchrun exit 0 and the stage file must both be true. A partial mp4 is not a stage."""
    return code == 0 and mp4.is_file() and mp4.stat().st_size >= 1024


def count_visible_cuda_devices() -> int:
    """Count GPUs torchrun should use (respect CUDA_VISIBLE_DEVICES; do not pin)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [p for p in cvd.split(",") if p.strip() != ""]
        return len(parts)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return len([ln for ln in proc.stdout.splitlines() if ln.strip()])
    except FileNotFoundError:
        pass
    return 0


def dancer_final_name(image_path: Path, music_path: Path) -> str:
    return f"{image_path.stem}_{music_path.stem}"


def dancer_global_mp4_name(final_name: str, seed: int | str, timestamp: str) -> str:
    return f"{final_name}_seed{seed}_{timestamp}.mp4"


def dancer_local_mp4_name(final_name: str, seed: int | str, timestamp: str) -> str:
    return f"{final_name}_{timestamp}_seed{seed}.mp4"


def dancer_canvas_hw() -> tuple[int, int]:
    """Return (height, width) for Wan-Dancer; upstream defaults 1280×720 (portrait)."""
    h = int(os.environ.get("WAN_HEIGHT") or "0")
    w = int(os.environ.get("WAN_WIDTH") or "0")
    if h > 0 and w > 0:
        return h, w
    size = (os.environ.get("WAN_SIZE") or os.environ.get("VIDEO_SIZE") or "720x1280").lower()
    size = size.replace("*", "x")
    parts = size.split("x")
    if len(parts) == 2:
        try:
            # Manifest / API size is width×height (720x1280). Upstream CLI is --width/--height.
            width, height = int(parts[0]), int(parts[1])
            if width > 0 and height > 0:
                return height, width
        except ValueError:
            pass
    return 1280, 720


def build_dancer_torchrun_cmd(
    *,
    python_bin: str,
    script_rel: str,
    nproc: int,
    master_port: int,
    image_path: Path,
    music_path: Path,
    prompt_path: Path,
    output_folder: Path,
    timestamp: str,
    steps: int,
    cfg_scale: int,
    seed: int | str,
    height: int = 1280,
    width: int = 720,
    global_video_path: Path | None = None,
) -> list[str]:
    """Argv for torchrun gen_video_global.py / gen_video_local.py (cwd = repo root)."""
    cmd = [
        python_bin,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={nproc}",
        "--master_addr=127.0.0.1",
        f"--master_port={master_port}",
        "--nnodes=1",
        "--node_rank=0",
        script_rel,
        "--seed",
        str(seed),
        "--image_path",
        str(image_path),
        "--prompt_path",
        str(prompt_path),
        "--music_path",
        str(music_path),
        "--output_folder",
        str(output_folder),
        "--timestamp",
        timestamp,
        "--num_inference_steps",
        str(steps),
        "--cfg_scale",
        str(cfg_scale),
        "--height",
        str(height),
        "--width",
        str(width),
    ]
    if global_video_path is not None:
        cmd.extend(["--global_video_path", str(global_video_path)])
    return cmd


def ffmpeg_trim_music(src: Path, dst: Path, max_seconds: float) -> int:
    """Trim audio/music to max_seconds as PCM wav for Wan-Dancer (librosa/soundfile)."""
    import shutil

    if max_seconds <= 0:
        shutil.copy2(src, dst)
        return 0
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-t",
        str(max_seconds),
        "-vn",
        "-acodec",
        "pcm_s16le",
        str(dst),
    ]
    eprint("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        eprint(proc.stderr[-2000:] if proc.stderr else "ffmpeg music trim failed")
        return proc.returncode
    return 0


def write_dancer_prompt_files(
    *,
    repo_path: Path,
    work: Path,
    prompt: str,
    style: str,
) -> tuple[Path, Path]:
    """Return (global_prompt_path, local_prompt_path)."""
    style = style.strip().lower()
    if style:
        if style not in DANCER_STYLE_PROMPTS:
            raise ValueError(f"unknown dance style {style!r}")
        g_name, l_name = DANCER_STYLE_PROMPTS[style]
        g_src = repo_path / "gen_video" / "prompt" / g_name
        l_src = repo_path / "gen_video" / "prompt" / l_name
        if not g_src.is_file() or not l_src.is_file():
            raise FileNotFoundError(f"dance style prompts missing under {repo_path / 'gen_video' / 'prompt'}")
        return g_src, l_src
    # No style: write the user caption for both stages (upstream appends its own fps phrase).
    g_path = work / "prompt_global.txt"
    l_path = work / "prompt_local.txt"
    text = prompt.strip() + "\n"
    g_path.write_text(text, encoding="utf-8")
    l_path.write_text(text, encoding="utf-8")
    return g_path, l_path


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """SIGKILL the child and its descendants. Do not kill the wrapper's session.

    A new session would escape the training worker's killpg when the job times out.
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


def run_dancer_torchrun(cmd: list[str], *, cwd: Path, env: dict[str, str], wait_timeout: float | None) -> int:
    eprint("running: " + " ".join(cmd))
    eprint(f"cwd={cwd}")
    # Stay in this process group so a worker timeout killpg reaps torchrun too.
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    last_pct = 10.0
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print(line, flush=True)
            if bumped := progress_from_log_line(line, last_pct):
                last_pct = max(last_pct, bumped)
        try:
            return proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            eprint("torchrun timed out; killing process group")
            _kill_process_group(proc)
            return 1
    except Exception:
        _kill_process_group(proc)
        raise


def a14b_canvas_hw(*, default: tuple[int, int] = (480, 832)) -> tuple[int, int]:
    """Return (width, height) for A14B jobs from WAN_WIDTH/HEIGHT or WAN_SIZE."""
    w = int(os.environ.get("WAN_WIDTH", "0") or "0")
    h = int(os.environ.get("WAN_HEIGHT", "0") or "0")
    if w > 0 and h > 0:
        return w, h
    size = (os.environ.get("WAN_SIZE") or os.environ.get("VIDEO_SIZE") or "").strip()
    if "x" in size.lower():
        parts = size.lower().replace("*", "x").split("x")
        if len(parts) == 2:
            try:
                return int(parts[0]), int(parts[1])
            except ValueError:
                pass
    return default


def build_a14b_gguf_config_kwargs(
    *,
    high_noise: str,
    low_noise: str,
    t5_path: str,
    vae_path: str,
    device: str = "cuda:0",
) -> dict:
    """Kwargs for WanPipelineConfig (DiffSynth-Engine 0.7.0). Paths must contain high_noise/low_noise."""
    high_l = high_noise.lower()
    low_l = low_noise.lower()
    if "high_noise" not in high_l:
        raise ValueError(f"high-noise path must contain 'high_noise': {high_noise}")
    if "low_noise" not in low_l:
        raise ValueError(f"low-noise path must contain 'low_noise': {low_noise}")
    return {
        "model_path": [high_noise, low_noise],
        "t5_path": t5_path,
        "vae_path": vae_path,
        "device": device,
        "offload_mode": "cpu_offload",
        "parallelism": 1,
        "dit_attn_impl": "sdpa",  # AttnImpl.SDPA — avoid flash-attn abort on SM120
    }


def run_a14b_gguf_job(
    *,
    python_bin: str,
    prompt: str,
    out: Path,
    seed: str,
    sub_env: dict[str, str],
) -> int:
    """Run DiffSynth-Engine WanPipelineConfig Q4 A14B (T2V or I2V). Never calls generate.py."""
    high = (sub_env.get("WAN_A14B_HIGH_NOISE") or "").strip()
    low = (sub_env.get("WAN_A14B_LOW_NOISE") or "").strip()
    t5 = (sub_env.get("WAN_A14B_T5") or "").strip()
    vae = (sub_env.get("WAN_A14B_VAE") or "").strip()
    variant = (sub_env.get("WAN_A14B_VARIANT") or "t2v").strip().lower()
    image = (
        sub_env.get("WAN_A14B_INPUT_IMAGE")
        or sub_env.get("WAN_IMAGE")
        or sub_env.get("VIDEO_IMAGE")
        or ""
    ).strip()
    if not high or not low or not t5 or not vae:
        eprint("WAN_A14B_HIGH_NOISE, WAN_A14B_LOW_NOISE, WAN_A14B_T5, WAN_A14B_VAE are required")
        return 1
    if variant == "i2v" and not image:
        eprint("wan2.2-i2v-a14b requires WAN_A14B_INPUT_IMAGE")
        return 1
    for p in (high, low, t5, vae):
        if not Path(p).is_file():
            eprint(f"missing weight file: {p}")
            return 1

    width, height = a14b_canvas_hw()
    frames = int(sub_env.get("WAN_FRAMES") or sub_env.get("VIDEO_FRAMES") or "81")
    steps = int(sub_env.get("WAN_STEPS") or "40")
    seed_i = int(seed) if str(seed).strip() else 42
    wait_timeout = float(sub_env.get("WAN_SUBPROCESS_TIMEOUT") or "7200")

    # Inline runner in the DiffSynth venv (imports diffsynth_engine).
    runner = Path(__file__).resolve().parent / "_wan_a14b_diffsynth_run.py"
    if not runner.is_file():
        # Write a one-shot inline via -c would be huge; ship sibling module below.
        eprint(f"missing DiffSynth runner helper: {runner}")
        return 1

    cmd = [
        python_bin,
        str(runner),
        "--high-noise",
        high,
        "--low-noise",
        low,
        "--t5",
        t5,
        "--vae",
        vae,
        "--prompt",
        prompt,
        "--output",
        str(out),
        "--width",
        str(width),
        "--height",
        str(height),
        "--frames",
        str(frames),
        "--steps",
        str(steps),
        "--seed",
        str(seed_i),
        "--variant",
        variant,
    ]
    if image:
        cmd.extend(["--image", image])

    progress(0, f"starting Wan A14B Q4 ({variant})")
    eprint(f"DiffSynth A14B: {width}x{height} frames={frames} steps={steps}")
    env = dict(sub_env)
    env.pop("PYTHONPATH", None)
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        eprint(f"failed to launch DiffSynth runner: {exc}")
        return 1
    last_pct = 0.0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print(line, flush=True)
            if bumped := progress_from_log_line(line, last_pct):
                last_pct = max(last_pct, bumped)
        try:
            code = proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            eprint("A14B DiffSynth timed out; killing process group")
            _kill_process_group(proc)
            return 1
    except Exception:
        _kill_process_group(proc)
        raise
    if code != 0:
        return code
    if not out.is_file() or out.stat().st_size < 1024:
        eprint(f"A14B output missing or too small: {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def build_a14b_mlx_cmd(
    *,
    cli: str,
    model_dir: str,
    precision: str,
    prompt: str,
    out: Path,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int,
) -> list[str]:
    """CLI for PocketAI pocketai-wan-video (MLX bf16 pack)."""
    return [
        cli,
        "--model-dir",
        precision,
        "--prompt",
        prompt,
        "--width",
        str(width),
        "--height",
        str(height),
        "--num-frames",
        str(frames),
        "--steps",
        str(steps),
        "--guide-scale",
        "3,4",
        "--scheduler",
        "unipc",
        "--seed",
        str(seed),
        "--output-path",
        str(out),
    ]


def run_animate2_mlx_job(
    *,
    python_bin: str,
    prompt: str,
    out: Path,
    seed: str,
    sub_env: dict[str, str],
) -> int:
    """Run Animate-2 MLX via animate2-mlx engine.generate_cli. No CUDA / Comfy / pose.

    CUDA contract: options.frames = segment clip_len; options.max_seconds trims the drive.
    """
    mlx_dir = (sub_env.get("WAN_ANIMATE2_MLX_DIR") or sub_env.get("WAN_CKPT_DIR") or "").strip()
    if not mlx_dir:
        eprint("WAN_ANIMATE2_MLX_DIR is required")
        return 1
    mlx_path = Path(mlx_dir).expanduser().resolve()
    if not (mlx_path / "mlx" / "animate2_dit.safetensors").is_file():
        eprint(f"Animate-2 MLX DiT missing under {mlx_path}/mlx/")
        return 1
    refer = (sub_env.get("WAN_REFER_IMAGE") or sub_env.get("VIDEO_REFER_IMAGE") or "").strip()
    drive = (sub_env.get("WAN_DRIVING_VIDEO") or sub_env.get("VIDEO_DRIVING_VIDEO") or "").strip()
    if not refer or not Path(refer).is_file():
        eprint("WAN_REFER_IMAGE (staged reference image) is required")
        return 1
    if not drive or not Path(drive).is_file():
        eprint("WAN_DRIVING_VIDEO (staged driving video) is required")
        return 1
    width = int(sub_env.get("WAN_WIDTH") or "0")
    height = int(sub_env.get("WAN_HEIGHT") or "0")
    clip_len = int(sub_env.get("WAN_CLIP_LEN") or sub_env.get("WAN_FRAMES") or "37")
    steps = int(sub_env.get("WAN_STEPS") or "10")
    fps = float(sub_env.get("WAN_FPS") or "16")
    max_seconds = float(sub_env.get("WAN_MAX_SECONDS") or "5")
    seed_i = int(seed) if str(seed).strip() else 42
    prompt_ref = (sub_env.get("WAN_PROMPT_REF") or prompt).strip()
    wait_timeout = float(sub_env.get("WAN_SUBPROCESS_TIMEOUT") or "7200")

    cmd = [
        python_bin,
        "-u",
        "-m",
        "engine.generate_cli",
        "--ref",
        refer,
        "--drive",
        drive,
        "--prompt",
        prompt,
        "--prompt-ref",
        prompt_ref,
        "--out",
        str(out),
        "--width",
        str(width),
        "--height",
        str(height),
        "--clip-len",
        str(clip_len),
        "--max-seconds",
        str(max_seconds),
        "--steps",
        str(steps),
        "--fps",
        str(fps),
        "--seed",
        str(seed_i),
        "--solver",
        "unipc",
    ]
    eprint(
        f"animate2-mlx: {width}x{height} clip_len={clip_len} max_seconds={max_seconds} "
        f"steps={steps} fps={fps} cwd={mlx_path}"
    )
    job_env = dict(sub_env)
    # engine package lives at animate2-mlx/; vendor mlx_video is on engine.__path__
    prev = job_env.get("PYTHONPATH", "")
    job_env["PYTHONPATH"] = str(mlx_path) + (os.pathsep + prev if prev else "")
    job_env["PYTHONUNBUFFERED"] = "1"
    progress(0, "starting Wan Animate-2 MLX")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(mlx_path),
            env=job_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        eprint(f"failed to launch Animate-2 MLX runner: {exc}")
        return 1
    last_pct = 0.0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print(line, flush=True)
            if bumped := progress_from_log_line(line, last_pct):
                last_pct = max(last_pct, bumped)
        try:
            code = proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            eprint("Animate-2 MLX timed out; killing process group")
            _kill_process_group(proc)
            return 1
    except Exception:
        _kill_process_group(proc)
        raise
    if code != 0:
        return code
    if not out.is_file() or out.stat().st_size < 512:
        eprint(f"Animate-2 MLX output missing or too small: {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def run_a14b_mlx_job(
    *,
    python_bin: str,
    prompt: str,
    out: Path,
    seed: str,
    sub_env: dict[str, str],
) -> int:
    """Run MLX bf16 A14B on Apple UMA via pocketai-wan-video. Never calls DiffSynth or generate.py."""
    pack = (sub_env.get("WAN_A14B_MLX_DIR") or "").strip()
    precision = (sub_env.get("WAN_A14B_MLX_MODEL") or "bf16").strip()
    cli = (sub_env.get("WAN_A14B_MLX_CLI") or "").strip()
    if not pack:
        eprint("WAN_A14B_MLX_DIR is required")
        return 1
    pack_path = Path(pack)
    model_subdir = pack_path / precision
    if not model_subdir.is_dir():
        eprint(f"MLX precision dir missing: {model_subdir}")
        return 1
    if not cli:
        cand = Path(python_bin).parent / "pocketai-wan-video"
        if cand.is_file():
            cli = str(cand)
        else:
            cli = python_bin
            # python -m entry if console script missing
    # Honor Go WAN_WIDTH/HEIGHT. Fallback is landscape 832x480 (never rewrite a set canvas).
    width, height = a14b_canvas_hw(default=(832, 480))
    frames = int(sub_env.get("WAN_FRAMES") or sub_env.get("VIDEO_FRAMES") or "81")
    steps = int(sub_env.get("WAN_STEPS") or "40")
    seed_i = int(seed) if str(seed).strip() else 42
    wait_timeout = float(sub_env.get("WAN_SUBPROCESS_TIMEOUT") or "14400")

    if cli.endswith("python3") or cli.endswith("python"):
        eprint("pocketai-wan-video CLI missing in venv-a14b-mlx")
        return 1

    cmd = build_a14b_mlx_cmd(
        cli=cli,
        model_dir=pack,
        precision=precision,
        prompt=prompt,
        out=out,
        width=width,
        height=height,
        frames=frames,
        steps=steps,
        seed=seed_i,
    )
    progress(0, "starting Wan A14B MLX bf16")
    eprint(f"MLX A14B: {width}x{height} frames={frames} steps={steps} cwd={pack}")
    env = dict(sub_env)
    env.pop("PYTHONPATH", None)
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
        eprint(f"failed to launch MLX runner: {exc}")
        return 1
    last_pct = 0.0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print(line, flush=True)
            if bumped := progress_from_log_line(line, last_pct):
                last_pct = max(last_pct, bumped)
        try:
            code = proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            eprint("A14B MLX timed out; killing process group")
            _kill_process_group(proc)
            return 1
    except Exception:
        _kill_process_group(proc)
        raise
    if code != 0:
        return code
    if not out.is_file() or out.stat().st_size < 1024:
        eprint(f"A14B MLX output missing or too small: {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def run_dancer_job(
    *,
    python_bin: str,
    repo_path: Path,
    ckpt_path: Path,
    prompt: str,
    out: Path,
    seed: str,
    sub_env: dict[str, str],
) -> int:
    """Run Wan-Dancer global then local torchrun over all visible GPUs (exactly 8)."""
    refer = Path(
        os.environ.get("WAN_REFER_IMAGE")
        or os.environ.get("VIDEO_REFER_IMAGE")
        or os.environ.get("WAN_IMAGE")
        or os.environ.get("VIDEO_IMAGE")
        or ""
    ).expanduser()
    music = Path(os.environ.get("WAN_MUSIC") or os.environ.get("VIDEO_MUSIC") or "").expanduser()
    if not refer.is_file():
        eprint(f"WAN_REFER_IMAGE not found: {refer}")
        return 1
    if not music.is_file():
        eprint(f"WAN_MUSIC not found: {music}")
        return 1

    global_py = repo_path / "gen_video" / "gen_video_global.py"
    local_py = repo_path / "gen_video" / "gen_video_local.py"
    if not global_py.is_file() or not local_py.is_file():
        eprint(f"Wan-Dancer gen_video scripts missing under {repo_path / 'gen_video'}")
        return 1

    models_link = repo_path / "models" / "Wan-AI" / "Wan-Dancer-14B"
    if not models_link.exists():
        eprint(
            f"Dancer model path missing at {models_link} — "
            "install with ./scripts/video/install_wan_video.sh --profile dancer "
            f"(expected symlink to {ckpt_path})"
        )
        return 1

    nproc = count_visible_cuda_devices()
    if nproc != 8:
        eprint(f"wan-dancer-14b requires exactly 8 visible CUDA GPUs; got {nproc}")
        return 1

    seed_i = int(seed) if str(seed).strip() else 0
    global_steps = int(os.environ.get("WAN_DANCER_GLOBAL_STEPS") or os.environ.get("WAN_STEPS") or "48")
    local_steps = int(os.environ.get("WAN_DANCER_LOCAL_STEPS") or "24")
    cfg_scale = int(os.environ.get("WAN_CFG_SCALE") or "5")
    max_seconds = float(os.environ.get("WAN_MAX_SECONDS") or "60")
    style = (os.environ.get("WAN_DANCE_STYLE") or "").strip().lower()
    timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"

    work = out.parent / f"{out.stem}_dancer_work"
    work.mkdir(parents=True, exist_ok=True)
    trimmed = work / "music_trim.wav"
    global_out = work / "global_video"
    local_out = work / "final_video"
    global_out.mkdir(parents=True, exist_ok=True)
    local_out.mkdir(parents=True, exist_ok=True)

    progress(2, f"trimming music to {max_seconds:.0f}s")
    trim_code = ffmpeg_trim_music(music, trimmed, max_seconds)
    if trim_code != 0:
        return trim_code
    if not trimmed.is_file():
        eprint(f"trimmed music missing: {trimmed}")
        return 1

    try:
        prompt_global, prompt_local = write_dancer_prompt_files(
            repo_path=repo_path, work=work, prompt=prompt, style=style
        )
    except (ValueError, FileNotFoundError) as err:
        eprint(str(err))
        return 1

    # Stage media with stable stems for upstream final_name = image_stem_music_stem.
    staged_img = work / f"ref{refer.suffix.lower() or '.png'}"
    staged_music = work / f"music{trimmed.suffix.lower()}"
    import shutil

    shutil.copy2(refer, staged_img)
    shutil.copy2(trimmed, staged_music)

    sub_env = dict(sub_env)
    sub_env["WAN_FORCE_SDPA"] = "0"
    sub_env["ZEROLLAMA_WAN_FORCE_SDPA"] = "0"
    sub_env["WAN_VAE_CPU"] = "0"
    sub_env["WAN_MMGP"] = "0"
    sub_env.pop("CUDA_VISIBLE_DEVICES", None)  # never pin one GPU for dancer

    timeout_raw = os.environ.get("WAN_SUBPROCESS_TIMEOUT", "").strip()
    wait_timeout: float | None = None
    if timeout_raw:
        try:
            wait_timeout = max(1.0, float(timeout_raw))
        except ValueError:
            pass

    final_name = dancer_final_name(staged_img, staged_music)
    global_mp4 = global_out / dancer_global_mp4_name(final_name, seed_i, timestamp)
    local_mp4 = local_out / dancer_local_mp4_name(final_name, seed_i, timestamp)

    height, width = dancer_canvas_hw()
    eprint(f"Wan-Dancer canvas height={height} width={width}")

    progress(8, "launching Wan-Dancer global torchrun")
    global_cmd = build_dancer_torchrun_cmd(
        python_bin=python_bin,
        script_rel="gen_video/gen_video_global.py",
        nproc=nproc,
        master_port=8899,
        image_path=staged_img,
        music_path=staged_music,
        prompt_path=prompt_global,
        output_folder=global_out,
        timestamp=timestamp,
        steps=global_steps,
        cfg_scale=cfg_scale,
        seed=seed_i,
        height=height,
        width=width,
    )
    code = run_dancer_torchrun(global_cmd, cwd=repo_path, env=sub_env, wait_timeout=wait_timeout)
    if not dancer_stage_accepted(code, global_mp4):
        eprint(
            f"Wan-Dancer global mp4 missing at {global_mp4} "
            f"(torchrun exit {code}; a failed stage is not a video)"
        )
        return 1 if code == 0 else code

    progress(55, "launching Wan-Dancer local torchrun")
    local_cmd = build_dancer_torchrun_cmd(
        python_bin=python_bin,
        script_rel="gen_video/gen_video_local.py",
        nproc=nproc,
        master_port=8089,
        image_path=staged_img,
        music_path=staged_music,
        prompt_path=prompt_local,
        output_folder=local_out,
        timestamp=timestamp,
        steps=local_steps,
        cfg_scale=cfg_scale,
        seed=seed_i,
        height=height,
        width=width,
        global_video_path=global_mp4,
    )
    code = run_dancer_torchrun(local_cmd, cwd=repo_path, env=sub_env, wait_timeout=wait_timeout)
    if not dancer_stage_accepted(code, local_mp4):
        eprint(
            f"Wan-Dancer local mp4 missing at {local_mp4} "
            f"(torchrun exit {code}; a failed stage is not a video)"
        )
        return 1 if code == 0 else code

    progress(96, "collecting Wan-Dancer output")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_mp4, out)
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def ensure_animate_process_checkpoint(ckpt_path: Path, replace: bool) -> int:
    process_ckpt = ckpt_path / "process_checkpoint"
    pose = process_ckpt / "pose2d" / "vitpose_h_wholebody.onnx"
    det = process_ckpt / "det" / "yolov10m.onnx"
    if not pose.is_file():
        eprint(f"animate process checkpoint missing: {pose}")
        return 1
    if not det.is_file():
        eprint(f"animate process checkpoint missing: {det}")
        return 1
    if replace:
        sam = process_ckpt / "sam2" / "sam2_hiera_large.pt"
        if not sam.is_file():
            eprint(f"animate replacement requires SAM2 weights at {sam}")
            return 1
    return 0


def run_animate_job(
    *,
    python_bin: str,
    repo_path: Path,
    ckpt_path: Path,
    entry_py: Path,
    prompt: str,
    size: str,
    frames: str,
    steps: str,
    out: Path,
    seed: str,
    offload: bool,
    t5_cpu: bool,
    convert_dtype: bool,
    profile: str,
    sub_env: dict[str, str],
) -> int:
    try:
        import torch
    except ImportError:
        eprint("torch is required for wan2.2-animate-14b")
        return 1
    if not torch.cuda.is_available():
        eprint("wan2.2-animate-14b requires CUDA; no GPU available")
        return 1

    refer = Path(os.environ.get("WAN_REFER_IMAGE") or os.environ.get("VIDEO_REFER_IMAGE") or "").expanduser()
    driving = Path(
        os.environ.get("WAN_DRIVING_VIDEO") or os.environ.get("VIDEO_DRIVING_VIDEO") or ""
    ).expanduser()
    if not refer.is_file():
        eprint(f"WAN_REFER_IMAGE not found: {refer}")
        return 1
    if not driving.is_file():
        eprint(f"WAN_DRIVING_VIDEO not found: {driving}")
        return 1

    mode = (os.environ.get("WAN_ANIMATE_MODE") or "animation").strip().lower()
    replace = mode == "replacement"
    if mode not in ("animation", "replacement"):
        eprint(f"unsupported WAN_ANIMATE_MODE: {mode}")
        return 1

    if code := ensure_animate_process_checkpoint(ckpt_path, replace):
        return code

    max_seconds = float(os.environ.get("WAN_MAX_SECONDS") or "5")
    fps = int(os.environ.get("WAN_FPS") or "30")
    refert_num = (os.environ.get("WAN_REFERT_NUM") or "1").strip() or "1"
    if refert_num not in ("1", "5"):
        eprint(f"WAN_REFERT_NUM must be 1 or 5 (got {refert_num})")
        return 1

    work = out.parent / f"{out.stem}_animate_work"
    work.mkdir(parents=True, exist_ok=True)
    trimmed = work / "driving_trim.mp4"
    process_results = work / "process_results"

    progress(2, f"trimming driving video to {max_seconds:.0f}s")
    eprint(f"WAN animate: trimming driving video to max_seconds={max_seconds}")
    if code := ffmpeg_trim_driving(driving, trimmed, max_seconds):
        return code

    preprocess_py = repo_path / "wan" / "modules" / "animate" / "preprocess" / "preprocess_data.py"
    if not preprocess_py.is_file():
        eprint(f"preprocess script not found: {preprocess_py}")
        return 1
    process_ckpt = ckpt_path / "process_checkpoint"
    area = animate_resolution_area(size)
    progress(5, "preprocessing pose / face")
    pre_cmd = build_animate_preprocess_cmd(
        python_bin=python_bin,
        preprocess_py=preprocess_py,
        process_ckpt=process_ckpt,
        video_path=trimmed,
        refer_path=refer,
        save_path=process_results,
        resolution_area=area,
        fps=fps,
        replace=replace,
    )
    # Preprocess imports process_pipepline from its own directory.
    pre_env = dict(sub_env)
    pre_cwd = str(preprocess_py.parent)
    eprint("running: " + " ".join(pre_cmd))
    pre = subprocess.run(
        pre_cmd,
        cwd=pre_cwd,
        env=pre_env,
        capture_output=True,
        text=True,
    )
    if pre.stdout:
        print(pre.stdout, flush=True)
    if pre.stderr:
        print(pre.stderr, file=sys.stderr, flush=True)
    if pre.returncode != 0:
        eprint(f"animate preprocess exited with code {pre.returncode}")
        return pre.returncode
    if not (process_results / "src_pose.mp4").is_file():
        eprint(f"expected preprocess output missing under {process_results}")
        return 1

    progress(15, "launching animate-14B generate.py")
    cmd = build_generate_cmd(
        python_bin=python_bin,
        entry_py=entry_py,
        task="animate-14B",
        size=size,
        ckpt_path=ckpt_path,
        prompt=prompt or "视频中的人在做动作",
        frames=frames,
        steps=steps,
        out=out,
        seed=seed,
        offload=offload,
        t5_cpu=t5_cpu,
        convert_dtype=convert_dtype,
        profile=profile,
        image=None,
        src_root_path=process_results,
        refert_num=refert_num,
        replace_flag=replace,
        use_relighting_lora=replace,
    )
    code = run_generate(cmd, repo_path=repo_path, sub_env=sub_env, progress_lo=15.0, progress_hi=96.0)
    if code != 0:
        eprint(f"generate.py exited with code {code}")
        return code
    if not output_mp4_ok(out):
        eprint(f"expected output missing or too small at {out}")
        return 1
    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


def run_generate(
    cmd: list[str],
    *,
    repo_path: Path,
    sub_env: dict[str, str],
    progress_lo: float,
    progress_hi: float,
) -> int:
    """Run one generate.py invocation; map tqdm into [progress_lo, progress_hi]."""
    eprint("running: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_path),
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    progress_re = re.compile(r"^\s*(\d+)%\s*\|", re.I)
    progress_line_re = re.compile(r"^PROGRESS:(\d+(?:\.\d+)?):?(.*)$")
    span = max(0.1, progress_hi - progress_lo)
    last_pct = progress_lo

    def remap(wrapper_pct: float) -> float:
        # Map legacy 5–100 wrapper band into this segment's band.
        frac = max(0.0, min(1.0, (wrapper_pct - 5.0) / 95.0))
        return progress_lo + frac * span

    for line in proc.stdout:
        line = line.rstrip()
        pm = progress_line_re.match(line)
        if pm:
            pct = remap(float(pm.group(1)))
            msg = (pm.group(2) or "").strip() or "generating"
            if pct > last_pct:
                last_pct = pct
                progress(pct, msg)
            continue
        if line:
            print(line, flush=True)
        if bumped := progress_from_log_line(line, last_pct):
            # progress_from_log_line already emitted absolute pct; remap roughly
            last_pct = max(last_pct, remap(bumped))
            continue
        m = progress_re.match(line)
        if m:
            tqdm_pct = float(m.group(1))
            pct = progress_lo + (tqdm_pct / 100.0) * span * 0.9
            if pct > last_pct:
                last_pct = pct
                progress(pct, "generating")

    timeout_raw = os.environ.get("WAN_SUBPROCESS_TIMEOUT", "").strip()
    wait_timeout: float | None = None
    if timeout_raw:
        try:
            wait_timeout = max(1.0, float(timeout_raw))
        except ValueError:
            pass

    try:
        code = proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        eprint("generate.py timed out")
        _kill_process_group(proc)
        return 1
    return code


def parse_wxh(size: str) -> tuple[int, int]:
    s = size.lower().replace("*", "x")
    parts = s.split("x")
    if len(parts) != 2:
        return 832, 480
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 832, 480


def ffmpeg_concat(segment_paths: list[Path], out: Path) -> int:
    """Concatenate segment MP4s; try stream copy then re-encode fallback.

    WHY -c copy first: cheap when Wan segments share codec/timebase.
    WHY libx264 fallback: per-segment Wan outputs often disagree on SPS/PPS;
    failing concat after expensive generation is worse than a re-encode.
    """
    list_file = out.parent / f"{out.stem}_concat.txt"
    lines = []
    for p in segment_paths:
        esc = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{esc}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_concat(extra: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            *extra,
            str(out),
        ]
        eprint("running: " + " ".join(cmd))
        return subprocess.run(cmd, capture_output=True, text=True)

    proc = run_concat(["-c", "copy"])
    if proc.returncode != 0:
        eprint(proc.stdout or "")
        eprint(proc.stderr or "")
        eprint("ffmpeg stream-copy concat failed; retrying with re-encode")
        proc = run_concat(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-an",
            ]
        )
        if proc.returncode != 0:
            eprint(proc.stdout or "")
            eprint(proc.stderr or "")
            eprint(f"ffmpeg concat failed with code {proc.returncode}")
            return proc.returncode
    try:
        list_file.unlink(missing_ok=True)
    except OSError:
        pass
    return 0


def ffmpeg_still_clip(image: Path, out: Path, size: str, duration_sec: float = 0.5) -> int:
    """Encode a short still clip from an image so the timeline can end on the final keyframe."""
    w, h = parse_wxh(size)
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image),
        "-t",
        str(duration_sec),
        "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "16",
        "-an",
        str(out),
    ]
    eprint("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        eprint(proc.stdout or "")
        eprint(proc.stderr or "")
        eprint(f"ffmpeg still clip failed with code {proc.returncode}")
        return proc.returncode
    if not output_mp4_ok(out):
        eprint(f"ffmpeg still clip produced no video at {out}")
        return 1
    return 0


def cleanup_keyframe_dir() -> None:
    # WHY opt-in VIDEO_CLEANUP_KEYFRAME_DIR: Go sets this when it staged the dir;
    # refuse to rmtree paths outside .../keyframes/ so a mis-set env cannot wipe arbitrary trees.
    if os.environ.get("VIDEO_CLEANUP_KEYFRAME_DIR", "").lower() not in ("1", "true", "yes"):
        return
    raw = os.environ.get("WAN_KEYFRAME_DIR") or os.environ.get("VIDEO_KEYFRAME_DIR") or ""
    if not raw:
        return
    path = Path(raw).expanduser()
    # Only remove dirs we staged under .../generated/keyframes/
    if "keyframes" not in path.parts:
        eprint(f"refusing to cleanup keyframe dir outside keyframes/: {path}")
        return
    try:
        import shutil

        shutil.rmtree(path, ignore_errors=True)
        eprint(f"cleaned keyframe staging dir {path}")
    except OSError as err:
        eprint(f"keyframe cleanup failed: {err}")


def main() -> int:
    try:
        return _main_impl()
    finally:
        cleanup_keyframe_dir()


def _main_impl() -> int:
    profile = os.environ.get("WAN_PROFILE", "")
    repo = os.environ.get("WAN_REPO", "")
    ckpt = os.environ.get("WAN_CKPT_DIR", "")
    prompt = os.environ.get("WAN_PROMPT", "")
    size = os.environ.get("WAN_SIZE") or os.environ.get("VIDEO_SIZE") or "832x480"
    frames = os.environ.get("WAN_FRAMES") or os.environ.get("VIDEO_FRAMES") or "49"
    steps = os.environ.get("WAN_STEPS", "25")
    out_path = os.environ.get("WAN_OUTPUT_PATH") or os.environ.get("VIDEO_OUTPUT_PATH") or ""
    offload = os.environ.get("WAN_OFFLOAD_MODEL", "false").lower() in ("1", "true", "yes")
    t5_cpu = os.environ.get("WAN_T5_CPU", "false").lower() in ("1", "true", "yes")
    seed = os.environ.get("WAN_SEED") or os.environ.get("VIDEO_SEED") or ""
    image_env = os.environ.get("WAN_IMAGE") or os.environ.get("VIDEO_IMAGE") or ""
    keyframe_dir_env = (
        os.environ.get("WAN_KEYFRAME_DIR") or os.environ.get("VIDEO_KEYFRAME_DIR") or ""
    )
    python_bin = wan_python()

    try:
        task = profile_task(profile)
    except ValueError as err:
        eprint(str(err))
        return 1

    out = Path(out_path).expanduser() if out_path else Path()
    if task in ("a14b-gguf", "a14b-mlx", "animate-2-mlx"):
        if not prompt or not out_path:
            eprint("WAN_PROMPT and WAN_OUTPUT_PATH are required")
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        if task == "a14b-gguf":
            progress(0, "starting Wan A14B Q4 (DiffSynth-Engine)")
            eprint(f"using python: {python_bin}")
            # Single-GPU best-fit pin (one expert in VRAM).
            sub_env = prepare_wan_subprocess_env(python_bin, pin_cuda_device=True)
            sub_env["WAN_MMGP"] = "0"
            return run_a14b_gguf_job(
                python_bin=python_bin,
                prompt=prompt,
                out=out,
                seed=seed,
                sub_env=sub_env,
            )
        if task == "animate-2-mlx":
            progress(0, "starting Wan Animate-2 MLX")
            eprint(f"using python: {python_bin}")
            sub_env = prepare_wan_subprocess_env(python_bin, pin_cuda_device=False)
            return run_animate2_mlx_job(
                python_bin=python_bin,
                prompt=prompt,
                out=out,
                seed=seed,
                sub_env=sub_env,
            )
        progress(0, "starting Wan A14B MLX bf16")
        eprint(f"using python: {python_bin}")
        sub_env = prepare_wan_subprocess_env(python_bin, pin_cuda_device=False)
        return run_a14b_mlx_job(
            python_bin=python_bin,
            prompt=prompt,
            out=out,
            seed=seed,
            sub_env=sub_env,
        )

    if not repo or not ckpt or not prompt or not out_path:
        eprint("WAN_REPO, WAN_CKPT_DIR, WAN_PROMPT, and WAN_OUTPUT_PATH are required")
        return 1

    repo_path = Path(repo).expanduser().resolve()
    ckpt_path = Path(ckpt).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if task == "dancer-14B":
        if not ckpt_path.is_dir():
            eprint(f"checkpoint dir not found: {ckpt_path}")
            return 1
        progress(0, "starting Wan-Dancer 14B")
        eprint(f"using python: {python_bin}")
        # Leave all GPUs visible — do not best-fit pin to one card.
        sub_env = prepare_wan_subprocess_env(python_bin, pin_cuda_device=False)
        sub_env["WAN_VAE_CPU"] = "0"
        sub_env["WAN_MMGP"] = "0"
        sub_env["WAN_FORCE_SDPA"] = "0"
        return run_dancer_job(
            python_bin=python_bin,
            repo_path=repo_path,
            ckpt_path=ckpt_path,
            prompt=prompt,
            out=out,
            seed=seed,
            sub_env=sub_env,
        )

    if task == "animate-2-14B":
        if not ckpt_path.is_dir():
            eprint(f"checkpoint dir not found: {ckpt_path}")
            return 1
        progress(0, "starting Wan Animate-2 14B")
        eprint(f"using python: {python_bin}")
        # Leave all GPUs visible — do not best-fit pin to one card.
        sub_env = prepare_wan_subprocess_env(python_bin, pin_cuda_device=False)
        sub_env["WAN_VAE_CPU"] = "0"
        sub_env["WAN_MMGP"] = "0"
        return run_animate2_job(
            python_bin=python_bin,
            repo_path=repo_path,
            ckpt_path=ckpt_path,
            prompt=prompt,
            out=out,
            seed=seed,
            sub_env=sub_env,
        )

    generate_py = repo_path / "generate.py"
    entry_py = Path(__file__).resolve().parent / "wan_generate_entry.py"
    if not generate_py.is_file():
        eprint(f"upstream generate.py not found under {repo_path}")
        return 1
    if not entry_py.is_file():
        eprint(f"entry script not found: {entry_py}")
        return 1
    if not ckpt_path.is_dir():
        eprint(f"checkpoint dir not found: {ckpt_path}")
        return 1

    if task == "animate-14B":
        progress(0, "starting Wan Animate-14B")
        eprint(f"using python: {python_bin}")
        sub_env = prepare_wan_subprocess_env(python_bin)
        # Animate uses GPU VAE; entry defaults WAN_VAE_CPU=1 when unset.
        sub_env["WAN_VAE_CPU"] = "0"
        sub_env["WAN_ALLOW_GPU_VAE"] = "1"
        sub_env["WAN_UNLOAD_T5"] = "1"
        sub_env["WAN_MMGP"] = "0"
        convert_dtype = os.environ.get("WAN_CONVERT_MODEL_DTYPE", "true").lower() in (
            "1",
            "true",
            "yes",
        )
        return run_animate_job(
            python_bin=python_bin,
            repo_path=repo_path,
            ckpt_path=ckpt_path,
            entry_py=entry_py,
            prompt=prompt,
            size=size,
            frames=frames,
            steps=steps,
            out=out,
            seed=seed,
            offload=True,
            t5_cpu=True,
            convert_dtype=convert_dtype,
            profile=profile,
            sub_env=sub_env,
        )

    keyframes = list_keyframe_images(Path(keyframe_dir_env).expanduser()) if keyframe_dir_env else []
    single_image: Path | None = None
    if image_env:
        single_image = Path(image_env).expanduser()
        if not single_image.is_file():
            eprint(f"WAN_IMAGE not found: {single_image}")
            return 1

    # Multi-keyframe: N images → N−1 start-conditioned segments, then append final still
    # so the timeline ends on the last keyframe (true FLF end-conditioning is a later runner).
    #
    # WHY not skip the final label: earlier drafts only conditioned on starts 0..N-2, leaving
    # the agent's last keyframe unused. The still is visual end-frame enforcement until FLF.
    if len(keyframes) >= 2:
        if "ti2v" not in task:
            eprint("multi-keyframe generation requires a TI2V task profile")
            return 1
        progress(0, f"starting Wan multi-keyframe ({len(keyframes)} images)")
        eprint(f"using python: {python_bin}")
        sub_env = prepare_wan_subprocess_env(python_bin)
        convert_dtype = os.environ.get("WAN_CONVERT_MODEL_DTYPE", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        segments: list[Path] = []
        n_seg = len(keyframes) - 1
        for i in range(n_seg):
            seg_out = out.parent / f"{out.stem}_seg{i:03d}.mp4"
            lo = 5.0 + (85.0 * i / n_seg)
            hi = 5.0 + (85.0 * (i + 1) / n_seg)
            progress(lo, f"segment {i + 1}/{n_seg} (start={keyframes[i].name})")
            cmd = build_generate_cmd(
                python_bin=python_bin,
                entry_py=entry_py,
                task=task,
                size=size,
                ckpt_path=ckpt_path,
                prompt=prompt,
                frames=frames,
                steps=steps,
                out=seg_out,
                seed=seed,
                offload=offload,
                t5_cpu=t5_cpu,
                convert_dtype=convert_dtype,
                profile=profile,
                image=keyframes[i],
            )
            code = run_generate(
                cmd, repo_path=repo_path, sub_env=sub_env, progress_lo=lo, progress_hi=hi
            )
            if code != 0:
                eprint(f"generate.py exited with code {code} on segment {i}")
                return code
            if not output_mp4_ok(seg_out):
                eprint(f"expected segment output missing or too small at {seg_out}")
                return 1
            segments.append(seg_out)

        progress(90, "encoding final keyframe still")
        still_out = out.parent / f"{out.stem}_final_still.mp4"
        code = ffmpeg_still_clip(keyframes[-1], still_out, size)
        if code != 0:
            return code
        segments.append(still_out)

        progress(94, "concatenating segments")
        code = ffmpeg_concat(segments, out)
        if code != 0:
            return code
        if not output_mp4_ok(out):
            eprint(f"concatenated output missing or too small at {out}")
            return 1
        for seg in segments:
            try:
                seg.unlink(missing_ok=True)
            except OSError:
                pass
        progress(100, "done")
        print("TRAINING_COMPLETE", flush=True)
        return 0

    progress(0, "starting Wan generation")
    eprint(f"using python: {python_bin}")
    sub_env = prepare_wan_subprocess_env(python_bin)
    convert_dtype = os.environ.get("WAN_CONVERT_MODEL_DTYPE", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    image = single_image
    if image is None and len(keyframes) == 1:
        image = keyframes[0]
    if image is not None and "ti2v" not in task and "i2v" not in task:
        eprint("WAN_IMAGE / keyframes require a TI2V (or I2V) task profile")
        return 1

    progress(5, "launching generate.py")
    cmd = build_generate_cmd(
        python_bin=python_bin,
        entry_py=entry_py,
        task=task,
        size=size,
        ckpt_path=ckpt_path,
        prompt=prompt,
        frames=frames,
        steps=steps,
        out=out,
        seed=seed,
        offload=offload,
        t5_cpu=t5_cpu,
        convert_dtype=convert_dtype,
        profile=profile,
        image=image,
    )
    code = run_generate(cmd, repo_path=repo_path, sub_env=sub_env, progress_lo=5.0, progress_hi=96.0)
    if code != 0:
        eprint(f"generate.py exited with code {code}")
        return code

    progress(96, "collecting output")
    if not out.is_file() or out.stat().st_size < 1024:
        eprint(f"expected output missing or too small at {out} (--save_file was passed to generate.py)")
        return 1

    progress(100, "done")
    print("TRAINING_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
