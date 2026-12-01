#!/usr/bin/env python3
"""SM120 (RTX 50xx) PyTorch/cuDNN compatibility for Wan video generation.

On torch 2.11+cu128 with RTX 5080 (compute 12.0), cuDNN-backed convolutions can
SIGABRT with ``free(): invalid pointer``. PyTorch's native CUDA conv path (cuDNN
disabled) is correct but slower. We probe once per torch/cuDNN build and cache
the result so runtime and install can apply the right workaround automatically.

Set WAN_DISABLE_CUDNN=1|0 to override probe/cache.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

PROBE_VERSION = 1
DEFAULT_PROBE_REL = ".zerollama/third_party/wan/.wan_torch_probe.json"


def torch_bundled_lib_dir(*, python: str | None = None) -> Path | None:
    """Locate site-packages/torch/lib without importing torch.

    Prefer the venv that owns ``python`` (``.../venv/bin/python``) without following
    symlinks into the base interpreter (uv/Homebrew). ``Path.resolve()`` on a venv
    python often lands in the toolchain prefix, which has no torch/lib — then
    DYLD sanitization is a no-op and serve's .venv-training torch wins.

    VIRTUAL_ENV is a fallback when ``python`` is omitted or not under a venv bin/.
    """
    roots: list[Path] = []
    py_arg = python
    py = Path(python or sys.executable).expanduser()
    if not py.is_absolute():
        py = Path.cwd() / py
    # Unresolved path: keep .../wan/venv even when bin/python3 → uv python.
    if py.parent.name == "bin":
        roots.append(py.parent.parent)
    # Only consult VIRTUAL_ENV when it matches the chosen interpreter, or when
    # no python= override was passed (avoid picking the caller's venv in tests).
    venv = (os.environ.get("VIRTUAL_ENV") or "").strip()
    if venv:
        venv_path = Path(venv).expanduser()
        if py_arg is None or _path_is_under(py, venv_path):
            roots.append(venv_path)
    try:
        resolved = py.resolve()
        if resolved.parent.name == "bin":
            roots.append(resolved.parent.parent)
    except OSError:
        pass

    seen: set[Path] = set()
    for venv_root in roots:
        try:
            key = venv_root.resolve()
        except OSError:
            key = venv_root
        if key in seen:
            continue
        seen.add(key)
        for candidate in sorted(venv_root.glob("lib/python*/site-packages/torch/lib")):
            if candidate.is_dir():
                return candidate
    return None


def _path_is_under(path: Path, root: Path) -> bool:
    try:
        path.expanduser().resolve().relative_to(root.expanduser().resolve())
        return True
    except (OSError, ValueError):
        # Unresolved compare for broken/temp fixtures.
        try:
            return root.expanduser() in path.expanduser().parents
        except OSError:
            return False


def _path_may_shadow_cudnn(entry: str) -> bool:
    p = entry.strip()
    if not p:
        return False
    if "hostlibs" in p:
        return True
    if any("cudnn" in part.lower() for part in Path(p).parts):
        return True
    try:
        d = Path(p)
        if d.is_dir() and any(d.glob("libcudnn.so*")):
            return True
    except OSError:
        pass
    return False


def _path_shadows_bundled_mlx(entry: str) -> bool:
    """True for zerollama's shipped libmlx (build/.../mlx_metal_*).

    Media venvs (mlx-audio, ltx-mlx) link the pip/uv mlx. Inheriting serve's
    DYLD entry loads the fork dylib first and the import dies with a missing
    symbol (get_arch_list). The in-process image runner wants that dylib;
    external venv children must not see it.
    """
    p = entry.strip().replace("\\", "/")
    if not p:
        return False
    if "mlx_metal" in p:
        return True
    if "/lib/ollama/" in p and "mlx" in p.lower():
        return True
    return False


def _path_is_foreign_torch_lib(entry: str, keep: str) -> bool:
    """True for another venv's site-packages/torch/lib (common DYLD clash on Darwin)."""
    p = entry.strip()
    if not p or p == keep:
        return False
    try:
        path = Path(p)
    except OSError:
        return False
    # .../site-packages/torch/lib
    if path.name == "lib" and path.parent.name == "torch":
        return True
    if "site-packages/torch/lib" in p.replace("\\", "/"):
        return True
    return False


def _sanitize_dylib_path(
    target: dict[str, str],
    key: str,
    *,
    torch_lib: str,
) -> None:
    raw = target.get(key, "")
    parts = [p for p in raw.split(":") if p and p != torch_lib]
    filtered = [
        p
        for p in parts
        if not _path_may_shadow_cudnn(p)
        and not _path_is_foreign_torch_lib(p, torch_lib)
        and not _path_shadows_bundled_mlx(p)
    ]
    if torch_lib:
        target[key] = ":".join([torch_lib, *filtered]) if filtered else torch_lib
    elif filtered:
        target[key] = ":".join(filtered)
    else:
        target.pop(key, None)


def sanitize_ld_library_path_for_pytorch(
    env: dict[str, str] | None = None,
    *,
    python: str | None = None,
) -> dict[str, str]:
    """Prepend torch/lib and drop entries that shadow bundled libs.

    Why: zerollama serve sets LD_LIBRARY_PATH / DYLD_LIBRARY_PATH for ggml and
    embeds .venv-training torch, and also prepends build/.../mlx_metal_*/ so the
    in-process runner finds libmlx. Wan's venv child must not load that older
    ``libtorch`` (macOS symptom: ``ImportError: cannot import name
    '_is_kineto_stopped'``). Music and ltx-mlx have no torch/lib, so the old
    early return left the product libmlx on DYLD and their mlx extension
    dlopen'd the wrong dylib. Linux also needs hostlibs/cuDNN filtering.
    """
    target = env if env is not None else os.environ
    torch_lib_path = torch_bundled_lib_dir(python=python)
    prefix = str(torch_lib_path) if torch_lib_path is not None else ""
    _sanitize_dylib_path(target, "LD_LIBRARY_PATH", torch_lib=prefix)
    # Darwin: serve embeds training torch into DYLD_*; that must not win.
    _sanitize_dylib_path(target, "DYLD_LIBRARY_PATH", torch_lib=prefix)
    _sanitize_dylib_path(target, "DYLD_FALLBACK_LIBRARY_PATH", torch_lib=prefix)
    return target

def safe_cudnn_version() -> int | None:
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        return torch.backends.cudnn.version()
    except RuntimeError:
        return None


def probe_cache_path() -> Path:
    env = os.environ.get("WAN_TORCH_PROBE_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / DEFAULT_PROBE_REL


def _probe_script() -> str:
    return """
import torch
import torch.nn as nn
if not torch.cuda.is_available():
    raise SystemExit(2)
cap = torch.cuda.get_device_capability(0)
if cap[0] < 12:
    raise SystemExit(3)
torch.backends.cudnn.enabled = True
x = torch.randn(1, 3, 16, 16, device="cuda")
nn.Conv2d(3, 8, 3).cuda()(x)
print("ok")
"""


def run_cudnn_conv_probe(python: str | None = None) -> dict[str, Any]:
    """Run isolated subprocess conv test; return probe record."""
    py = python or sys.executable
    sanitize_ld_library_path_for_pytorch(python=py)
    import torch

    record: dict[str, Any] = {
        "probe_version": PROBE_VERSION,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": safe_cudnn_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0))
        if torch.cuda.is_available()
        else None,
        "cudnn_conv_ok": None,
        "disable_cudnn_recommended": False,
    }
    if not torch.cuda.is_available():
        record["cudnn_conv_ok"] = None
        record["note"] = "no cuda"
        return record
    cap = torch.cuda.get_device_capability(0)
    if cap[0] < 12:
        record["cudnn_conv_ok"] = True
        record["note"] = "pre-sm120"
        return record

    try:
        probe_env = os.environ.copy()
        sanitize_ld_library_path_for_pytorch(probe_env, python=py)
        proc = subprocess.run(
            [py, "-c", _probe_script()],
            capture_output=True,
            text=True,
            timeout=60,
            env=probe_env,
        )
    except subprocess.TimeoutExpired:
        record["cudnn_conv_ok"] = False
        record["disable_cudnn_recommended"] = True
        record["note"] = "probe timeout"
        return record

    if proc.returncode == 0 and "ok" in proc.stdout:
        record["cudnn_conv_ok"] = True
        record["disable_cudnn_recommended"] = False
        return record

    record["cudnn_conv_ok"] = False
    record["disable_cudnn_recommended"] = True
    err = (proc.stderr or proc.stdout or "").strip().splitlines()
    record["probe_error"] = err[-1] if err else f"exit {proc.returncode}"
    return record


def load_probe_cache(path: Path | None = None) -> dict[str, Any] | None:
    p = path or probe_cache_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("probe_version") != PROBE_VERSION:
        return None
    import torch

    if data.get("torch") != torch.__version__:
        return None
    cudnn = safe_cudnn_version()
    if cudnn is None or data.get("cudnn") != cudnn:
        return None
    return data


def save_probe_cache(record: dict[str, Any], path: Path | None = None) -> Path:
    p = path or probe_cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2) + "\n")
    return p


def should_disable_cudnn(
    *,
    python: str | None = None,
    cache_path: Path | None = None,
) -> bool:
    """Return True when cuDNN conv must be disabled for this torch/GPU combo."""
    override = os.environ.get("WAN_DISABLE_CUDNN", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False

    cached = load_probe_cache(cache_path)
    if cached is not None and cached.get("disable_cudnn_recommended") is not None:
        return bool(cached["disable_cudnn_recommended"])

    record = run_cudnn_conv_probe(python)
    try:
        save_probe_cache(record, cache_path)
    except OSError:
        pass
    return bool(record.get("disable_cudnn_recommended"))


def apply_torch_workarounds(*, python: str | None = None) -> dict[str, Any]:
    """Apply SM120 workarounds in the current process. Returns status dict."""
    sanitize_ld_library_path_for_pytorch(python=python)
    import torch

    status: dict[str, Any] = {
        "torch": torch.__version__,
        "cudnn_disabled": False,
        "vae_cpu_patched": False,
    }
    if should_disable_cudnn(python=python):
        torch.backends.cudnn.enabled = False
        status["cudnn_disabled"] = True
    return status


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    python = sys.executable
    sanitize_ld_library_path_for_pytorch(python=python)
    cache = probe_cache_path()
    if args and args[0] == "--print-cache":
        data = load_probe_cache(cache)
        print(json.dumps(data or {}, indent=2))
        return 0
    record = run_cudnn_conv_probe(python)
    path = save_probe_cache(record, cache)
    print(json.dumps(record, indent=2))
    print(f"cache: {path}", file=sys.stderr)
    if record.get("disable_cudnn_recommended"):
        print(
            "SM120 cuDNN conv probe FAILED — Wan will disable cuDNN at runtime "
            "(native CUDA conv). Track upstream: torch+cuDNN on compute 12.0.",
            file=sys.stderr,
        )
        return 1
    print("SM120 cuDNN conv probe OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
