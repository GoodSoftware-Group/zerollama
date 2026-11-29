#!/usr/bin/env python3
"""Apply Zerollama SigLIP soft-missing patches to a HunyuanVideo-1.5 checkout.

T2V builds zero vision states and never encodes a still, but create_pipeline always
loads the vision encoder and wraps it in auto_offload_model. Upstream raises if the
SigLIP directory is absent; a loader that returns None still TypeErrors inside
auto_offload_model(None, ...). Patch both.

Usage: python3 hunyuan_siglip_soft_missing.py /path/to/HunyuanVideo-1.5
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch_repo(repo: Path) -> None:
    pipe = repo / "hyvideo" / "pipelines" / "hunyuan_video_pipeline.py"
    commons = repo / "hyvideo" / "commons" / "__init__.py"
    if not pipe.is_file():
        raise FileNotFoundError(f"pipeline not found: {pipe}")
    if not commons.is_file():
        raise FileNotFoundError(f"commons not found: {commons}")

    text = pipe.read_text()
    if "ZEROLLAMA_SIGLIP_SOFT_MISSING" not in text:
        old = """    @classmethod
    def _load_vision_encoder(cls, pretrained_model_name_or_path, device):
        vision_encoder_path = f'{pretrained_model_name_or_path}/vision_encoder/siglip'
        if not os.path.exists(vision_encoder_path):
            msg = f"{vision_encoder_path} not found. Please refer to checkpoints-download.md to download the vision encoder checkpoints."
            loguru.logger.error(msg)
            raise FileNotFoundError(msg)
        vision_encoder = VisionEncoder("""
        new = """    @classmethod
    def _load_vision_encoder(cls, pretrained_model_name_or_path, device):
        vision_encoder_path = f'{pretrained_model_name_or_path}/vision_encoder/siglip'
        if not os.path.exists(vision_encoder_path):
            # ZEROLLAMA_SIGLIP_SOFT_MISSING: T2V uses zero vision states; I2V is gated in Go.
            loguru.logger.warning(f"{vision_encoder_path} not found; continuing without SigLIP (T2V only)")
            return None
        vision_encoder = VisionEncoder("""
        if old not in text:
            raise RuntimeError(f"could not locate _load_vision_encoder block in {pipe}")
        pipe.write_text(text.replace(old, new, 1))
        print(f"patched {pipe}")
    else:
        print("SigLIP loader soft-missing already applied")

    ctext = commons.read_text()
    if "ZEROLLAMA_SIGLIP_SOFT_MISSING" not in ctext:
        old = """@contextmanager
def auto_offload_model(models, device, enabled=True):
    from diffusers.hooks.group_offloading import _is_group_offload_enabled
    if enabled:
        if isinstance(models, nn.Module):
            models = [models]
        for model in models:
            if model is not None:
                model.to(device)
    yield
    if enabled:
        for model in models:
            if model is not None:
                model.to(torch.device('cpu'))
"""
        new = """@contextmanager
def auto_offload_model(models, device, enabled=True):
    from diffusers.hooks.group_offloading import _is_group_offload_enabled
    # ZEROLLAMA_SIGLIP_SOFT_MISSING: bare None (missing SigLIP) must no-op; lists already skip None.
    if models is None:
        yield
        return
    if enabled:
        if isinstance(models, nn.Module):
            models = [models]
        for model in models:
            if model is not None:
                model.to(device)
    yield
    if enabled:
        for model in models:
            if model is not None:
                model.to(torch.device('cpu'))
"""
        if old not in ctext:
            raise RuntimeError(f"could not locate auto_offload_model in {commons}")
        commons.write_text(ctext.replace(old, new, 1))
        print(f"patched {commons}")
    else:
        print("auto_offload_model None no-op already applied")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} /path/to/HunyuanVideo-1.5", file=sys.stderr)
        return 2
    patch_repo(Path(sys.argv[1]).expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
