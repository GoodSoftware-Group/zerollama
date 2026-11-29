#!/usr/bin/env python3
"""Unit test: SigLIP soft-missing patches (no download). Fixture mirrors upstream snippets."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "hunyuan_siglip_soft_missing", ROOT / "hunyuan_siglip_soft_missing.py"
)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

LOADER_SRC = '''    @classmethod
    def _load_vision_encoder(cls, pretrained_model_name_or_path, device):
        vision_encoder_path = f'{pretrained_model_name_or_path}/vision_encoder/siglip'
        if not os.path.exists(vision_encoder_path):
            msg = f"{vision_encoder_path} not found. Please refer to checkpoints-download.md to download the vision encoder checkpoints."
            loguru.logger.error(msg)
            raise FileNotFoundError(msg)
        vision_encoder = VisionEncoder(
            vision_encoder_type="siglip",
        )
        return vision_encoder
'''

OFFLOAD_SRC = '''@contextmanager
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
'''


class TestSiglipSoftMissingPatch(unittest.TestCase):
    def test_patch_loader_and_offload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pipe = root / "hyvideo" / "pipelines" / "hunyuan_video_pipeline.py"
            commons = root / "hyvideo" / "commons" / "__init__.py"
            pipe.parent.mkdir(parents=True)
            commons.parent.mkdir(parents=True)
            pipe.write_text(LOADER_SRC)
            commons.write_text(OFFLOAD_SRC)

            mod.patch_repo(root)
            ptext = pipe.read_text()
            ctext = commons.read_text()
            self.assertIn("ZEROLLAMA_SIGLIP_SOFT_MISSING", ptext)
            self.assertIn("return None", ptext)
            self.assertNotIn("raise FileNotFoundError", ptext)
            self.assertIn("ZEROLLAMA_SIGLIP_SOFT_MISSING", ctext)
            self.assertIn("if models is None:", ctext)

            # Idempotent.
            mod.patch_repo(root)


if __name__ == "__main__":
    unittest.main()
