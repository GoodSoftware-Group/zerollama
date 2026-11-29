#!/usr/bin/env python3
"""Unit tests for Wan 2.2 A14B Q4 / MLX recipe selection (no download, no model launch)."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("wan_video_generate", ROOT / "wan_video_generate.py")
assert spec and spec.loader
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class TestWanA14BArgv(unittest.TestCase):
    def test_profile_task(self) -> None:
        self.assertEqual(w.profile_task("wan2.2-t2v-a14b"), "a14b-gguf")
        self.assertEqual(w.profile_task("wan2.2-i2v-a14b"), "a14b-gguf")
        self.assertEqual(w.profile_task("wan2.2-t2v-a14b-mlx"), "a14b-mlx")
        with self.assertRaises(ValueError):
            w.profile_task("nota14b-mlx")

    def test_ti2v_cpu_vae_does_not_apply_to_every_wan22(self) -> None:
        import os

        base = {k: os.environ.get(k) for k in ("WAN_PROFILE", "WAN_VAE_CPU", "WAN_MMGP", "WAN_ALLOW_GPU_VAE", "ZEROLLAMA_WAN_VAE_CPU")}
        try:
            os.environ.pop("ZEROLLAMA_WAN_VAE_CPU", None)
            os.environ["WAN_MMGP"] = "0"
            os.environ.pop("WAN_ALLOW_GPU_VAE", None)
            os.environ["WAN_PROFILE"] = "wan2.2-ti2v-5b"
            os.environ.pop("WAN_VAE_CPU", None)
            ti2v = w.wan_subprocess_env()
            self.assertEqual(ti2v.get("WAN_VAE_CPU"), "1")

            os.environ["WAN_PROFILE"] = "wan2.2-t2v-a14b"
            os.environ["WAN_VAE_CPU"] = "0"
            a14b = w.wan_subprocess_env()
            self.assertEqual(a14b.get("WAN_VAE_CPU"), "0")
        finally:
            for k, v in base.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_gguf_config_requires_high_low_noise_substrings(self) -> None:
        kw = w.build_a14b_gguf_config_kwargs(
            high_noise="/ckpt/t2v/high_noise_model/HighNoise-Q4_K_M.gguf",
            low_noise="/ckpt/t2v/low_noise_model/LowNoise-Q4_K_M.gguf",
            t5_path="/ckpt/umt5-xxl-encoder-Q4_K_M.gguf",
            vae_path="/ckpt/Wan2.1_VAE.safetensors",
        )
        self.assertEqual(kw["parallelism"], 1)
        self.assertEqual(kw["offload_mode"], "cpu_offload")
        self.assertEqual(kw["dit_attn_impl"], "sdpa")
        self.assertEqual(len(kw["model_path"]), 2)
        self.assertIn("high_noise", kw["model_path"][0].lower())
        self.assertIn("low_noise", kw["model_path"][1].lower())
        self.assertTrue(kw["t5_path"].endswith("Q4_K_M.gguf"))
        self.assertIn("Wan2.1_VAE", kw["vae_path"])
        with self.assertRaises(ValueError):
            w.build_a14b_gguf_config_kwargs(
                high_noise="/ckpt/HighNoise/x.gguf",
                low_noise="/ckpt/low_noise_model/x.gguf",
                t5_path="/t5.gguf",
                vae_path="/vae.safetensors",
            )

    def test_mlx_cmd_bf16_no_gguf(self) -> None:
        cmd = w.build_a14b_mlx_cmd(
            cli="/venv/bin/pocketai-wan-video",
            model_dir="/pack",
            precision="bf16",
            prompt="a horse runs",
            out=Path("/tmp/out.mp4"),
            width=832,
            height=480,
            frames=81,
            steps=40,
            seed=7,
        )
        self.assertEqual(cmd[0], "/venv/bin/pocketai-wan-video")
        self.assertIn("--model-dir", cmd)
        self.assertEqual(cmd[cmd.index("--model-dir") + 1], "bf16")
        self.assertEqual(cmd[cmd.index("--width") + 1], "832")
        self.assertEqual(cmd[cmd.index("--height") + 1], "480")
        joined = " ".join(cmd)
        self.assertNotIn(".gguf", joined)
        self.assertNotIn("high_noise", joined)

    def test_mlx_honors_explicit_portrait_canvas(self) -> None:
        """Regression: must not rewrite an explicit 480x832 request to 832x480."""
        cmd = w.build_a14b_mlx_cmd(
            cli="/venv/bin/pocketai-wan-video",
            model_dir="/pack",
            precision="bf16",
            prompt="portrait",
            out=Path("/tmp/out.mp4"),
            width=480,
            height=832,
            frames=81,
            steps=40,
            seed=1,
        )
        self.assertEqual(cmd[cmd.index("--width") + 1], "480")
        self.assertEqual(cmd[cmd.index("--height") + 1], "832")

    def test_i2v_requires_image_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.mp4"
            # Missing image for i2v
            code = w.run_a14b_gguf_job(
                python_bin=sys.executable,
                prompt="cat on beach",
                out=out,
                seed="1",
                sub_env={
                    "WAN_A14B_VARIANT": "i2v",
                    "WAN_A14B_HIGH_NOISE": str(Path(td) / "high_noise_model" / "x.gguf"),
                    "WAN_A14B_LOW_NOISE": str(Path(td) / "low_noise_model" / "y.gguf"),
                    "WAN_A14B_T5": str(Path(td) / "t5.gguf"),
                    "WAN_A14B_VAE": str(Path(td) / "Wan2.1_VAE.safetensors"),
                    "WAN_FRAMES": "81",
                    "WAN_SIZE": "480x832",
                },
            )
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
