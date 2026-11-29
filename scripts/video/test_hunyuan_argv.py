#!/usr/bin/env python3
"""Unit tests for HunyuanVideo 1.5 recipe selection (no download, no model launch)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("hunyuan_video_generate", ROOT / "hunyuan_video_generate.py")
assert spec and spec.loader
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


class TestHunyuan15Argv(unittest.TestCase):
    def test_cuda_cmd_cfg_distilled_480p_offload(self) -> None:
        cmd = h.build_cuda_cmd(
            python_bin="/venv/bin/python3",
            generate_py=Path("/repo/generate.py"),
            prompt="a horse runs",
            out=Path("/tmp/out.mp4"),
            model_path="/repo/ckpts",
            resolution="480p",
            aspect_ratio="832:480",
            frames=121,
            steps=50,
            dtype="bf16",
            seed=7,
            image_path=None,
        )
        self.assertEqual(cmd[0], "/venv/bin/python3")
        self.assertEqual(cmd[1], "/repo/generate.py")
        joined = " ".join(cmd)
        self.assertIn("--cfg_distilled", cmd)
        self.assertEqual(cmd[cmd.index("--cfg_distilled") + 1], "true")
        self.assertEqual(cmd[cmd.index("--resolution") + 1], "480p")
        self.assertEqual(cmd[cmd.index("--aspect_ratio") + 1], "832:480")
        self.assertEqual(cmd[cmd.index("--video_length") + 1], "121")
        self.assertEqual(cmd[cmd.index("--num_inference_steps") + 1], "50")
        self.assertEqual(cmd[cmd.index("--offloading") + 1], "true")
        self.assertEqual(cmd[cmd.index("--group_offloading") + 1], "true")
        self.assertEqual(cmd[cmd.index("--overlap_group_offloading") + 1], "false")
        self.assertEqual(cmd[cmd.index("--sr") + 1], "false")
        self.assertEqual(cmd[cmd.index("--rewrite") + 1], "false")
        self.assertEqual(cmd[cmd.index("--save_generation_config") + 1], "false")
        self.assertEqual(cmd[cmd.index("--use_sageattn") + 1], "false")
        self.assertEqual(cmd[cmd.index("--sparse_attn") + 1], "false")
        self.assertNotIn("--image_path", cmd)
        self.assertNotIn("720p", joined)
        self.assertNotIn("torchrun", joined)

    def test_cuda_i2v_has_image(self) -> None:
        cmd = h.build_cuda_cmd(
            python_bin="/venv/bin/python3",
            generate_py=Path("/repo/generate.py"),
            prompt="cat",
            out=Path("/tmp/out.mp4"),
            model_path="/ckpt",
            resolution="480p",
            aspect_ratio="480:832",
            frames=121,
            steps=50,
            dtype="bf16",
            seed=1,
            image_path="/staging/000.png",
        )
        self.assertEqual(cmd[cmd.index("--image_path") + 1], "/staging/000.png")
        self.assertEqual(cmd[cmd.index("--aspect_ratio") + 1], "480:832")

    def test_mlx_cmd_bf16_defaults(self) -> None:
        cmd = h.build_mlx_cmd(
            cli="/venv/bin/pocketai-video",
            prompt="a horse runs",
            out=Path("/tmp/out.mp4"),
            width=832,
            height=480,
            frames=81,
            steps=10,
            seed=7,
        )
        self.assertEqual(cmd[0], "/venv/bin/pocketai-video")
        self.assertEqual(cmd[1], "a horse runs")
        self.assertEqual(cmd[cmd.index("--width") + 1], "832")
        self.assertEqual(cmd[cmd.index("--height") + 1], "480")
        self.assertEqual(cmd[cmd.index("--frames") + 1], "81")
        self.assertEqual(cmd[cmd.index("--steps") + 1], "10")
        self.assertEqual(cmd[cmd.index("--output") + 1], "/tmp/out.mp4")
        joined = " ".join(cmd)
        self.assertNotIn("generate.py", joined)
        self.assertNotIn("ckpts", joined)
        self.assertNotIn(".gguf", joined)
        self.assertNotIn("Q4", joined)
        self.assertNotIn("Q8", joined)

    def test_mlx_cmd_help_aliases(self) -> None:
        help_text = "usage: pocketai-video [--output-path PATH] [--num-frames N] [--steps N]"
        cmd = h.build_mlx_cmd(
            cli="/venv/bin/pocketai-video",
            prompt="x",
            out=Path("/tmp/out.mp4"),
            width=832,
            height=480,
            frames=81,
            steps=10,
            seed=None,
            help_text=help_text,
        )
        self.assertIn("--output-path", cmd)
        self.assertIn("--num-frames", cmd)
        self.assertNotIn("--output", cmd[2:])  # flag form, not path value

    def test_mlx_profile_detection(self) -> None:
        self.assertTrue(h.is_mlx_profile("hunyuanvideo-1.5-t2v-mlx", "t2v-mlx"))
        self.assertTrue(h.is_mlx_profile("hunyuanvideo-1.5-t2v-mlx", ""))
        self.assertFalse(h.is_mlx_profile("hunyuanvideo-1.5-t2v", "t2v"))
        self.assertFalse(h.is_mlx_profile("hunyuanvideo-1.5-i2v", "i2v"))
        # Explicit CUDA variant is not stolen by another family's mlx name.
        self.assertFalse(h.is_mlx_profile("wan2.2-t2v-a14b-mlx", "t2v"))
        self.assertFalse(h.is_mlx_profile("wan2.2-t2v-a14b-mlx", ""))

    def test_kill_group_noop_when_already_exited(self) -> None:
        import subprocess

        proc = subprocess.Popen(["/usr/bin/true"])
        proc.wait()
        h.kill_process_group(proc)


if __name__ == "__main__":
    unittest.main()
