#!/usr/bin/env python3
"""Argv / helper unit checks for Wan2.2-Animate-2-14B (no weights, no GPU)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import wan_video_generate as w  # noqa: E402


class TestWanAnimate2Argv(unittest.TestCase):
    def test_profile_task(self) -> None:
        self.assertEqual(w.profile_task("wan2.2-animate-2-14b"), "animate-2-14B")
        self.assertEqual(w.profile_task("wan2.2-animate-14b"), "animate-14B")

    def test_demo_cmd_has_media_and_prompt(self) -> None:
        cmd = w.build_animate2_demo_cmd(
            python_bin="python3",
            demo_py=Path("/tmp/wan_animate_2_demo.py"),
            config_py=Path("/tmp/wan_animate_2.yaml"),
            prompt="a woman in a red jacket",
            refer_img=Path("/tmp/refer.png"),
            refer_video=Path("/tmp/drive.mp4"),
            width=720,
            height=1280,
            fps=24,
            clip_len=81,
            steps=40,
            guide_scale=3.0,
            seed="7",
            output_dir=Path("/tmp/out"),
        )
        self.assertIn("--refer-img-file", cmd)
        self.assertIn("/tmp/refer.png", cmd)
        self.assertIn("--refer-video-file", cmd)
        self.assertIn("/tmp/drive.mp4", cmd)
        self.assertIn("--prompt", cmd)
        self.assertIn("a woman in a red jacket", cmd)
        self.assertIn("--clip_len", cmd)
        self.assertIn("81", cmd)
        self.assertIn("--sample_guide_scale", cmd)
        self.assertIn("--output-dir", cmd)

    def test_results_mp4_is_success_signal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertIsNone(w.find_animate2_results_mp4(root))
            session = root / "session_abc"
            session.mkdir()
            missing = w.find_animate2_results_mp4(root)
            self.assertIsNone(missing)
            mp4 = session / "results.mp4"
            mp4.write_bytes(b"fake")
            found = w.find_animate2_results_mp4(root)
            self.assertEqual(found, mp4)
            stale = w.find_animate2_results_mp4(root, not_before=mp4.stat().st_mtime + 10)
            self.assertIsNone(stale)

    def test_failed_demo_does_not_accept_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "results.mp4"
            mp4.write_bytes(b"x")
            self.assertFalse(w.animate2_result_accepted(1, mp4))
            self.assertFalse(w.animate2_result_accepted(0, None))
            self.assertTrue(w.animate2_result_accepted(0, mp4))

    def test_output_mp4_rejects_tiny_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tiny = Path(td) / "out.mp4"
            tiny.write_bytes(b"x")
            self.assertFalse(w.output_mp4_ok(tiny))
            tiny.write_bytes(b"x" * 2048)
            self.assertTrue(w.output_mp4_ok(tiny))

    def test_prepare_env_skips_cuda_pin(self) -> None:
        import os

        prev = os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        prev_wan = os.environ.pop("WAN_CUDA_DEVICE", None)
        try:
            env = w.prepare_wan_subprocess_env(sys.executable, pin_cuda_device=False)
            self.assertFalse(env.get("CUDA_VISIBLE_DEVICES", "").strip())
        finally:
            if prev is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev
            if prev_wan is not None:
                os.environ["WAN_CUDA_DEVICE"] = prev_wan


if __name__ == "__main__":
    raise SystemExit(unittest.main())
