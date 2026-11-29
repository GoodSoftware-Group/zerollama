#!/usr/bin/env python3
"""Argv / helper unit checks for Wan-Dancer-14B (no weights, no GPU)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import wan_video_generate as w  # noqa: E402


class TestWanDancerArgv(unittest.TestCase):
    def test_profile_task(self) -> None:
        self.assertEqual(w.profile_task("wan-dancer-14b"), "dancer-14B")
        self.assertEqual(w.profile_task("wan2.2-animate-14b"), "animate-14B")

    def test_torchrun_global_cmd(self) -> None:
        cmd = w.build_dancer_torchrun_cmd(
            python_bin="python3",
            script_rel="gen_video/gen_video_global.py",
            nproc=8,
            master_port=8899,
            image_path=Path("/tmp/ref.png"),
            music_path=Path("/tmp/music.wav"),
            prompt_path=Path("/tmp/prompt_global.txt"),
            output_folder=Path("/tmp/global_video"),
            timestamp="20260101_120000_1",
            steps=48,
            cfg_scale=5,
            seed=0,
            height=1280,
            width=720,
        )
        self.assertIn("--nproc_per_node=8", cmd)
        self.assertIn("--image_path", cmd)
        self.assertIn("/tmp/ref.png", cmd)
        self.assertIn("--music_path", cmd)
        self.assertIn("/tmp/music.wav", cmd)
        self.assertIn("--prompt_path", cmd)
        self.assertIn("gen_video/gen_video_global.py", cmd)
        self.assertIn("--master_port=8899", cmd)
        self.assertIn("--height", cmd)
        self.assertIn("1280", cmd)
        self.assertIn("--width", cmd)
        self.assertIn("720", cmd)
        self.assertNotIn("--global_video_path", cmd)

    def test_canvas_hw_from_size(self) -> None:
        import os

        prev = {k: os.environ.pop(k, None) for k in ("WAN_SIZE", "VIDEO_SIZE", "WAN_HEIGHT", "WAN_WIDTH")}
        try:
            os.environ["WAN_SIZE"] = "720x1280"
            height, width = w.dancer_canvas_hw()
            self.assertEqual((height, width), (1280, 720))
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_torchrun_local_cmd_adds_global(self) -> None:
        cmd = w.build_dancer_torchrun_cmd(
            python_bin="python3",
            script_rel="gen_video/gen_video_local.py",
            nproc=8,
            master_port=8089,
            image_path=Path("/tmp/ref.png"),
            music_path=Path("/tmp/music.wav"),
            prompt_path=Path("/tmp/prompt_local.txt"),
            output_folder=Path("/tmp/final_video"),
            timestamp="20260101_120000_1",
            steps=24,
            cfg_scale=5,
            seed=0,
            global_video_path=Path("/tmp/global.mp4"),
        )
        self.assertIn("--nproc_per_node=8", cmd)
        self.assertIn("--global_video_path", cmd)
        self.assertIn("/tmp/global.mp4", cmd)
        self.assertIn("--master_port=8089", cmd)
        self.assertIn("24", cmd)

    def test_success_is_local_mp4_name(self) -> None:
        final = w.dancer_final_name(Path("ref.png"), Path("music.wav"))
        self.assertEqual(final, "ref_music")
        global_name = w.dancer_global_mp4_name(final, 0, "ts1")
        self.assertEqual(global_name, "ref_music_seed0_ts1.mp4")
        local_name = w.dancer_local_mp4_name(final, 0, "ts1")
        self.assertEqual(local_name, "ref_music_ts1_seed0.mp4")
        # Success signal is the local file name, not torchrun exit code alone.
        self.assertTrue(local_name.endswith("_seed0.mp4"))
        self.assertNotEqual(global_name, local_name)

    def test_failed_torchrun_does_not_accept_stage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "stage.mp4"
            mp4.write_bytes(b"x" * 2048)
            self.assertFalse(w.dancer_stage_accepted(1, mp4))
            self.assertFalse(w.dancer_stage_accepted(0, Path(td) / "missing.mp4"))
            tiny = Path(td) / "tiny.mp4"
            tiny.write_bytes(b"x")
            self.assertFalse(w.dancer_stage_accepted(0, tiny))
            self.assertTrue(w.dancer_stage_accepted(0, mp4))

    def test_kill_tree_stops_child(self) -> None:
        import subprocess

        proc = subprocess.Popen(["/bin/sh", "-c", "sleep 60 & wait"])
        w._kill_process_group(proc)
        self.assertIsNotNone(proc.poll())

    def test_write_prompt_files_without_style(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            g, l = w.write_dancer_prompt_files(
                repo_path=work, work=work, prompt="a dancer", style=""
            )
            self.assertEqual(g.read_text(encoding="utf-8").strip(), "a dancer")
            self.assertEqual(l.read_text(encoding="utf-8").strip(), "a dancer")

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
