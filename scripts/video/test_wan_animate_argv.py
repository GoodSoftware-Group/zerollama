#!/usr/bin/env python3
"""Argv / helper unit checks for Wan2.2-Animate-14B (no weights, no preprocess)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import wan_video_generate as w  # noqa: E402


class TestWanAnimateArgv(unittest.TestCase):
    def test_profile_task(self) -> None:
        self.assertEqual(w.profile_task("wan2.2-animate-14b"), "animate-14B")

    def test_generate_size_orientation(self) -> None:
        self.assertEqual(w.animate_generate_size("640*360"), "1280*720")
        self.assertEqual(w.animate_generate_size("360*640"), "720*1280")
        self.assertEqual(w.wan_size("832x480", task="animate-14B"), "1280*720")

    def test_resolution_area_passthrough(self) -> None:
        self.assertEqual(w.animate_resolution_area("832x480"), (832, 480))
        self.assertEqual(w.animate_resolution_area("1280x720"), (1280, 720))

    def test_preprocess_animation_cmd(self) -> None:
        cmd = w.build_animate_preprocess_cmd(
            python_bin="python3",
            preprocess_py=Path("/tmp/preprocess_data.py"),
            process_ckpt=Path("/tmp/process_checkpoint"),
            video_path=Path("/tmp/drive.mp4"),
            refer_path=Path("/tmp/refer.png"),
            save_path=Path("/tmp/out"),
            resolution_area=(832, 480),
            fps=30,
            replace=False,
        )
        self.assertIn("--retarget_flag", cmd)
        self.assertNotIn("--replace_flag", cmd)
        self.assertNotIn("--use_flux", cmd)
        self.assertEqual(cmd[cmd.index("--resolution_area") + 1 : cmd.index("--resolution_area") + 3], ["832", "480"])

    def test_preprocess_replacement_cmd(self) -> None:
        cmd = w.build_animate_preprocess_cmd(
            python_bin="python3",
            preprocess_py=Path("/tmp/preprocess_data.py"),
            process_ckpt=Path("/tmp/process_checkpoint"),
            video_path=Path("/tmp/drive.mp4"),
            refer_path=Path("/tmp/refer.png"),
            save_path=Path("/tmp/out"),
            resolution_area=(1280, 720),
            fps=24,
            replace=True,
        )
        self.assertIn("--replace_flag", cmd)
        self.assertNotIn("--retarget_flag", cmd)

    def test_generate_animate_cmd(self) -> None:
        cmd = w.build_generate_cmd(
            python_bin="python3",
            entry_py=Path("/tmp/wan_generate_entry.py"),
            task="animate-14B",
            size="832x480",
            ckpt_path=Path("/tmp/ckpt"),
            prompt="note",
            frames="77",
            steps="20",
            out=Path("/tmp/out.mp4"),
            seed="7",
            offload=True,
            t5_cpu=True,
            convert_dtype=True,
            profile="wan2.2-animate-14b",
            image=None,
            src_root_path=Path("/tmp/process_results"),
            refert_num="1",
            replace_flag=True,
            use_relighting_lora=True,
        )
        self.assertIn("--src_root_path", cmd)
        self.assertIn("/tmp/process_results", cmd)
        self.assertIn("--refert_num", cmd)
        self.assertIn("1", cmd)
        self.assertIn("--replace_flag", cmd)
        self.assertIn("--use_relighting_lora", cmd)
        self.assertIn("--convert_model_dtype", cmd)
        # Orientation-only legal --size for generate.py (area stays for preprocess).
        self.assertEqual(cmd[cmd.index("--size") + 1], "1280*720")


if __name__ == "__main__":
    raise SystemExit(unittest.main())
