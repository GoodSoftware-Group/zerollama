#!/usr/bin/env python3
"""The run_script worker must not treat a stub file as a finished video or audio clip."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import training  # noqa: E402


class TestRunScriptArtifact(unittest.TestCase):
    def test_video_stub_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tiny = Path(td) / "out.mp4"
            tiny.write_bytes(b"x")
            self.assertIsNone(training.run_script_artifact_ready(str(tiny)))
            tiny.write_bytes(b"x" * 2048)
            self.assertEqual(training.run_script_artifact_ready(str(tiny)), str(tiny))

    def test_missing_and_directory_are_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(training.run_script_artifact_ready(str(Path(td) / "missing.mp4")))
            self.assertIsNone(training.run_script_artifact_ready(td))
            self.assertIsNone(training.run_script_artifact_ready(""))
            self.assertIsNone(training.run_script_artifact_ready(None))

    def test_audio_header_only_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "out.wav"
            wav.write_bytes(b"x" * 40)
            self.assertIsNone(training.run_script_artifact_ready(str(wav)))
            wav.write_bytes(b"x" * 80)
            self.assertEqual(training.run_script_artifact_ready(str(wav)), str(wav))


if __name__ == "__main__":
    unittest.main()
