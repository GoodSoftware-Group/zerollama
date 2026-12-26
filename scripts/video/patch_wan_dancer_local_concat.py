#!/usr/bin/env python3
"""Idempotent patch: only rank 0 concatenates the final Wan-Dancer local mp4, then barrier.

Upstream gen_video_local.py section 5 runs concatenate_videoclips on every rank and
writes the same path. That races under torchrun. Segment mux is already rank-0 guarded.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MARKER = "ZEROLLAMA_DANCER_CONCAT_RANK0"

OLD = '''    ## 5. combine with music
    music_path = args.music_path
    music = mpy.AudioFileClip(music_path)
    total_duration = music.duration  
    output_video_folder = args.output_folder
    os.makedirs(output_video_folder, exist_ok=True)
    seed = args.seed
    if len(video_paths) > 0:
        output_video_path = os.path.join(output_video_folder, final_name + '_' + str(time_name) + "_seed" + str(seed) + '.mp4')
        clips = [mpy.VideoFileClip(vp) for vp in video_paths]
        final_clip = mpy.concatenate_videoclips(clips, method="compose")
        final_clip.audio = music
        final_clip = final_clip[:total_duration-0.2] 
        final_clip.write_videofile(output_video_path, codec='libx264', audio_codec='aac', fps=FPS)
        logger.info(f"Final video saved to {output_video_path}")
    else:
        logger.warning("No video files found to concatenate.")
'''

NEW = f'''    ## 5. combine with music
    # {MARKER}: only rank 0 concatenates; then barrier (idempotent zerollama patch).
    if dist.get_rank() == 0:
        music_path = args.music_path
        music = mpy.AudioFileClip(music_path)
        total_duration = music.duration
        output_video_folder = args.output_folder
        os.makedirs(output_video_folder, exist_ok=True)
        seed = args.seed
        if len(video_paths) > 0:
            output_video_path = os.path.join(output_video_folder, final_name + '_' + str(time_name) + "_seed" + str(seed) + '.mp4')
            clips = [mpy.VideoFileClip(vp) for vp in video_paths]
            final_clip = mpy.concatenate_videoclips(clips, method="compose")
            final_clip.audio = music
            final_clip = final_clip[:total_duration-0.2]
            final_clip.write_videofile(output_video_path, codec='libx264', audio_codec='aac', fps=FPS)
            logger.info(f"Final video saved to {{output_video_path}}")
        else:
            logger.warning("No video files found to concatenate.")
    dist.barrier(device_ids=[dist.get_rank()])
'''


def patch_file(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"already patched: {path}")
        return False
    # Normalize trailing spaces on the total_duration line for matching.
    normalized = text.replace("music.duration  \n", "music.duration\n")
    old_norm = OLD.replace("music.duration  \n", "music.duration\n")
    if old_norm not in normalized:
        # Fallback: match a looser pattern around section 5.
        pattern = re.compile(
            r"    ## 5\. combine with music\n"
            r"    music_path = args\.music_path\n"
            r".*?"
            r"        logger\.warning\(\"No video files found to concatenate\.\"\)\n",
            re.DOTALL,
        )
        if not pattern.search(normalized):
            raise SystemExit(f"concat section not found in {path}; upstream may have changed")
        patched = pattern.sub(NEW, normalized, count=1)
    else:
        patched = normalized.replace(old_norm, NEW, 1)
    path.write_text(patched, encoding="utf-8")
    print(f"patched {path}")
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <gen_video_local.py>", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"missing: {path}", file=sys.stderr)
        return 1
    patch_file(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
