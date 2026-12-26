"""Turn-boundary checkpoint selection."""

from __future__ import annotations

from runtime.kv.turn_boundary import (
    KEEP_LAST_TURNS,
    SIBLING_PREFIX_TOKENS,
    aligned_prefix_ends,
    marker_prefixes,
    resolve_turn_end_tokens,
    shares_sibling_prefix,
    turn_checkpoint_blocks,
)


def test_sibling_prefix_is_64_tokens():
    assert SIBLING_PREFIX_TOKENS == 64
    assert shares_sibling_prefix(64)
    assert not shares_sibling_prefix(63)


def test_marker_prefixes_keep_the_last_two_cuts():
    prompt = "sys<|im_end|>user one<|im_end|>user two<|im_end|>asst"
    prefs = marker_prefixes(prompt)
    assert prefs == [
        "sys<|im_end|>user one<|im_end|>",
        "sys<|im_end|>user one<|im_end|>user two<|im_end|>",
    ]
    assert len(prefs) == KEEP_LAST_TURNS


def test_marker_at_end_of_prompt_is_not_a_turn_cut():
    prompt = "hello<|im_end|>"
    assert marker_prefixes(prompt) == []


def test_aligned_prefix_drops_a_bpe_mismatch():
    full = [1, 2, 3, 4, 5]
    ends = aligned_prefix_ends(full, [[1, 2], [9, 9, 9], [1, 2, 3, 4]])
    assert ends == [2, 4]


def test_explicit_turn_ends_skip_the_marker_scan():
    seen: list[str] = []

    def tokenize(text: str) -> list[int]:
        seen.append(text)
        return [1]

    ends = resolve_turn_end_tokens(
        "sys<|im_end|>",
        [1, 2, 3, 4],
        [2, 4, 9],
        tokenize,
        allow_marker_scan=True,
    )
    assert ends == (2, 4)
    assert seen == []


def test_marker_scan_uses_tokenize_and_alignment():
    prompt = "ab<|im_end|>cd<|im_end|>ef"
    full = list(range(len(prompt)))

    def tokenize(text: str) -> list[int]:
        return full[: len(text)]

    ends = resolve_turn_end_tokens(
        prompt,
        full,
        None,
        tokenize,
        allow_marker_scan=True,
    )
    assert ends == (len("ab<|im_end|>"), len("ab<|im_end|>cd<|im_end|>"))


def test_turn_checkpoint_blocks_map_ends_onto_blocks():
    blocks = turn_checkpoint_blocks(
        [100, 600, 2000],
        block_size=512,
        num_blocks=8,
        num_tokens=4096,
    )
    # last two ends: 600 -> block 1, 2000 -> block 3
    assert blocks == [1, 3]
