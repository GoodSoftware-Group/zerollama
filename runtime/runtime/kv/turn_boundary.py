"""Last-two-turn prefix checkpoints.

Flyx keeps a checkpoint at the last two message boundaries and at the
prompt end, so a later edit or a short side request can resume from the
shared system prompt instead of the sliding-window tail alone. Flare
FL1 is the same rule. Slots here are content-addressed, so this module
only decides which blocks stay in the store mask.

A shared prefix of 256 bytes is Flyx's sibling test. 64 tokens is that
threshold at about 4 bytes each. Hash-derived slots already keep a
shared prefix when another holder remains; this constant is the cutoff
a caller can use when it has a matched-token count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

SIBLING_PREFIX_TOKENS = 64
KEEP_LAST_TURNS = 2

# Cuts that chat templates put at a message boundary. A hit is kept only
# when tokenizing the prefix reproduces the front of the full prompt.
_TURN_MARKERS = (
    "<|im_end|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "<|turn|>",
)


def shares_sibling_prefix(matched_tokens: int, *, minimum: int = SIBLING_PREFIX_TOKENS) -> bool:
    """True when two prompts share enough prefix to be the same system+tools."""
    return int(matched_tokens) >= int(minimum)


def normalize_turn_ends(
    turn_end_tokens: Sequence[int] | None,
    *,
    num_tokens: int,
) -> list[int]:
    """Exclusive message-end positions inside ``0 < end <= num_tokens``."""
    if not turn_end_tokens or num_tokens <= 0:
        return []
    ends: list[int] = []
    seen: set[int] = set()
    for raw in turn_end_tokens:
        try:
            end = int(raw)
        except (TypeError, ValueError):
            continue
        if end <= 0 or end > num_tokens or end in seen:
            continue
        seen.add(end)
        ends.append(end)
    ends.sort()
    return ends


def marker_prefixes(prompt: str, *, keep_last: int = KEEP_LAST_TURNS) -> list[str]:
    """Prompt prefixes that end on a chat-template turn marker.

    A marker that only finishes the string is the prompt end. The store
    mask already keeps that block.
    """
    if not prompt or keep_last <= 0:
        return []
    ends: list[int] = []
    for marker in _TURN_MARKERS:
        start = 0
        while True:
            found = prompt.find(marker, start)
            if found < 0:
                break
            ends.append(found + len(marker))
            start = found + len(marker)
    if not ends:
        return []
    ends = sorted(set(ends))
    body = prompt.rstrip()
    ends = [end for end in ends if end < len(body)]
    if not ends:
        return []
    chosen = ends[-keep_last:]
    return [prompt[:end] for end in chosen]


def aligned_prefix_ends(
    full_ids: Sequence[int],
    prefix_ids: Sequence[Sequence[int]],
    *,
    keep_last: int = KEEP_LAST_TURNS,
) -> list[int]:
    """Ends whose prefix ids are exactly the front of ``full_ids``.

    A BPE merge across the cut makes the prefix tokenize differently.
    Those cuts are dropped instead of pinning the wrong block.
    """
    if not full_ids or keep_last <= 0:
        return []
    ends: list[int] = []
    seen: set[int] = set()
    full = list(full_ids)
    for raw in prefix_ids:
        pids = list(raw)
        n = len(pids)
        if n <= 0 or n > len(full) or n in seen:
            continue
        if full[:n] != pids:
            continue
        seen.add(n)
        ends.append(n)
    ends.sort()
    if len(ends) > keep_last:
        ends = ends[-keep_last:]
    return ends


def resolve_turn_end_tokens(
    prompt: str,
    token_ids: Sequence[int],
    explicit: Sequence[int] | None,
    tokenize_prefix: Callable[[str], Sequence[int] | None] | None,
    *,
    allow_marker_scan: bool,
) -> tuple[int, ...]:
    """Explicit ``turn_ends`` win. Otherwise scan template markers."""
    num = len(token_ids)
    norm = normalize_turn_ends(explicit, num_tokens=num)
    if norm:
        if len(norm) > KEEP_LAST_TURNS:
            norm = norm[-KEEP_LAST_TURNS:]
        return tuple(norm)
    if not allow_marker_scan or tokenize_prefix is None:
        return ()
    prefixes = marker_prefixes(prompt)
    if not prefixes:
        return ()
    prefix_ids: list[Sequence[int]] = []
    for pref in prefixes:
        try:
            ids = tokenize_prefix(pref)
        except Exception:
            continue
        if not ids:
            continue
        prefix_ids.append(ids)
    return tuple(aligned_prefix_ends(token_ids, prefix_ids))


def turn_checkpoint_blocks(
    turn_end_tokens: Sequence[int] | None,
    *,
    block_size: int,
    num_blocks: int,
    num_tokens: int | None = None,
    keep_last: int = KEEP_LAST_TURNS,
) -> list[int]:
    """Block indexes that hold the last ``keep_last`` message ends."""
    if num_blocks <= 0 or keep_last <= 0:
        return []
    limit = num_tokens if num_tokens is not None else num_blocks * max(1, block_size)
    ends = normalize_turn_ends(turn_end_tokens, num_tokens=max(0, limit))
    if len(ends) > keep_last:
        ends = ends[-keep_last:]
    bs = max(1, int(block_size))
    blocks: list[int] = []
    seen: set[int] = set()
    for end in ends:
        block = (end - 1) // bs
        if block < 0 or block >= num_blocks or block in seen:
            continue
        seen.add(block)
        blocks.append(block)
    return blocks
