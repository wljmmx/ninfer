#!/usr/bin/env python3
"""CPU reference for QSA own-KV draft-attention selection and prefix rollback.

This is the first P1 prototype from task-100/task-68. It does not run CUDA or touch the model.
It captures the selection layer that separates q4lite/HF Qwen4 QSA from dense attention:

  * the artifact's indexer geometry is group=4, budget=2048 tokens (=512 groups);
  * complete-group scores are the q4lite group scores; the highest budget groups survive;
  * the unfinished group's tokens are always appended as the tail;
  * the visible width is min(n_kv, budget + n_kv % group), matching q4lite's steps kernel;
  * a speculative window accepts only its first `keep` rows; rejected rows are removed before
    the next selection, so a formerly-tail group can become complete later.

The score producer (indexer q/k norm, RoPE, 4-token mean, relu-sum) is deliberately outside
the first selection reference. `prepared_indexer_group_scores` covers only the final score stage:
the sum over the four query indexer heads of relu(q_h . k_group), assuming q/k are already
normalized/rotated by the existing QSA prepare stage. Projection, 4-token mean, RMSNorm gamma
and RoPE must still be checked against an upstream oracle.
The synthetic tie rule here (higher score, then lower group id) is a reference convention, not
a claim about any CUDA radix tie order; test vectors for kernel comparisons should use unique
scores.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

GROUP_SIZE = 4
INDEXER_BUDGET_TOKENS = 2048  # artifact metadata: indexer_budget=2048, compress_ratio=4
INDEXER_BUDGET_GROUPS = INDEXER_BUDGET_TOKENS // GROUP_SIZE


@dataclass(frozen=True)
class Selection:
    n_kv: int
    width: int
    kept_groups: tuple[int, ...]
    tail_tokens: tuple[int, ...]

    def selected_tokens(self) -> tuple[int, ...]:
        tokens = [group * GROUP_SIZE + offset for group in self.kept_groups
                  for offset in range(GROUP_SIZE)]
        tokens.extend(self.tail_tokens)
        return tuple(tokens)

    def mask(self) -> tuple[bool, ...]:
        selected = set(self.selected_tokens())
        return tuple(i in selected for i in range(self.n_kv))


def selection_width(n_kv: int, budget_tokens: int = INDEXER_BUDGET_TOKENS,
                    group_size: int = GROUP_SIZE) -> int:
    """q4lite steps_kernel: complete groups up to budget plus the unfinished tail."""
    if n_kv < 0 or budget_tokens < 0 or group_size <= 0 or budget_tokens % group_size:
        raise ValueError("invalid QSA selection geometry")
    return min(n_kv, budget_tokens + n_kv % group_size)


def select_own_kv(n_kv: int, complete_group_scores: Sequence[float],
                  budget_tokens: int = INDEXER_BUDGET_TOKENS,
                  group_size: int = GROUP_SIZE) -> Selection:
    """Select QSA's complete groups and always retain the unfinished tail.

    complete_group_scores has one value per complete group (n_kv // group_size). The reference
    computes no scores itself: the caller supplies the post-indexer group scores.
    """
    if group_size <= 0 or budget_tokens < 0 or budget_tokens % group_size:
        raise ValueError("invalid QSA selection geometry")
    groups = n_kv // group_size
    tail = n_kv % group_size
    if groups != len(complete_group_scores):
        raise ValueError("one score is required per complete group")
    scores = [float(score) for score in complete_group_scores]
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("group scores must be finite")
    budget_groups = budget_tokens // group_size
    if groups <= budget_groups:
        kept = tuple(range(groups))
    else:
        ranked = sorted(range(groups), key=lambda index: (-scores[index], index))
        kept = tuple(sorted(ranked[:budget_groups]))
    tail_tokens = tuple(range(groups * group_size, n_kv))
    width = selection_width(n_kv, budget_tokens, group_size)
    if width != len(kept) * group_size + len(tail_tokens):
        raise AssertionError("selection width differs from the q4lite width rule")
    selection = Selection(n_kv=n_kv, width=width, kept_groups=kept, tail_tokens=tail_tokens)
    if len(selection.selected_tokens()) != width:
        raise AssertionError("selection token count differs from width")
    return selection


def prepared_indexer_group_scores(query_heads: Sequence[Sequence[float]],
                                  group_keys: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """Score complete groups from prepared indexer q/k vectors.

    q is [4 heads][head_dim]; every complete group has one shared key (indexer_kv_heads=1) and
    contributes sum_heads relu(dot(q_head, key_group)). "Prepared" means the q/k values have
    already passed the QSA prepare stage (norm + RoPE); this function is the score aggregation
    reference only, not the projection/normalization producer.
    """
    if len(query_heads) != 4:
        raise ValueError("Qwen4 indexer q must have four heads")
    dim = len(query_heads[0])
    if dim == 0 or any(len(q) != dim for q in query_heads):
        raise ValueError("indexer query heads have inconsistent dimensions")
    scores = []
    for key in group_keys:
        if len(key) != dim:
            raise ValueError("indexer key dimension differs from the query")
        scores.append(math.fsum(max(0.0, math.fsum(
            query[d] * key[d] for d in range(dim))) for query in query_heads))
    return tuple(scores)


class OwnKvCursor:
    """Visible-length state for a speculative window.

    A real implementation also restores the indexer's raw-key tail and KV tail from a snapshot;
    this cursor is the count/visibility part of that rollback. It intentionally rejects a
    window apply whose prior length no longer matches, so a stale rollback is not silent.
    """

    def __init__(self, n_kv: int = 0) -> None:
        if n_kv < 0:
            raise ValueError("negative KV length")
        self.n_kv = n_kv

    def append(self, rows: int) -> None:
        if rows < 0:
            raise ValueError("negative append")
        self.n_kv += rows

    def rollback_to(self, saved_n_kv: int) -> None:
        if saved_n_kv < 0 or saved_n_kv > self.n_kv:
            raise ValueError("rollback outside the visible prefix")
        self.n_kv = saved_n_kv

    def apply_window(self, prior_n_kv: int, window_rows: int, accepted: int) -> None:
        if (window_rows < 0 or accepted < 0 or accepted > window_rows or
                prior_n_kv < 0 or prior_n_kv + window_rows != self.n_kv):
            raise ValueError("window does not match the visible prefix")
        self.n_kv = prior_n_kv + accepted


@dataclass(frozen=True)
class LaneSnapshot:
    complete_groups: int
    raw_tail: tuple[float, ...]


class QsaOwnKvLaneState:
    """Per-lane snapshot/restore reference for own indexer/KV state.

    The state keeps the completed group payloads and the unfinished raw-key tail. The payload
    here is a scalar stand-in (mean of the four raw values) used only to detect whether a
    rollback reconstructed the right groups; the real implementation stores 128-wide index
    keys after its prepare stage.

    Snapshot captures the visible complete-group count and the raw tail. A speculative window
    must be rolled back to that snapshot and then the accepted prefix re-appended: merely
    decrementing the token count is wrong when the window completed a group from the old tail
    or when rejected tokens shared a group with accepted ones.
    """

    def __init__(self, group_size: int = GROUP_SIZE) -> None:
        if group_size <= 0:
            raise ValueError("invalid group size")
        self.group_size = group_size
        self.group_keys: list[float] = []
        self.raw_tail: list[float] = []

    @property
    def n_kv(self) -> int:
        return len(self.group_keys) * self.group_size + len(self.raw_tail)

    def snapshot(self) -> LaneSnapshot:
        return LaneSnapshot(len(self.group_keys), tuple(self.raw_tail))

    def rollback(self, snapshot: LaneSnapshot) -> None:
        if (snapshot.complete_groups < 0 or
                snapshot.complete_groups > len(self.group_keys) or
                len(snapshot.raw_tail) >= self.group_size):
            raise ValueError("snapshot does not belong to this lane")
        del self.group_keys[snapshot.complete_groups:]
        self.raw_tail = list(snapshot.raw_tail)

    def append(self, value: float) -> None:
        self.raw_tail.append(float(value))
        if len(self.raw_tail) == self.group_size:
            self.group_keys.append(math.fsum(self.raw_tail) / self.group_size)
            self.raw_tail.clear()

    def append_window_accepted(self, values: Sequence[float], accepted: int) -> None:
        """Append one speculative window, then keep only its accepted prefix."""
        if accepted < 0 or accepted > len(values):
            raise ValueError("accepted count outside the window")
        snapshot = self.snapshot()
        for value in values:
            self.append(value)
        if accepted < len(values):
            self.rollback(snapshot)
            for value in values[:accepted]:
                self.append(value)

    def score_with(self, query: float) -> tuple[float, ...]:
        """Scalar-only selection probe: the stand-in group score is query * payload."""
        return tuple(query * key for key in self.group_keys)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _self_test() -> None:
    expected_widths = {
        0: 0, 1: 1, 2048: 2048, 2049: 2049, 2050: 2050, 2051: 2051,
        2052: 2048, 262144: 2048, 262147: 2051,
    }
    for n_kv, width in expected_widths.items():
        _check(selection_width(n_kv) == width, f"width({n_kv})")

    # Every token visible through the complete 2048-group-budget/tail boundary.
    for n_kv in range(0, 2052):
        scores = tuple(float(index % 17) for index in range(n_kv // GROUP_SIZE))
        sel = select_own_kv(n_kv, scores)
        _check(all(sel.mask()), f"dense equivalence below the boundary at n={n_kv}")
        _check(sel.width == n_kv, f"width below boundary at n={n_kv}")

    # At 2052 a complete group must be dropped; the tail cannot rescue it.
    sel = select_own_kv(2052, tuple(float(i) for i in range(513)))
    _check(sel.width == 2048, "n=2052 width")
    _check(not any(sel.mask()[:4]), "lowest group dropped at n=2052")
    _check(sum(sel.mask()) == 2048, "n=2052 selected count")

    # Tail is always kept even when its group score is the lowest. Here group 0 is dropped,
    # while the unfinished group 513 contributes its two raw tokens 2052 and 2053.
    sel = select_own_kv(2054, tuple(float(i) for i in range(513)))
    _check(sel.width == 2050, "n=2054 width")
    _check(sel.tail_tokens == (2052, 2053), "unfinished tail is always included")
    _check(sel.mask()[2052:], "tail mask")
    _check(sum(sel.mask()) == 2050, "n=2054 selected count")
    _check(len(sel.kept_groups) == 512 and 0 not in sel.kept_groups,
           "top-512 complete groups kept")

    # Full 262k: selection width stays 2048 complete-group tokens; a 3-token tail is extra.
    groups = 262144 // GROUP_SIZE
    sel = select_own_kv(262144, tuple(float(i) for i in range(groups)))
    _check(sel.width == 2048, "262144 width")
    _check(sel.kept_groups == tuple(range(groups - 512, groups)), "262144 top groups")
    sel = select_own_kv(262147, tuple(float(i) for i in range(groups)))
    _check(sel.width == 2051 and sel.tail_tokens == (262144, 262145, 262146),
           "262147 tail")

    # Qwen4 indexer score stage: four query heads share one key per complete group.
    q_heads = ((1.0, 2.0), (-1.0, 1.0), (2.0, 0.0), (0.0, -1.0))
    group_keys = ((3.0, 4.0), (-2.0, 1.0), (1.0, -5.0), (0.0, 0.0))
    scores = prepared_indexer_group_scores(q_heads, group_keys)
    _check(scores == (18.0, 3.0, 7.0, 0.0), "four-head relu score aggregation")
    sel = select_own_kv(16, scores)
    _check(sel.kept_groups == (0, 1, 2, 3), "scores select all four complete groups")

    # Window rollback: after 4 speculative rows only keep=2 remains visible. The next window
    # starts at group 512/513 boundary, then rejects its suffix again.
    cursor = OwnKvCursor(2048)
    cursor.append(4)
    cursor.apply_window(2048, 4, 2)
    _check(cursor.n_kv == 2050, "accepted-prefix cursor")
    _check(select_own_kv(cursor.n_kv,
                         tuple(0.0 for _ in range(cursor.n_kv // GROUP_SIZE))).width == 2050,
           "accepted prefix makes the boundary all-visible")
    cursor.append(4)
    cursor.apply_window(2050, 4, 2)
    _check(cursor.n_kv == 2052, "second accepted-prefix cursor")
    sel = select_own_kv(cursor.n_kv, tuple(0.0 for _ in range(513)))
    _check(sel.width == 2048, "crossed boundary after accepted window")
    try:
        cursor.apply_window(2048, 3, 1)  # stale prior length: 2048+3 != current 2052
    except ValueError:
        pass
    else:
        raise AssertionError("stale window was accepted")

    # Per-lane state allocation/snapshot/restore: constructing from scratch and keeping an
    # accepted prefix must reproduce exactly the same groups and raw tail as appending only
    # the accepted prefix would have. Cross the group boundary so a rejected token would have
    # changed a compressed group if the implementation merely edited a count.
    lane = QsaOwnKvLaneState()
    for index in range(2046):  # 511 complete groups + a two-token raw tail
        lane.append(float(index))
    _check(lane.n_kv == 2046 and len(lane.group_keys) == 511 and len(lane.raw_tail) == 2,
           "partial-tail lane before speculative window")
    before = lane.snapshot()
    window = [1000.0, 1001.0, 1002.0, 1003.0]
    lane.append_window_accepted(window, 2)
    _check(lane.n_kv == 2048 and len(lane.group_keys) == 512 and lane.raw_tail == [],
           "accepted prefix completes the previously partial group")
    expected_keys = list(lane.group_keys)
    fresh = QsaOwnKvLaneState()
    for index in range(2046):
        fresh.append(float(index))
    for value in window[:2]:
        fresh.append(value)
    _check(fresh.group_keys == lane.group_keys and fresh.raw_tail == lane.raw_tail and
           fresh.n_kv == lane.n_kv, "snapshot+prefix rebuild equals fresh accepted state")
    _check(before.complete_groups == 511 and before.raw_tail == (2044.0, 2045.0),
           "snapshot contains raw tail")

    # A rejected suffix after a boundary must not leave its completed group behind. Accepting
    # two of four from n=2048 gives a pure 2-token tail at 2050.
    lane.append_window_accepted([7.0, 8.0, 9.0, 10.0], 2)
    _check(lane.n_kv == 2050 and len(lane.group_keys) == 512 and lane.raw_tail == [7.0, 8.0],
           "rejected suffix group removed and tail rebuilt")
    _check(lane.group_keys[:511] == expected_keys[:511] and lane.group_keys[511] ==
           math.fsum([2044.0, 2045.0, 1000.0, 1001.0]) / 4.0,
           "later group is the accepted tail completion, not rejected data")
    sel = select_own_kv(lane.n_kv, lane.score_with(1.0))
    _check(sel.width == 2050 and sel.tail_tokens == (2048, 2049),
           "tail selection sees only accepted prefix")


if __name__ == "__main__":
    _self_test()
    print("qsa own-KV reference: width, boundary, tail, topk, score-stage, lane-snapshot and rollback checks passed")
