"""Many-part ``concat``: rejoining slices of staggered / nested frames at a
nonzero anchor, gap handling per index family, span re-merging, invariant
checks, and joins of thousands of parts."""

from __future__ import annotations

from itertools import pairwise
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tdseries import (
    DimensionError,
    Frame,
    GridIndex,
    IncompatibleError,
    LabelIndex,
    Series,
    SpanIndex,
    StampIndex,
    wrap,
)
from tdseries._concat import concat
from tdseries._ticks import ticks

S = 1_000_000_000
ANCHOR = 1_700_000_000_000_000_123


# ---- builders in exact ticks ------------------------------------------------


def _grid(start: int, sr: int, n: int) -> Series:
    index = GridIndex(sr_num=sr, size=n, t_start_ticks=start, dur_ticks=n * S // sr)
    return Series(np.arange(n, dtype=np.float64), ("time",), {"time": index})


def _hits(start: int, dur: int, rel: list[int]) -> Series:
    index = StampIndex(stamps=np.array(rel, dtype=np.int64), t_start_ticks=start, dur_ticks=dur)
    return Series(np.arange(len(rel), dtype=np.float64), ("time",), {"time": index})


def _spans(start: int, dur: int, rows: list[tuple[int, int, int]]) -> Series:
    """``rows`` are ``(start, end, id)``; the data repeats the id."""
    table = np.array(rows, dtype=np.int64).reshape(-1, 3)
    index = SpanIndex(
        starts=table[:, 0],
        ends=table[:, 1],
        ids=table[:, 2],
        t_start_ticks=start,
        dur_ticks=dur,
    )
    return Series(table[:, 2].astype(np.float64), ("time",), {"time": index})


def _frame(entries: dict[str, Any], start: int, dur: int) -> Frame:
    return Frame(entries, t_start=ticks(start), t_end=ticks(start + dur))


def _stamps(s: Series) -> list[int]:
    index = s.tindex
    assert isinstance(index, StampIndex)
    return index.abs_stamps_ticks.tolist()


def _span_rows(s: Series) -> list[tuple[int, int, int]]:
    index = s.tindex
    assert isinstance(index, SpanIndex)
    return list(
        zip(
            index.abs_starts_ticks.tolist(),
            index.abs_ends_ticks.tolist(),
            index.ids.tolist(),
            strict=True,
        )
    )


def _staggered() -> Frame:
    """``[ANCHOR, ANCHOR + 4 s)`` with children covering different windows."""
    sensors = Frame(
        {
            "gps": _hits(ANCHOR + 3 * S // 2, S, [0, S // 3, S - 1]),
            "id": "unit-7",
            "inner": Frame({"imu": _grid(ANCHOR + 2 * S, 20, 30)}),
        }
    )
    return Frame(
        {
            "sensors": sensors,
            "audio": _grid(ANCHOR, 10, 40),
            "late": _grid(ANCHOR + 5 * S // 4, 8, 16),
            "hits": _hits(ANCHOR + S // 2, 3 * S, [0, 7, S, S, 2 * S]),
            "vad": _spans(
                ANCHOR + S // 4, 3 * S, [(0, 3 * S, 1), (S // 2, 2 * S, 2), (S, S + 5, 3)]
            ),
            "pos": wrap(np.array([1.0, 2.0, 3.0])),
        }
    )


def _cut(f: Any, points: list[int]) -> list[Any]:
    return [f.ticks[a:b] for a, b in pairwise(points)]


# ---- slices rejoin exactly ----------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(
    st.lists(
        # Quarter seconds hit child edges; the rest cut mid-sample.
        st.one_of(st.integers(0, 16).map(lambda q: q * S // 4), st.integers(0, 4 * S)),
        min_size=2,
        max_size=9,
        unique=True,
    )
)
def test_staggered_nested_slices_rejoin(offsets: list[int]):
    f = _staggered()
    points = [ANCHOR + o for o in sorted(offsets)]
    assert concat(_cut(f, points)).equal(f.ticks[points[0] : points[-1]])


def test_seam_sample_shared_by_many_parts_is_kept_once():
    audio = _grid(ANCHOR, 10, 4)
    # Sample 1 covers [0.1 s, 0.2 s) and appears in four of the five parts.
    offsets = [0, 120_000_000, 140_000_000, 160_000_000, 200_000_000, 400_000_000]
    parts = _cut(audio, [ANCHOR + o for o in offsets])
    assert sum(p.shape[0] for p in parts) > 4
    assert concat(parts).equal(audio)


# ---- placement ------------------------------------------------------------------


def test_right_only_entry_keeps_its_offset_at_nonzero_anchor():
    a = Frame({"audio": _grid(ANCHOR, 10, 10)})
    b = Frame({"audio": _grid(50 * S, 10, 10), "hits": _hits(50 * S + S // 4, S // 2, [3])})
    joined = concat([a, b])
    assert joined.t_start_ticks == ANCHOR
    assert joined.dur_ticks == 2 * S
    assert joined["audio"].t_end_ticks == ANCHOR + 2 * S
    assert joined["hits"].t_start_ticks == ANCHOR + S + S // 4
    assert _stamps(joined["hits"]) == [ANCHOR + S + S // 4 + 3]


def test_series_are_glued_regardless_of_their_anchors():
    joined = concat([_hits(ANCHOR, 10, [1]), _hits(0, 10, [2]), _hits(5, 10, [3])])
    assert _stamps(joined) == [ANCHOR + 1, ANCHOR + 12, ANCHOR + 23]
    assert joined.duration_ticks == 30


def test_sparse_entries_keep_gaps():
    def part(start: int) -> Frame:
        # Children occupy [20, 50) of a 100-tick frame.
        return _frame(
            {
                "hits": _hits(start + 20, 30, [0, 29]),
                "vad": _spans(start + 20, 30, [(0, 30, 9)]),
                "nested": Frame({"hits": _hits(start + 20, 30, [5])}),
            },
            start,
            100,
        )

    joined = concat([part(ANCHOR), part(0), part(7)])
    assert _stamps(joined["hits"]) == [ANCHOR + t for t in (20, 49, 120, 149, 220, 249)]
    assert joined["hits"].t_start_ticks == ANCHOR + 20
    assert joined["hits"].duration_ticks == 230
    # Equal ids do not merge when the rows do not touch.
    assert _span_rows(joined["vad"]) == [
        (ANCHOR + t + 20, ANCHOR + t + 50, 9) for t in (0, 100, 200)
    ]
    assert joined["nested"].t_start_ticks == ANCHOR + 20
    assert joined["nested"].dur_ticks == 230
    assert _stamps(joined["nested"]["hits"]) == [ANCHOR + t for t in (25, 125, 225)]


def test_entry_missing_from_a_middle_part_leaves_a_gap():
    full = _frame({"hits": _hits(0, 100, [10])}, 0, 100)
    joined = concat([full, _frame({}, 0, 100), full])
    assert _stamps(joined["hits"]) == [10, 210]


def test_grid_gap_is_rejected():
    part = _frame({"audio": _grid(0, 10, 5)}, 0, S)
    with pytest.raises(IncompatibleError, match="gap"):
        concat([part, part])


# ---- spans ------------------------------------------------------------------------


@st.composite
def _span_part(draw) -> Series:
    rows = draw(
        st.lists(
            st.tuples(st.integers(0, 3), st.integers(1, 4), st.integers(0, 5)),
            max_size=5,
            unique_by=lambda row: row[2],
        )
    )
    bounds = sorted((a, min(a + length, 4), i) for a, length, i in rows)
    return _spans(ANCHOR, 4 if bounds else 0, bounds)


@settings(deadline=None, max_examples=200)
@given(st.lists(_span_part(), min_size=2, max_size=6))
def test_overlapping_spans_match_the_pairwise_index_rule(parts: list[Series]):
    index, values = parts[0].tindex, parts[0].data
    for part in parts[1:]:
        index, _, keep = index.concat(part.tindex)
        kept = part.data if keep is None else part.data[keep]
        values = np.concatenate([values, kept])

    joined = concat(parts)
    assert joined.tindex.equal(index)
    np.testing.assert_array_equal(joined.data, values)


# ---- entry order and compatibility ------------------------------------------------


def test_entries_keep_first_seen_order():
    a = Frame({"z": _hits(0, 10, []), "id": 1})
    b = Frame({"b": _hits(0, 10, []), "z": _hits(0, 10, []), "a": 2})
    assert list(concat([a, b]).keys()) == ["z", "id", "b", "a"]


@pytest.mark.parametrize(
    ("same", "other"),
    [
        ("A", "B"),
        (wrap(np.array([1.0, 2.0])), wrap(np.array([1.0, 3.0]))),
        (Frame({"id": 1}), Frame({"id": 2})),
        (Frame({"id": 1}), Frame({"id": 1, "extra": 2})),
        (1, _hits(0, 10, [])),
        (_hits(0, 10, []), Frame({"hits": _hits(0, 10, [])})),
    ],
)
def test_conflict_in_a_late_part_raises(same: Any, other: Any):
    def part(value: Any) -> Frame:
        nested = Frame({"hits": _hits(0, 10, [1]), "x": value})
        return Frame({"nested": nested})

    assert concat([part(same), part(same)])["nested"].dur_ticks == 20
    with pytest.raises(IncompatibleError):
        concat([part(same), part(same), part(other)])


def test_nested_frame_reduced_to_metadata_by_a_slice_still_joins():
    nested = _frame({"hits": _hits(ANCHOR, 40, [5]), "id": "x"}, ANCHOR, 100)
    f = Frame({"audio": _hits(ANCHOR, 100, [0, 99]), "nested": nested})
    joined = concat(_cut(f, [ANCHOR, ANCHOR + 30, ANCHOR + 60, ANCHOR + 80, ANCHOR + 100]))
    assert joined["audio"].equal(f["audio"])
    assert joined["nested"]["hits"].equal(nested["hits"])
    assert joined["nested"]["id"] == "x"


def test_carried_over_entries_are_checked_for_dim_conflicts():
    a = Frame({"p": wrap(np.zeros(2), dims=("mic",))})
    b = Frame({"q": wrap(np.zeros(3), dims=("mic",))})
    with pytest.raises(DimensionError):
        concat([a, b])


def test_series_with_different_labels_or_index_family_raise():
    def labelled(names: list[str]) -> Series:
        index = StampIndex(stamps=np.array([1], dtype=np.int64), dur_ticks=10)
        return Series(
            np.zeros((1, 2)), ("time", "mic"), {"time": index, "mic": LabelIndex(tuple(names))}
        )

    joined = concat([labelled(["a", "b"])] * 3)
    assert joined.shape == (3, 2)
    with pytest.raises(IncompatibleError):
        concat([labelled(["a", "b"]), labelled(["a", "b"]), labelled(["a", "c"])])
    with pytest.raises(IncompatibleError):
        concat([_hits(0, 10, [1]), _spans(0, 10, [(0, 1, 1)])])


def test_part_collection_is_validated():
    s = _hits(0, 10, [1])
    assert concat(p for p in [s, s]).shape == (2,)
    assert concat([s]).equal(s)
    with pytest.raises(ValueError, match="at least one"):
        concat([])
    with pytest.raises(IncompatibleError):
        concat(cast(Any, [s, Frame({"s": s})]))


# ---- thousands of parts -------------------------------------------------------------


def test_thousands_of_parts_rejoin():
    dur = 20 * S
    short = [(k * 40_000_000, k * 40_000_000 + 60_000_000, k + 1) for k in range(499)]
    f = Frame(
        {
            "audio": _grid(ANCHOR, 1000, 20_000),
            "hits": _hits(ANCHOR, dur, list(range(0, dur, 10_000_000))),
            # Row 0 runs through every part; the others overlap their neighbours.
            "vad": _spans(ANCHOR, dur, [(0, dur, 0), *short]),
        }
    )
    # 2000 windows whose cuts fall inside samples.
    points = [*(ANCHOR + k * 9_999_001 for k in range(2000)), ANCHOR + dur]
    assert concat(_cut(f, points)).equal(f)
