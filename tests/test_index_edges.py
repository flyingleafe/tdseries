"""Edge cases of the time indexes: tick-exact grids at epoch anchors, cuts on
and next to sample edges, seam compatibility, span search, and storage that
cannot change under a caller's feet."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

from tdseries._ticks import TICKS_PER_SECOND, ticks
from tdseries.errors import IncompatibleError
from tdseries.indexes import GridIndex, SpanIndex, StampIndex, TimeIndex

EPOCH = 1_700_000_000_123_456_789
RATES = [Fraction(44_100), Fraction(48_000, 441), Fraction(1, 3)]
PHASES = [0.0, -0.5, -1 / 3, Fraction(-1, 3), Fraction(-7, 1024)]


def _rejoin(index: TimeIndex, cuts: list[int]) -> TimeIndex:
    """Slice ``index`` at ``cuts`` and glue the pieces back left to right."""
    pieces = [index.slice(a, b)[0] for a, b in pairwise(cuts)]
    joined = pieces[0]
    for piece in pieces[1:]:
        joined = joined.concat(piece)[0]
    return joined


# ---- grid: ticks ------------------------------------------------------------


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("phase", PHASES)
def test_sample_ticks_are_exact_at_epoch(rate: Fraction, phase: float | Fraction):
    g = GridIndex.create(rate, 50, t_start=ticks(EPOCH), phase=phase)
    # The float -1/3 is not exactly 1/3, but is far closer than half a tick.
    exact = Fraction(phase).limit_denominator(1024)
    want = [
        EPOCH + math.floor((k + exact) * TICKS_PER_SECOND / rate + Fraction(1, 2))
        for k in range(50)
    ]
    assert g.sample_times_ticks().tolist() == want
    assert g.t_first_edge_ticks == want[0]


@pytest.mark.parametrize("rate", RATES)
def test_samples_keep_their_ticks_when_sliced(rate: Fraction):
    g = GridIndex.create(rate, 40, t_start=ticks(EPOCH), phase=-0.5)
    a = g.t_start_ticks + g.dur_ticks // 3
    part, sel = g.slice(a, g.t_end_ticks)
    assert isinstance(sel, slice)
    np.testing.assert_array_equal(part.sample_times_ticks(), g.sample_times_ticks()[sel])


# ---- grid: cuts -------------------------------------------------------------


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("phase", PHASES)
def test_cuts_around_every_sample_edge_rejoin(rate: Fraction, phase: float | Fraction):
    g = GridIndex.create(rate, 12, t_start=ticks(EPOCH), phase=phase)
    near_edges = {int(e) + d for e in g.sample_times_ticks() for d in (-1, 0, 1)}
    inside = {c for c in near_edges if g.t_start_ticks <= c <= g.t_end_ticks}
    cuts = sorted(inside | {int(g.t_start_ticks), int(g.t_end_ticks)})
    for cut in cuts:
        assert _rejoin(g, [cuts[0], cut, cuts[-1]]).equal(g)
    assert _rejoin(g, cuts).equal(g)


def test_nested_slices_equal_the_direct_slice():
    g = GridIndex.create(Fraction(44_100, 256), 100, t_start=ticks(EPOCH), phase=Fraction(-1, 3))
    nested = g
    for step in range(1, 40):
        nested, _ = nested.slice(nested.t_start_ticks + 7_654_321 + step, nested.t_end_ticks)
    direct, _ = g.slice(nested.t_start_ticks, g.t_end_ticks)
    assert nested.equal(direct)
    assert nested.exact_phase == direct.exact_phase


def test_cuts_in_a_domain_longer_than_the_samples_rejoin():
    g = GridIndex.create(10, 3, dur=TICKS_PER_SECOND)  # samples stop at 0.3 s
    for cut in (250_000_000, 300_000_000, 555_555_555, 900_000_000):
        assert _rejoin(g, [0, cut, TICKS_PER_SECOND]).equal(g)
    tail, sel = g.slice(555_555_555, TICKS_PER_SECOND)
    assert tail.n == 0
    assert np.arange(3)[sel].size == 0


@pytest.mark.parametrize("cut", [300_000_000, 345_678_901])
def test_zero_length_window_is_neutral(cut: int):
    g = GridIndex.create(10, 10)
    assert _rejoin(g, [0, cut, cut, TICKS_PER_SECOND]).equal(g)


# ---- grid: seams ------------------------------------------------------------


def test_seam_off_by_a_twentieth_of_a_sample_raises():
    g = GridIndex.create(10, 10)
    left, _ = g.slice(0, 500_000_000)
    right, _ = g.slice(505_000_000, TICKS_PER_SECOND)
    with pytest.raises(IncompatibleError):
        left.concat(right)


def test_tick_rounded_chunks_accumulate():
    # 480 samples at 44.1 kHz last a non-integer number of ticks, so every
    # chunk adds about a quarter tick of drift against the ideal grid.
    chunk = GridIndex.create(44_100, 480)
    joined = chunk
    for _ in range(499):
        joined, _, right_sel = joined.concat(chunk)
        assert right_sel is None
    assert joined.n == 500 * 480
    assert joined.dur_ticks == 500 * chunk.dur_ticks


# ---- stamps / spans: storage -------------------------------------------------


def test_index_content_is_detached_and_read_only():
    raw = np.array([10, 20, 30], dtype=np.int64)
    stamps = StampIndex(raw, dur_ticks=100)
    spans = SpanIndex(raw, raw + 5, raw, dur_ticks=100)
    raw[:] = 0
    assert stamps.stamps.tolist() == [10, 20, 30]
    assert spans.starts.tolist() == [10, 20, 30]
    assert spans.ids.tolist() == [10, 20, 30]

    for index in (stamps, stamps.slice(0, 25)[0], stamps.slice(15, 100)[0], stamps.shift(1)):
        with pytest.raises(ValueError):
            index.stamps[0] = 0
    for index in (spans, spans.slice(12, 100)[0], spans.concat(spans)[0], spans.shift(1)):
        for content in (index.starts, index.ends, index.ids):
            with pytest.raises(ValueError):
                content[0] = 0


def test_shift_shares_content():
    stamps = StampIndex(np.arange(5), dur_ticks=10)
    spans = SpanIndex(np.arange(5), np.arange(5) + 2, np.arange(5), dur_ticks=10)
    assert stamps.shift(7).stamps is stamps.stamps
    assert spans.shift(7).starts is spans.starts
    assert spans.shift(7).ends is spans.ends


# ---- spans: window search ----------------------------------------------------


def test_overlapping_span_windows_match_a_full_scan():
    rng = np.random.default_rng(0)
    starts = np.sort(rng.integers(0, 200, size=40))
    ends = np.minimum(starts + rng.choice([1, 5, 150], size=40), 250)
    index = SpanIndex(starts, ends, np.arange(40), dur_ticks=250)
    for a in range(0, 251, 3):
        for b in range(a, 251, 7):
            part, sel = index.slice(a, b)
            keep = np.flatnonzero((ends > a) & (starts < b)) if b > a else np.arange(0)
            assert part.ids.tolist() == keep.tolist()
            assert np.arange(40)[sel].tolist() == keep.tolist()
            assert part.starts.tolist() == (np.maximum(starts[keep], a) - a).tolist()
            assert part.ends.tolist() == (np.minimum(ends[keep], b) - a).tolist()


def test_adjacent_surviving_spans_select_a_slice():
    index = SpanIndex(np.arange(0, 100, 10), np.arange(5, 105, 10), np.arange(10), dur_ticks=100)
    _, sel = index.slice(22, 61)
    assert sel == slice(2, 7)


def test_span_seam_drops_only_the_merged_right_rows():
    # Two spans straddle the cut, a third merely starts at it.
    index = SpanIndex(
        np.array([0, 10, 50]), np.array([60, 90, 70]), np.array([1, 2, 3]), dur_ticks=100
    )
    left, _ = index.slice(0, 50)
    right, _ = index.slice(50, 100)
    joined, left_sel, right_sel = left.concat(right)
    assert joined.equal(index)
    assert left_sel is None
    assert np.arange(3)[right_sel].tolist() == [2]


def test_generated_span_ids_are_distinct():
    starts = np.arange(10_000)
    index = SpanIndex.from_spans(ticks(starts), ticks(starts + 1))
    assert np.unique(index.ids).size == 10_000
    assert index.ids.min() >= 0


# ---- seconds-first inputs ------------------------------------------------------


def test_bare_integers_are_seconds():
    stamps = StampIndex.from_stamps(np.array([1, 2]), t_start=0, t_end=3)
    assert stamps.abs_stamps_ticks.tolist() == [TICKS_PER_SECOND, 2 * TICKS_PER_SECOND]
    assert stamps.dur_ticks == 3 * TICKS_PER_SECOND

    spans = SpanIndex.from_spans(np.array([1]), np.array([2]), t_start=0, t_end=3)
    assert spans.abs_starts_ticks.tolist() == [TICKS_PER_SECOND]
    assert spans.abs_ends_ticks.tolist() == [2 * TICKS_PER_SECOND]

    grid = GridIndex.create(10, 30, t_start=2)
    assert grid.t_start_ticks == 2 * TICKS_PER_SECOND
    assert grid.time_to_position(3) == 10


def test_exposed_anchors_round_trip_as_ticks():
    base = GridIndex.create(10, 30, t_start=ticks(EPOCH))
    assert GridIndex.create(10, 30, t_start=base.t_start_ticks + 5).t_start_ticks == EPOCH + 5
    assert GridIndex.create(10, 30, t_start=base.t_end_ticks).t_start_ticks == base.t_end_ticks
    assert base.time_to_position(base.t_start_ticks + TICKS_PER_SECOND) == 10
    shifted = base.shift(5).slice(EPOCH + 10, EPOCH + 20)[0]
    assert StampIndex.from_stamps([], t_start=shifted.t_start_ticks).t_start_ticks == EPOCH + 10
