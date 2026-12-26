"""Interpolation, resampling and alignment against exact rational references."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tdseries._align import align, interpolate, resample, resample_on
from tdseries._ticks import TICKS_PER_SECOND, ticks
from tdseries.errors import DomainError
from tdseries.indexes import GridIndex, LabelIndex, SampleRate, StampIndex
from tdseries.series import Series, events, spans, uniform

from .strategies import tick_anchors, uniform_series
from .test_backends import BACKENDS, _is_native, _to_backend

KINDS = ["linear", "previous", "nearest"]
EPOCH = 1_700_000_000_123_456_789

# The last rate needs products beyond 64 bits.
RATES: list[SampleRate] = [8000, 44100, 48000, (44100, 256), (999_999_937, 1_000_003)]


@st.composite
def cut_grids(draw) -> Series:
    """A grid series cut at arbitrary ticks, so its phase is arbitrary too."""
    n = draw(st.integers(1, 16))
    data = np.array(draw(st.lists(st.integers(-9, 9), min_size=n, max_size=n)), dtype=float)
    s = uniform(data, draw(st.sampled_from(RATES)), t_start=ticks(draw(tick_anchors)))
    a = draw(st.integers(0, s.duration_ticks - 1))
    b = draw(st.integers(a + 1, s.duration_ticks))
    cut = s.slice_ticks(s.t_start_ticks + a, s.t_start_ticks + b)
    assume(cut.shape[0] > 0)
    return cut


def edges_of(index: GridIndex) -> list[Fraction]:
    cell = Fraction(TICKS_PER_SECOND * index.sr_den, index.sr_num)
    return [index.t_start_ticks + (index.exact_phase + k) * cell for k in range(index.n)]


def reference(edges: list[Fraction], data: np.ndarray, t: Fraction, kind: str) -> float:
    """One clamped query, by exhaustive search over exact edges."""
    for edge, value in zip(edges, data, strict=True):
        if abs(t - edge) <= Fraction(1, 2):
            return float(value)
    if t < edges[0]:
        return float(data[0])
    if t > edges[-1]:
        return float(data[-1])
    k = max(i for i, edge in enumerate(edges) if edge <= t)
    weight = (t - edges[k]) / (edges[k + 1] - edges[k])
    if kind == "previous" or (kind == "nearest" and weight <= Fraction(1, 2)):
        return float(data[k])
    if kind == "nearest":
        return float(data[k + 1])
    return float(data[k]) + float(weight) * float(data[k + 1] - data[k])


# ---- point queries ---------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@settings(deadline=None, max_examples=100)
@given(cut_grids(), st.data())
def test_grid_queries_match_exact_reference(kind: str, s: Series, data):
    reach = 2 * s.duration_ticks + 10
    offsets = data.draw(st.lists(st.integers(-reach, 2 * reach), max_size=8))
    query = np.array([s.t_start_ticks + o for o in offsets], dtype=np.int64)
    index = s.tindex
    assert isinstance(index, GridIndex)
    edges = edges_of(index)
    expected = [reference(edges, s.data, Fraction(int(q)), kind) for q in query]
    np.testing.assert_allclose(interpolate(s, ticks(query), kind=kind), expected, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_own_timestamps_return_the_samples(kind: str):
    # 44.1 kHz edges fall between ticks; rounding must not reach a neighbour.
    s = uniform(np.random.default_rng(0).normal(size=2000), 44100)
    out = interpolate(s, s.timestamps, kind=kind, fill="error")
    np.testing.assert_array_equal(out, s.data)


@pytest.mark.parametrize(
    ("kind", "fill", "expected"),
    [
        ("linear", "clamp", [3, 1, 1, 2, 3]),
        ("linear", "nan", [np.nan, np.nan, np.nan, 2, np.nan]),
        ("linear", 0, [0, 0, 1, 2, 3]),
        ("previous", "clamp", [3, 1, 1, 1, 3]),
        ("previous", "nan", [np.nan, np.nan, np.nan, 1, 3]),
        ("previous", -9.0, [-9, -9, -9, 1, 3]),
        ("nearest", "clamp", [3, 1, 1, 1, 3]),
        ("nearest", "nan", [np.nan, np.nan, np.nan, 1, np.nan]),
        ("nearest", 0, [0, 0, 1, 1, 3]),
    ],
)
def test_fill_outside_samples_and_domain(kind: str, fill: str | float, expected: list[float]):
    s = events(np.array([2.0, 6.0]), np.array([1.0, 3.0]), t_start=0, t_end=10)
    query = np.array([12.0, -1.0, 1.0, 4.0, 7.0])  # deliberately unordered
    np.testing.assert_array_equal(interpolate(s, query, kind=kind, fill=fill), expected)


@pytest.mark.parametrize("outlier", [-1.0, 12.0])
def test_error_fill_checks_every_query(outlier: float):
    s = events(np.array([0.0, 6.0]), np.array([1.0, 3.0]), t_start=0, t_end=10)
    with pytest.raises(DomainError):
        interpolate(s, np.array([1.0, outlier, 2.0]), fill="error")
    np.testing.assert_allclose(interpolate(s, np.array([6.0, 0.0]), fill="error"), [3.0, 1.0])


def test_coincident_events_use_the_last():
    s = events(np.array([1.0, 2.0, 2.0, 4.0]), np.array([0.0, 10.0, 20.0, 40.0]))
    np.testing.assert_allclose(interpolate(s, np.array([1.5, 2.0, 3.0])), [5.0, 20.0, 30.0])


def test_queries_at_the_far_ends_of_int64():
    s = uniform(np.array([1.0, 2.0, 3.0]), 44100, t_start=ticks(EPOCH))
    query = ticks(np.array([9 * 10**18, -9 * 10**18]))
    np.testing.assert_array_equal(interpolate(s, query), [3.0, 1.0])
    np.testing.assert_array_equal(interpolate(s, query, fill=0), [0.0, 0.0])


def test_infinite_sample_does_not_leak_into_exact_hits():
    s = uniform(np.array([np.inf, 1.0, 2.0]), 1)
    np.testing.assert_array_equal(interpolate(s, np.array([0.0, 1.0, 1.5])), [np.inf, 1.0, 1.5])


def test_time_axis_stays_in_place():
    data = np.arange(12.0).reshape(4, 3)
    s = Series(
        data,
        ("time", "mic"),
        {"time": GridIndex.create(1, 4), "mic": LabelIndex(("a", "b", "c"))},
    )
    np.testing.assert_allclose(interpolate(s, np.array([0.5, 2.0])), [[1.5, 2.5, 3.5], [6, 7, 8]])
    out = resample_on(s, GridIndex.create(2, 8))
    assert out.dims == s.dims
    assert out.shape == (8, 3)
    assert out.dim_index("mic") is s.dim_index("mic")


def test_empty_queries_and_empty_sources():
    s = uniform(np.zeros((2, 4)), 4)
    assert interpolate(s, np.array([])).shape == (2, 0)
    empty = events(np.array([]), np.zeros((2, 0)), t_start=0, t_end=1)
    query = np.array([0.25, 0.5])
    np.testing.assert_array_equal(interpolate(empty, query), np.zeros((2, 2)))
    np.testing.assert_array_equal(interpolate(empty, query, fill=7), np.full((2, 2), 7.0))
    assert np.isnan(interpolate(empty, query, fill="nan")).all()
    with pytest.raises(DomainError):
        interpolate(empty, query, fill="error")


@pytest.mark.parametrize("n", [0, 3])
def test_invalid_arguments(n: int):
    s = uniform(np.zeros(n), 4)
    query = np.array([0.0])
    bad: Any = None
    with pytest.raises(ValueError, match="kind"):
        interpolate(s, query, kind="cubic")
    with pytest.raises(ValueError, match="fill"):
        interpolate(s, query, fill="zero")
    with pytest.raises(TypeError, match="fill"):
        interpolate(s, query, fill=bad)
    with pytest.raises(ValueError, match="1-D"):
        interpolate(s, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="domain"):
        align(s, domain="outer")


def test_sources_without_point_values():
    query = np.array([0.0])
    with pytest.raises(TypeError, match="SpanIndex"):
        interpolate(spans(np.array([0.0]), np.array([1.0]), np.array([1.0])), query)
    with pytest.raises(ValueError, match="index-only"):
        interpolate(events(np.array([0.0])), query)


class SliceOnly:
    """The minimal payload: slices only, and a record of what was read."""

    def __init__(self, base: np.ndarray) -> None:
        self._base = base
        self.shape = base.shape
        self.ndim = base.ndim
        self.dtype = base.dtype
        self.read = 0

    def __getitem__(self, key: tuple[Any, ...], /) -> np.ndarray:
        assert all(isinstance(k, slice) for k in key)
        part = self._base[key]
        self.read += part.size
        return part


def test_tiny_query_reads_only_its_window():
    payload = SliceOnly(np.arange(1_000_000.0))
    s = Series(payload, ("time",), {"time": GridIndex.create(1000, 1_000_000)})
    np.testing.assert_allclose(interpolate(s, np.array([500.0025, 500.0005])), [500002.5, 500000.5])
    assert payload.read <= 4


# ---- resampling ------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(uniform_series(min_n=0))
def test_resample_at_own_rate_is_identity(s: Series):
    index = s.tindex
    assert isinstance(index, GridIndex)
    assert resample(s, index.rate).equal(s)


@settings(deadline=None, max_examples=100)
@given(cut_grids(), st.sampled_from(RATES))
def test_resample_keeps_the_domain_and_covers_it(s: Series, sr: SampleRate):
    out = resample(s, sr)
    index = out.tindex
    assert isinstance(index, GridIndex)
    assert (out.t_start_ticks, out.t_end_ticks) == (s.t_start_ticks, s.t_end_ticks)
    assert index.phase == 0.0
    cell = 1 / index.rate * TICKS_PER_SECOND
    # The first edge not in the grid is the end of the domain or later.
    assert (index.n - 1) * cell < s.duration_ticks <= index.n * cell + Fraction(1, 2)


def test_resample_empty_domain_and_empty_events():
    empty = resample(uniform(np.zeros((2, 0)), 8000, t_start=3), 16000)
    assert empty.shape == (2, 0)
    assert (empty.t_start_ticks, empty.duration_ticks) == (3 * TICKS_PER_SECOND, 0)
    silent = resample(events(np.array([]), np.array([]), t_start=0, t_end=2), 4)
    assert silent.shape == (8,)
    assert silent.duration_ticks == 2 * TICKS_PER_SECOND


@pytest.mark.parametrize("kind", KINDS)
@settings(deadline=None, max_examples=100)
@given(cut_grids(), cut_grids(), st.integers(-(10**8), 10**8))
def test_grid_target_matches_exact_reference(kind: str, s: Series, other: Series, gap: int):
    target = other.tindex.shift(s.t_start_ticks - other.t_start_ticks + gap)
    source = s.tindex
    assert isinstance(target, GridIndex) and isinstance(source, GridIndex)
    out = resample_on(s, target, kind=kind)
    assert out.tindex is target
    edges = edges_of(source)
    expected = [reference(edges, s.data, t, kind) for t in edges_of(target)]
    np.testing.assert_allclose(out.data, expected, atol=1e-6)


def test_resample_on_own_window_shares_memory():
    s = uniform(np.arange(1000.0), 44100, t_start=ticks(EPOCH))
    window = s.slice_ticks(EPOCH + 1_234_567, EPOCH + 9_876_543)
    out = resample_on(s, window, fill=0)
    assert out.equal(window)
    assert np.shares_memory(out.data, s.data)


def test_as_of_join_has_no_lookahead():
    quotes = events(np.array([1.0, 3.0]), np.array([10.0, 30.0]), t_start=0, t_end=5)
    trades = events(np.array([0.5, 1.0, 2.9, 4.0]), np.zeros(4), t_start=0, t_end=5)
    out = resample_on(quotes, trades, kind="previous", fill="nan")
    np.testing.assert_array_equal(out.data, [np.nan, 10.0, 10.0, 30.0])
    assert out.tindex.equal(trades.tindex)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_and_dtype_are_kept(backend: str):
    target = GridIndex.create(4, 6)
    ramp = uniform(np.arange(4, dtype=np.float32).reshape(1, 4), 2)
    out = resample_on(_to_backend(ramp, backend), target)
    assert _is_native(out.data, backend)
    np.testing.assert_array_equal(np.asarray(out.data), [[0.0, 0.5, 1.0, 1.5, 2.0, 2.5]])
    assert np.asarray(out.data).dtype == np.float32

    stages = _to_backend(uniform(np.array([1, 2], dtype=np.uint8), 2), backend)
    held = np.asarray(resample_on(stages, target, kind="previous", fill=0).data)
    assert held.dtype == np.uint8
    np.testing.assert_array_equal(held, [1, 1, 2, 2, 0, 0])
    for fill, tail in (("nan", np.nan), (-1, -1.0)):  # uint8 holds neither
        out = np.asarray(resample_on(stages, target, kind="previous", fill=fill).data)
        assert out.dtype.kind == "f"
        np.testing.assert_array_equal(out, [1, 1, 2, 2, tail, tail])


def test_resample_on_rejects_spans():
    s = uniform(np.zeros(4), 4)
    with pytest.raises(TypeError, match="SpanIndex"):
        resample_on(s, spans(np.array([0.0]), np.array([1.0])))


# ---- alignment -------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(cut_grids(), cut_grids(), st.data())
def test_intersection_cuts_the_reference_like_a_slice(a: Series, b: Series, data):
    # Place b's start inside a.
    start = a.t_start_ticks + data.draw(st.integers(0, a.duration_ticks))
    b = b.shift(ticks(start - b.t_start_ticks))
    left, right = align(a, b)
    assert left.equal(a.slice_ticks(start, min(a.t_end_ticks, b.t_end_ticks)))
    assert right.tindex.equal(left.tindex)


def test_union_mixes_clips_over_the_hull():
    a = uniform(np.ones(4), 4)
    b = uniform(np.full(4, 2.0), 4, t_start=0.5)
    for clips in ((a, b), (b, a)):
        out = align(*clips, domain="union", fill=0)
        assert all(s.tindex.equal(GridIndex.create(4, 6)) for s in out)
        np.testing.assert_array_equal(out[0].data + out[1].data, [1, 1, 3, 3, 2, 2])


@settings(deadline=None, max_examples=100)
@given(cut_grids(), st.integers(0, 10**8), st.integers(0, 10**8))
def test_union_continues_the_reference_lattice(a: Series, before: int, after: int):
    start, end = a.t_start_ticks - before, a.t_end_ticks + after
    hull = events(ticks(np.array([start])), np.zeros(1), t_end=ticks(end))
    wide, _ = align(a, hull, domain="union", fill="nan")
    index, old = wide.tindex, a.tindex
    assert isinstance(index, GridIndex) and isinstance(old, GridIndex)
    assert (wide.t_start_ticks, wide.t_end_ticks) == (start, end)
    values = np.asarray(wide.data)
    kept = np.flatnonzero(~np.isnan(values))
    np.testing.assert_array_equal(values[kept], a.data)
    assert edges_of(index)[int(kept[0])] == edges_of(old)[0]


def test_union_keeps_the_stamps_of_an_event_reference():
    a = events(np.array([2.0, 3.0]), np.array([1.0, 2.0]), t_start=1, t_end=4)
    b = uniform(np.arange(10.0), 1)
    left, right = align(a, b, domain="union")
    index = left.tindex
    assert isinstance(index, StampIndex)
    assert (left.t_start, left.t_end) == (0.0, 10.0)
    np.testing.assert_array_equal(left.timestamps, [2.0, 3.0])
    np.testing.assert_array_equal(left.data, a.data)
    np.testing.assert_array_equal(right.data, [2.0, 3.0])


def test_explicit_reference_counts_as_an_operand():
    s = uniform(np.arange(10.0), 1)
    grid = GridIndex.create(2, 8, t_start=2)
    (out,) = align(s, to=grid)
    assert out.tindex.equal(grid)
    np.testing.assert_allclose(out.data, 2 + np.arange(8) / 2)
    (out,) = align(s, to=grid, domain="union")
    assert out.tindex.equal(GridIndex.create(2, 20))


def test_align_edge_cases():
    assert align() == ()
    a = uniform(np.zeros(4), 4)
    with pytest.raises(DomainError, match="no time"):
        align(a, a.shift(5))
    with pytest.raises(TypeError, match="SpanIndex"):
        align(a, to=spans(np.array([0.0]), np.array([1.0])))
    a_only, touching = align(a, a.shift(1))
    assert a_only.duration_ticks == touching.duration_ticks == 0
