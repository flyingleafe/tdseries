"""Framed transforms: index bookkeeping, and windowed evaluation agreeing with
whole-series evaluation exactly (integer payloads, so ``.equal`` throughout)."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from itertools import pairwise
from typing import Literal

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tdseries._ticks import TICKS_PER_SECOND, ticks
from tdseries.errors import DimensionError, DomainError, IncompatibleError
from tdseries.framing import Framed, transform
from tdseries.indexes import GridIndex, LabelIndex, StampIndex
from tdseries.series import Series

UNIX = 1_700_000_000_123_456_789

Kernel = Callable[[np.ndarray], np.ndarray]
PadMode = Literal["constant", "reflect", "edge"]


def kernel(spec: Framed, mode: PadMode = "constant", seed: int = 0) -> Kernel:
    """An integer FIR filterbank of one band, padding its input itself."""
    weights = np.random.default_rng(seed).integers(-9, 10, spec.win)

    def run(x: np.ndarray) -> np.ndarray:
        pad = [(0, 0)] * (x.ndim - 1) + [(spec.left, spec.right)]
        padded = np.pad(x, pad, mode=mode)
        if padded.shape[-1] < spec.win:
            return np.zeros((*x.shape[:-1], 0), dtype=x.dtype)
        frames = np.lib.stride_tricks.sliding_window_view(padded, spec.win, axis=-1)
        return frames[..., :: spec.hop, :] @ weights

    return run


def grid_series(n: int, rate: Fraction | int = 8000, t_start: int = 0, seed: int = 0) -> Series:
    data = np.random.default_rng(seed).integers(-100, 100, n)
    return Series(data, ("time",), {"time": GridIndex.create(rate, n, t_start=ticks(t_start))})


def grid(series: Series) -> GridIndex:
    index = series.tindex
    assert isinstance(index, GridIndex)
    return index


def first_edge(index: GridIndex) -> Fraction:
    return index.t_start_ticks + index.exact_phase * TICKS_PER_SECOND / index.rate


@st.composite
def specs(draw, max_win: int = 12, max_hop: int = 9) -> Framed:
    win = draw(st.integers(1, max_win))
    hop = draw(st.integers(1, max_hop))
    if draw(st.booleans()):
        return Framed(win, hop, center=True)
    return Framed(
        win,
        hop,
        left=draw(st.integers(0, win)),
        right=draw(st.integers(0, win)),
        offset=Fraction(draw(st.integers(-8, 8)), 2),
    )


@st.composite
def sources(draw, max_n: int = 120) -> Series:
    """Uniform series, optionally cut at arbitrary ticks (sub-sample phase)."""
    n = draw(st.integers(1, max_n))
    rate = draw(st.sampled_from([8000, 44100, Fraction(44100, 256), Fraction(1000, 3)]))
    t0 = draw(st.sampled_from([0, -987_654_321, UNIX]))
    series = grid_series(n, rate, t0, draw(st.integers(0, 99)))
    if draw(st.booleans()):
        bound = st.integers(series.t_start_ticks, series.t_end_ticks)
        a, b = sorted((draw(bound), draw(bound)))
        series = series.slice_ticks(a, b)
        assume(grid(series).size > 0)
    return series


@st.composite
def cuts(draw, index: GridIndex) -> list[int]:
    """Ordered ticks in the index's domain, both ends included."""
    inner = draw(st.lists(st.integers(index.t_start_ticks, index.t_end_ticks), max_size=4))
    return [index.t_start_ticks, *sorted(inner), index.t_end_ticks]


pad_modes: st.SearchStrategy[PadMode] = st.sampled_from(("constant", "reflect", "edge"))


# ---- output index ----------------------------------------------------------


def test_centered_stft_index():
    source = GridIndex.create(44100, 10240, t_start=ticks(UNIX))
    out = Framed(1024, 256, center=True).output_index(source)
    assert out.rate == Fraction(44100, 256)
    assert (out.size, out.phase) == (41, -0.5)
    assert (out.t_start_ticks, out.dur_ticks) == (source.t_start_ticks, source.dur_ticks)


def test_uncovered_tail_leaves_the_output_domain():
    # 2 steps of a 100-sample hop on 250 samples: the last 50 yield nothing.
    out = Framed(100, 100).output_index(GridIndex.create(1000, 250))
    assert out.equal(GridIndex.create(10, 2))


@given(sources())
def test_causal_filter_keeps_the_index(x: Series):
    assert Framed(5, 1, left=4).output_index(grid(x)).equal(grid(x))


@settings(deadline=None)
@given(sources(), specs(), st.data())
def test_output_index_upholds_slice_concat(x: Series, spec: Framed, data):
    out = spec.output_index(grid(x))
    whole, _ = out.slice(out.t_start_ticks, out.t_end_ticks)
    assert whole.equal(out)
    m = data.draw(st.integers(out.t_start_ticks, out.t_end_ticks))
    left, _ = out.slice(out.t_start_ticks, m)
    right, _ = out.slice(m, out.t_end_ticks)
    assert left.concat(right)[0].equal(out)


# ---- inverse ---------------------------------------------------------------


@settings(deadline=None)
@given(st.integers(1, 500), specs(), st.sampled_from([0, UNIX]))
def test_inverse_restores_a_whole_recording(n: int, spec: Framed, t0: int):
    source = GridIndex.create(44100, n, t_start=ticks(t0))
    out = spec.output_index(source)
    assume(out.size > 0)
    assert spec.inverse_index(out, n).equal(source)


@settings(deadline=None)
@given(sources(), specs())
def test_inverse_restores_a_cut_input_given_its_extent(x: Series, spec: Framed):
    source = grid(x)
    out = spec.output_index(source)
    assume(out.size > 0)
    extent = (source.t_start_ticks, source.t_end_ticks)
    assert spec.inverse_index(out, source.size, extent=extent).equal(source)


def test_inverse_rejects_inconsistent_arguments():
    spec = Framed(4, 2)
    out = spec.output_index(GridIndex.create(1000, 10))
    with pytest.raises(IncompatibleError):
        spec.inverse_index(out, 12)
    with pytest.raises(DomainError):
        spec.inverse_index(out, 10, extent=(5_000_000, 10_000_000))
    with pytest.raises(IncompatibleError):
        spec.inverse_index(spec.output_index(GridIndex.create(1000, 3)), 3)


# ---- composition -----------------------------------------------------------


@settings(deadline=None)
@given(sources(), specs(), specs(max_win=5, max_hop=4))
def test_composition_matches_the_chained_grid(x: Series, a: Framed, b: Framed):
    middle = a.output_index(grid(x))
    assume(middle.size > 0)
    chained = b.output_index(middle)
    composed = (a >> b).output_index(grid(x))
    assert (composed.size, composed.rate) == (chained.size, chained.rate)
    if composed.size:
        assert first_edge(composed) == first_edge(chained)


@given(specs(), specs(), specs())
def test_composition_is_associative(a: Framed, b: Framed, c: Framed):
    assert (a >> b) >> c == a >> (b >> c)


# ---- windowed evaluation ---------------------------------------------------


@settings(deadline=None, max_examples=300)
@given(sources(), specs(), pad_modes, st.data())
def test_windows_rejoin_into_the_whole(x: Series, spec: Framed, mode: PadMode, data):
    fn = kernel(spec, mode)
    whole = transform(x, fn, time=spec)
    points = data.draw(cuts(grid(whole)))
    windows = [transform(x, fn, time=spec, output_ticks=w) for w in pairwise(points)]
    for (a, b), window in zip(pairwise(points), windows, strict=True):
        assert window.equal(whole.slice_ticks(a, b))
    joined = windows[0]
    for window in windows[1:]:
        joined = joined.concat(window)
    assert joined.equal(whole)


@settings(deadline=None, max_examples=300)
@given(sources(), specs(), specs(max_win=5, max_hop=4), pad_modes, st.data())
def test_windows_of_a_composed_transform(x: Series, a: Framed, b: Framed, mode: PadMode, data):
    # Each stage pads for itself, so the edge context has to serve both.
    assume(a.steps(grid(x).size) > 0)
    first, second = kernel(a, mode, 1), kernel(b, mode, 2)
    spec = a >> b

    def fn(samples: np.ndarray) -> np.ndarray:
        return second(first(samples))

    whole = transform(x, fn, time=spec)
    for w in pairwise(data.draw(cuts(grid(whole)))):
        assert transform(x, fn, time=spec, output_ticks=w).equal(whole.slice_ticks(*w))


@settings(deadline=None, max_examples=300)
@given(sources(), specs(), pad_modes, st.data())
def test_required_input_is_sufficient(x: Series, spec: Framed, mode: PadMode, data):
    fn = kernel(spec, mode)
    whole = transform(x, fn, time=spec)
    for a, b in pairwise(data.draw(cuts(grid(whole)))):
        part = x.slice_ticks(*spec.required_input(grid(x), a, b))
        assert transform(part, fn, time=spec).slice_ticks(a, b).equal(whole.slice_ticks(a, b))


def test_required_input_is_exact_and_hop_aligned():
    # 1 kHz, so 1 sample = 1 ms.  Steps 10 and 11 read samples [36, 48);
    # hop 4 puts the preceding multiple at 36.
    ms = 1_000_000
    source = GridIndex.create(1000, 1000, t_start=ticks(UNIX))
    spec = Framed(8, 4, left=4, right=4)
    window = spec.required_input(source, UNIX + 40 * ms, UNIX + 48 * ms)
    assert window == (UNIX + 36 * ms, UNIX + 48 * ms)


@pytest.mark.parametrize("position", [0.0, 0.5, 1.0])
def test_window_runs_the_kernel_on_a_bounded_input(position: float):
    spec = Framed(1024, 256, center=True)
    x = grid_series(200_000, 44100, UNIX)
    inner = kernel(spec, "reflect")
    seen: list[int] = []

    def fn(samples: np.ndarray) -> np.ndarray:
        seen.append(samples.shape[-1])
        return inner(samples)

    length = 1_000_000
    a = x.t_start_ticks + int(position * (x.duration_ticks - length))
    window = transform(x, fn, time=spec, output_ticks=(a, a + length))
    assert (window.t_start_ticks, window.t_end_ticks) == (a, a + length)
    assert seen[0] <= 3 * spec.win


@pytest.mark.parametrize("end", ["t_start_ticks", "t_end_ticks"])
def test_empty_window_keeps_the_output_shape(end: str):
    x = grid_series(64)
    spec = Framed(8, 4)
    band = kernel(spec)

    def fn(samples: np.ndarray) -> np.ndarray:
        return np.stack([band(samples), band(samples)])

    dims = ("band", "time")
    t = getattr(transform(x, fn, time=spec, dims=dims), end)
    assert transform(x, fn, time=spec, dims=dims, output_ticks=(t, t)).shape == (2, 0)


def test_window_outside_the_output_domain_is_rejected():
    x = grid_series(64)
    spec = Framed(8, 4)
    with pytest.raises(DomainError):
        transform(x, kernel(spec), time=spec, output_ticks=(-1, 1000))


def test_torch_stft_windows_match():
    torch = pytest.importorskip("torch")
    spec = Framed(64, 16, center=True)
    samples = torch.from_numpy(np.random.default_rng(0).standard_normal((2, 1000)))
    index = GridIndex.create(16000, 1000, t_start=ticks(UNIX))
    x = Series(samples, ("mic", "time"), {"mic": LabelIndex(("a", "b")), "time": index})
    taper = torch.hann_window(64, dtype=torch.float64)

    def stft(d):
        return torch.stft(d, 64, 16, window=taper, center=True, return_complex=True)

    dims = ("mic", "freq", "time")
    whole = transform(x, stft, time=spec, dims=dims)
    points = [whole.t_start_ticks, UNIX + 1_234_567, UNIX + 40_000_001, whole.t_end_ticks]
    for w in pairwise(points):
        window = transform(x, stft, time=spec, dims=dims, output_ticks=w)
        expected = whole.slice_ticks(*w)
        assert window.tindex.equal(expected.tindex)
        assert window.dim_index("mic") == LabelIndex(("a", "b"))
        assert torch.allclose(window.data, expected.data, rtol=0, atol=1e-12)


# ---- output dims and contract violations -----------------------------------


def test_label_index_must_be_replaced_when_the_dim_is_resized():
    index = GridIndex.create(1000, 8)
    x = Series(np.ones((2, 8)), ("mic", "time"), {"mic": LabelIndex(("a", "b")), "time": index})
    spec = Framed(1, 1)

    def mixdown(d: np.ndarray) -> np.ndarray:
        return d.sum(axis=0, keepdims=True)

    with pytest.raises(DimensionError):
        transform(x, mixdown, time=spec)
    mixed = transform(x, mixdown, time=spec, indexes={"mic": LabelIndex(("mix",))})
    assert mixed.sel["mic", "mix"].shape == (8,)


def test_step_count_must_match_the_spec():
    with pytest.raises(DimensionError, match="time steps"):
        transform(grid_series(64), lambda d: d, time=Framed(8, 4))


def test_non_uniform_series_is_rejected():
    stamps = StampIndex(np.array([1, 5]), dur_ticks=10)
    x = Series(np.zeros(2), ("time",), {"time": stamps})
    with pytest.raises(TypeError, match="resample"):
        transform(x, lambda d: d, time=Framed(1, 1))


def test_center_conflicts_with_explicit_padding():
    with pytest.raises(ValueError, match="center"):
        Framed(8, 4, center=True, left=2)
