"""Tests for ``tdseries._ticks`` -- the seconds<->int64-tick conversion
boundary -- and for the public time convention built on it: bare numbers are
always seconds (ints included), ticks / ms / us are explicit wrappers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import tdseries as td
from tdseries._ticks import (
    TICKS_PER_SECOND,
    array_to_ticks,
    secs_array_to_ticks,
    secs_to_ticks,
    ticks_array_to_secs,
    ticks_to_secs,
    to_ticks,
)

from .strategies import tick_anchors

# Whole seconds whose tick count fits int64.
_whole_seconds = st.integers(min_value=-9_000_000_000, max_value=9_000_000_000)
_float_seconds = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)

# ---- scalar secs_to_ticks / ticks_to_secs ---------------------------------


def test_secs_to_ticks_whole_seconds():
    assert secs_to_ticks(0.0) == 0
    assert secs_to_ticks(1.0) == TICKS_PER_SECOND
    assert secs_to_ticks(2.0) == 2 * TICKS_PER_SECOND


def test_secs_to_ticks_rounds_to_nearest():
    assert secs_to_ticks(0.5) == 500_000_000
    # round-half-to-even for an exact .5 ns boundary is not reachable at this
    # magnitude; just check ordinary nearest-tick rounding.
    assert secs_to_ticks(0.123456789) == 123_456_789


def test_secs_to_ticks_roundtrip_small_magnitude():
    for x in (0.0, 1.0, 0.123456789, 3600.5):
        assert ticks_to_secs(secs_to_ticks(x)) == pytest.approx(x, abs=1e-9)


@settings(deadline=None, max_examples=100)
@given(_float_seconds)
def test_secs_to_ticks_roundtrip_property(x: float):
    assert ticks_to_secs(secs_to_ticks(x)) == pytest.approx(x, abs=1e-6)


# ---- to_ticks: bare numbers are seconds, wrapped values are exact ----------


def test_to_ticks_int_is_whole_seconds():
    assert to_ticks(1) == TICKS_PER_SECOND
    assert to_ticks(0) == 0
    assert to_ticks(5) == 5 * TICKS_PER_SECOND
    assert to_ticks(-2) == -2 * TICKS_PER_SECOND


def test_to_ticks_float_is_quantised_seconds():
    assert to_ticks(1.0) == TICKS_PER_SECOND
    assert to_ticks(0.5) == 500_000_000
    assert to_ticks(-1.75) == -1_750_000_000


@pytest.mark.parametrize("value", [np.int32(3), np.int64(3), np.float32(3.0), np.float64(3.0)])
def test_to_ticks_numpy_scalars_are_seconds(value: Any):
    assert to_ticks(value) == 3 * TICKS_PER_SECOND


@settings(deadline=None, max_examples=100)
@given(_whole_seconds)
def test_to_ticks_int_seconds_exact_property(n: int):
    """Whole seconds are multiplied exactly, never routed through float."""
    assert to_ticks(n) == n * TICKS_PER_SECOND


@settings(deadline=None, max_examples=100)
@given(st.integers(min_value=-1_000_000, max_value=1_000_000))
def test_to_ticks_int_and_float_seconds_agree(n: int):
    assert to_ticks(n) == to_ticks(float(n))


@settings(deadline=None, max_examples=100)
@given(tick_anchors)
def test_to_ticks_wrapped_ticks_identity_property(t: int):
    """``ticks()`` never re-quantises an exact count, even at Unix-epoch
    magnitude (~1.6e18) where float64 would lose precision."""
    assert to_ticks(td.ticks(t)) == t
    assert to_ticks(td.ticks(-t)) == -t
    assert to_ticks(td.ticks(np.int64(t))) == t


def test_to_ticks_returns_plain_int():
    """A plain ``int`` result cannot smuggle the explicit-ticks marker into
    index fields."""
    for value in (2, 2.0, np.int64(2), td.ticks(2), td.ms(2), td.us(2)):
        assert type(to_ticks(value)) is int


def test_unwrapped_epoch_nanoseconds_raise():
    """The likeliest migration mistake -- passing epoch nanoseconds without
    ``ticks()`` -- must fail loudly instead of wrapping around int64."""
    t = 1_700_000_000_000_000_000
    with pytest.raises(OverflowError):
        to_ticks(t)
    with pytest.raises(OverflowError):
        array_to_ticks(np.array([t], dtype=np.int64))


# ---- ms / us / ticks wrappers ----------------------------------------------


def test_unit_wrappers_scale_scalars():
    assert to_ticks(td.ticks(7)) == 7
    assert to_ticks(td.us(7)) == 7_000
    assert to_ticks(td.ms(7)) == 7_000_000
    assert to_ticks(td.us(1.5)) == 1_500
    assert to_ticks(td.ms(-1.5)) == -1_500_000


def test_unit_wrappers_scale_arrays():
    np.testing.assert_array_equal(array_to_ticks(td.ticks(np.array([1, 2]))), [1, 2])
    np.testing.assert_array_equal(array_to_ticks(td.us(np.array([1, 2]))), [1_000, 2_000])
    np.testing.assert_array_equal(array_to_ticks(td.ms(np.array([1, 2]))), [1_000_000, 2_000_000])
    np.testing.assert_array_equal(array_to_ticks(td.ms(np.array([0.5, 1.5]))), [500_000, 1_500_000])


def test_integer_ms_is_exact_at_unix_magnitude():
    # The nanosecond count is not representable in float64.
    epoch_ms = 1_700_000_000_123
    expected = 1_700_000_000_123_000_000
    assert int(float(expected)) != expected
    assert to_ticks(td.ms(epoch_ms)) == expected
    assert int(array_to_ticks(td.ms(np.array([epoch_ms], dtype=np.int64)))[0]) == expected


def test_ticks_rejects_fractional_input():
    with pytest.raises(TypeError):
        td.ticks(1.5)
    with pytest.raises(TypeError):
        td.ticks(np.array([1.0, 2.5]))


def test_ticks_integer_offsets_stay_ticks():
    t0 = td.ticks(1_000)
    assert to_ticks(t0 + 5) == 1_005
    assert to_ticks(5 + t0) == 1_005
    assert to_ticks(t0 - 5) == 995
    assert to_ticks(-t0) == -1_000


# ---- array conversions ------------------------------------------------------


def test_array_to_ticks_bare_arrays_are_seconds():
    for values in (np.array([0, 1, 3]), np.array([0.0, 1.0, 3.0]), [0, 1, 3]):
        out = array_to_ticks(values)
        assert out.dtype == np.int64
        np.testing.assert_array_equal(out, [0, TICKS_PER_SECOND, 3 * TICKS_PER_SECOND])


def test_array_to_ticks_narrow_int_dtype_does_not_overflow():
    out = array_to_ticks(np.array([3, -3], dtype=np.int32))
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, [3 * TICKS_PER_SECOND, -3 * TICKS_PER_SECOND])


@settings(deadline=None, max_examples=100)
@given(st.lists(tick_anchors, max_size=8))
def test_array_to_ticks_wrapped_identity_property(values: list[int]):
    arr = np.array(values, dtype=np.int64)
    out = array_to_ticks(td.ticks(arr))
    assert out.dtype == np.int64
    assert out.tolist() == values


@settings(deadline=None, max_examples=100)
@given(st.lists(_whole_seconds, max_size=8))
def test_array_to_ticks_int_seconds_exact_property(values: list[int]):
    out = array_to_ticks(np.array(values, dtype=np.int64))
    assert out.tolist() == [v * TICKS_PER_SECOND for v in values]


@settings(deadline=None, max_examples=100)
@given(st.lists(_float_seconds, max_size=8))
def test_array_and_scalar_float_quantisation_agree(values: list[float]):
    """An event and a cut given as the same float must land on the same tick."""
    out = array_to_ticks(np.array(values, dtype=np.float64))
    assert out.tolist() == [to_ticks(v) for v in values]


def test_secs_array_to_ticks_dtype_and_values():
    out = secs_array_to_ticks(np.array([0.0, 0.5, 1.0]))
    assert out.dtype == np.int64
    assert list(out) == [0, 500_000_000, TICKS_PER_SECOND]


def test_ticks_array_to_secs_dtype_and_values():
    out = ticks_array_to_secs(np.array([0, 500_000_000, TICKS_PER_SECOND], dtype=np.int64))
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=1e-12)


def test_array_roundtrip_small_magnitude():
    secs = np.array([0.0, 1.5, 3600.25])
    out = ticks_array_to_secs(secs_array_to_ticks(secs))
    np.testing.assert_allclose(out, secs, atol=1e-9)


@pytest.mark.parametrize("wrap", [np.asarray, td.ticks, td.ms, td.us])
def test_array_to_ticks_empty(wrap: Callable[[Any], Any]):
    out = array_to_ticks(wrap(np.array([], dtype=np.float64)))
    assert out.dtype == np.int64
    assert out.shape == (0,)


# ---- the convention at the public API ---------------------------------------


def test_uniform_t_start_units():
    data = np.arange(10.0)
    expected = td.uniform(data, sr=10, t_start=td.ticks(3_000_000_000))
    assert expected.t_start_ticks == 3_000_000_000
    for t_start in (3, 3.0, td.ms(3_000), td.us(3_000_000)):
        assert td.uniform(data, sr=10, t_start=t_start).equal(expected)


def test_grid_index_create_mixes_seconds_anchor_with_tick_duration():
    idx = td.GridIndex.create(10, 10, t_start=2, dur=1_500_000_000)
    assert idx.t_start_ticks == 2_000_000_000
    assert idx.dur_ticks == 1_500_000_000


def test_events_integer_inputs_are_seconds():
    values = np.array([10.0, 20.0])
    expected = td.events(
        td.ticks(np.array([1_000_000_000, 2_000_000_000])),
        values,
        t_start=0,
        t_end=td.ticks(3_000_000_000),
    )
    assert td.events(np.array([1, 2]), values, t_start=0, t_end=3).equal(expected)
    assert td.events(np.array([1.0, 2.0]), values, t_start=0.0, t_end=3.0).equal(expected)
    wrapped = td.events(td.ms(np.array([1_000, 2_000])), values, t_start=0, t_end=td.ms(3_000))
    assert wrapped.equal(expected)


def test_events_domain_inferred_from_wrapped_ticks():
    t0 = 1_700_000_000_000_000_001
    es = td.events(td.ticks(np.array([t0, t0 + 7], dtype=np.int64)))
    assert es.t_start_ticks == t0
    assert es.t_end_ticks == t0 + 8


def test_spans_integer_inputs_are_seconds():
    ids = np.array([1, 2], dtype=np.int64)
    expected = td.spans(
        td.ticks(np.array([1_000_000_000, 3_000_000_000])),
        td.ticks(np.array([2_000_000_000, 4_000_000_000])),
        ids=ids,
        t_start=0,
        t_end=td.ticks(5_000_000_000),
    )
    from_ints = td.spans(np.array([1, 3]), np.array([2, 4]), ids=ids, t_start=0, t_end=5)
    assert from_ints.equal(expected)
    # Each bound carries its own unit.
    mixed = td.spans(
        np.array([1.0, 3.0]), td.ms(np.array([2_000, 4_000])), ids=ids, t_start=0, t_end=5
    )
    assert mixed.equal(expected)


def _series_and_frame() -> tuple[td.Series, td.Frame]:
    series = td.uniform(np.arange(60.0), sr=10)  # [0, 6) s
    return series, td.Frame({"audio": series})


def test_shift_units():
    for obj in _series_and_frame():
        expected = obj.shift_ticks(2_000_000_000)
        assert expected.t_start_ticks == 2_000_000_000
        for dt in (2, 2.0, td.ms(2_000), td.us(2_000_000), td.ticks(2_000_000_000)):
            assert obj.shift(dt).equal(expected)


def test_time_accessor_units():
    for obj in _series_and_frame():
        expected = obj.ticks[1_000_000_000:4_000_000_000]
        assert obj.time[1:4].equal(expected)
        assert obj.time[1.0:4.0].equal(expected)
        assert obj.time[td.ms(1_000) : td.ticks(4_000_000_000)].equal(expected)


def test_frame_declared_domain_units():
    series, _ = _series_and_frame()
    expected = td.Frame({"audio": series}, t_start=td.ticks(0), t_end=td.ticks(8_000_000_000))
    assert expected.t_end_ticks == 8_000_000_000
    for t_end in (8, 8.0, td.ms(8_000)):
        assert td.Frame({"audio": series}, t_start=0, t_end=t_end).equal(expected)


def test_interpolate_query_units():
    s = td.uniform(np.arange(5.0) * 10.0, sr=1)
    np.testing.assert_allclose(s.interpolate(np.array([1, 3])), [10.0, 30.0])
    np.testing.assert_allclose(s.interpolate(np.array([0.5, 1.5])), [5.0, 15.0])
    np.testing.assert_allclose(s.interpolate(td.ms(np.array([500, 1_500]))), [5.0, 15.0])
    np.testing.assert_allclose(
        s.interpolate(td.ticks(np.array([500_000_000, 1_500_000_000]))), [5.0, 15.0]
    )
