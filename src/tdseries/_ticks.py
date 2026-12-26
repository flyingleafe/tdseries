"""Seconds at the public boundary; integer nanoseconds inside the time algebra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias, overload

import numpy as np

TICKS_PER_SECOND = 1_000_000_000
TimeLike: TypeAlias = int | float | np.integer | np.floating


class Tick(int):
    """An exact tick count. Adding/subtracting an integer offset stays in ticks."""

    __slots__ = ()

    def __add__(self, other: object) -> Tick:
        if not isinstance(other, (int, np.integer)):
            return NotImplemented
        return Tick(int(self) + int(other))

    __radd__ = __add__

    def __sub__(self, other: object) -> Tick:
        if not isinstance(other, (int, np.integer)):
            return NotImplemented
        return Tick(int(self) - int(other))

    def __rsub__(self, other: object) -> Tick:
        if not isinstance(other, (int, np.integer)):
            return NotImplemented
        return Tick(int(other) - int(self))

    def __mul__(self, other: object) -> Tick:
        if not isinstance(other, (int, np.integer)):
            return NotImplemented
        return Tick(int(self) * int(other))

    __rmul__ = __mul__

    def __neg__(self) -> Tick:
        return Tick(-int(self))


@dataclass(frozen=True, slots=True)
class _TickArray:
    values: np.ndarray


def _check_range(lo: int, hi: int) -> None:
    if lo < -(1 << 63) or hi >= 1 << 63:
        raise OverflowError("time outside int64 ticks; wrap nanosecond inputs with td.ticks(...)")


def _scalar(value: TimeLike, scale: int) -> Tick:
    if isinstance(value, (int, np.integer)):
        count = int(value) * scale
    elif scale == 1:
        raise TypeError("ticks require integers")
    else:
        count = round(float(value) * scale)
    _check_range(count, count)
    return Tick(count)


def _array(values: Any, scale: int) -> np.ndarray:
    a = np.asarray(values)
    if a.dtype.kind in "iu":
        if a.size and (scale != 1 or a.dtype.kind == "u"):
            _check_range(int(a.min()) * scale, int(a.max()) * scale)
        if scale == 1:
            return a.astype(np.int64, copy=False)
        return np.multiply(a, scale, dtype=np.int64, casting="unsafe")
    if not a.size:
        return np.empty(a.shape, dtype=np.int64)
    if scale == 1 or a.dtype.kind != "f":
        raise TypeError("ticks require integers; seconds, ms and us require numeric values")
    rounded = np.asarray(np.multiply(a, scale, dtype=np.float64))
    np.rint(rounded, out=rounded)
    _check_range(int(rounded.min()), int(rounded.max()))
    return rounded.astype(np.int64)


def _unit(value: Any, scale: int) -> Tick | _TickArray:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _scalar(value, scale)
    return _TickArray(_array(value, scale))


@overload
def ticks(value: TimeLike) -> Tick: ...
@overload
def ticks(value: Any) -> Any: ...
def ticks(value: Any) -> Any:
    """Mark an integer or an entire integer array as exact nanosecond ticks."""
    return _unit(value, 1)


@overload
def ms(value: TimeLike) -> Tick: ...
@overload
def ms(value: Any) -> Any: ...
def ms(value: Any) -> Any:
    """Express a scalar or array in milliseconds."""
    return _unit(value, 1_000_000)


@overload
def us(value: TimeLike) -> Tick: ...
@overload
def us(value: Any) -> Any: ...
def us(value: Any) -> Any:
    """Express a scalar or array in microseconds."""
    return _unit(value, 1_000)


def secs_to_ticks(seconds: TimeLike) -> Tick:
    """Quantize seconds once, without floating-point conversion for whole seconds."""
    return _scalar(seconds, TICKS_PER_SECOND)


def to_ticks(value: TimeLike) -> int:
    if isinstance(value, Tick):
        return int(value)
    return int(secs_to_ticks(value))


def ticks_to_secs(ticks: int) -> float:
    return ticks / TICKS_PER_SECOND


def secs_array_to_ticks(seconds: np.ndarray) -> np.ndarray:
    return _array(seconds, TICKS_PER_SECOND)


def array_to_ticks(values: Any) -> np.ndarray:
    if isinstance(values, _TickArray):
        return values.values
    if isinstance(values, Tick):
        return np.asarray(values, dtype=np.int64)
    if isinstance(values, (list, tuple)) and any(isinstance(v, Tick) for v in values):
        return np.fromiter(map(to_ticks, values), dtype=np.int64, count=len(values))
    return _array(values, TICKS_PER_SECOND)


def ticks_array_to_secs(ticks: np.ndarray) -> np.ndarray:
    return np.asarray(ticks, dtype=np.float64) / TICKS_PER_SECOND
