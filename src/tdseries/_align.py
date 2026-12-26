"""Point-wise evaluation of a series at other times, and grid reconciliation.

Every query (explicit ticks, a target grid, target stamps) is an integer
lattice ``origin + step * x`` in rational ticks, so locating it in a source is
integer arithmetic at any epoch and for any rational rate. Only the
interpolation weight, bounded by one sample, is a float.

The time axis resolves one tick: a query within half a tick of a sample edge
*is* that sample. Hence ``interpolate(s.timestamps)`` returns the samples even
when their edges fall between ticks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np
from array_api_compat import array_namespace, device, is_array_api_obj

from ._array import take, to_numpy_f64
from ._ticks import TICKS_PER_SECOND, array_to_ticks, ticks
from .errors import DomainError
from .indexes import GridIndex, SampleRate, StampIndex, TimeIndex, normalize_rate
from .series import Series

_HALF = Fraction(1, 2)
_ROUNDING = 1e-14  # float noise of a remainder in [0, 1), with margin


# ---- locating queries in a source index ------------------------------------


@dataclass(frozen=True, slots=True)
class _Points:
    """Query times ``origin + step * x`` in absolute ticks.

    ``x=None`` means ``0..count-1``. ``start`` is the declared start of the
    index the queries come from: a first cell cut by it begins there.
    """

    count: int
    x: np.ndarray | None = None
    step: Fraction = Fraction(1)
    origin: Fraction = Fraction(0)
    start: int | None = None


@dataclass(frozen=True, slots=True)
class _Plan:
    """What to read: ``at``, blended towards ``at + 1`` by ``weight``, with
    ``outside`` queries replaced by the fill value."""

    at: slice | np.ndarray
    weight: np.ndarray | None = None
    outside: np.ndarray | None = None


def _cell(index: GridIndex) -> Fraction:
    """Sample period in ticks."""
    return Fraction(TICKS_PER_SECOND * index.sr_den, index.sr_num)


def _first_edge(index: GridIndex) -> Fraction:
    """Edge of sample 0 in absolute ticks."""
    return int(index.t_start_ticks) + index.exact_phase * _cell(index)


def _index_points(index: TimeIndex) -> _Points:
    if isinstance(index, GridIndex):
        start = int(index.t_start_ticks)
        return _Points(index.n, None, _cell(index), _first_edge(index), start)
    if isinstance(index, StampIndex):
        start = int(index.t_start_ticks)
        return _Points(index.n, index.stamps, origin=Fraction(start), start=start)
    raise TypeError(f"cannot resample onto a {type(index).__name__}; use a grid or stamps")


def _split(
    x: np.ndarray, ratio: Fraction, offset: Fraction, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """``x * ratio + offset`` as int64 floor and float64 remainder; values
    within ``tol`` of an integer become that integer."""
    p, q = ratio.numerator, ratio.denominator
    whole = math.floor(offset)
    if p * q < 1 << 62:
        turns, rest = np.divmod(x, q)
        rest *= p
        carry, rest = np.divmod(rest, q)
        turns *= p
        turns += carry
        frac = rest / q
    else:  # the products need more than 64 bits
        wide = x.astype(object) * p
        turns = (wide // q).astype(np.int64)
        frac = ((wide % q) / q).astype(np.float64)
    turns += whole
    frac += float(offset - whole)
    up = np.floor(frac + tol)
    turns += up.astype(np.int64)
    frac -= up
    frac[frac <= tol] = 0.0
    return turns, frac


def _tolerance(cell: Fraction) -> float:
    """Half a tick in samples, at least the rounding noise of the remainder."""
    return max(_ROUNDING, float(min(_HALF, _HALF / cell)))


def _shared_lattice_run(source: TimeIndex, points: _Points) -> slice | None:
    """The source slice equal to ``points``, if they are consecutive samples."""
    if not isinstance(source, GridIndex) or points.x is not None:
        return None
    cell = _cell(source)
    if points.step != cell:
        return None
    offset = (points.origin - _first_edge(source)) / cell
    first = round(offset)
    if abs(offset - first) > _tolerance(cell):
        return None
    if first < 0 or first + points.count > source.n:
        return None
    return slice(first, first + points.count)


def _locate(
    source: GridIndex | StampIndex, points: _Points, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample at or before each query (-1 = none) and the fraction of the way
    to the next one; positive on the last sample means past it."""
    if isinstance(source, GridIndex):
        cell = _cell(source)
        first = _first_edge(source)
        last = first + (source.n - 1) * cell
    else:
        cell = Fraction(1)
        first = Fraction(int(source.t_start_ticks) + int(source.stamps[0]))
        last = Fraction(int(source.t_start_ticks) + int(source.stamps[-1]))
    # Distant queries only need to stay outside; this bounds every product.
    lo = math.floor((first - 2 - points.origin) / points.step)
    hi = math.ceil((last + 2 - points.origin) / points.step)
    x = np.clip(x, lo, hi)

    if isinstance(source, GridIndex):
        return _split(x, points.step / cell, (points.origin - first) / cell, _tolerance(cell))

    stamps = source.stamps
    now, _ = _split(x, points.step, points.origin - int(source.t_start_ticks), 0.5)
    at = np.searchsorted(stamps, now, side="right") - 1
    left = np.maximum(at, 0)
    gap = stamps[np.minimum(left + 1, source.n - 1)] - stamps[left]
    since = now - stamps[left]
    weight = (since > 0).astype(np.float64)
    np.divide(since, gap, out=weight, where=gap > 0)
    return at, weight


def _in_domain(source: TimeIndex, points: _Points, x: np.ndarray) -> np.ndarray:
    """Queries inside the source's declared ``[t_start, t_end)``."""
    start, end = int(source.t_start_ticks), int(source.t_end_ticks)
    inside = x < math.ceil((end - _HALF - points.origin) / points.step)
    if points.start is None or start > points.start:
        inside &= x >= math.ceil((start - _HALF - points.origin) / points.step)
    elif end <= points.start:
        inside[:] = False
    return inside


def _plan(source: GridIndex | StampIndex, points: _Points, kind: str, fill: str | float) -> _Plan:
    clamp = fill == "clamp"
    by_domain = not clamp and (kind == "previous" or not isinstance(fill, str))
    if source.n == 0:
        return _Plan(slice(0, 0), None, None if clamp else np.ones(points.count, dtype=bool))

    run = _shared_lattice_run(source, points)
    if run is not None:
        ends = np.array([0, points.count - 1])
        if not by_domain or _in_domain(source, points, ends).all():
            return _Plan(run)

    x = np.arange(points.count, dtype=np.int64) if points.x is None else points.x
    at, weight = _locate(source, points, x)
    before = at < 0
    after = (at >= source.n) | ((at == source.n - 1) & (weight > 0))
    outside = None
    if by_domain:
        outside = ~_in_domain(source, points, x)
        if kind == "previous":
            outside |= before
    elif not clamp:
        outside = before | after
    if outside is not None and not outside.any():
        outside = None

    np.clip(at, 0, source.n - 1, out=at)
    if kind == "previous":
        return _Plan(at, None, outside)
    weight[before | after] = 0.0
    if kind == "nearest":
        at += weight > 0.5 + _ROUNDING
        return _Plan(at, None, outside)
    return _Plan(at, weight if weight.any() else None, outside)


# ---- reading the payload ---------------------------------------------------


def _check_kind(kind: str) -> None:
    if kind not in ("linear", "previous", "nearest"):
        raise ValueError(f"unsupported interpolation kind: {kind!r}")


def _fill_value(fill: str | float) -> int | float | None:
    """The replacement value, or ``None`` when queries are never replaced."""
    if isinstance(fill, str):
        if fill not in ("clamp", "nan", "error"):
            raise ValueError(f"unsupported fill: {fill!r}")
        return math.nan if fill == "nan" else None
    if isinstance(fill, (np.integer, np.floating, np.bool_)):
        return fill.item()
    if isinstance(fill, (int, float)):
        return fill
    raise TypeError(f"fill must be 'clamp', 'nan', 'error' or a number, not {type(fill).__name__}")


def _holds(xp: Any, dtype: Any, value: int | float) -> bool:
    """Whether ``dtype`` represents a fill ``value`` (floats: up to rounding)."""
    if xp.isdtype(dtype, "bool"):
        return value in (0, 1)
    if xp.isdtype(dtype, "integral"):
        if isinstance(value, float) and not value.is_integer():
            return False
        info = xp.iinfo(dtype)
        return int(info.min) <= int(value) <= int(info.max)
    return xp.isdtype(dtype, "numeric")


def _covering_window(data: Any, axis: int, plan: _Plan) -> tuple[Any, _Plan]:
    """Read the samples a plan touches with one slice, the only access a
    minimal ``Sliceable`` payload guarantees."""
    if isinstance(plan.at, slice):
        return take(data, axis, plan.at), replace(plan, at=slice(None))
    if plan.at.size == 0:
        return take(data, axis, slice(0, 0)), plan
    first = int(plan.at.min())
    stop = int(plan.at.max()) + (1 if plan.weight is None else 2)
    stop = min(stop, int(data.shape[axis]))
    return take(data, axis, slice(first, stop)), replace(plan, at=plan.at - first)


def _evaluate(
    series: Series, points: _Points, kind: str, fill: str | float, *, as_f64: bool
) -> Any:
    """Values at ``points``, time axis in place: float64 numpy if ``as_f64``,
    else on the payload's backend and device."""
    _check_kind(kind)
    value = _fill_value(fill)
    source = series.tindex
    if not isinstance(source, (GridIndex, StampIndex)):
        raise TypeError(f"{type(source).__name__} has no point-wise values to interpolate")
    if series.data is None:
        raise ValueError("cannot interpolate an index-only Series (data is None)")
    plan = _plan(source, points, kind, fill)
    if fill == "error" and plan.outside is not None and plan.outside.any():
        raise DomainError(
            f"{int(plan.outside.sum())} of {points.count} query times fall outside the data of "
            f"[{source.t_start}, {source.t_end}) s"
        )

    axis = series.dims.index("time")
    data: Any = series.data
    if not is_array_api_obj(data):
        data, plan = _covering_window(data, axis, plan)

    def read(at: slice | np.ndarray) -> Any:
        part = take(data, axis, at)
        return to_numpy_f64(part) if as_f64 else part

    out: Any = read(plan.at)
    xp: Any = array_namespace(out)
    where = device(out)
    dtype = out.dtype
    if kind == "linear":
        keep = xp.isdtype(dtype, ("real floating", "complex floating"))
    else:
        keep = value is None or _holds(xp, dtype, value)
    if not keep:
        dtype = xp.asarray(0.0).dtype
        out = xp.astype(out, dtype)

    if value is not None and xp.isdtype(dtype, ("bool", "integral")):
        value = int(value)
    if source.n == 0:
        shape = (*out.shape[:axis], points.count, *out.shape[axis + 1 :])
        return xp.full(shape, 0 if value is None else value, dtype=dtype, device=where)

    along = tuple(-1 if i == axis else 1 for i in range(out.ndim))
    if plan.weight is not None and isinstance(plan.at, np.ndarray):
        moving = plan.weight > 0
        right = read(plan.at + moving)
        if right.dtype != dtype:
            right = xp.astype(right, dtype)
        weight = xp.asarray(plan.weight.reshape(along), dtype=dtype, device=where)
        with np.errstate(invalid="ignore"):
            blend = out + weight * (right - out)
        if not moving.all():  # an infinite sample must survive an exact hit
            blend = xp.where(xp.asarray(moving.reshape(along), device=where), blend, out)
        out = blend
    if plan.outside is not None and value is not None:
        outside = xp.asarray(plan.outside.reshape(along), device=where)
        out = xp.where(outside, xp.asarray(value, dtype=dtype, device=where), out)
    return out


# ---- public operations -----------------------------------------------------


def interpolate(
    series: Series, times: Any, *, kind: str = "linear", fill: str | float = "clamp"
) -> np.ndarray:
    """Values at absolute ``times`` (1-D, any order; seconds unless wrapped by
    ``td.ticks`` / ``td.ms`` / ``td.us``) as a new float64 numpy array, with
    the time axis where it is in ``dims``.

    ``kind`` is ``"linear"``, ``"previous"`` (hold the last sample) or
    ``"nearest"`` (ties go to the earlier sample). ``fill`` decides queries the
    source does not define:

    - ``"clamp"``: the closest sample (zero for a series without samples).
    - ``"nan"`` / ``"error"``: outside the span of the samples. A held sample
      extends to the end of the declared domain.
    - a number: outside the declared domain, and for ``"previous"`` also before
      the first sample. Elsewhere in the domain the edge samples are held.
    """
    query = array_to_ticks(times)
    if query.ndim != 1:
        raise ValueError(f"query times must be 1-D, got shape {query.shape}")
    points = _Points(int(query.shape[0]), query)
    values = _evaluate(series, points, kind, fill, as_f64=True)
    return np.require(values, requirements=["O", "W"])


def _onto(series: Series, index: TimeIndex, kind: str, fill: str | float) -> Series:
    values = _evaluate(series, _index_points(index), kind, fill, as_f64=False)
    return Series(values, series.dims, {**series.indexes, "time": index})


def resample_on(
    series: Series, target: Series | TimeIndex, *, kind: str = "linear", fill: str | float = "clamp"
) -> Series:
    """Evaluate ``series`` on the grid or stamps of ``target``; the result
    carries exactly that index and stays on the payload's backend.

    ``"previous"`` and ``"nearest"`` keep the dtype unless it cannot hold the
    fill value; ``"linear"`` turns integers into the backend's default float.
    See :func:`interpolate` for ``kind`` and ``fill``.
    """
    index = target.tindex if isinstance(target, Series) else target
    return _onto(series, index, kind, fill)


def _grid_size(first: Fraction, end: int, cell: Fraction) -> int:
    """Samples whose edge lies before ``end``. An edge within half a tick of
    ``end`` is the end: durations are rounded to ticks."""
    return max(0, math.ceil((end - _HALF - first) / cell))


def resample(series: Series, new_sr: SampleRate, *, kind: str = "linear") -> Series:
    """Resample onto a phase-0 grid at ``new_sr`` covering exactly the same
    declared domain (an empty domain gives an empty grid)."""
    num, den = normalize_rate(new_sr)
    source = series.tindex
    start, dur = int(source.t_start_ticks), int(source.dur_ticks)
    size = _grid_size(Fraction(0), dur, Fraction(TICKS_PER_SECOND * den, num))
    index = GridIndex(sr_num=num, sr_den=den, size=size, t_start_ticks=start, dur_ticks=dur)
    return _onto(series, index, kind, "clamp")


def _extend(index: GridIndex | StampIndex, start: int, end: int) -> TimeIndex:
    """``index`` with its domain widened to ``[start, end)``: a grid continues
    its own lattice, stamps stay as they are."""
    old_start, old_end = int(index.t_start_ticks), int(index.t_end_ticks)
    if (start, end) == (old_start, old_end):
        return index
    if isinstance(index, StampIndex):
        stamps = index.stamps + (old_start - start)
        return StampIndex._from_owned(stamps, start, end - start)
    cell = _cell(index)
    first = _first_edge(index)
    added = 0
    phase = index.exact_phase
    if start < old_start:
        offset = (start - first) / cell
        added = -math.floor(offset)
        phase = -added - offset
    size = index.size + added
    if end > old_end:
        size = max(size, _grid_size(first - added * cell, end, cell))
    return GridIndex.create(index.rate, size, t_start=ticks(start), phase=phase, dur=end - start)


def align(
    *series: Series,
    domain: str = "intersection",
    to: Series | TimeIndex | None = None,
    kind: str = "linear",
    fill: str | float = "clamp",
) -> tuple[Series, ...]:
    """Bring every series onto one shared time index.

    ``to`` (default: the first series) supplies the grid or stamps and counts
    as one of the operands whose declared domains are intersected or united.
    An intersection cuts that index as ``.ticks[a:b]`` would; a union
    continues a grid's lattice over the hull, while stamps gain no events.
    Use :func:`resample_on` for an exact target whatever the domains.
    See :func:`interpolate` for ``kind`` and ``fill``.
    """
    if domain not in ("intersection", "union"):
        raise ValueError(f"unsupported domain: {domain!r}")
    _check_kind(kind)
    _fill_value(fill)
    if not series:
        return ()
    reference = series[0] if to is None else to
    index = reference.tindex if isinstance(reference, Series) else reference
    if not isinstance(index, (GridIndex, StampIndex)):
        raise TypeError(f"cannot align onto a {type(index).__name__}; use a grid or stamps")

    operands = [index, *(s.tindex for s in series)]
    starts = [int(i.t_start_ticks) for i in operands]
    ends = [int(i.t_end_ticks) for i in operands]
    if domain == "union":
        shared = _extend(index, min(starts), max(ends))
    else:
        start, end = max(starts), min(ends)
        if start > end:
            raise DomainError(f"series share no time: latest start {start} > first end {end} ticks")
        shared, _ = index.slice(start, end)
    return tuple(_onto(s, shared, kind, fill) for s in series)
