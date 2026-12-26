"""Many-part concatenation along time, for ``Series`` and ``Frame``.

Parts are glued end to end: part ``k`` starts where part ``k - 1`` ends,
whatever its own anchor.  Within a frame, every child keeps its offset from the
frame's start, so a child that stops short of the seam (or starts after it)
leaves a gap.  Event and span series keep the gap as empty domain; a uniform
grid cannot represent one, so it raises ``IncompatibleError``.

All parts of an entry are gathered first and joined once, so the cost is linear
in the total size, however many parts there are.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeVar, overload

import numpy as np

from ._array import concat as concat_arrays
from ._array import take
from .errors import IncompatibleError
from .frame import Frame, _invariant_equal, _is_temporal, _validate_dims
from .indexes import GridIndex, PosSel, SpanIndex, StampIndex, TimeIndex
from .series import Series, _dim_index_equal

_Node = TypeVar("_Node", Series, Frame)
_Index = TypeVar("_Index", bound=TimeIndex)


@overload
def concat(parts: Iterable[Frame]) -> Frame: ...
@overload
def concat(parts: Iterable[Series]) -> Series: ...
def concat(parts: Iterable[Frame] | Iterable[Series]) -> Frame | Series:
    """Glue all ``parts`` (all ``Series`` or all ``Frame``) end to end along
    time; the result starts where the first part starts.

    Frame entries are matched by name and keep first-seen order.  Temporal
    entries are joined at their offsets within each frame, invariant entries
    must agree, and entries missing from some parts are carried over.
    """
    items = list(parts)
    if not items:
        raise ValueError("concat needs at least one part")
    frames = [p for p in items if isinstance(p, Frame)]
    if len(frames) == len(items):
        return _concat_frames(frames)
    series = [p for p in items if isinstance(p, Series)]
    if len(series) == len(items):
        _check_series(series)
        return _glue_series(_end_to_end(series))
    kinds = ", ".join(sorted({type(p).__name__ for p in items}))
    raise IncompatibleError(f"concat needs all Series or all Frame parts, got {kinds}")


def _end_to_end(parts: list[_Node]) -> list[tuple[int, _Node]]:
    """Pair each part with its start in the result, in ticks."""
    placed: list[tuple[int, _Node]] = []
    pos = parts[0].t_start_ticks
    for part in parts:
        placed.append((pos, part))
        pos += part.duration_ticks
    return placed


# =========================================================================
# Frames
# =========================================================================
#
# Below, "placed" lists pair a part with the tick at which it starts in the
# coordinates of the enclosing result.


def _concat_frames(frames: list[Frame]) -> Frame:
    if len(frames) == 1:
        return frames[0]
    dur = sum(f.dur_ticks for f in frames)
    out = _glue_frames(_end_to_end(frames), frames[0].t_start_ticks, dur)
    _validate_dims(out)
    return out


def _glue_frames(placed: list[tuple[int, Frame]], start: int, dur: int) -> Frame:
    """Join frames into one with domain ``[start, start + dur)``."""
    columns: dict[str, list[tuple[int, Any]]] = {}
    for pos, frame in placed:
        for name, value in frame.entries.items():
            columns.setdefault(name, []).append((pos - start, value))
    entries = {name: _glue_entry(name, column) for name, column in columns.items()}
    return Frame._from_local(entries, start, dur, any(f.has_time for _, f in placed))


def _glue_entry(name: str, column: list[tuple[int, Any]]) -> Any:
    """Join one entry's values, each paired with its *frame's* start."""
    values = [v for _, v in column]
    first = values[0]
    temporal = [(off + v.t_start_ticks, v) for off, v in column if _is_temporal(v)]

    if not temporal:
        if not all(first is v or _invariant_equal(first, v) for v in values[1:]):
            raise IncompatibleError(f"invariant entry {name!r} conflicts on concat")
        return first

    if len(values) == 1:
        return first.shift_ticks(column[0][0])

    if len(temporal) != len(values):
        raise IncompatibleError(f"entry {name!r} is temporal on one side, invariant on the other")
    if all(isinstance(v, Frame) for v in values):
        start = temporal[0][0]
        last_pos, last = temporal[-1]
        return _glue_frames(temporal, start, last_pos + last.duration_ticks - start)
    if any(isinstance(v, Frame) for v in values):
        raise IncompatibleError(f"entry {name!r} is a Frame on one side, a Series on the other")
    _check_series(values)
    return _glue_series(temporal)


# =========================================================================
# Series
# =========================================================================


def _check_series(parts: list[Series]) -> None:
    """Everything but time must match the first part."""
    first = parts[0]
    others = {d: first.dim_index(d) for d in first.dims if d is not None and d != "time"}
    for part in parts[1:]:
        if part.dims != first.dims:
            raise IncompatibleError(f"dims differ: {first.dims} vs {part.dims}")
        if (part.data is None) != (first.data is None):
            raise IncompatibleError("one operand is index-only, the other has data")
        for name, index in others.items():
            if not _dim_index_equal(index, part.dim_index(name)):
                raise IncompatibleError(f"non-time index for dim {name!r} differs")


def _glue_series(placed: list[tuple[int, Series]]) -> Series:
    first = placed[0][1]
    if len(placed) == 1:
        return first
    index, sels = _glue_indexes([(pos, s.tindex) for pos, s in placed])
    data = None
    if first.data is not None:
        axis = first._time_axis()
        data = concat_arrays(
            [
                s.data if sel is None else take(s.data, axis, sel)
                for (_, s), sel in zip(placed, sels, strict=True)
            ],
            axis,
        )
    return Series(data, first.dims, {**first.indexes, "time": index})


# =========================================================================
# Time indexes
# =========================================================================
#
# Each returns the joined index and, per part, the positions to keep
# (``None`` = all).


def _glue_indexes(placed: list[tuple[int, TimeIndex]]) -> tuple[TimeIndex, list[PosSel]]:
    first = placed[0][1]
    if isinstance(first, GridIndex):
        return _glue_grids(_same_family(placed, GridIndex))
    if isinstance(first, StampIndex):
        return _glue_stamps(_same_family(placed, StampIndex))
    if isinstance(first, SpanIndex):
        return _glue_spans(_same_family(placed, SpanIndex))
    raise TypeError(f"cannot concat {type(first).__name__}")


def _same_family(
    placed: list[tuple[int, TimeIndex]], family: type[_Index]
) -> list[tuple[int, _Index]]:
    out: list[tuple[int, _Index]] = []
    for pos, index in placed:
        if not isinstance(index, family):
            raise IncompatibleError(f"cannot concat {family.__name__} with {type(index).__name__}")
        out.append((pos, index))
    return out


def _glue_grids(placed: list[tuple[int, GridIndex]]) -> tuple[GridIndex, list[PosSel]]:
    # A grid index is O(1) in size, so folding the pairwise rule is linear and
    # keeps its seam check and shared-sample removal.
    start, first = placed[0]
    glued = first.shift(start - first.t_start_ticks)
    sels: list[PosSel] = [None]
    for pos, grid in placed[1:]:
        gap = pos - glued.t_end_ticks
        if gap:
            raise IncompatibleError(f"cannot concat sample grids across a gap of {gap} ticks")
        glued, _, sel = glued.concat(grid)
        sels.append(sel)
    return glued, sels


def _glue_stamps(placed: list[tuple[int, StampIndex]]) -> tuple[StampIndex, list[PosSel]]:
    start = placed[0][0]
    last_pos, last = placed[-1]
    stamps = np.empty(sum(idx.n for _, idx in placed), dtype=np.int64)
    at = 0
    for pos, idx in placed:
        np.add(idx.stamps, pos - start, out=stamps[at : at + idx.n])
        at += idx.n
    index = StampIndex._from_owned(stamps, start, last_pos + last.dur_ticks - start)
    return index, [None] * len(placed)


def _glue_spans(placed: list[tuple[int, SpanIndex]]) -> tuple[SpanIndex, list[PosSel]]:
    """Join spans, merging rows that a cut split in two: same id, one ending
    at the seam and the other starting at it."""
    start = end = placed[0][0]
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    sels: list[PosSel] = []
    n = 0  # rows in the result so far
    open_rows: dict[int, int] = {}  # id -> result row that ends exactly at `end`
    extended: dict[int, int] = {}  # result row -> its end after merging

    for pos, idx in placed:
        off = pos - start
        if pos != end:  # a gap: nothing reaches this part
            open_rows = {}
        end = pos + idx.dur_ticks

        merged: dict[int, int] = {}  # row of this part -> result row it continues
        if open_rows:
            at_seam = int(np.searchsorted(idx.starts, 0, side="right"))
            opening = {span_id: row for row, span_id in enumerate(idx.ids[:at_seam].tolist())}
            merged = {row: open_rows[i] for i, row in opening.items() if i in open_rows}

        if merged:
            dropped = list(merged)
            keep = np.ones(idx.n, dtype=bool)
            keep[dropped] = False
            rows = n + np.cumsum(keep) - 1
            rows[dropped] = list(merged.values())
            for row, target in merged.items():
                extended[target] = off + int(idx.ends[row])
            sels.append(keep)
            starts.append(idx.starts[keep] + off)
            ends.append(idx.ends[keep] + off)
            ids.append(idx.ids[keep])
        else:
            rows = np.arange(n, n + idx.n)
            sels.append(None)
            starts.append(idx.starts + off)
            ends.append(idx.ends + off)
            ids.append(idx.ids)
        n += idx.n - len(merged)

        if idx.dur_ticks:  # an empty window leaves the seam where it was
            closing = np.flatnonzero(idx.ends == idx.dur_ticks)
            closing = closing[np.argsort(rows[closing])]  # last row wins for a repeated id
            open_rows = dict(zip(idx.ids[closing].tolist(), rows[closing].tolist(), strict=True))

    all_ends = np.concatenate(ends)
    if extended:
        all_ends[list(extended)] = list(extended.values())
    index = SpanIndex._from_owned(
        np.concatenate(starts), all_ends, np.concatenate(ids), start, end - start
    )
    return index, sels
