"""Dimension indexes — the mapping from tensor positions to a dimension's domain.

A *dimension* is a name shared by axes of several tensors in a frame, plus a
*domain* its positions are mapped into.  Each tensor axis carries an *index*:
a monotone map ``positions 0..n-1 → domain coordinates``.  Slicing is
expressed in domain coordinates and translated per-tensor into positional
selections, which is what lets tensors of *different lengths* share one
dimension coherently.

Two families:

* ``DimIndex`` — ordinary dimensions.

  - ``RangeIndex`` (implicit default): the domain *is* the position range, so
    every tensor sharing the dim must have equal size.
  - ``LabelIndex``: positions carry hashable labels from a shared label
    domain; sizes may differ across tensors, selection by label.

* ``TimeIndex`` — the time dimension.  Domain = int64 ticks at
  ``TICKS_PER_SECOND``.  Every ``TimeIndex`` declares a half-open domain
  ``[t_start_ticks, t_start_ticks + dur_ticks)`` and supports exact
  ``slice`` / ``concat`` / O(1) ``shift``:

  - ``GridIndex``  — uniform sample grid (audio): anchor + count + an exact
    *rational* rate (``sr_num / sr_den``) + sub-sample ``phase``; the
    cut->sample-index map is exact integer arithmetic for every rate.
    Storing the rate as a reduced fraction keeps framed-transform rates such
    as ``44100 / 256`` exact, so wav -> STFT -> iSTFT -> wav roundtrips
    preserve the index; there is no float-rate epsilon fallback.
  - ``StampIndex`` — sorted point events (RPS, IMU): explicit relative
    int64 timestamps.
  - ``SpanIndex``  — half-open intervals (VAD, labels): starts/ends plus
    identity tags so segments split by a cut re-merge exactly on concat.

The invariant every ``TimeIndex`` upholds (property-tested):

    slice(a, b) ⊕ slice(b, c) == slice(a, c)   for t_start ≤ a ≤ b ≤ c ≤ t_end
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from fractions import Fraction
from operator import index as exact_int
from typing import Any, Self, TypeVar

import numpy as np

from ._ticks import (
    TICKS_PER_SECOND,
    Tick,
    TimeLike,
    array_to_ticks,
    ticks_array_to_secs,
    ticks_to_secs,
    to_ticks,
)
from .errors import DomainError, IncompatibleError

# A positional selection along one axis: ``None`` means "take all"; an
# ``int`` drops the axis.
PosSel = slice | np.ndarray | int | None

# A sample rate accepted by the ``GridIndex`` constructors: an ``int`` or an
# integral ``float`` (samples per second), an exact ``Fraction``, or a
# ``(numerator, denominator)`` integer tuple.  Non-integral floats are
# rejected -- pass a ``Fraction`` or a ``(num, den)`` tuple instead.
SampleRate = int | float | Fraction | tuple[int, int]


def normalize_rate(sr: SampleRate) -> tuple[int, int]:
    """Coerce a :data:`SampleRate` to a reduced ``(sr_num, sr_den)`` pair with
    both parts ``> 0``.

    A non-integral ``float`` cannot be represented exactly and is rejected;
    the caller should pass a ``Fraction`` (e.g. ``Fraction(44100, 256)``) or a
    ``(num, den)`` tuple to express a fractional rate exactly.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, float, Fraction, tuple, np.integer)):
        raise TypeError(f"unsupported sample-rate type {type(sr).__name__}")
    if isinstance(sr, tuple):
        num, den = int(sr[0]), int(sr[1])
    elif isinstance(sr, Fraction):
        num, den = sr.numerator, sr.denominator
    elif isinstance(sr, float):
        if not math.isfinite(sr):
            raise ValueError(f"sample rate must be finite, got {sr!r}")
        if not sr.is_integer():
            raise ValueError(
                f"non-integral float sample rate {sr!r} cannot be stored exactly; "
                "pass a Fraction (e.g. Fraction(44100, 256)) or a (num, den) tuple"
            )
        num, den = int(sr), 1
    else:
        num, den = int(sr), 1
    if num <= 0 or den <= 0:
        raise ValueError(f"sample rate must be > 0, got ({num}, {den})")
    g = math.gcd(num, den)
    return num // g, den // g


# =========================================================================
# Ordinary dimensions
# =========================================================================


class DimIndex(ABC):
    """Index of an ordinary (non-time) dimension."""

    @property
    @abstractmethod
    def n(self) -> int: ...

    @abstractmethod
    def take(self, sel: PosSel) -> DimIndex | None:
        """Positional subset.  Returns ``None`` if the dim is dropped
        (integer selector)."""

    @abstractmethod
    def equal(self, other: DimIndex) -> bool: ...


@dataclass(frozen=True)
class RangeIndex(DimIndex):
    """The default index: positions are their own coordinates."""

    size: int

    @property
    def n(self) -> int:
        return self.size

    def take(self, sel: PosSel) -> DimIndex | None:
        if isinstance(sel, (int, np.integer)):
            return None
        return RangeIndex(_sel_length(sel, self.size))

    def equal(self, other: DimIndex) -> bool:
        return isinstance(other, RangeIndex) and other.size == self.size


@dataclass(frozen=True)
class LabelIndex(DimIndex):
    """Positions carry hashable labels from a shared domain (mic names,
    rotor ids, ...).  Tensors sharing a label-indexed dim may have
    *different* sizes; selection by label resolves per-tensor."""

    labels: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", tuple(self.labels))
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique")

    @property
    def n(self) -> int:
        return len(self.labels)

    def take(self, sel: PosSel) -> DimIndex | None:
        if isinstance(sel, (int, np.integer)):
            return None
        if isinstance(sel, slice):
            return LabelIndex(self.labels[sel])
        arr = np.asarray(sel)
        if arr.dtype == bool:
            picked = [lbl for lbl, keep in zip(self.labels, arr, strict=True) if keep]
        else:
            picked = [self.labels[int(i)] for i in arr]
        return LabelIndex(tuple(picked))

    def locate(self, want) -> PosSel:
        """Map a label or sequence of labels to a positional selection.
        Labels absent from this index are silently skipped (that position
        simply does not exist in this tensor)."""
        pos = {lbl: i for i, lbl in enumerate(self.labels)}
        if isinstance(want, (list, tuple, np.ndarray)):
            return np.asarray([pos[w] for w in want if w in pos], dtype=np.int64)
        if want not in pos:
            raise KeyError(f"label {want!r} not in index {self.labels!r}")
        return pos[want]

    def equal(self, other: DimIndex) -> bool:
        return isinstance(other, LabelIndex) and other.labels == self.labels


def _sel_length(sel: PosSel, n: int) -> int:
    """Length of a positional selection applied to an axis of size ``n``."""
    if sel is None:
        return n
    if isinstance(sel, slice):
        return len(range(*sel.indices(n)))
    arr = np.asarray(sel)
    if arr.dtype == bool:
        return int(arr.sum())
    return int(arr.shape[0])


# =========================================================================
# Time
# =========================================================================


_T = TypeVar("_T")


def _new(cls: type[_T], fields: dict[str, Any]) -> _T:
    """Build a frozen index from already-valid fields, skipping
    ``__post_init__`` and its O(n) copy + validation."""
    obj = object.__new__(cls)
    obj.__dict__.update(fields)
    return obj


def _freeze(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


def _owned(values: Any) -> np.ndarray:
    """A private read-only int64 copy, detached from the caller's array."""
    return _freeze(np.array(values, dtype=np.int64))


def _compact(pos: np.ndarray) -> slice | np.ndarray:
    """Ascending positions as a ``slice`` when they are contiguous, so the
    data axis can be viewed instead of gathered."""
    if pos.size == 0:
        return slice(0, 0)
    lo, hi = int(pos[0]), int(pos[-1]) + 1
    return slice(lo, hi) if hi - lo == pos.size else pos


class TimeIndex(ABC):
    """Index of the time dimension.  Domain = absolute int64 ticks.

    Concrete indexes store their content *relative* to ``t_start_ticks``
    (the single absolute anchor), which is what makes ``shift`` O(1).
    """

    t_start_ticks: int
    dur_ticks: int

    # ---- shared domain accessors -----------------------------------------
    @property
    def t_end_ticks(self) -> Tick:
        return Tick(self.t_start_ticks + self.dur_ticks)

    @property
    def t_start(self) -> float:
        return ticks_to_secs(self.t_start_ticks)

    @property
    def t_end(self) -> float:
        return ticks_to_secs(self.t_end_ticks)

    @property
    def duration(self) -> float:
        return ticks_to_secs(self.dur_ticks)

    @property
    @abstractmethod
    def n(self) -> int:
        """Number of positions along the dim (samples / events / spans)."""

    @property
    @abstractmethod
    def timestamps(self) -> np.ndarray:
        """The time coordinate of every position along the dim, float
        seconds: sample left-edges for a grid, event times for stamps,
        ``[start, end)`` edge pairs for spans."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        # NumPy pickles do not preserve the read-only flag.
        for name, value in state.items():
            if isinstance(value, np.ndarray):
                _freeze(value)
            object.__setattr__(self, name, value)

    def _relative_window(self, a_ticks: int, b_ticks: int) -> tuple[int, int]:
        """Validate absolute ``[a, b)`` and return it relative to
        ``t_start_ticks``, as plain Python ints."""
        t0 = int(self.t_start_ticks)
        ra, rb = exact_int(a_ticks) - t0, exact_int(b_ticks) - t0
        if not 0 <= ra <= rb <= self.dur_ticks:
            raise DomainError(
                f"slice({a_ticks}, {b_ticks}) outside [{t0}, {t0 + self.dur_ticks}] (ticks)"
            )
        return ra, rb

    @abstractmethod
    def slice(self, a_ticks: int, b_ticks: int) -> tuple[TimeIndex, PosSel]:
        """Restrict to absolute ``[a, b)`` ticks.  Returns the new index and
        the positional selection to apply to the data axis."""

    def shift(self, dt_ticks: int) -> Self:
        """Move the whole timeline by ``dt`` ticks.  O(1): the immutable
        content is shared, only the anchor changes."""
        dt = exact_int(dt_ticks)
        if dt == 0:
            return self
        return _new(type(self), {**vars(self), "t_start_ticks": Tick(self.t_start_ticks + dt)})

    @abstractmethod
    def concat(self, other: TimeIndex) -> tuple[TimeIndex, PosSel, PosSel]:
        """Glue ``other`` so its domain starts at ``self.t_end_ticks``.
        Returns ``(new_index, left_sel, right_sel)`` — the positional
        selections to apply to the two data operands before concatenation."""

    @abstractmethod
    def equal(self, other: TimeIndex) -> bool: ...


# ---- uniform sample grid -------------------------------------------------

# Upper bound on the accepted seam misfit, in samples, however many
# tick-rounded grids have been glued together.
_MAX_SEAM_MISFIT = Fraction(1, 10)


def _exact_phase(phase: float, denom: int) -> Fraction:
    """The rational a float ``phase`` stands for.  Phases produced by cutting
    at ticks are multiples of ``1/denom``, so a float that is the rounding of
    such a multiple means that multiple; any other float means itself."""
    p = round(phase * denom)
    return Fraction(p, denom) if p / denom == phase else Fraction(phase)


@dataclass(frozen=True)
class GridIndex(TimeIndex):
    """Uniform sample grid: position ``k`` occupies the cell starting at
    ``t_start + (phase + k)/sr``.

    No per-sample edge times are stored; every edge is derived from
    ``(t_start_ticks, phase, rate)``.  The rate is an *exact* reduced fraction
    ``sr_num / sr_den`` samples per second (both parts ``> 0``), so
    framed-transform rates such as ``44100 / 256`` stay exact and every
    cut-time -> sample-index map is exact rational arithmetic -- there is no
    float-rate epsilon fallback.  ``phase`` in [-1, 0] is the offset of sample
    0's left edge from ``t_start`` in sample units; ``exact_phase`` is the
    rational behind that float, and is what slicing and gluing compute with.
    """

    sr_num: int
    size: int
    sr_den: int = 1
    t_start_ticks: int = 0
    dur_ticks: int = 0
    phase: float = 0.0
    exact_phase: Fraction = field(init=False, repr=False, compare=False)
    # Half-ticks by which the rounded ``dur_ticks`` may miss the sample grid:
    # one for a fresh grid, summed when grids with a misfit are glued.
    _slack: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        num, den = int(self.sr_num), int(self.sr_den)
        if num <= 0 or den <= 0:
            raise ValueError(f"sr_num ({num}) and sr_den ({den}) must be > 0")
        g = math.gcd(num, den)
        object.__setattr__(self, "sr_num", num // g)
        object.__setattr__(self, "sr_den", den // g)
        object.__setattr__(self, "size", int(self.size))
        if not -1.0 <= self.phase <= 0.0:
            raise ValueError(f"phase ({self.phase}) must be in [-1, 0]")
        if self.size < 0:
            raise ValueError(f"size ({self.size}) < 0")
        if self.dur_ticks < 0:
            raise ValueError(f"dur_ticks ({self.dur_ticks}) < 0")
        object.__setattr__(self, "t_start_ticks", Tick(self.t_start_ticks))
        object.__setattr__(self, "dur_ticks", int(self.dur_ticks))
        object.__setattr__(
            self, "exact_phase", _exact_phase(float(self.phase), TICKS_PER_SECOND * self.sr_den)
        )
        object.__setattr__(self, "_slack", 1)

    @classmethod
    def create(
        cls,
        sr: SampleRate,
        size: int,
        *,
        t_start: TimeLike = 0.0,
        phase: float | Fraction = 0.0,
        dur: int | None = None,
    ) -> GridIndex:
        """Grid whose declared domain matches the sample grid to the nearest
        tick (unless ``dur`` ticks are given explicitly).  ``t_start`` is in
        seconds unless wrapped by an explicit unit; ``sr`` is coerced to an
        exact ``(sr_num, sr_den)`` fraction by :func:`normalize_rate`.  Pass
        ``phase`` as a ``Fraction`` to keep it exact."""
        num, den = normalize_rate(sr)
        t0 = to_ticks(t_start)
        if dur is None:
            # dur = round(size * TICKS_PER_SECOND * sr_den / sr_num), exact
            # integer arithmetic with round-half-away-from-zero (all > 0).
            q, r = divmod(int(size) * TICKS_PER_SECOND * den, num)
            dur = q + (1 if 2 * r >= num else 0)
        idx = cls(
            sr_num=num,
            size=size,
            sr_den=den,
            t_start_ticks=t0,
            dur_ticks=dur,
            phase=float(phase),
        )
        if isinstance(phase, Fraction):
            object.__setattr__(idx, "exact_phase", phase)
        return idx

    @property
    def sr(self) -> float:
        """The sample rate as a float (display / interop)."""
        return self.sr_num / self.sr_den

    @property
    def rate(self) -> Fraction:
        """The exact sample rate as a :class:`fractions.Fraction`."""
        return Fraction(self.sr_num, self.sr_den)

    @property
    def n(self) -> int:
        return self.size

    @property
    def t_first_edge_ticks(self) -> Tick:
        """Left edge of sample 0, nearest tick (halves round up)."""
        rel = self.exact_phase * TICKS_PER_SECOND / self.rate
        return Tick(self.t_start_ticks + math.floor(rel + Fraction(1, 2)))

    @property
    def t_first_edge(self) -> float:
        return ticks_to_secs(self.t_start_ticks) + self.phase / self.sr

    @property
    def timestamps(self) -> np.ndarray:
        """Absolute left-edge time of each sample, float seconds (alias of
        :meth:`sample_times`)."""
        return self.sample_times()

    def sample_times(self) -> np.ndarray:
        """Absolute left-edge time of each sample, float seconds."""
        return self.t_first_edge + np.arange(self.size) / self.sr

    def sample_times_ticks(self) -> np.ndarray:
        """Absolute left-edge time of each sample, int64 ticks (nearest,
        halves round up).  Exact at any anchor magnitude, so a sample keeps
        its tick when the grid is sliced."""
        step = TICKS_PER_SECOND / self.rate
        first = self.exact_phase * step
        # edge k = (first + k * step) ticks, over the common denominator m.
        # Splitting off whole ticks keeps the remainders below m.
        m = math.lcm(step.denominator, first.denominator)
        step_q, step_r = divmod(step.numerator * (m // step.denominator), m)
        first_q, first_r = divmod(first.numerator * (m // first.denominator), m)
        k = np.arange(self.size, dtype=np.int64)
        if 2 * m * (self.size + 2) >= 2**63:
            k = k.astype(object)  # exact Python ints; only for extreme rates / phases
        nearest = (2 * (k * step_r + first_r) + m) // (2 * m)
        return (k * step_q + nearest + (int(self.t_start_ticks) + first_q)).astype(np.int64)

    def time_to_position(self, t: TimeLike) -> int:
        """Position of the sample cell containing time ``t`` (seconds unless
        wrapped by an explicit unit)."""
        return math.floor(self._position(to_ticks(t) - int(self.t_start_ticks)))

    def _position(self, rel_ticks: int) -> Fraction:
        """Exact, fractional sample position of a time relative to
        ``t_start_ticks``."""
        return Fraction(rel_ticks * self.sr_num, TICKS_PER_SECOND * self.sr_den) - self.exact_phase

    def slice(self, a_ticks: int, b_ticks: int) -> tuple[GridIndex, PosSel]:
        ra, rb = self._relative_window(a_ticks, b_ticks)
        pos_a = self._position(ra)
        ka = math.floor(pos_a)
        # The declared domain may extend past the last sample.
        start = min(ka, self.size)
        stop = min(math.ceil(self._position(rb)), self.size)
        phase = ka - pos_a  # in (-1, 0]
        fields = {
            **vars(self),
            "size": stop - start,
            "t_start_ticks": Tick(self.t_start_ticks + ra),
            "dur_ticks": rb - ra,
            "phase": float(phase),
            "exact_phase": phase,
        }
        return _new(type(self), fields), slice(start, stop)

    def concat(self, other: TimeIndex) -> tuple[GridIndex, PosSel, PosSel]:
        if not isinstance(other, GridIndex):
            raise IncompatibleError(f"cannot concat GridIndex with {type(other).__name__}")
        if (self.sr_num, self.sr_den) != (other.sr_num, other.sr_den):
            raise IncompatibleError(f"sample rates differ: {self.sr} vs {other.sr}")
        grid = self
        slack = max(self._slack, other._slack)
        right_sel: PosSel = None
        right_n = other.size
        if other.size == 0:
            pass  # no samples to line up; only the domain grows
        elif self.size == 0 and self.dur_ticks == 0:
            grid = other
        else:
            # Index, on self's grid, of other's sample 0 once other's t_start
            # lands at self's t_end.  Cuts of one grid meet at an exact
            # integer; independently built grids miss it by the rounding of
            # their durations to whole ticks, and by nothing more.
            offset = self._position(self.dur_ticks) + other.exact_phase
            k = round(offset)
            misfit = abs(offset - k)
            if misfit:
                slack = self._slack + other._slack
                half_tick = Fraction(self.sr_num, 2 * TICKS_PER_SECOND * self.sr_den)
                if misfit > min(slack * half_tick, _MAX_SEAM_MISFIT):
                    raise IncompatibleError(
                        f"incompatible sample grids: seam falls {float(misfit):.3g} samples "
                        "off the grid, more than tick rounding explains"
                    )
            if self.size and k == self.size - 1:
                # The seam sample exists on both sides — de-duplicate.
                right_sel = slice(1, None)
                right_n -= 1
            elif k != self.size:
                raise IncompatibleError(
                    f"incompatible sample grids: integer offset {k} "
                    f"(expected {self.size} or {self.size - 1})"
                )
        fields = {
            **vars(grid),
            "size": self.size + right_n,
            "t_start_ticks": self.t_start_ticks,
            "dur_ticks": self.dur_ticks + other.dur_ticks,
            "_slack": slack,
        }
        return _new(type(self), fields), None, right_sel

    def equal(self, other: TimeIndex) -> bool:
        if not isinstance(other, GridIndex):
            return False
        return (
            self.t_start_ticks == other.t_start_ticks
            and self.dur_ticks == other.dur_ticks
            and self.sr_num == other.sr_num
            and self.sr_den == other.sr_den
            and self.size == other.size
            and self.exact_phase == other.exact_phase
        )


# ---- point events ----------------------------------------------------------


@dataclass(frozen=True)
class StampIndex(TimeIndex):
    """Sorted point-event timestamps, stored relative to ``t_start_ticks``
    in a read-only array."""

    stamps: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0, np.int64))
    t_start_ticks: int = 0
    dur_ticks: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "stamps", _owned(self.stamps))
        object.__setattr__(self, "t_start_ticks", Tick(self.t_start_ticks))
        object.__setattr__(self, "dur_ticks", int(self.dur_ticks))
        self._validate()

    @classmethod
    def _from_owned(cls, stamps: np.ndarray, start: int, dur: int) -> StampIndex:
        """Take ownership of a validated relative stamp array."""
        fields = {"stamps": _freeze(stamps), "t_start_ticks": Tick(start), "dur_ticks": dur}
        return _new(cls, fields)

    def _validate(self) -> None:
        ts = self.stamps
        if ts.ndim != 1:
            raise ValueError("stamps must be 1-D")
        if self.dur_ticks < 0:
            raise ValueError(f"dur_ticks ({self.dur_ticks}) < 0")
        if ts.size:
            if ts[0] < 0:
                raise ValueError("events before t_start (relative < 0)")
            if ts[-1] >= self.dur_ticks:
                raise ValueError(
                    f"events outside domain (relative {ts[-1]} >= dur {self.dur_ticks})"
                )
            if np.any(ts[1:] < ts[:-1]):
                raise ValueError("stamps must be sorted ascending")

    @classmethod
    def from_stamps(
        cls,
        timestamps: Any,
        *,
        t_start: TimeLike | None = None,
        t_end: TimeLike | None = None,
    ) -> StampIndex:
        """Build from *absolute* timestamps (seconds unless wrapped by an
        explicit unit); domain inferred from the first/last event when not
        given."""
        ts_ticks = array_to_ticks(timestamps)
        if ts_ticks.ndim != 1:
            raise ValueError("stamps must be 1-D")
        t0 = (int(ts_ticks[0]) if ts_ticks.size else 0) if t_start is None else to_ticks(t_start)
        rel = ts_ticks - int(t0)
        if t_end is None:
            dur = int(rel[-1]) + 1 if rel.size else 0
        else:
            dur = int(to_ticks(t_end) - t0)
        idx = cls._from_owned(rel, t0, dur)
        idx._validate()
        return idx

    @property
    def n(self) -> int:
        return int(self.stamps.shape[0])

    @property
    def abs_stamps_ticks(self) -> np.ndarray:
        return self.stamps + self.t_start_ticks

    @property
    def abs_stamps(self) -> np.ndarray:
        return ticks_array_to_secs(self.stamps + self.t_start_ticks)

    @property
    def timestamps(self) -> np.ndarray:
        """Absolute event times, float seconds (alias of
        :attr:`abs_stamps`)."""
        return self.abs_stamps

    def slice(self, a_ticks: int, b_ticks: int) -> tuple[StampIndex, PosSel]:
        ra, rb = self._relative_window(a_ticks, b_ticks)
        lo, hi = np.searchsorted(self.stamps, [ra, rb], side="left").tolist()  # half-open right
        stamps = self.stamps[lo:hi]
        idx = self._from_owned(stamps - ra if ra else stamps, self.t_start_ticks + ra, rb - ra)
        return idx, slice(lo, hi)

    def concat(self, other: TimeIndex) -> tuple[StampIndex, PosSel, PosSel]:
        if not isinstance(other, StampIndex):
            raise IncompatibleError(f"cannot concat StampIndex with {type(other).__name__}")
        stamps = np.concatenate([self.stamps, other.stamps + self.dur_ticks])
        idx = self._from_owned(stamps, self.t_start_ticks, self.dur_ticks + other.dur_ticks)
        return idx, None, None

    def equal(self, other: TimeIndex) -> bool:
        if not isinstance(other, StampIndex):
            return False
        return (
            self.t_start_ticks == other.t_start_ticks
            and self.dur_ticks == other.dur_ticks
            and bool(np.array_equal(self.stamps, other.stamps))
        )


# ---- half-open spans ---------------------------------------------------------


def _new_ids(count: int) -> np.ndarray:
    """``count`` random 62-bit non-negative int64 identity tags, from a
    generator freshly seeded with OS entropy."""
    return np.random.default_rng().integers(1 << 62, size=count, dtype=np.int64)


@dataclass(frozen=True)
class SpanIndex(TimeIndex):
    """Sorted half-open intervals ``[start, end)`` relative to
    ``t_start_ticks``, in read-only arrays; may overlap arbitrarily.

    Each span carries an identity tag: a cut through a span emits two rows
    sharing the tag, and concat at a matching seam re-merges them — the
    algebraic marker that makes ``slice(a,b) ⊕ slice(b,c) == slice(a,c)``
    hold exactly.
    """

    starts: np.ndarray = field(repr=False)
    ends: np.ndarray = field(repr=False)
    ids: np.ndarray = field(repr=False)
    t_start_ticks: int = 0
    dur_ticks: int = 0
    # Running maximum of ``ends``: non-decreasing even when spans overlap, so
    # the first span reaching past a cut can be found by binary search.
    _max_ends: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        s, e, ids = _owned(self.starts), _owned(self.ends), _owned(self.ids)
        self._validate(s, e, ids, self.dur_ticks)
        fields = self._fields(s, e, ids, self.t_start_ticks, int(self.dur_ticks))
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    @classmethod
    def _from_owned(
        cls, starts: np.ndarray, ends: np.ndarray, ids: np.ndarray, start: int, dur: int
    ) -> SpanIndex:
        """Take ownership of validated relative span arrays."""
        return _new(cls, cls._fields(starts, ends, ids, start, dur))

    @staticmethod
    def _fields(
        starts: np.ndarray, ends: np.ndarray, ids: np.ndarray, t_start_ticks: int, dur_ticks: int
    ) -> dict[str, Any]:
        return {
            "starts": _freeze(starts),
            "ends": _freeze(ends),
            "ids": _freeze(ids),
            "t_start_ticks": Tick(t_start_ticks),
            "dur_ticks": dur_ticks,
            "_max_ends": _freeze(np.maximum.accumulate(ends)),
        }

    @staticmethod
    def _validate(s: np.ndarray, e: np.ndarray, ids: np.ndarray, dur_ticks: int) -> None:
        if s.shape != e.shape or s.ndim != 1:
            raise ValueError("starts and ends must be 1-D and same shape")
        if np.any(e <= s):
            raise ValueError("each span must have end > start")
        if np.any(s[1:] < s[:-1]):
            raise ValueError("spans must be sorted by start")
        if ids.shape != s.shape:
            raise ValueError("ids must be 1-D with length M")
        if dur_ticks < 0:
            raise ValueError(f"dur_ticks ({dur_ticks}) < 0")
        if s.size:
            if s[0] < 0:
                raise ValueError("span starts before t_start (relative < 0)")
            if e.max() > dur_ticks:
                raise ValueError(f"span ends after t_end (relative {e.max()} > dur {dur_ticks})")

    @classmethod
    def from_spans(
        cls,
        starts: Any,
        ends: Any,
        ids: np.ndarray | None = None,
        *,
        t_start: TimeLike | None = None,
        t_end: TimeLike | None = None,
    ) -> SpanIndex:
        """Build from *absolute* bounds (seconds unless wrapped by an explicit
        unit).  Fresh identity tags are generated when ``ids`` is not given."""
        s_ticks = array_to_ticks(starts)
        e_ticks = array_to_ticks(ends)
        t0 = (int(s_ticks.min()) if s_ticks.size else 0) if t_start is None else to_ticks(t_start)
        rel_s = np.asarray(s_ticks - int(t0))
        rel_e = np.asarray(e_ticks - int(t0))
        if t_end is None:
            dur = int(rel_e.max()) if rel_e.size else 0
        else:
            dur = int(to_ticks(t_end) - t0)
        tags = _new_ids(rel_s.size) if ids is None else _owned(ids)
        cls._validate(rel_s, rel_e, tags, dur)
        return cls._from_owned(rel_s, rel_e, tags, t0, dur)

    @property
    def n(self) -> int:
        return int(self.starts.shape[0])

    @property
    def abs_starts_ticks(self) -> np.ndarray:
        return self.starts + self.t_start_ticks

    @property
    def abs_ends_ticks(self) -> np.ndarray:
        return self.ends + self.t_start_ticks

    @property
    def abs_starts(self) -> np.ndarray:
        return ticks_array_to_secs(self.starts + self.t_start_ticks)

    @property
    def abs_ends(self) -> np.ndarray:
        return ticks_array_to_secs(self.ends + self.t_start_ticks)

    @property
    def timestamps(self) -> np.ndarray:
        """Per-span edge times, float seconds, shape ``(n, 2)``: the
        ``[start, end)`` bounds of each span, in order (column stack of
        :attr:`abs_starts` / :attr:`abs_ends`)."""
        return np.column_stack([self.abs_starts, self.abs_ends])

    def slice(self, a_ticks: int, b_ticks: int) -> tuple[SpanIndex, PosSel]:
        ra, rb = self._relative_window(a_ticks, b_ticks)
        # Every span before ``lo`` ends by ``ra``; every span from ``hi`` on
        # starts at or after ``rb``.  Only those in between need a look.
        lo = int(np.searchsorted(self._max_ends, ra, side="right"))
        hi = int(np.searchsorted(self.starts, rb, side="left")) if rb > ra else lo
        sel = _compact(lo + np.flatnonzero(self.ends[lo:hi] > ra))
        fields = self._fields(
            np.maximum(self.starts[sel], ra) - ra,
            np.minimum(self.ends[sel], rb) - ra,
            self.ids[sel],
            self.t_start_ticks + ra,
            rb - ra,
        )
        return _new(type(self), fields), sel

    def concat(self, other: TimeIndex) -> tuple[SpanIndex, PosSel, PosSel]:
        if not isinstance(other, SpanIndex):
            raise IncompatibleError(f"cannot concat SpanIndex with {type(other).__name__}")
        seam = self.dur_ticks
        # Merge pairs: same id ending at the seam (left) / starting at it (right).
        left_at_seam = np.flatnonzero(self.ends == seam)
        right_at_seam = np.flatnonzero(other.starts == 0)
        _, li, ri = np.intersect1d(
            self.ids[left_at_seam], other.ids[right_at_seam], return_indices=True
        )
        left_ends = self.ends
        right_sel: slice | np.ndarray | None = None
        if li.size:
            merged = right_at_seam[ri]
            left_ends = self.ends.copy()
            left_ends[left_at_seam[li]] = other.ends[merged] + seam
            right_keep = np.ones(other.n, dtype=bool)
            right_keep[merged] = False
            right_sel = _compact(np.flatnonzero(right_keep))
        rows = slice(None) if right_sel is None else right_sel

        fields = self._fields(
            np.concatenate([self.starts, other.starts[rows] + seam]),
            np.concatenate([left_ends, other.ends[rows] + seam]),
            np.concatenate([self.ids, other.ids[rows]]),
            self.t_start_ticks,
            seam + other.dur_ticks,
        )
        # Left rows are kept as-is (only their index bounds changed); the
        # merged right rows are dropped.
        return _new(type(self), fields), None, right_sel

    def equal(self, other: TimeIndex) -> bool:
        if not isinstance(other, SpanIndex):
            return False
        return (
            self.t_start_ticks == other.t_start_ticks
            and self.dur_ticks == other.dur_ticks
            and bool(np.array_equal(self.starts, other.starts))
            and bool(np.array_equal(self.ends, other.ends))
            and bool(np.array_equal(self.ids, other.ids))
        )
