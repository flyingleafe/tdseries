"""Framed transforms: the time bookkeeping of strided sliding-window functions.

The numerical kernel (STFT, convolution stack, pooling, ...) belongs to the
caller.  :class:`Framed` only states which input samples each output step
reads, and from that derives

* the output :class:`~tdseries.indexes.GridIndex` (exact rational rate), its
  inverse, and the composition of several stages;
* the input window needed to evaluate a given output window.

:func:`transform` applies a kernel to a :class:`~tdseries.series.Series`, whole
or restricted to one output window.  Hops are counted from the *series'* sample
0 in both cases, so independently evaluated windows rejoin into the whole:

    transform(x, f, time=spec, output_ticks=(a, b)) == transform(x, f, time=spec).ticks[a:b]
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ._array import take
from ._ticks import TICKS_PER_SECOND, ticks
from .errors import DimensionError, DomainError, IncompatibleError
from .indexes import DimIndex, GridIndex, RangeIndex, TimeIndex
from .series import Series

_HALF = Fraction(1, 2)


def _cell_ticks(rate: Fraction) -> Fraction:
    """Exact duration of one grid cell, in ticks."""
    return TICKS_PER_SECOND / rate


@dataclass(frozen=True, init=False)
class Framed:
    """Output step ``k`` reads input samples
    ``[k*hop - left, k*hop - left + win)``.

    ``left`` / ``right`` count the samples of padding *the kernel itself* adds
    before / after its input, so ``n`` samples give
    ``1 + (n + left + right - win) // hop`` steps (the usual convolution rule).

    Common cases::

        Framed(1024, 256, center=True)   # torch.stft(center=True): win//2 on both sides
        Framed(1024, 256)                # no padding
        Framed(5, 1, left=4)             # causal

    ``offset`` places the output on the time line: the left edge of output cell
    0 relative to the left edge of input sample 0, in input samples.  By default
    cell ``k`` starts at input sample ``k*hop``; with ``center=True`` it is
    centred on its window instead (output phase -0.5 for an even ``win``).
    """

    win: int
    hop: int
    left: int
    right: int
    offset: Fraction

    def __init__(
        self,
        win: int,
        hop: int,
        *,
        center: bool = False,
        left: int | None = None,
        right: int | None = None,
        offset: Fraction | int | None = None,
    ) -> None:
        win, hop = operator.index(win), operator.index(hop)
        if win < 1 or hop < 1:
            raise ValueError(f"win ({win}) and hop ({hop}) must be >= 1")
        if center:
            if left is not None or right is not None:
                raise ValueError("center=True already determines left and right")
            left = right = win // 2
            if offset is None:
                offset = Fraction(win - hop, 2) - left
        left = 0 if left is None else operator.index(left)
        right = 0 if right is None else operator.index(right)
        if left < 0 or right < 0:
            raise ValueError(f"left ({left}) and right ({right}) must be >= 0")
        object.__setattr__(self, "win", win)
        object.__setattr__(self, "hop", hop)
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "offset", Fraction(0 if offset is None else offset))

    def __rshift__(self, other: object) -> Framed:
        """``a >> b``: the spec of applying ``a`` and then ``b``.

        Step counts and step times equal those of the two stages in sequence,
        provided ``a`` yields at least one step.  The declared domain is clipped
        once, against the original input, so it can be wider than the chained
        one where ``a`` leaves the end of its input uncovered.
        """
        if not isinstance(other, Framed):
            return NotImplemented
        return Framed(
            win=(other.win - 1) * self.hop + self.win,
            hop=self.hop * other.hop,
            left=other.left * self.hop + self.left,
            right=other.right * self.hop + self.right,
            offset=other.offset * self.hop + self.offset,
        )

    def steps(self, size: int) -> int:
        """Number of output steps for ``size`` input samples (0 for 0)."""
        if size == 0:
            return 0
        return max(0, 1 + (size + self.left + self.right - self.win) // self.hop)

    # ---- index maps -----------------------------------------------------
    def output_index(self, source: GridIndex) -> GridIndex:
        """The time index of the transform's output.

        The domain is the input's, clipped to the span the output cells cover:
        a tail too short to yield a step is not part of the output domain.  (If
        ``offset`` puts whole cells outside the input's domain, the domain
        extends just far enough to touch them.)
        """
        rate = source.rate / self.hop
        size = self.steps(source.size)
        if size == 0:
            return GridIndex.create(rate, 0, t_start=ticks(source.t_start_ticks))
        # Everything below is in ticks relative to the source's t_start.
        cell = _cell_ticks(rate)
        first = (source.exact_phase + self.offset) * _cell_ticks(source.rate)
        last = first + (size - 1) * cell
        # Keep t_start inside cell 0 and t_end inside cell size-1, which is what
        # GridIndex.slice/concat need to stay exact.  The covered end is rounded
        # like GridIndex.create rounds a duration.
        start = min(max(0, math.ceil(first)), math.ceil(first + cell) - 1)
        end = max(
            min(source.dur_ticks, math.floor(last + cell + _HALF)),
            math.floor(last) + 1,
        )
        return GridIndex.create(
            rate,
            size,
            t_start=ticks(source.t_start_ticks + start),
            phase=(first - start) / cell,
            dur=end - start,
        )

    def inverse_index(
        self, output: GridIndex, size: int, *, extent: tuple[int, int] | None = None
    ) -> GridIndex:
        """The input index that :meth:`output_index` maps to ``output``.

        ``size`` is the input's sample count, which ``output`` only determines up
        to a hop.  ``extent`` is the input's ``(t_start_ticks, t_end_ticks)``;
        when omitted, the domain is that of a whole recording: from the left
        edge of sample 0 to the right edge of the last sample.  Pass it for an
        input that was itself cut between samples.
        """
        if output.size == 0:
            raise IncompatibleError("an empty output does not determine its input grid")
        if self.steps(size) != output.size:
            raise IncompatibleError(
                f"{size} input samples give {self.steps(size)} steps, output has {output.size}"
            )
        rate = output.rate * self.hop
        cell = _cell_ticks(rate)
        # Left edge of input sample 0, relative to the output's t_start.
        first = output.exact_phase * _cell_ticks(output.rate) - self.offset * cell
        if extent is None:
            start = math.ceil(first)
            end = math.floor(first + size * cell + _HALF)
        else:
            start = extent[0] - output.t_start_ticks
            end = extent[1] - output.t_start_ticks
        phase = (first - start) / cell
        if not -1 <= phase <= 0:
            raise DomainError(f"extent {extent} does not start within input sample 0")
        return GridIndex.create(
            rate,
            size,
            t_start=ticks(output.t_start_ticks + start),
            phase=phase,
            dur=end - start,
        )

    # ---- pullback -------------------------------------------------------
    def required_input(self, source: GridIndex, a_ticks: int, b_ticks: int) -> tuple[int, int]:
        """The input tick window from which the output window ``[a, b)`` can be
        computed, so that with ``w = spec.required_input(x.tindex, a, b)``::

            f(x).ticks[a:b] == f(x.ticks[w[0]:w[1]]).ticks[a:b]

        It covers the receptive field and ``[a, b)`` itself, starts on a multiple
        of ``hop`` samples from the source's sample 0, and includes the samples
        that padding is derived from where the window touches an end of the input.
        """
        _, _, pull = self._pull(source, a_ticks, b_ticks)
        cell = _cell_ticks(source.rate)
        first = source.exact_phase * cell
        start, end = source.t_start_ticks, source.t_end_ticks
        if pull.stop < source.size:
            end = start + math.floor(first + pull.stop * cell)
        if pull.start > 0:
            start += math.ceil(first + pull.start * cell)
        return start, end

    def _pull(self, source: GridIndex, a: int, b: int) -> tuple[GridIndex, slice, slice]:
        """Plan the evaluation of output window ``[a, b)``: the window's index,
        the input positions to run the kernel on, and -- in the middle -- the
        steps of that run which make up the window."""
        output = self.output_index(source)
        window, sel = output.slice(a, b)
        k0, k1 = 0, output.size
        if isinstance(sel, slice):
            k0, k1, _ = sel.indices(output.size)
        n = source.size
        if output.size == 0:
            return window, slice(0, 0), slice(0, n)

        # An empty window still runs one step: the kernel alone knows the
        # output's other dims, dtype and backend.
        eval0 = min(k0, output.size - 1)
        eval1 = max(k1, eval0 + 1)
        read0 = eval0 * self.hop - self.left
        read1 = (eval1 - 1) * self.hop - self.left + self.win

        cell = _cell_ticks(source.rate)
        phase = source.exact_phase
        lo = min(read0, math.floor((a - source.t_start_ticks) / cell - phase))
        hi = max(read1, math.ceil((b - source.t_start_ticks) / cell - phase))
        # Steps that read padding must see the same padding as in a full run.
        # Reflect / replicate padding -- of any stage of a composed spec -- is a
        # function of the samples within these distances of the padded end.
        if read0 < 0:
            hi = max(hi, self.win + self.left)
        if read1 > n:
            lo = min(lo, n - (self.win + self.right + self.hop))
        skipped = max(0, lo) // self.hop
        return (
            window,
            slice(k0 - skipped, max(k0, k1) - skipped),
            slice(skipped * self.hop, min(hi, n)),
        )


def transform(
    series: Series,
    fn: Callable[[Any], Any],
    *,
    time: Framed,
    dims: tuple[str | None, ...] | None = None,
    indexes: Mapping[str, DimIndex] | None = None,
    output_ticks: tuple[int, int] | None = None,
) -> Series:
    """Apply the array function ``fn`` along the time dim of a uniform series.

    ``fn`` receives the payload (axes as in ``series.dims``) and returns an array
    whose axes are ``dims`` (default: unchanged).  It must do what ``time``
    declares, including its own ``left`` / ``right`` padding, and treat all time
    positions alike.

    ``output_ticks=(a, b)`` returns just that window of the output, in absolute
    ticks.  ``fn`` then runs only on the input the window needs, and the result
    equals the same window cut from the full output.  Padding may be anything
    computed from the nearest samples (constant, reflect, replicate), but not
    circular.

    Label indexes of dims that survive into ``dims`` are kept; ``indexes`` adds
    or replaces indexes of non-time dims.
    """
    source = series.tindex
    if not isinstance(source, GridIndex):
        raise TypeError(
            f"transform needs a uniform (GridIndex) series, got {type(source).__name__}; "
            "resample it first"
        )
    if series.data is None:
        raise ValueError("cannot transform an index-only Series (data is None)")
    out_dims = series.dims if dims is None else tuple(dims)
    if "time" not in out_dims:
        raise DimensionError(f"output dims {out_dims} must include 'time'")

    data = series.data
    size = source.size
    keep: slice | None = None
    if output_ticks is None:
        target = time.output_index(source)
    else:
        target, keep, pull = time._pull(source, *output_ticks)
        size = pull.stop - pull.start
        if size != source.size:
            data = take(data, series.dims.index("time"), pull)

    out = fn(data)
    if len(out.shape) != len(out_dims):
        raise DimensionError(f"fn returned shape {tuple(out.shape)} for output dims {out_dims}")
    axis = out_dims.index("time")
    if int(out.shape[axis]) != time.steps(size):
        raise DimensionError(
            f"fn returned {int(out.shape[axis])} time steps for {size} samples, "
            f"but {time} gives {time.steps(size)}"
        )
    if keep is not None:
        out = take(out, axis, keep)

    out_indexes: dict[str, DimIndex | TimeIndex] = {
        name: index
        for name, index in series.indexes.items()
        if name in out_dims and not isinstance(index, RangeIndex)
    }
    out_indexes.update(indexes or {})
    out_indexes["time"] = target
    return Series(out, out_dims, out_indexes)
