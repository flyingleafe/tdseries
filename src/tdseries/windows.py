"""Window geometry only: sources choose how to read, callers choose how to iterate."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Protocol, Self

from ._ticks import TimeLike, to_ticks

if TYPE_CHECKING:
    from .frame import Frame


class FrameSource(Protocol):
    """A recording supporting bounded, absolute tick reads with optional projection."""

    @property
    def t_start_ticks(self) -> int: ...
    @property
    def t_end_ticks(self) -> int: ...
    def read_ticks(
        self, a_ticks: int, b_ticks: int, *, keys: Iterable[str] | None = None
    ) -> Frame: ...


def _bounds(
    start: int, end: int, duration: TimeLike, stride: TimeLike | None, partial: bool
) -> Iterator[tuple[int, int]]:
    width = to_ticks(duration)
    step = width if stride is None else to_ticks(stride)
    if width <= 0 or step <= 0:
        raise ValueError("duration and stride must each be at least one tick")
    for a in range(start, end if partial else end - width + 1, step):
        yield a, min(a + width, end)


def windows(
    source: FrameSource,
    duration: TimeLike,
    stride: TimeLike | None = None,
    *,
    partial: bool = False,
    keys: Iterable[str] | None = None,
) -> Iterator[Frame]:
    """Read successive windows on demand. Only complete windows unless partial=True."""
    projection = None if keys is None else tuple(keys)
    for a, b in _bounds(source.t_start_ticks, source.t_end_ticks, duration, stride, partial):
        yield source.read_ticks(a, b, keys=projection)


class Windowed(Protocol):
    """Common relative-time interface for a Series or Frame."""

    @property
    def t_start_ticks(self) -> int: ...
    @property
    def t_end_ticks(self) -> int: ...
    def slice_ticks(self, a_ticks: int, b_ticks: int) -> Self: ...

    def window(self, offset: TimeLike = 0, duration: TimeLike | None = None) -> Self:
        """Slice relative to this object's start; default duration runs to the end."""
        a = self.t_start_ticks + to_ticks(offset)
        b = self.t_end_ticks if duration is None else a + to_ticks(duration)
        return self.slice_ticks(a, b)

    def windows(
        self, duration: TimeLike, stride: TimeLike | None = None, *, partial: bool = False
    ) -> Iterator[Self]:
        """Yield relative windows; partial=True also emits truncated final windows."""
        for a, b in _bounds(self.t_start_ticks, self.t_end_ticks, duration, stride, partial):
            yield self.slice_ticks(a, b)
