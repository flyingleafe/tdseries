"""Bounded notebook representations. Never format arrays or compute coordinates."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from itertools import islice
from typing import TYPE_CHECKING, Any

from .indexes import GridIndex, SpanIndex, StampIndex

if TYPE_CHECKING:
    from .frame import Frame
    from .series import Series


@dataclass(frozen=True, slots=True)
class LeafInfo:
    dims: tuple[str | None, ...]
    shape: tuple[int, ...]
    dtype: Any
    index: str
    t_start_ticks: int | None
    t_end_ticks: int | None


def describe(s: Series) -> LeafInfo:
    ti = s.tindex if s.has_time else None
    kind = "static"
    if isinstance(ti, GridIndex):
        kind = f"grid {ti.rate} Hz"
    elif isinstance(ti, StampIndex):
        kind = "events"
    elif isinstance(ti, SpanIndex):
        kind = "spans"
    return LeafInfo(
        s.dims,
        s.shape,
        getattr(s.data, "dtype", None),
        kind,
        ti.t_start_ticks if ti else None,
        ti.t_end_ticks if ti else None,
    )


def _rows(obj: Any, path: str = "") -> Iterator[tuple[str, ...]]:
    from .frame import Frame
    from .series import Series

    if isinstance(obj, Frame):
        for key, value in obj.entries.items():
            yield from _rows(value, f"{path}.{key}" if path else key)
    elif isinstance(obj, Series):
        info = describe(obj)
        axes = " x ".join(
            str(n) if name is None else f"{name}:{n}"
            for name, n in zip(info.dims, info.shape, strict=True)
        )
        yield path, axes or "scalar", str(info.dtype) if info.dtype is not None else "—", info.index
    else:
        value = ""
        if isinstance(obj, str):
            value = repr(obj[:60]) + ("…" if len(obj) > 60 else "")
        elif isinstance(obj, (int, float, bool, type(None))):
            value = repr(obj)
        yield path, value, type(obj).__name__, "metadata"


def render(obj: Frame | Series, *, html: bool = False) -> str:
    title = type(obj).__name__
    if obj.has_time:
        title += f" · {obj.duration:.9g} s · start {obj.t_start!r} s"
    rows = list(islice(_rows(obj), 21))
    if len(rows) > 20:
        rows[-1] = ("…", "", "", "")
    if html:
        from .series import Series

        columns = ("Name", "Dimensions / value", "Type", "Index")
        if isinstance(obj, Series):
            columns = ("Dimensions", "Type", "Index")
            rows = [row[1:] for row in rows]

        def cells(tag: str, row: tuple[str, ...]) -> str:
            return "".join(
                f'<{tag} style="text-align:left;padding:.2em 1em .2em 0">{escape(c)}</{tag}>'
                for c in row
            )

        head = cells("th", columns)
        body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
        return (
            '<div style="font-family:system-ui;font-size:90%;margin:.4em 0;overflow:auto">'
            f"<b>{escape(title)}</b><table><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div>"
        )
    if not rows:
        return title + " (empty)"
    widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
    return "\n".join(
        [title]
        + ["  ".join(c.ljust(n) for c, n in zip(row, widths, strict=True)).strip() for row in rows]
    )
