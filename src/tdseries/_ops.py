"""Element-wise application without implicit alignment or missing-label fills."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Number
from typing import TYPE_CHECKING, Any

from array_api_compat import array_namespace

from .errors import DimensionError, IncompatibleError
from .indexes import RangeIndex

if TYPE_CHECKING:
    from .series import Series


def apply(fn: Callable[..., Any], *args: Any) -> Series:
    """Apply a backend operation to Series and scalars, matching axes by name.

    Shared axes must have identical indexes. Missing named axes broadcast;
    anonymous axes need the same layout across non-scalar operands.
    """
    from .series import Series, _dim_index_equal

    operands = [s for s in args if isinstance(s, Series)]
    if not operands or not all(isinstance(s, (Series, Number)) for s in args):
        raise TypeError("apply expects at least one Series and otherwise numeric scalars")
    first = operands[0]
    dims = list(first.dims)
    indexes = dict(first.indexes)
    sizes = dict(zip(first.dims, first.shape, strict=True))
    for s in operands:
        if s.data is None:
            raise ValueError("element-wise operations require data")
        if (None in dims or None in s.dims) and s.dims != tuple(dims):
            raise DimensionError("name anonymous axes before broadcasting different layouts")
        for name, size in zip(s.dims, s.shape, strict=True):
            if name is None:
                if s.shape != first.shape:
                    raise DimensionError("anonymous axes require matching shapes")
                continue
            if name in sizes:
                if size != sizes[name] or (
                    (name in indexes or name in s.indexes)
                    and not _dim_index_equal(
                        indexes[name] if name in indexes else RangeIndex(sizes[name]),
                        s.dim_index(name),
                    )
                ):
                    raise IncompatibleError(f"indexes differ on {name!r}; align explicitly")
            else:
                sizes[name] = size
                if name in s.indexes:
                    indexes[name] = s.indexes[name]
                if dims and dims[-1] == "time":
                    dims.insert(-1, name)
                else:
                    dims.append(name)
    xp = array_namespace(*(s.data for s in operands))
    layout = tuple(dims)

    def broadcast(s: Any) -> Any:
        if not isinstance(s, Series):
            return s
        if s.dims == layout:
            return s.data
        order = tuple(s.dims.index(d) for d in dims if d in s.dims)
        data = s.data if order == tuple(range(s.ndim)) else xp.permute_dims(s.data, order)
        return xp.reshape(data, tuple(sizes[d] if d in s.dims else 1 for d in dims))

    result = fn(*(broadcast(s) for s in args))
    expected = first.shape if None in dims else tuple(sizes[d] for d in dims)
    if tuple(result.shape) != expected:
        raise DimensionError(f"element-wise result has shape {result.shape}, expected {expected}")
    return Series(result, layout, indexes)
