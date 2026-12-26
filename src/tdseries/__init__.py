"""tdseries — immutable pytree frames of tensors with named, indexed dimensions.

Time is a first-class dimension indexed in exact int64 ticks
(``TICKS_PER_SECOND = 1e9``); slice / concat / shift compose exactly:
``frame.ticks[a:b].concat(frame.ticks[b:c]) == frame.ticks[a:c]``.

Usage::

    import tdseries as td

    frame = td.Frame({
        "audio":     td.uniform(audio_8xT, sr=44100, dims=("mic", "time")),
        "mic_pos":   td.wrap(pos_8x3, dims=("mic", None)),
        "rps":       td.events(ts, rps_4xM, dims=("rotor", "time")),
        "rotor_pos": td.wrap(rpos_4x3, dims=("rotor", None)),
        "vad":       td.spans(starts, ends),
        "meta":      td.Frame({"recording_id": "FLY124"}),
    })

    sub = frame.slice["mic", 0]      # audio (T,), mic_pos (3,) — same mic 0
    clip = frame.time[1.0:4.5]       # all temporal leaves cut, invariants kept
    one = frame["rps"]               # absolute-time Series; frame unchanged
"""

from ._align import align
from ._array import Sliceable
from ._concat import concat
from ._display import LeafInfo
from ._ops import apply
from ._ticks import TICKS_PER_SECOND, ms, secs_to_ticks, ticks, ticks_to_secs, us
from .errors import DimensionError, DomainError, IncompatibleError
from .frame import Frame
from .framing import Framed
from .indexes import (
    DimIndex,
    GridIndex,
    LabelIndex,
    RangeIndex,
    SampleRate,
    SpanIndex,
    StampIndex,
    TimeIndex,
    normalize_rate,
)
from .series import Series, events, spans, uniform, video, wrap
from .windows import FrameSource, windows

__all__ = [
    "TICKS_PER_SECOND",
    "DimIndex",
    "DimensionError",
    "DomainError",
    "Frame",
    "FrameSource",
    "Framed",
    "GridIndex",
    "IncompatibleError",
    "LabelIndex",
    "LeafInfo",
    "RangeIndex",
    "SampleRate",
    "Series",
    "Sliceable",
    "SpanIndex",
    "StampIndex",
    "TimeIndex",
    "align",
    "apply",
    "concat",
    "events",
    "ms",
    "normalize_rate",
    "secs_to_ticks",
    "spans",
    "ticks",
    "ticks_to_secs",
    "uniform",
    "us",
    "video",
    "windows",
    "wrap",
]
