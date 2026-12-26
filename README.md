# tdseries

Immutable pytree frames of tensors with **named, indexed dimensions**, where
**time** is a first-class dimension stored in exact int64 ticks (nanoseconds).

Built for bundling media signals with co-recorded telemetry *and* the static
geometry that shares their non-time dimensions — e.g. multichannel audio
`(mic, time)` together with microphone positions `(mic, 3)`, rotor speeds
`(rotor, time)` together with rotor positions `(rotor, 3)`:

```python
import tdseries as td

frame = td.Frame({
    "audio":     td.uniform(audio_8xT, sr=44100, dims=("mic", "time")),
    "mic_pos":   td.wrap(pos_8x3, dims=("mic", None)),
    "rps":       td.events(stamps, rps_4xM, dims=("rotor", "time")),
    "rotor_pos": td.wrap(rpos_4x3, dims=("rotor", None)),
    "vad":       td.spans(starts, ends),
    "recording_id": "FLY124",
})

sub  = frame.slice["mic", 0]     # audio -> (T,), mic_pos -> (3,): same mic
clip = frame.time[1.0:4.5]       # seconds; all temporal leaves cut exactly
raw  = frame.ticks[a:b]          # exact int64 tick window
rps  = frame["rps"]              # self-contained absolute-time Series
```

## The model

A *dimension* is a name plus a domain; every tensor axis carrying the name has
an **index** mapping positions into that domain. Slices are expressed in
domain coordinates and translated per-tensor — which is how tensors of
*different lengths* share one dimension:

| Index | Domain | Example |
|---|---|---|
| `RangeIndex` (default) | positions | `mic`, `rotor` |
| `LabelIndex` | hashable labels | mic serial numbers |
| `GridIndex` | int64 ticks, uniform grid + sub-sample phase | audio |
| `StampIndex` | int64 ticks, sorted point events | RPS, IMU |
| `SpanIndex` | int64 ticks, half-open intervals with identity tags | VAD |

Time is exact: all anchors and cut points are int64 tick counts, `shift` is
O(1), and the algebra satisfies, at the sample level and without tolerances,

```
x.ticks[a:b].concat(x.ticks[b:c]) == x.ticks[a:c]
```

for any tick cut points — including sub-sample cuts through audio and cuts
through the middle of a VAD span (split spans re-merge via identity tags).

Frame structure and indexes are immutable. Extracted entries carry absolute
time. Payloads and arbitrary Python metadata are borrowed, not deep-copied:
avoid mutating a shared array in place.

## Time units and migration from 0.2

**Bare numbers mean seconds**, including integers and NumPy arrays. This is
a breaking change for integer inputs to `shift`, `t_start`/`t_end`, event
times, span edges, `time_to_position` and interpolation queries. There is
no magnitude heuristic. In particular, `shift(1)` now means one second.

| If you used nanoseconds | Write |
|---|---|
| `x.shift(n)` | `x.shift_ticks(n)` or `x.shift(td.ticks(n))` |
| `td.uniform(data, sr, t_start=n)` | `td.uniform(data, sr, t_start=td.ticks(n))` |
| `td.events(ns, values)` | `td.events(td.ticks(ns), values)` |
| `td.spans(a, b)` | `td.spans(td.ticks(a), td.ticks(b))` |
| `x.interpolate(ns)` | `x.interpolate(td.ticks(ns))` |

`td.ms` and `td.us` also accept scalars and arrays. `x.time[1:2]` and
`x.ticks[a:b]` are unchanged. Scalar tick anchors such as `x.t_start_ticks`
retain their unit when passed straight back or offset by a Python integer.
After converting to a plain integer or NumPy array, mark the unit explicitly.
Low-level `TimeIndex.slice`/`shift`, tick fields and `GridIndex.create(dur=...)`
still use ticks.

## Inspect and stream one recording

`frame` and `frame["audio"]` have compact text and notebook displays.
`frame.dims` reports the distinct sizes per axis and `frame.schema` describes
Series leaves by dotted path without reading samples. Frame keys complete in
IPython.

```python
clip = frame.window(offset=1, duration=td.ms(250))  # relative to frame start
for chunk in frame.select(["audio", "rps"]).windows(4, stride=2):
    process(chunk)

# Include a short final window. Read and consume one chunk at a time.
for chunk in td.windows(frame, 5, partial=True, keys=["audio"]):
    write_result(chunk)
```

`windows` defaults to complete windows, with stride equal to duration. Grid
cells and spans straddling a cut appear in both adjacent windows. Use
`td.concat(parts)` to reassemble non-overlapping, contiguous time windows
in memory: it resolves seams and joins each payload once. Don't accumulate
a growing prefix with repeated binary concatenation.

A `Series` can wrap a memory map or a `td.Sliceable` reader with `shape`,
`ndim`, `dtype` and tuple indexing. Basic slicing reads only the requested
positions; advanced selections require support for those selectors. For
indexes that also live out of core, implement `td.FrameSource` with
`t_start_ticks`, `t_end_ticks` and `read_ticks(a_ticks, b_ticks, *, keys=None)`
returning a `Frame`. `td.windows` pulls from it without a scheduler or cache.

## Align and combine

```python
audio = frame["audio"]
speed = frame["rps"].resample_on(audio, kind="previous")
left, right = td.align(a, b, to=a, domain="union", fill=0)
mix = 0.5 * left + 0.3 * right
```

`td.apply(fn, *series)` and arithmetic match axes by name. Shared indexes
must agree, including time; no samples are implicitly dropped. Name anonymous
axes before broadcasting different layouts. Use `linear`, `nearest` or
`previous` for point sampling, not as an anti-aliasing filter. `interpolate`
returns NumPy float64 as before. `resample` and `resample_on` keep the
backend and floating dtype. `resample` covers the exact original duration,
so a partial final cell can add a sample and an empty domain stays empty.

## Framed transforms

Pass the numerical kernel and describe its window geometry separately:

```python
spec = td.Framed(win=1024, hop=256, center=True)
features = audio.transform(stft, time=spec, dims=("mic", "freq", "time"))
part = audio.transform(stft, time=spec, dims=features.dims, output_ticks=(a, b))
```

`stft` here is your array function, including its own padding. For a bounded
read, pass the **original** Series and absolute output ticks; don't slice
the input first. This preserves global hop alignment and trims context.
Use `spec.output_index(audio.tindex)` to get bounds without computing data.
`spec.required_input(audio.tindex, a, b)` gives the input tick window, and
`spec_a >> spec_b` composes stages. Kernels must be local and independent
of chunk position; circular padding and whole-recording statistics aren't.

`tdseries` owns time and dimension semantics within a recording. Use
[dload](https://github.com/flyingleafe/dload) for datasets, shuffling and
batching, and [tdplot](https://github.com/flyingleafe/tdplot) for plotting.

See [`DESIGN.md`](./DESIGN.md) for the full contract.

## Development

```sh
nix develop        # or: uv sync
uv run pytest
uv run python benchmarks/windows.py  # fixed window at two recording sizes
```

`nix develop` provides Python + uv and pre-commit hooks (ruff, ruff-format,
pyright). Data leaves may be any Array-API array — numpy, torch, JAX, CuPy, …
— dispatched through [`array-api-compat`](https://github.com/data-apis/array-api-compat);
torch stays optional (`uv sync --extra torch`). The time/dimension index layer
is numpy-`int64` regardless of the payload backend.

## Lineage

Extracted from the `utils.data` module of the harmonic-noise-suppression
research project; the tick/phase arithmetic and the slice/concat/shift
invariants are ported from there, the named-dimension frame model is new.
