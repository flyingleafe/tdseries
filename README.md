# tdseries

[Try the interactive demo and guide](https://flyingleafe.github.io/tdseries/) · [Examples](#four-recordings-to-explore) · [Benchmarks](#performance)

**Cut video, audio, sensor readings and annotations on one timeline.** Keep each
track at its native rate. Ask for the two seconds around a robot's turn, or
cut a spoken phrase out of a video without converting seconds to array offsets.

```sh
pip install tdseries
```

Python 3.11+ · NumPy by default · PyTorch and JAX arrays supported

## Try it in a notebook

The zeros stand in for arrays from your camera and audio recorder.

```python
import numpy as np
import tdseries as td

rgb = np.zeros((120, 90, 160, 3), dtype=np.uint8)
recording = td.Frame({
    "video": td.video(rgb, 30),
    "audio": td.uniform(np.zeros(4 * 16_000, dtype=np.float32), 16_000),
    "speed": td.events([0.1, 1.3, 2.7], np.array([0.0, 0.4, 0.8]), t_end=4),
    "words": td.spans([0.8, 2.2], [1.4, 3.1], np.array(["turn", "left"])),
})

clip = recording.time[1:3]
assert clip["video"].shape[0] == 60
assert clip["audio"].shape == (32_000,)
assert clip["words"].data.tolist() == ["turn", "left"]
assert np.shares_memory(clip["video"].data, rgb)
clip  # compact table in Jupyter, without formatting the pixel arrays
```

The clip keeps its absolute times. The first word now spans `[1, 1.4)`; the
second spans `[2.2, 3)`. A cut through a frame or word can put it in both
halves. Rejoining resolves the shared boundary rather than duplicating it:

```python
assert recording.time[:1.013].concat(recording.time[1.013:]) == recording
```

![Two seconds selected from a narrated video, with the matching waveform and clipped transcript](https://raw.githubusercontent.com/flyingleafe/tdseries/v0.3.1/docs/preview.png)

[Play the narrated example](https://flyingleafe.github.io/tdseries/#cut-a-narrated-movie) · [Build the guide locally](#development)

## Four recordings to explore

Each script generates its inputs or uses the included six-second synthetic
narration. No external datasets or credentials. Clone the repository for the
example scripts and their fixtures.

```sh
git clone https://github.com/flyingleafe/tdseries.git
cd tdseries
uv run python examples/robotics.py
uv run python examples/annotated.py
uv run python examples/dropped_frames.py
uv run --with av python examples/seek_video.py
```

| Example | What to look for |
|---|---|
| [Robot log](https://github.com/flyingleafe/tdseries/blob/master/examples/robotics.py) | Correct a device clock offset, cut 30 fps RGB, four microphones and irregular IMU together, then reject stale readings during a dropout. |
| [Narrated video](https://github.com/flyingleafe/tdseries/blob/master/examples/annotated.py) | Cut through two phrases, keep their text, rebase a clip for export and reassemble nine chunks. |
| [Dropped frames](https://github.com/flyingleafe/tdseries/blob/master/examples/dropped_frames.py) | Ask which images were **captured** versus which image was **visible** during a 20 ms gap. |
| [Compressed MP4](https://github.com/flyingleafe/tdseries/blob/master/examples/seek_video.py) | Seek from a keyframe with PyAV, read RGB only on demand and compare the chunks with sequential decoding. Accepts a short constant-rate file as an argument. |

### Choose the video clock

```python
camera = td.video(rgb, (30_000, 1001))               # exact fractional rate
captures = td.video(rgb, timestamps=td.ms(pts_ms))   # irregular capture times
```

`video` accepts decoded arrays or a sliceable reader, not a filename. The
standard layouts are `(time, height, width)` and `(time, height, width, channel)`.
Specify `dims` for channels-first tensors, batches or multiple resolutions.
Shared positional names imply equal sizes: use distinct spatial axis names
for cameras of different resolutions. For explicit display intervals use
`td.spans(starts, ends, rgb, dims=camera.dims)`.

### Align only when you need paired values

```python
# Use the full track so the last observation before a clip is available.
speed = recording["speed"].resample_on(recording["video"], kind="previous", fill="nan")
paired = recording.with_entry("speed", speed)
for chunk in paired.select(["speed", "audio"]).windows(1, stride=0.5):
    print(chunk.t_start, chunk["speed"].shape)
```

`previous` holds the last value; it doesn't detect stale sensors. `nearest`
can look ahead. `linear` interpolates point values, not a band-limited
signal. Use `td.align` to choose an intersection or union explicitly.
`td.apply` and Series arithmetic broadcast by dimension name and require
matching shared indexes. No implicit time joins.

### Read a window, not the whole file

- `frame.time[a:b]` uses absolute seconds. `frame.window(offset=2, duration=1)`
  starts two seconds into the recording. `.ticks[a:b]` uses exact nanoseconds.
- `frame.schema`, `frame.dims` and notebook key completion inspect metadata.
  `.sel["mic", "front_left"]` can select a microphone and its position together.
- `td.windows(source, 5, keys=["audio"], partial=True)` projects **before**
  reading, including the short tail. Implement `td.FrameSource` for external
  indexes, or put a `td.Sliceable` reader or memory map in a `Series`.
- `td.concat(parts)` joins each payload once. It materializes the result;
  consume windows directly for bounded memory. Structure and indexes are
  read-only; payloads and arbitrary metadata are shared, not deep-copied.
- `td.Framed` describes a local kernel's window, padding and hop. Pass
  `output_ticks=(a, b)` to `Series.transform` on the original recording to
  read context without restarting the hop at a cut. See the [guide](https://github.com/flyingleafe/tdseries/blob/master/docs/index.qmd).

## Performance

Local measurements on an Intel Core Ultra 7 165U, Python 3.12.13, NumPy 2.5.0
and PyAV 19.1.0. Median per call across seven warm batches. Synthetic fixtures;
construction excluded except where stated. These are examples, not throughput
claims about arbitrary codecs, storage or resolutions.

| Workload | Measured time |
|---|---:|
| 1 s view of a 60 s robot log, all tracks | 50 µs |
| Match IMU readings to all 1,800 camera frames | 139 µs |
| 2 s view of narrated video, audio and subtitles | 54 µs |
| Reassemble nine narrated cuts, including pixel copies | 828 µs |
| Query a 20 ms gap in 4.8 s / 480 s of irregular video | 35 / 34 µs |
| Open, index packets and close an 8 s MP4 | 357 µs |
| Project just the gyro from that recording, zero frames decoded | 18 µs |
| Seek and return six RGB frames, 6 / 18 / 30 frames decoded | 453 / 501 / 836 µs |

In-memory cuts above return **views**, not freshly decoded pixels. The MP4
recipe uses MPEG-4 Part 2 at 160×96, 30 fps, with a keyframe every second.
Opening scans the packets; each cut seeks independently. Reproduce with:

```sh
uv run --with av python -m benchmarks.multimodal --mp4
uv run python benchmarks/windows.py  # fixed window at two index sizes
```

## Installation and compatibility

For a local install from the checkout, use `pip install -e .`. The core
has no decoder, plotting or training-pipeline dependency. See
[tdplot](https://github.com/flyingleafe/tdplot) for visualization and
[dload](https://github.com/flyingleafe/dload) for dataset management.

**Migrating from 0.2:** bare integers now mean seconds, just like floats.
Wrap nanosecond timestamp arrays and bounds with `td.ticks(...)`, or call
`shift_ticks(n)`. `td.ms` and `td.us` accept scalars or arrays. Scalar tick
anchors keep their unit through Python integer offsets. `interpolate` returns
NumPy float64; `resample` keeps the backend and floating dtype and covers
the full domain, including a partial last cell. An empty domain stays empty.

## Development

```sh
uv sync
uv run pytest
# Build and serve the interactive guide (requires FFmpeg and Quarto):
uv run python -m docs.prepare
quarto render docs/index.qmd
uv run python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open <http://127.0.0.1:8000/>. The rendered `docs/index.html` embeds the
media and window data. Serve it over HTTP(S), including on localhost:
Quarto's Observable runtime does not support `file://`.

`nix develop` supplies the hooked development shell. See [DESIGN.md](https://github.com/flyingleafe/tdseries/blob/master/DESIGN.md)
for the time algebra and [ROADMAP.md](https://github.com/flyingleafe/tdseries/blob/master/ROADMAP.md) for scope. tdseries grew out
of research on harmonic noise suppression in drone recordings.
