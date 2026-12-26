"""Cut a compressed video by time, decoding only the frames each cut needs.

    uv run --with av python examples/seek_video.py            # synthesizes a clip
    uv run --with av python examples/seek_video.py short.mp4  # or bring your own

A compressed frame depends on earlier frames back to a keyframe. `VideoReader` is a
`td.Sliceable`: it seeks to the last keyframe before a cut and stops at the cut's end.

The recipe supports constant-frame-rate files whose timestamps are evenly spaced in
the container's own clock, which is usual for MP4 and MOV. It rejects anything else.
Rotation metadata is ignored. Opening scans every packet, without decoding any.
Each reader owns one decoder: open one per thread or process.
"""

import argparse
import tempfile
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

import tdseries as td

FPS, SECONDS, GOP = 30, 8, 30
HEIGHT, WIDTH, SQUARE = 96, 160, 24


def make_clip(path: Path) -> None:
    """Write 8 s of a moving pattern: MPEG-4 Part 2, 160x96, 30 fps, 1 s between keyframes."""
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    image = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        codec.gop_size, codec.bit_rate = GOP, 500_000
        for i in range(FPS * SECONDS):
            image[..., 0] = 127 + 90 * np.sin((x + 3 * i) / 12)
            image[..., 1] = 2 * y
            image[..., 2] = 80
            left = 2 * i % (WIDTH - SQUARE)
            image[36 : 36 + SQUARE, left : left + SQUARE] = 255, 220, 0
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


class VideoReader:
    """Time-first RGB uint8 frames, decoded on indexing. `decoded` counts decoder output."""

    def __init__(self, container: Any) -> None:
        self._container = container
        self._stream = container.streams.video[0]
        shown, keys = [], []
        for packet in container.demux(self._stream):
            if packet.size == 0:  # end-of-stream marker
                continue
            if packet.pts is None:
                raise ValueError("video has packets without presentation timestamps")
            if packet.is_keyframe:
                keys.append(packet.pts)
            if not packet.is_discard:  # trimmed files keep hidden frames for decoding
                shown.append(packet.pts)

        # Packets arrive in decode order, which differs from display order with B-frames.
        pts = np.sort(np.array(shown, dtype=np.int64))
        steps = np.diff(pts)
        if not steps.size or steps[0] <= 0 or np.any(steps != steps[0]):
            raise ValueError("expected at least two frames with evenly spaced timestamps")
        self._first, self._step = int(pts[0]), int(steps[0])
        self._keys = sorted(keys)
        if not self._keys or self._keys[0] > self._first:
            raise ValueError("video does not start with a keyframe")

        base = Fraction(self._stream.time_base.numerator, self._stream.time_base.denominator)
        self.rate = 1 / (self._step * base)
        self.t_start = td.ticks(round(self._first * base * 1_000_000_000))
        codec = self._stream.codec_context
        self.shape = (len(pts), codec.height, codec.width, 3)
        self.ndim = 4
        self.dtype = np.dtype(np.uint8)
        self.decoded = 0

    def __getitem__(self, key: tuple[Any, ...]) -> np.ndarray:
        when, *rest = key
        if not isinstance(when, slice) or when.step not in (None, 1):
            raise TypeError("time must be a contiguous slice")
        start, stop, _ = when.indices(self.shape[0])
        crop = tuple(rest)
        # A zero-cost stand-in for one frame gives the cropped shape before decoding.
        cropped = np.broadcast_to(self.dtype.type(0), self.shape[1:])[crop].shape
        out = np.empty((max(stop - start, 0), *cropped), self.dtype)
        if not len(out):
            return out

        want = self._first + start * self._step
        keyframe = self._keys[bisect_right(self._keys, want) - 1]
        self._container.seek(keyframe, stream=self._stream)  # also resets the decoder
        filled = 0
        for frame in self._container.decode(self._stream):
            self.decoded += 1
            if frame.pts < want:
                continue
            if frame.pts > want:
                break
            out[filled] = frame.to_ndarray(format="rgb24")[crop]
            filled += 1
            want += self._step
            if filled == len(out):
                return out
        raise ValueError(f"could not decode frame {start + filled}")


@contextmanager
def open_video(path: Path) -> Iterator[td.Series]:
    """Yield a (time, height, width, channel) Series on the file's own timeline.

    Cuts are ordinary NumPy-backed Series and stay valid after the file closes.
    """
    with av.open(str(path)) as container:
        reader = VideoReader(container)
        yield td.video(reader, reader.rate, t_start=reader.t_start)


def check_sequential(path: Path, video: td.Series) -> int:
    """Compare chunks covering the whole video with one uninterrupted decode."""
    half_frame = video.duration / video.shape[0] / 2
    with av.open(str(path)) as container:
        frames = container.decode(video=0)
        frame, count = next(frames), 1
        for chunk in video.windows(0.7, partial=True):
            for t, image in zip(chunk.timestamps, chunk.data, strict=True):
                # A frame straddling a cut is in both chunks, so it may repeat.
                if frame.time < t - half_frame:
                    frame, count = next(frames), count + 1
                if not np.array_equal(image, frame.to_ndarray(format="rgb24")):
                    raise AssertionError(f"chunk differs from sequential decode at {t:.3f} s")
        if next(frames, None) is not None:
            raise AssertionError("chunks end before the video does")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut a compressed video by time.")
    parser.add_argument("video", type=Path, nargs="?", help="short constant-frame-rate file")
    path = parser.parse_args().video
    with tempfile.TemporaryDirectory() as tmp:
        if path is None:
            path = Path(tmp) / "pattern.mp4"
            make_clip(path)
        with open_video(path) as video:
            demo(path, video)


def demo(path: Path, video: td.Series) -> None:
    reader = video.data
    print(f"{path.name}: {video.shape}, {float(reader.rate):g} fps, {video.duration:g} s")
    print(f"decoded after opening: {reader.decoded}")

    # Another sensor on the same clock. Selecting it first leaves the video untouched.
    gyro = np.sin(np.arange(int(video.duration * 200)) / 20)
    recording = td.Frame({"video": video, "gyro": td.uniform(gyro, 200, t_start=reader.t_start)})
    a = video.t_start + 0.55 * video.duration
    b = min(a + 0.2, video.t_end)
    motion = recording.select(["gyro"]).time[a:b]
    print(f"gyro only: {motion['gyro'].shape[0]} samples, decoded {reader.decoded} frames")

    # Slice bounds are absolute seconds, and the cut keeps its place on the timeline.
    clip = recording.time[a:b]["video"]
    print(
        f"time[{a:.2f}:{b:.2f}]: {clip.shape[0]} frames from {clip.t_start:.2f} s, "
        f"decoded {reader.decoded}"
    )

    before = reader.decoded
    tail = video.time[max(video.t_end - 0.1, video.t_start) :]
    print(f"last 0.1 s: {tail.shape[0]} frames, decoded {reader.decoded - before}")

    count = check_sequential(path, video)
    print(f"0.7 s chunks match a sequential decode of all {count} frames")


if __name__ == "__main__":
    main()
