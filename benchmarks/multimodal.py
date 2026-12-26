"""Run from the repository root: uv run --with av python -m benchmarks.multimodal --mp4"""

import argparse
import platform
import tempfile
from collections.abc import Callable
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np

import tdseries as td
from examples import annotated, dropped_frames, robotics


def measure(label: str, operation: Callable[[], object], count: int = 50) -> None:
    operation()  # warm caches; neither fixture creation nor the first call is timed
    times = repeat(operation, number=count, repeat=7)
    print(f"{label:48} {median(times) * 1e6 / count:9.2f} us/op")


def robot(seconds: int) -> None:
    log = robotics.make_recording(seconds)
    camera, imu = log["camera"], log["imu"]
    assert np.shares_memory(log.window(2, 1)["camera"].data, camera.data)
    measure(f"Robot {seconds:2}s / 1 s synchronized view", lambda: log.window(2, 1))
    measure(
        f"Robot {seconds:2}s / IMU onto all {camera.shape[0]} frames",
        lambda: imu.resample_on(camera, kind="previous", fill="nan"),
        count=10,
    )


def media() -> None:
    movie = annotated.make_recording()
    assert np.shares_memory(movie.time[2.5:4.5]["video"].data, movie["video"].data)
    measure("Narration / 2 s video, audio and cue view", lambda: movie.time[2.5:4.5])
    parts = list(movie.windows(td.ms(730), partial=True))
    assert td.concat(parts) == movie
    measure(f"Narration / rejoin {len(parts)} cuts (copy pixels)", lambda: td.concat(parts), 5)
    for n in (120, 12_000):
        cam = dropped_frames.make_recording(n)
        measure(f"Dropped frames / 20 ms of {n * 0.04:g} s", lambda c=cam: c.time[0.08:0.10])


def compressed(path: Path) -> None:
    import av

    from examples.seek_video import make_clip, open_video

    print(f"PyAV {av.__version__} / MPEG-4 Part 2, 160x96, 30 fps, 8 s")
    make_clip(path)

    def scan() -> None:
        with open_video(path) as track:
            assert track.data.decoded == 0

    measure("MP4 / open, index packets, close", scan, 3)
    with open_video(path) as track:
        reader = track.data
        log = td.Frame({"camera": track, "gyro": td.uniform(np.arange(1600), 200)})
        measure(
            "MP4 / project gyro only",
            lambda: log.read_ticks(4_400_000_000, 4_600_000_000, keys=("gyro",)),
        )
        assert reader.decoded == 0
        for start in (4.0, 4.4, 4.8):
            before = reader.decoded
            clip = log.window(start, 0.2)
            decoded = reader.decoded - before
            assert clip["camera"].shape[0] == 6 and 6 <= decoded < track.shape[0]
            measure(
                f"MP4 / {start}s, 6 RGB frames ({decoded} decoded)",
                lambda t=start: log.window(t, 0.2),
                count=3,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp4", action="store_true", help="include the optional PyAV example")
    args = parser.parse_args()
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / {platform.machine()}")
    print("Median of 7 warm batches, time per operation")
    robot(6)
    robot(60)
    media()
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            compressed(Path(tmp) / "camera.mp4")
