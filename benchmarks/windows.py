"""Run with `uv run python benchmarks/windows.py`. Timings exclude construction."""

from timeit import repeat

import numpy as np

import tdseries as td


def recording(n: int) -> td.Frame:
    t = np.arange(n, dtype=np.int64) * 1000
    epoch = td.ticks(1_700_000_000_000_000_001)
    frame = td.Frame(
        {
            "audio": td.uniform(np.zeros(n, dtype=np.float32), 1_000_000),
            "events": td.events(td.ticks(t)),
            "spans": td.spans(td.ticks(t), td.ticks(t + 500), ids=np.arange(n)),
        }
    )
    return frame.shift(epoch)


def main() -> None:
    print("rows per index | operation | best us/call")
    for n in (10_000, 1_000_000):
        frame = recording(n)
        a = frame.t_start_ticks + frame.duration_ticks // 2
        b = a + 100_000
        for name, fn in (
            ("shift", lambda f=frame: f.shift(1)),
            ("extract", lambda f=frame: f["events"]),
            ("100 us window", lambda f=frame, lo=a, hi=b: f.ticks[lo:hi]),
        ):
            best = min(repeat(fn, repeat=3, number=100))
            print(f"{n:14,d} | {name:13s} | {best * 1e4:8.2f}")


if __name__ == "__main__":
    main()
