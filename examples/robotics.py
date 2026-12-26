"""A robot log: camera, microphones and an IMU on another clock.

Run with `uv run python examples/robotics.py`. All signals are synthetic.
"""

import numpy as np

import tdseries as td

FPS, AUDIO_SR, IMU_RATE = 30, 16_000, 200
HEIGHT, WIDTH = 48, 64
MICS = ("front_left", "front_right", "rear_left", "rear_right")
MIC_POS = np.array([[0.1, 0.08, 0.0], [0.1, -0.08, 0.0], [-0.1, 0.08, 0.0], [-0.1, -0.08, 0.0]])
SOUND_SOURCE = np.array([0.4, 0.3, 0.0])  # metres, close to the front left mic
IMU_AXES = ("ax", "ay", "az", "gx", "gy", "gz")  # m/s^2 and rad/s

# The host logs Unix time; the IMU counts nanoseconds since it was powered on.
# Float seconds cannot hold a Unix time to the nanosecond, so mark both as ticks.
START = td.ticks(1_767_225_600_000_000_123)
IMU_CLOCK_AT_START = td.ticks(41_250_000_137)
HOST_MINUS_IMU = START - IMU_CLOCK_AT_START

SECOND = td.TICKS_PER_SECOND
MILLISECOND = SECOND // 1000
MAX_IMU_AGE = td.ms(20)


def yaw_rate(t: np.ndarray) -> np.ndarray:
    """The robot swings left and right every four seconds (rad/s)."""
    return 0.6 * np.sin(0.5 * np.pi * t)


def labelled(series: td.Series, dim: str, labels: tuple[str, ...]) -> td.Series:
    return td.Series(series.data, series.dims, {**series.indexes, dim: td.LabelIndex(labels)})


def make_camera(seconds: int) -> td.Series:
    """RGB frames of an orange landmark that drifts as the robot turns."""
    t = np.arange(seconds * FPS) / FPS
    heading = 0.6 * (1 - np.cos(0.5 * np.pi * t)) / (0.5 * np.pi)
    columns = 54 - np.rint(60 * heading).astype(int)
    pixels = np.empty((len(t), HEIGHT, WIDTH, 3), dtype=np.uint8)
    pixels[:] = np.linspace(40, 120, HEIGHT, dtype=np.uint8)[:, None, None]
    for image, column in zip(pixels, columns, strict=True):
        image[16:32, column - 3 : column + 4] = (255, 120, 0)
    return td.video(pixels, FPS, t_start=START)


def make_audio(seconds: int) -> td.Series:
    """Motor hum that gets louder in turns, delayed and attenuated per mic."""
    t = np.arange(seconds * AUDIO_SR) / AUDIO_SR
    loudness = 0.1 + np.abs(yaw_rate(t))
    distance = np.linalg.norm(MIC_POS - SOUND_SOURCE, axis=1)
    samples = np.empty((len(MICS), len(t)), dtype=np.float32)
    for row, metres in zip(samples, distance, strict=True):
        row[:] = loudness * np.sin(2 * np.pi * 220 * (t - metres / 343)) * distance.min() / metres
    audio = td.uniform(samples, AUDIO_SR, dims=("mic", "time"), t_start=START)
    return labelled(audio, "mic", MICS)


def make_imu(seconds: int) -> td.Series:
    """Jittered 200 Hz samples that start 12 ms late and drop out for 100 ms."""
    rng = np.random.default_rng(7)
    since_start = 12 * MILLISECOND + np.arange(seconds * IMU_RATE - 2) * (SECOND // IMU_RATE)
    since_start += rng.integers(-800_000, 800_001, size=len(since_start))
    lost = (since_start >= 2500 * MILLISECOND) & (since_start < 2600 * MILLISECOND)
    since_start = since_start[~lost]

    turn = yaw_rate(since_start / SECOND)
    values = rng.normal(scale=0.002, size=(len(IMU_AXES), len(turn))).astype(np.float32)
    values[IMU_AXES.index("ay")] += 0.5 * turn  # driving at 0.5 m/s
    values[IMU_AXES.index("az")] += 9.81
    values[IMU_AXES.index("gz")] += turn
    imu = td.events(
        td.ticks(since_start + int(IMU_CLOCK_AT_START)),
        values,
        dims=("axis", "time"),
        t_start=IMU_CLOCK_AT_START,
        t_end=IMU_CLOCK_AT_START + seconds * SECOND,
    )
    # Only the anchor moves: stamps and values are shared, no rounding.
    return labelled(imu, "axis", IMU_AXES).shift(HOST_MINUS_IMU)


def make_recording(seconds: int = 6) -> td.Frame:
    """One log on the host clock; about 0.55 MB per second."""
    return td.Frame(
        {
            "camera": make_camera(seconds),
            "audio": make_audio(seconds),
            "imu": make_imu(seconds),
            "mic_pos": labelled(td.wrap(MIC_POS, dims=("mic", None)), "mic", MICS),
        }
    )


def imu_at_camera(recording: td.Frame) -> tuple[td.Series, np.ndarray, np.ndarray]:
    """The last IMU sample known at each camera frame, never a future one.

    Returns the held values, the IMU row behind each frame (-1 before the
    first sample) and its age in ticks. Needs frame times but no pixels.
    """
    imu, frames = recording["imu"], recording["camera"].tindex
    held = imu.resample_on(frames, kind="previous", fill="nan")

    row_ids = td.Series(np.arange(imu.tindex.n), ("time",), {"time": imu.tindex})
    rows = row_ids.resample_on(frames, kind="previous", fill=-1).data
    age = frames.sample_times_ticks() - imu.t_start_ticks - imu.tindex.stamps[rows]
    age[rows < 0] = -1  # No previous reading.
    return held, rows, age


def main() -> None:
    recording = make_recording()
    print(recording, "\n")
    print(recording["imu"], "\n")

    # The clock correction is exact and undoes itself without touching the data.
    imu = recording["imu"]
    on_imu_clock = imu.shift(-HOST_MINUS_IMU)
    assert imu.t_start_ticks == recording.t_start_ticks == START
    assert on_imu_clock.t_start_ticks == IMU_CLOCK_AT_START
    assert on_imu_clock.data is imu.data

    # One window cuts every sensor at its own rate. Contiguous reads are views.
    clip = recording.window(offset=2, duration=1)
    assert clip["camera"].shape == (30, HEIGHT, WIDTH, 3)
    assert clip["audio"].shape == (4, 16_000)
    assert np.shares_memory(clip["camera"].data, recording["camera"].data)

    # A label selects the signal and the position of the same microphone.
    front_left = recording.sel["mic", "front_left"]
    assert front_left["audio"].dims == ("time",)
    assert np.array_equal(front_left["mic_pos"].data, MIC_POS[0])

    # Holding the previous sample is causal, but it also bridges dropouts.
    # Check the age before trusting a value.
    held, rows, age = imu_at_camera(recording)
    fresh = (rows >= 0) & (age <= MAX_IMU_AGE)
    assert rows[[0, 1, 75, 78, 79]].tolist() == [-1, 4, 497, 497, 504]
    assert np.flatnonzero(~fresh).tolist() == [0, 76, 77, 78]
    assert np.isnan(held.data[:, 0]).all()
    assert (age[rows >= 0] >= 0).all()

    gz = held.sel["axis", "gz"].data
    truth = yaw_rate(np.arange(len(gz)) / FPS)
    assert np.allclose(gz[fresh], truth[fresh], atol=0.02)

    print("frame  IMU row  age ms  gz rad/s")
    for k in (0, 1, 75, 76, 77, 78, 79):
        age_ms = f"{age[k] / MILLISECOND:6.1f}" if rows[k] >= 0 else "     -"
        note = "" if fresh[k] else "  rejected"
        print(f"{k:5d}  {rows[k]:7d}  {age_ms}  {gz[k]:8.3f}{note}")

    # Camera and matched IMU now share one time index, ready for a model.
    trusted = held.with_data(np.where(fresh, held.data, np.float32(np.nan)))
    pairs = recording.select(["camera"]).with_entry("imu", trusted)
    batch = pairs.window(offset=2, duration=1)
    assert batch["camera"].shape[0] == batch["imu"].shape[1] == 30

    # Project first and the camera is never read, only audio and IMU.
    print("\nsecond  hum RMS  gz RMS  loudest mic")
    for second, chunk in enumerate(td.windows(recording, 1, keys=["audio", "imu"])):
        assert "camera" not in chunk
        hum = np.sqrt(np.mean(chunk["audio"].data ** 2, axis=1))
        turning = np.sqrt(np.mean(chunk["imu"].sel["axis", "gz"].data ** 2))
        loudest = MICS[int(hum.argmax())]
        assert loudest == "front_left"
        print(f"{second:6d}  {hum.max():7.3f}  {turning:6.3f}  {loudest}")


if __name__ == "__main__":
    main()
