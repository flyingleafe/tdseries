"""Cut narrated video and phrase-level captions together. No media stack required."""

import wave
from pathlib import Path

import numpy as np

import tdseries as td


def pictures() -> np.ndarray:
    """Six seconds at 24 fps. Two markers swap sides during the final cue."""
    y, x = np.ogrid[:90, :160]
    rgb = np.empty((144, 90, 160, 3), dtype=np.uint8)
    rgb[:] = (18, 29, 45)
    for i, image in enumerate(rgb):
        phase = np.pi * np.clip((i / 24 - 4.35) / 1.1, 0, 1)
        dx, dy = 42 * np.cos(phase), 21 * np.sin(phase)
        image[(x - 80 + dx) ** 2 + (y - 45 + dy) ** 2 <= 15**2] = (255, 95, 89)
        image[(x - 80 - dx) ** 2 + (y - 45 - dy) ** 2 <= 15**2] = (76, 175, 255)
    return rgb


def make_recording() -> td.Frame:
    # Original synthetic narration (eSpeak NG 1.52, en-us, 152 wpm).
    with wave.open(str(Path(__file__).with_name("voice.wav")), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        sound = td.uniform(samples, wav.getframerate())
    captions = td.spans(
        [0.2, 2.1, 3.8],
        [1.2, 3.0, 5.6],
        np.array(["Red on the left.", "Blue on the right.", "Now, switch places."]),
        t_start=0,
        t_end=6,
    )
    return td.Frame({"video": td.video(pictures(), 24), "audio": sound, "captions": captions})


def main() -> None:
    movie = make_recording()
    # Both boundaries fall inside a cue. Text stays intact, its visible bounds change.
    clip = movie.time[2.5:4.5]
    captions = clip["captions"]
    for (start, end), phrase in zip(captions.timestamps, captions.data, strict=True):
        print(f"{start:.1f}-{end:.1f} s  {phrase}")
    assert clip["video"].shape[0] == 48 and clip["audio"].shape == (44_100,)
    assert clip["captions"].data.tolist() == ["Blue on the right.", "Now, switch places."]
    np.testing.assert_allclose(clip["captions"].timestamps, [[2.5, 3.0], [3.8, 4.5]])
    # Independent decoders/editors often want local rather than absolute time.
    local = clip.shift_ticks(-clip.t_start_ticks)
    assert local["captions"].t_start == 0
    assert td.concat(movie.windows(td.ms(730), partial=True)) == movie


if __name__ == "__main__":
    main()
