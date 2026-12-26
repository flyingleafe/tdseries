"""Build the guide's inline media and exact window summaries from the runnable example."""

import base64
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from examples import annotated

HERE = Path(__file__).parent


def main() -> None:
    movie = annotated.make_recording()
    video = movie["video"]
    _, height, width, _ = video.shape
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "scene.webm"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(video.tindex.rate),
            "-i",
            "pipe:0",
            "-i",
            str(Path(annotated.__file__).with_name("voice.wav")),
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "12",
            "-c:a",
            "libopus",
            str(output),
        ]
        subprocess.run(cmd, input=video.data.tobytes(), check=True)
        encoded = output.read_bytes()
    windows = []
    for i in range(41):
        clip = movie.window(i / 10, 2)
        captions = clip["captions"]
        windows.append(
            {
                "start": clip.t_start,
                "end": clip.t_end,
                "frames": clip["video"].shape[0],
                "samples": clip["audio"].shape[0],
                "cues": [
                    [a, b, text]
                    for (a, b), text in zip(captions.timestamps, captions.data, strict=True)
                ],
            }
        )
    audio = movie["audio"].data.astype(float)
    peaks = np.abs(audio.reshape(300, -1)).max(axis=1)
    payload = {
        "webm": base64.b64encode(encoded).decode(),
        "windows": windows,
        "peaks": (peaks / peaks.max()).round(3).tolist(),
    }
    (HERE / "_demo.json").write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
