"""Capture times and on-screen intervals answer different video questions."""

import numpy as np

import tdseries as td


def make_recording(n: int = 120) -> td.Frame:
    # A 25 Hz camera misses every third exposure. Keep the measured times.
    positions = np.arange(n, dtype=np.int64)
    kept = positions[positions % 3 != 2]
    pts = kept * 40  # device timestamps in milliseconds
    stop = n * 40
    # Small grayscale images with a bright column at the exposure number modulo 32.
    pixels = np.zeros((len(pts), 18, 32), dtype=np.uint8)
    pixels[np.arange(len(pts)), :, kept % 32] = 255
    captures = td.video(pixels, timestamps=td.ms(pts), t_end=td.ms(stop))
    # Policy: hold each image until the next exposure. Index the same buffer twice.
    visible = td.spans(
        td.ms(pts), td.ms(np.r_[pts[1:], stop]), pixels, dims=captures.dims, ids=kept
    )
    return td.Frame({"captured": captures, "visible": visible})


def main() -> None:
    camera = make_recording()
    clip = camera.time[td.ms(80) : td.ms(100)]
    assert clip["captured"].shape[0] == 0  # no exposure
    assert clip["visible"].shape[0] == 1  # the 40 ms image is still on screen
    assert clip["visible"].data[0, 0].argmax() == 1
    assert np.shares_memory(clip["visible"].data, camera["captured"].data)
    assert td.concat(camera.windows(td.ms(55), partial=True)) == camera
    print(clip)


if __name__ == "__main__":
    main()
