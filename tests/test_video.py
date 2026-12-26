from fractions import Fraction

import numpy as np
import pytest

import tdseries as td


def test_ntsc_cut_is_a_view_and_rejoins_with_audio_and_text():
    rgb = np.arange(60 * 3 * 4 * 3, dtype=np.uint8).reshape(60, 3, 4, 3)
    f = td.Frame(
        {
            "camera": td.video(rgb, (30_000, 1001)),
            "audio": td.uniform(np.arange(96_096), 48_000),
            "speech": td.spans([0.2, 0.9], [0.7, 1.2], np.array(["one", "two"])),
        }
    ).shift(td.ticks(1_700_000_000_000_000_001))
    clip = f.window(0.5, 0.5)
    image = clip["camera"]
    assert image.dims == ("time", "height", "width", "channel")
    assert image.tindex.rate == Fraction(30_000, 1001)
    assert np.shares_memory(image.data, rgb)
    np.testing.assert_array_equal(image.data, rgb[14:30])
    assert clip["audio"].shape == (24_000,)
    assert clip["speech"].data.tolist() == ["one", "two"]
    assert td.concat(f.windows(0.5, partial=True)) == f


def test_capture_stamps_are_half_open_and_keep_missing_frames_missing():
    gray = np.arange(12).reshape(3, 2, 2)
    x = td.video(gray, timestamps=td.ms([0, 40, 120]), t_end=td.ms(160))
    assert x.dims == ("time", "height", "width")
    assert x.time[0.08:0.12].shape == (0, 2, 2)
    np.testing.assert_array_equal(x.time[0.04:0.12].data, gray[1:2])
    assert td.concat(x.windows(td.ms(40))) == x


def test_batched_channels_first_with_nonleading_time():
    torch = pytest.importorskip("torch")
    data = torch.zeros((2, 3, 50, 8, 16))
    s = td.video(data, 25, dims=("batch", "channel", "time", "height", "width"))
    sub = s.time[1:].slice["channel", 0]
    assert sub.shape == (2, 25, 8, 16)
    assert sub.data.untyped_storage().data_ptr() == data.untyped_storage().data_ptr()


def test_ambiguous_or_inconsistent_video_inputs_are_rejected():
    frames = np.empty((2, 3, 4))
    with pytest.raises(ValueError, match="exactly one"):
        td.video(frames)
    with pytest.raises(ValueError, match="exactly one"):
        td.video(frames, 30, timestamps=[0, 1])
    with pytest.raises(ValueError, match="t_end"):
        td.video(frames, 30, t_end=2)
    with pytest.raises(td.DimensionError):
        td.video(frames, timestamps=[0])
    with pytest.raises(td.DimensionError):
        td.video(frames[0], 25)
