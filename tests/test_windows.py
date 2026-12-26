"""Nonzero origins, lazy projection, metadata and structural sharing."""

import operator
import pickle
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import tdseries as td


def test_overlap_partial_and_subsample_windows():
    x = td.uniform(np.arange(10), 4, t_start=td.ticks(1_700_000_000_000_000_001))
    f = td.Frame({"x": x})
    assert f.window(offset=1, duration=td.ms(500))["x"].data.tolist() == [4, 5]
    assert [w.duration for w in x.windows(1, td.ms(500))] == [1, 1, 1, 1]
    assert [w.duration for w in f.windows(1, partial=True)] == [1, 1, 0.5]
    assert td.concat(f.windows(td.ms(333), partial=True)) == f
    assert list(x.windows(3)) == []
    with pytest.raises(td.DomainError):
        x.window(-1)
    with pytest.raises(ValueError):
        list(f.windows(1, 0))
    with pytest.raises(ValueError):
        list(f.windows(td.us(0.0001)))


def test_nested_window_with_no_temporal_children_rejoins():
    x = td.uniform(np.arange(4), 4, t_start=12)
    inner = td.Frame({"x": x, "id": 1}, t_start=10, t_end=15)
    f = td.Frame({"inner": inner})
    assert td.concat(f.windows(1)) == f
    assert f.window(0, 1)["inner"].t_start == 10
    assert f.window(0, 1)["inner"]["id"] == 1


class Recording:
    """A window-addressable, file-backed channel that records its reads."""

    def __init__(self, path: Path):
        self.data = np.memmap(path, mode="w+", shape=(1000,), dtype=np.float32)
        self.data[:] = np.arange(1000)
        self.shape = self.data.shape
        self.ndim = self.data.ndim
        self.dtype = self.data.dtype
        self.reads: list[tuple] = []

    def __getitem__(self, key: tuple):
        self.reads.append(key)
        return self.data[key]


def test_projection_and_display_do_not_read_data(tmp_path: Path):
    a, b = Recording(tmp_path / "a"), Recording(tmp_path / "b")
    f = td.Frame({"a": td.uniform(a, 100), "b": td.uniform(b, 100), "<tag>": "<unsafe>"})
    assert f.schema["b"].shape == (1000,)
    assert f.dims == {"time": (1000,)}
    assert f._ipython_key_completions_() == ["a", "b", "<tag>"]
    assert "100 Hz" in repr(f)
    html = f._repr_html_()
    assert "&lt;unsafe&gt;" in html and "<tag>" not in html
    assert "float32" in f["a"]._repr_html_()
    chunks = td.windows(f, 1, keys=iter(["b"]))
    assert a.reads == b.reads == []
    first, second = next(chunks), next(chunks)
    assert a.reads == []
    assert b.reads == [(slice(0, 100),), (slice(100, 200),)]
    assert np.shares_memory(first["b"].data, b.data)
    assert second["b"].data[0] == 100


def test_metadata_is_structurally_immutable_but_payload_is_shared():
    x = td.uniform(np.arange(20), 10)
    indexes = dict(x.indexes)
    y = td.Series(x.data, x.dims, indexes)
    indexes.clear()
    f = td.Frame({"x": y, "markers": td.events([0, 1])})
    with pytest.raises(TypeError):
        operator.setitem(cast(Any, f.entries), "bad", x)
    with pytest.raises(TypeError):
        operator.delitem(cast(Any, y.indexes), "time")
    for obj in (f, x):
        with pytest.raises(TypeError):
            hash(obj)
    shifted = f.shift(5)
    assert shifted.entries is f.entries
    assert shifted["x"].data is x.data
    assert shifted["markers"].tindex.stamps is f["markers"].tindex.stamps
    restored = pickle.loads(pickle.dumps(shifted))
    assert restored == shifted
    assert not restored["markers"].tindex.stamps.flags.writeable


def test_reusing_exact_anchors_as_public_inputs():
    x = td.uniform(np.arange(8), 4, t_start=td.ticks(1_700_000_000_000_000_001))
    y = td.uniform(x.data, 4, t_start=x.tindex.t_start_ticks + 15)
    assert y.t_start_ticks == x.t_start_ticks + 15
    assert x.shift(x.duration_ticks).t_start_ticks == x.t_end_ticks
