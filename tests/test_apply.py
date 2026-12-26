import operator

import numpy as np
import pytest

import tdseries as td


def test_permuted_named_axes_and_scalar_mix():
    a = td.uniform(np.arange(6).reshape(2, 3), 1, dims=("mic", "time"))
    b = td.uniform(np.arange(6).reshape(3, 2), 1, dims=("time", "mic"))
    out = 0.5 * a + b / 2
    assert out.dims == a.dims
    np.testing.assert_array_equal(out.data, (a.data + b.data.T) / 2)
    np.testing.assert_allclose((2 / (10 - b)).data, 2 / (10 - b.data))


def test_outer_broadcast_preserves_indexes_and_time_axis():
    labels = td.LabelIndex(("left", "right"))
    gain = td.wrap(np.array([2, 3]), ("mic",), {"mic": labels})
    a = td.uniform(np.arange(6).reshape(3, 2), 1, dims=("rotor", "time"))
    out = td.apply(operator.mul, gain, a)
    assert out.dims == ("mic", "rotor", "time")
    assert out.dim_index("mic") is labels
    assert out.tindex is a.tindex
    np.testing.assert_array_equal(out.data, gain.data[:, None, None] * a.data)
    with pytest.raises(td.IncompatibleError):
        _ = gain + gain.slice["mic", ::-1]
    with pytest.raises(td.IncompatibleError):
        _ = a * a.shift_ticks(1)
    with pytest.raises(td.DimensionError):
        _ = a * td.wrap(np.ones(3))
    with pytest.raises(ValueError):
        _ = td.events([1, 2]) + 2


def test_torch_named_broadcast_keeps_autograd():
    torch = pytest.importorskip("torch")
    x = torch.arange(6.0, requires_grad=True)
    s = td.uniform(x.reshape(2, 3), 3, dims=("mic", "time"))
    gain = td.wrap(torch.tensor([2.0, 3.0]), ("mic",))
    result = s * gain
    result.data.sum().backward()
    assert x.grad.tolist() == [2, 2, 2, 3, 3, 3]
