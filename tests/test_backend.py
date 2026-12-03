import subprocess
import sys

import aidge_backend_cpu  # Registers the reference kernels.
import aidge_core as ai
import numpy as np
import pytest
import torch

from aidge_backend_torch_ops import BACKEND, register
from aidge_backend_torch_ops.devices import cpu_view


def tensor(values):
    return ai.Tensor(np.array(values, dtype=np.float32))


def run(scheduler, *inputs):
    (output,) = scheduler.forward(data=[tensor(value) for value in inputs])
    return np.array(output)


def test_import_does_not_register_backend():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import aidge_core as ai; from aidge_backend_torch_ops import catalogue; "
            "assert 'torch' not in ai.get_keys_AddOp()",
        ],
        check=True,
    )


def test_registered_add_and_relu_match_native_cpu():
    assert register() == register() == BACKEND

    def make_scheduler(backend):
        add, relu = ai.Add("sum"), ai.ReLU("activation")
        graph = add >> relu
        graph.compile(backend, ai.dtype.float32, dims=[[2, 3], [3]])
        for node in (add, relu):
            assert node.get_operator().get_impl().backend() == backend
        return ai.SequentialScheduler(graph)

    scheduled = make_scheduler(BACKEND)
    native = make_scheduler("cpu")
    right = [1, -3, 5]
    for left in ([[-5, 1, 0], [3, 4, -7]], [[2, 5, -12], [0, -4, 3]]):
        result = run(scheduled, left, right)
        np.testing.assert_array_equal(result, run(native, left, right))
        np.testing.assert_array_equal(result, np.maximum(np.add(left, right), 0))
        assert result.dtype == np.float32


@pytest.mark.parametrize("no_bias", [False, True])
def test_fc_with_nonzero_parameters_matches_aidge_cpu(no_bias):
    weights = np.array([[1, 3, 2], [-2, 0, 4]], dtype=np.float32)
    bias = np.array([-1, 2], dtype=np.float32)
    x = np.array([[2, -1, 3], [1, 0, -2]], dtype=np.float32)

    def make_scheduler(backend):
        fc = ai.FC(3, 2, no_bias=no_bias, name="dense")
        graph = ai.GraphView().push(fc)
        graph.compile(backend, ai.dtype.float32, dims=[list(x.shape)])
        assert fc.get_operator().get_impl().backend() == backend
        for port, values in zip(fc.inputs()[1:], (weights, bias)):
            if port.node is not None:
                port.node.get_operator().get_output(0).copy_from(tensor(values))
        return ai.SequentialScheduler(graph)

    actual = run(make_scheduler(register()), x)
    np.testing.assert_array_equal(actual, run(make_scheduler("cpu"), x))
    expected = x @ weights.T if no_bias else x @ weights.T + bias
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.uint64, np.bool_])
def test_cpu_view_shares_aidge_buffer(dtype):
    value = ai.Tensor(np.ones((2, 3), dtype=dtype))
    array = np.asarray(value)
    borrowed = cpu_view(value)
    assert borrowed.data_ptr() == array.ctypes.data
    borrowed.zero_()
    assert not array.any()


def test_catalogue_registration():
    from aidge_backend_torch_ops.catalogue import SUPPORTED_OPERATORS

    assert len(SUPPORTED_OPERATORS) == 66
    for kind in set(SUPPORTED_OPERATORS) - {"Producer"}:
        assert register() in getattr(ai, f"get_keys_{kind}Op")()


def test_mixed_dtypes_through_aidge_scheduler():
    compare = ai.Greater("mask")
    cast = ai.Cast(ai.dtype.int64, "mask_as_int")
    graph = compare >> cast
    graph.compile(register(), ai.dtype.float32, dims=[[2, 1], [1, 3]])
    result = run(ai.SequentialScheduler(graph), [[-1.0], [1.0]], [[0.0, -2.0, 3.0]])
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[0, 1, 0], [1, 1, 0]])


def test_resize_uses_aidge_inferred_output_and_default_roi():
    resize = ai.Resize(size=[1, 1, 4, 4], interpolation_mode="round_prefer_floor")
    graph = ai.GraphView().push(resize)
    graph.compile(register(), ai.dtype.float32, dims=[[1, 1, 2, 2]])
    scheduler = ai.SequentialScheduler(graph)
    x = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
    for data in (x, x + 7):
        np.testing.assert_array_equal(run(scheduler, data), data.repeat(2, 2).repeat(2, 3))


def test_max_pool_indices_in_graph_output_order():
    pool = ai.MaxPooling2D([2, 2], stride_dims=[2, 2], ceil_mode=True)
    graph = ai.GraphView().push(pool)
    graph.set_ordered_outputs([ai.Port(pool, 1), ai.Port(pool, 0)])
    x = np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3)
    graph.compile(register(), ai.dtype.float32, dims=[list(x.shape)])
    indices, values = (np.asarray(out) for out in ai.SequentialScheduler(graph).forward(data=[tensor(x)]))
    assert indices.dtype == np.int64
    np.testing.assert_array_equal(indices, x[:, :, 1:, 1:].astype(np.int64))
    np.testing.assert_array_equal(values, x[:, :, 1:, 1:])


def test_device_validation():
    with pytest.raises(ValueError, match="unsupported Torch device"):
        register("mps")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            register("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_native_scheduler_uses_cpu_port_buffers():
    graph = ai.Add() >> ai.ReLU()
    graph.compile(register("cuda:0"), ai.dtype.float32, dims=[[2], [2]])
    outputs = ai.SequentialScheduler(graph).forward(data=[tensor([2, -3]), tensor([1, 1])])
    assert outputs[0].backend == "cpu"
    np.testing.assert_array_equal(np.asarray(outputs[0]), [3, 0])
