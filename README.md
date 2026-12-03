# Aidge Torch operator backend

Run Torch kernels through Aidge's `SequentialScheduler`. The backend handles feed-forward inference, using the same 66 operator types as [aidge-export-torch-script](https://github.com/fsperotto/aidge-export-torch-script), including Aidge-managed Producers.

## Install

Install PyTorch for the target device first, then run `python -m pip install .`. For development, install `.[test]` and run `python -m pytest`.

## Run a graph

```python
import aidge_core as ai
import numpy as np

from aidge_backend_torch_ops import register

graph = ai.Add("sum") >> ai.ReLU("activation")
backend = register(device="cpu")
graph.compile(backend, ai.dtype.float32, dims=[[2], [2]])
run = ai.SequentialScheduler(graph)

x = ai.Tensor(np.array([-2.0, 3.0], dtype=np.float32))
y = ai.Tensor(np.array([1.0, 4.0], dtype=np.float32))
(result,) = run.forward(data=[x, y])
print(np.asarray(result))  # [0. 7.]
```

Registration is explicit and idempotent. Use the returned backend name when calling `graph.compile` or `graph.set_backend`. CPU uses the name `torch`. `register("cuda")` selects the current CUDA device, and `register("cuda:1")` selects GPU 1. Registration raises an error if the requested GPU is unavailable.

On CPU, `torch.from_numpy` borrows Aidge's host buffer through a NumPy view, preserving the pointer, shape and strides. Kernels treat input views as read-only and copy their results into Aidge's output buffers. CUDA mode keeps Aidge port buffers on CPU and transfers inputs and outputs at each operator. Aidge 0.11.1 exposes a Python host buffer and no Python DLPack interface. For a graph that keeps intermediate tensors on GPU, use [aidge-backend-torch-full](https://github.com/fsperotto/aidge-backend-torch-full).

## Supported operators

The catalogue shares the Torch exporter's supported configurations. Aidge prepares port dtypes and shapes for the native scheduler. Storage supports bool, float16/32/64, int8/16/32/64, and uint8/64. Individual Torch kernels accept the dtypes and devices supported by PyTorch for that operation.

| Aidge operators | Supported configurations |
| --- | --- |
| `Abs`, `Ceil`, `Erf`, `Exp`, `Floor`, `Ln`, `Neg`, `Reciprocal`, `Sign`, `Sqrt` | Elementwise math. Transcendental operations expect floating-point inputs |
| `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Cos`, `Cosh`, `Sin`, `Sinh`, `Tan`, `Tanh` | Elementwise trigonometric and hyperbolic functions |
| `Add`, `Div`, `Max`, `Min`, `Mod`, `Mul`, `Pow`, `Sub` | Elementwise operations. `Div` requires floating point. `Mod` with `fmod=False` requires integer inputs |
| `And`, `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Not`, `Where` | Logical, comparison, and selection operations |
| `FC`, `MatMul` | Dense and matrix operations |
| `Conv1D`, `Conv2D`, `Conv3D` | Channels-first layouts, stride, dilation and optional bias |
| `BatchNorm2D` | NCHW inference using stored running statistics |
| `AvgPooling2D` | Floating-point NCHW, unit dilation, zero `ignore_pads` |
| `MaxPooling2D` | NCHW, row-major indices in Aidge's full-input indexing convention |
| `Clip` | Scalar bounds |
| `Concat`, `Flatten`, `Identity`, `Squeeze`, `Transpose`, `Unsqueeze` | Aidge axis and permutation conventions |
| `Gather` | Axis-based indexing with a linked indices tensor or indices and shape attributes |
| `Pad` | Constant, edge, and reflect modes |
| `Reshape`, `Shape` | Runtime dimensions, including Reshape dimensions copied from the input when specified as zero and `allow_zero=False` and Aidge's inclusive Shape end axis |
| `Resize` | Sizes or scales, nearest rounding modes and linear spatial interpolation. Edge padding and stretch aspect ratio. Linear supports half-pixel and align-corners coordinates. Nearest also supports asymmetric coordinates |
| `LeakyReLU`, `LogSoftmax`, `ReLU`, `Sigmoid`, `Softmax` | Activations with configured slope or axis where applicable |
| `Cast` | Bool, float16/32/64, int8/16/32/64, uint8 and uint64 |
| `Split` | Explicit section sizes in the operator attributes |
| `Producer` | Materialized tensors from Aidge `Producer` nodes |

## Torch mappings

| Aidge operator | Torch implementation | Translation | Details |
| --- | --- | --- | --- |
| `Abs` | `torch.abs` | Direct | |
| `Acos` | `torch.acos` | Direct | |
| `Acosh` | `torch.acosh` | Direct | |
| `Add` | `torch.add` | Direct | |
| `And` | `torch.logical_and` | Direct | |
| `Asin` | `torch.asin` | Direct | |
| `Asinh` | `torch.asinh` | Direct | |
| `Atan` | `torch.atan` | Direct | |
| `Atanh` | `torch.atanh` | Direct | |
| `AvgPooling2D` | `torch.nn.functional.avg_pool2d` | Adapted | Maps `kernel_dims`, `stride_dims`, and `ceil_mode` to `kernel_size`, `stride`, and `ceil_mode`. |
| `BatchNorm2D` | `torch.nn.functional.batch_norm` | Adapted | Reorders inputs to `(x, mean, variance, scale, shift)` and passes `epsilon` as `eps`. Uses inference mode with stored statistics. |
| `Cast` | `Tensor.to(dtype=...)` | Adapted | Maps the Aidge target dtype to the corresponding Torch dtype. |
| `Ceil` | `torch.ceil` | Direct | |
| `Clip` | `torch.clamp` | Adapted | Uses scalar `min` and `max` from attributes or extracts connected bounds with `Tensor.item()`. |
| `Concat` | `torch.cat` | Adapted | Packs the ordered operands into a list and passes Aidge `axis` as `dim`. |
| `Conv1D` | `torch.nn.functional.conv1d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Conv2D` | `torch.nn.functional.conv2d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Conv3D` | `torch.nn.functional.conv3d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Cos` | `torch.cos` | Direct | |
| `Cosh` | `torch.cosh` | Direct | |
| `Div` | `torch.div` | Direct | |
| `Equal` | `torch.eq` | Direct | |
| `Erf` | `torch.erf` | Direct | |
| `Exp` | `torch.exp` | Direct | |
| `FC` | `torch.nn.functional.linear` | Direct | |
| `Flatten` | `Tensor.reshape` | Adapted | Normalizes the split axis and uses `math.prod` on the runtime dimensions on each side to form a two-dimensional shape. |
| `Floor` | `torch.floor` | Direct | |
| `Gather` | `Tensor indexing` | Adapted | Normalizes the axis and uses a `torch.long` index tensor at that axis. Attribute indices are materialized with `torch.tensor` and reshaped to `gathered_shape`. |
| `Greater` | `torch.gt` | Direct | |
| `GreaterOrEqual` | `torch.ge` | Direct | |
| `Identity` | `Python assignment` | Alias | Reuses the input tensor directly. |
| `LeakyReLU` | `torch.nn.functional.leaky_relu` | Adapted | Passes the Aidge `negative_slope`. |
| `Less` | `torch.lt` | Direct | |
| `LessOrEqual` | `torch.le` | Direct | |
| `Ln` | `torch.log` | Direct | |
| `LogSoftmax` | `torch.log_softmax` | Adapted | Passes Aidge `axis` as `dim`. |
| `MatMul` | `torch.matmul` | Direct | |
| `Max` | `torch.maximum` | Composed | Applies pairwise elementwise maxima in operand order. |
| `MaxPooling2D` | `torch.nn.functional.max_pool2d` | Adapted / composed | Maps kernel size, stride, dilation and ceiling mode. If indices are used, requests them and adds the batch/channel plane offset to produce full-input row-major indices. |
| `Min` | `torch.minimum` | Composed | Applies pairwise elementwise minima in operand order. |
| `Mod` | `torch.fmod` / `torch.remainder` | Adapted | Selects `torch.fmod` when `fmod=True`, otherwise `torch.remainder` for integer inputs. |
| `Mul` | `torch.mul` | Direct | |
| `Neg` | `torch.neg` | Direct | |
| `Not` | `torch.logical_not` | Direct | |
| `Pad` | `torch.nn.functional.pad` / `Tensor.index_select` | Adapted / composed | Constant mode reorders the pad pairs for `F.pad`. Edge and reflect modes build per-axis indices with `torch.arange` and adjust them before `index_select`. |
| `Pow` | `torch.pow` | Direct | |
| `Producer` | Aidge tensor or a Torch snapshot | Stored tensor | Aidge owns the scheduled port value. The full backend snapshots Producers on the selected device. |
| `ReLU` | `torch.relu` | Direct | |
| `Reciprocal` | `torch.reciprocal` | Direct | |
| `Reshape` | `Tensor.reshape` | Adapted | Reads the shape from an attribute or tensor. With `allow_zero=False`, replaces zeros with the corresponding runtime input dimensions. |
| `Resize` | `torch.nn.functional.interpolate` / `Tensor.index_select` | Adapted / composed | Linear modes select linear, bilinear, or trilinear interpolation and set `align_corners`. Nearest modes build source coordinates per axis, apply the selected rounding and edge clamping, then use `index_select`. |
| `Shape` | `Tensor.shape → torch.tensor` | Composed | Slices runtime dimensions using Aidge's inclusive end axis and packs them into an `int64` tensor on the input device. |
| `Sigmoid` | `torch.sigmoid` | Direct | |
| `Sign` | `torch.sign` | Direct | |
| `Sin` | `torch.sin` | Direct | |
| `Sinh` | `torch.sinh` | Direct | |
| `Softmax` | `torch.softmax` | Adapted | Passes Aidge `axis` as `dim`. |
| `Split` | `torch.split` | Adapted | Passes the explicit section sizes and Aidge `axis` as `dim`, then unpacks the returned tensors in port order. |
| `Sqrt` | `torch.sqrt` | Direct | |
| `Squeeze` | `Tensor.squeeze` | Adapted | Reads axes from attributes or a connected tensor. An empty axis list squeezes all singleton dimensions. |
| `Sub` | `torch.sub` | Direct | |
| `Tan` | `torch.tan` | Direct | |
| `Tanh` | `torch.tanh` | Direct | |
| `Transpose` | `Tensor.permute` | Adapted | Passes the full Aidge `output_dims_order` permutation. |
| `Unsqueeze` | `Tensor.unsqueeze` | Composed | Reads the axes, normalizes negative axes against the output rank, sorts them, then inserts dimensions sequentially. |
| `Where` | `torch.where` | Direct | |
