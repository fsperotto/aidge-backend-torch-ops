"""Bind Aidge attributes to the shared Torch kernels."""

import math
from functools import partial, reduce

import torch
from torch.nn import functional as F

from . import kernels


DTYPES = {
    "boolean": torch.bool,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "uint64": torch.uint64,
}

DIRECT = {
    "Abs": torch.abs,
    "Acos": torch.acos,
    "Acosh": torch.acosh,
    "Add": torch.add,
    "And": torch.logical_and,
    "Asin": torch.asin,
    "Asinh": torch.asinh,
    "Atan": torch.atan,
    "Atanh": torch.atanh,
    "Ceil": torch.ceil,
    "Cos": torch.cos,
    "Cosh": torch.cosh,
    "Div": torch.div,
    "Equal": torch.eq,
    "Erf": torch.erf,
    "Exp": torch.exp,
    "FC": F.linear,
    "Floor": torch.floor,
    "Greater": torch.gt,
    "GreaterOrEqual": torch.ge,
    "Identity": lambda x: x,
    "Less": torch.lt,
    "LessOrEqual": torch.le,
    "Ln": torch.log,
    "MatMul": torch.matmul,
    "Mul": torch.mul,
    "Neg": torch.neg,
    "Not": torch.logical_not,
    "Pow": torch.pow,
    "ReLU": torch.relu,
    "Reciprocal": torch.reciprocal,
    "Sigmoid": torch.sigmoid,
    "Sign": torch.sign,
    "Sin": torch.sin,
    "Sinh": torch.sinh,
    "Sqrt": torch.sqrt,
    "Sub": torch.sub,
    "Tan": torch.tan,
    "Tanh": torch.tanh,
    "Where": torch.where,
    "Max": lambda *inputs: reduce(torch.maximum, inputs),
    "Min": lambda *inputs: reduce(torch.minimum, inputs),
}


_LAYOUTS = {
    "Conv1D": "ncw", "Conv2D": "nchw", "Conv3D": "ncdhw", "BatchNorm2D": "nchw",
    "AvgPooling2D": "nchw", "MaxPooling2D": "nchw",
}


def validate_layout(kind, tensor):
    layout = _LAYOUTS.get(kind)
    if layout and tensor is not None and tensor.dformat.name not in {"default", "any", layout}:
        raise ValueError(f"expected {layout.upper()} data, got {tensor.dformat.name}")



def _pool(kind, attrs, output_count):
    average = kind == "AvgPooling2D"
    if average and (any(attrs["ignore_pads"]) or list(attrs["dilations"]) != [1, 1]):
        raise ValueError("average pooling requires unit dilation and zero ignore_pads")
    indices = output_count == 2
    if indices and attrs["storage_order"]:
        raise ValueError("column-major pooling indices are unsupported")
    if average:
        return partial(F.avg_pool2d, kernel_size=attrs["kernel_dims"],
                       stride=attrs["stride_dims"], ceil_mode=attrs["ceil_mode"])
    return partial(
        kernels._max_pool2d if indices else F.max_pool2d,
        kernel_size=attrs["kernel_dims"], stride=attrs["stride_dims"],
        dilation=attrs["dilations"], ceil_mode=attrs["ceil_mode"],
    )


def _flatten(x, *, axis):
    return x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))


def _split(attrs, output_count):
    sizes = tuple(attrs["split"])
    if not sizes or len(sizes) != output_count:
        raise ValueError("Split requires explicit section sizes in its attributes")

    def apply(x, sections=None):
        if sections is not None:
            raise ValueError("Split does not support a section sizes tensor")
        return torch.split(x, sizes, dim=attrs["axis"])

    return apply


def _batch_norm(attrs):
    if attrs["training_mode"]:
        raise ValueError("only inference BatchNorm is supported")

    def apply(x, scale, shift, mean, variance):
        return F.batch_norm(x, mean, variance, scale, shift, eps=attrs["epsilon"])

    return apply


def _pad(attrs):
    mode = {"CONSTANT": "constant", "EDGE": "replicate", "REFLECT": "reflect"}.get(attrs["mode"].name)
    if mode is None:
        raise ValueError("Pad supports constant, edge, and reflect modes")

    def apply(x, pads=None, value=None, axes=None):
        return kernels._pad(
            x, attrs["pads"] if pads is None else pads,
            attrs["constant_value"] if value is None else value.item(),
            attrs["axes"] if axes is None else axes, mode=mode,
        )

    return apply


def _reshape(attrs):
    def apply(x, shape=None):
        if shape is None:
            shape = attrs["shape"]
            if not shape:
                raise ValueError("Reshape requires a shape")
        return kernels._reshape(x, shape, allow_zero=attrs["allow_zero"])

    return apply


def _gather(attrs):
    indices = None
    if attrs["indices"]:
        indices = tuple(attrs["indices"])

    def apply(x, index=None):
        if index is None:
            if indices is None:
                raise ValueError("Gather requires indices")
            index = torch.tensor(indices, dtype=torch.int64, device=x.device).reshape(
                attrs["gathered_shape"]
            )
        return kernels._gather(x, index, axis=attrs["axis"])

    return apply


def _resize(attrs):
    mode = attrs["interpolation_mode"].name
    coordinate = attrs["coordinate_transformation_mode"].name
    axes = tuple(attrs["axes"])
    region = tuple(attrs["roi"])
    if attrs["aspect_ratio"].name != "STRETCH" or attrs["padding_mode"].name != "EDGE":
        raise ValueError("Resize requires stretch aspect ratio and edge padding")
    if attrs["antialias"] or attrs["exclude_outside"]:
        raise ValueError("Resize antialias and exclude_outside are unsupported")
    if coordinate not in {"HALF_PIXEL", "ASYMMETRIC", "ALIGN_CORNERS"}:
        raise ValueError(f"unsupported Resize coordinate mode {coordinate}")
    if mode not in {"LINEAR", "FLOOR", "CEIL", "ROUND_PREFER_FLOOR", "ROUND_PREFER_CEIL"}:
        raise ValueError(f"unsupported Resize interpolation {mode}")
    if mode == "LINEAR" and coordinate == "ASYMMETRIC":
        raise ValueError("linear Resize with asymmetric coordinates is unsupported")

    def apply(x, roi=None, scales=None, sizes=None):
        # Aidge's shape inference fills the attribute with the default full ROI.
        rank = len(axes) if axes else x.ndim
        full_region = (0,) * rank + (1,) * rank
        if roi is not None or (region and region != full_region):
            raise ValueError("Resize does not support a custom ROI")
        if (scales is None) == (sizes is None):
            raise ValueError("Resize requires exactly one scales or sizes tensor")
        return kernels._resize(x, scales, sizes, axes, mode, coordinate)

    return apply


def _clip(attrs):
    def apply(x, lower=None, upper=None):
        return torch.clamp(
            x, min=attrs["min"] if lower is None else lower.item(),
            max=attrs["max"] if upper is None else upper.item(),
        )

    return apply


def _axes_call(kind, attrs):
    def apply(x, axes=None):
        return kernels._axes_call(
            x, attrs["axes"] if axes is None else axes, unsqueeze=kind == "Unsqueeze",
        )

    return apply


def _cast(attrs):
    target = attrs["target_type"].name
    if target not in DTYPES:
        raise ValueError(f"unsupported Cast target dtype {target}")
    return lambda x: x.to(dtype=DTYPES[target])


def _mod(attrs):
    if attrs["fmod"]:
        return torch.fmod

    def apply(x, y):
        if x.is_floating_point() or y.is_floating_point():
            raise ValueError("floating-point Mod requires fmod=True")
        return torch.remainder(x, y)

    return apply


def _shape(x, *, start, end):
    return torch.tensor(x.shape[start:end + 1 or None], dtype=torch.int64, device=x.device)


def _convolution(function, attrs):
    return partial(
        function, stride=tuple(attrs["stride_dims"]),
        dilation=tuple(attrs["dilation_dims"]),
    )


_CONFIGURED = {
    "AvgPooling2D": lambda attrs, count: _pool("AvgPooling2D", attrs, count),
    "BatchNorm2D": lambda attrs, _: _batch_norm(attrs),
    "Cast": lambda attrs, _: _cast(attrs),
    "Clip": lambda attrs, _: _clip(attrs),
    "Concat": lambda attrs, _: lambda *inputs: torch.cat(inputs, dim=attrs["axis"]),
    "Conv1D": lambda attrs, _: _convolution(F.conv1d, attrs),
    "Conv2D": lambda attrs, _: _convolution(F.conv2d, attrs),
    "Conv3D": lambda attrs, _: _convolution(F.conv3d, attrs),
    "Flatten": lambda attrs, _: partial(_flatten, axis=attrs["axis"]),
    "Gather": lambda attrs, _: _gather(attrs),
    "LeakyReLU": lambda attrs, _: lambda x: F.leaky_relu(x, attrs["negative_slope"]),
    "LogSoftmax": lambda attrs, _: partial(torch.log_softmax, dim=attrs["axis"]),
    "MaxPooling2D": lambda attrs, count: _pool("MaxPooling2D", attrs, count),
    "Mod": lambda attrs, _: _mod(attrs),
    "Pad": lambda attrs, _: _pad(attrs),
    "Reshape": lambda attrs, _: _reshape(attrs),
    "Resize": lambda attrs, _: _resize(attrs),
    "Shape": lambda attrs, _: partial(_shape, start=attrs["start"], end=attrs["end"]),
    "Softmax": lambda attrs, _: partial(torch.softmax, dim=attrs["axis"]),
    "Split": _split,
    "Squeeze": lambda attrs, _: _axes_call("Squeeze", attrs),
    "Transpose": lambda attrs, _: lambda x: x.permute(attrs["output_dims_order"]),
    "Unsqueeze": lambda attrs, _: _axes_call("Unsqueeze", attrs),
}

SUPPORTED_OPERATORS = tuple(sorted({"Producer", *DIRECT, *_CONFIGURED}))


def bind(kind, attrs, output_count):
    """Prepare a callable for a node's attributes and number of live outputs."""
    if kind in DIRECT:
        return DIRECT[kind]
    if kind in _CONFIGURED:
        return _CONFIGURED[kind](attrs, output_count)
    raise ValueError(f"unsupported operator {kind}")


def result_tensors(kind, result, output_count):
    """Normalize scalar and multi-output results into a tuple of tensors."""
    outputs = result if kind == "Split" or output_count > 1 else (result,)
    if len(outputs) != output_count:
        raise ValueError(f"expected {output_count} kernel outputs, got {len(outputs)}")
    return tuple(outputs)
