"""Torch implementations of the adapted operators from aidge-export-torch-script."""

import math

import torch
from torch.nn import functional as F


def _gather(x, indices, *, axis):
    axis = axis if axis >= 0 else axis + x.ndim
    selection = (slice(None),) * axis + (indices.to(dtype=torch.long),)
    return x[selection]


def _pad(x, pads, value, axes, *, mode):
    if isinstance(pads, torch.Tensor):
        pads = pads.tolist()
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    if not axes:
        axes = range(x.ndim - len(pads) // 2, x.ndim)
    if len(pads) != 2 * len(axes):
        raise ValueError("Pad expects a start and end value for each axis")
    pairs = [(0, 0)] * x.ndim
    for axis, pair in zip(axes, zip(pads[:len(axes)], pads[len(axes):])):
        pairs[axis] = pair
    if mode == "constant":
        return F.pad(x, tuple(amount for pair in reversed(pairs) for amount in pair),
                     value=float(value))
    for axis, (front, back) in enumerate(pairs):
        if not (front or back):
            continue
        length = x.shape[axis]
        positions = torch.arange(-front, length + back, device=x.device)
        if mode == "replicate":
            positions = positions.clamp(0, length - 1)
        else:
            if front >= length or back >= length:
                raise ValueError("Reflect padding must be smaller than its input axis")
            positions = torch.where(
                positions < 0, -positions, torch.minimum(positions, 2 * length - 2 - positions)
            )
        x = x.index_select(axis, positions)
    return x


def _reshape(x, shape, *, allow_zero):
    if isinstance(shape, torch.Tensor):
        shape = shape.tolist()
    if not allow_zero:
        shape = [x.shape[i] if size == 0 else size for i, size in enumerate(shape)]
    return x.reshape(shape)


def _axes_call(x, axes, *, unsqueeze):
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    if not unsqueeze:
        return x.squeeze(tuple(axes)) if axes else x.squeeze()
    rank = x.ndim + len(axes)
    for axis in sorted(axis + rank if axis < 0 else axis for axis in axes):
        x = x.unsqueeze(axis)
    return x


def _resize(x, scales, sizes, axes, mode, coordinate):
    axes = tuple(axis + x.ndim if axis < 0 else axis for axis in axes) or tuple(range(x.ndim))
    input_sizes = tuple(x.shape[axis] for axis in axes)
    use_sizes = scales is None
    if use_sizes:
        sizes = sizes.tolist()
        scales = [out / old for out, old in zip(sizes, input_sizes)]
    else:
        scales = scales.tolist()
        sizes = [math.floor(old * scale) for old, scale in zip(input_sizes, scales)]
    if len(axes) != len(sizes) or len(axes) != len(scales):
        raise ValueError("Resize expects one size or scale per axis")

    if mode == "LINEAR":
        spatial_axes = tuple(range(2, x.ndim))
        changed = dict(zip(axes, zip(input_sizes, sizes, scales)))
        if x.ndim not in (3, 4, 5) or any(
            axis not in spatial_axes and (old != new or scale != 1)
            for axis, (old, new, scale) in changed.items()
        ):
            raise ValueError("linear Resize requires NCW, NCHW, or NCDHW spatial axes")
        mode = {3: "linear", 4: "bilinear", 5: "trilinear"}[x.ndim]
        factors = tuple(changed[axis][2] if axis in changed else 1.0 for axis in spatial_axes)
        if use_sizes or coordinate == "ALIGN_CORNERS":
            target = tuple(changed[axis][1] if axis in changed else x.shape[axis]
                           for axis in spatial_axes)
            return F.interpolate(x, size=target, mode=mode, align_corners=coordinate == "ALIGN_CORNERS")
        return F.interpolate(x, scale_factor=factors, mode=mode, align_corners=False)

    # Construct ONNX coordinates explicitly, including the requested nearest tie rule.
    for axis, old, size, scale in zip(axes, input_sizes, sizes, scales):
        positions = torch.arange(size, device=x.device, dtype=torch.float64)
        if coordinate == "HALF_PIXEL":
            positions = (positions + 0.5) / scale - 0.5
        elif coordinate == "ALIGN_CORNERS":
            positions *= (old - 1) / max(size - 1, 1)
        else:
            positions /= scale
        if mode == "FLOOR":
            indices = positions.floor()
        elif mode == "CEIL":
            indices = positions.ceil()
        elif mode == "ROUND_PREFER_FLOOR":
            indices = (positions - 0.5).ceil()
        else:
            indices = (positions + 0.5).floor()
        x = x.index_select(axis, indices.clamp(0, old - 1).long())
    return x


def _max_pool2d(x, kernel_size, *, stride, dilation, ceil_mode):
    values, indices = F.max_pool2d(
        x, kernel_size, stride=stride, dilation=dilation,
        ceil_mode=ceil_mode, return_indices=True,
    )
    # Aidge indices address the entire input tensor, including batch and channel.
    planes = torch.arange(x.shape[0] * x.shape[1], device=x.device)
    offsets = planes.reshape(x.shape[0], x.shape[1], 1, 1) * (x.shape[2] * x.shape[3])
    return values, indices + offsets
