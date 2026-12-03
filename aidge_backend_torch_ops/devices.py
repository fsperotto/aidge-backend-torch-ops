"""Device selection and host-buffer interoperability with Aidge."""

import re

import numpy as np
import torch

from .catalogue import DTYPES


def resolve_device(device):
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", str(device)):
        raise ValueError(f"unsupported Torch device {device!r}; use cpu, cuda, or cuda:N")
    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"Torch device {target} requires an available CUDA runtime")
        index = torch.cuda.current_device() if target.index is None else target.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"Torch CUDA device {index} is unavailable")
        target = torch.device("cuda", index)
    return target


def cpu_view(tensor):
    """Borrow an Aidge CPU buffer. Callers must keep it allocated and treat inputs as read-only."""
    if tensor.backend != "cpu" or tensor.dtype.name not in DTYPES:
        raise ValueError(f"expected a supported Aidge CPU tensor, got {tensor.backend} {tensor.dtype}")
    array = np.asarray(tensor)
    # Aidge may publish a platform-specific long/long-long dtype alias.
    return torch.from_numpy(array.view(np.dtype(array.dtype.name)))
