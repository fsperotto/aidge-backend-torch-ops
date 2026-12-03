"""Run Torch kernels through the Aidge native scheduler."""

BACKEND = "torch"


def register(device="cpu"):
    """Register Torch kernels for a compute device and return the Aidge backend name."""
    from .backend import register_backend
    from .devices import resolve_device

    return register_backend(resolve_device(device))


__all__ = ["BACKEND", "register"]
