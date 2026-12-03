"""Connect the Torch kernels to Aidge's operator and storage registries."""

from threading import Lock

import aidge_core as ai
import numpy as np
import torch

from . import BACKEND
from .catalogue import DTYPES, SUPPORTED_OPERATORS, bind, result_tensors, validate_layout
from .devices import cpu_view


_OPERATOR_TYPES = tuple(kind for kind in SUPPORTED_OPERATORS if kind != "Producer")
_registration_lock = Lock()
_registered = set()


class _TorchImplementation(ai.OperatorImpl):
    def __init__(self, operator, kind, backend, device):
        super().__init__(operator, backend)
        self._kind = kind
        self._device = device

    def _view(self, tensor, port):
        if not isinstance(tensor, ai.Tensor):
            raise TypeError(f"{port} requires an Aidge tensor")
        try:
            return cpu_view(tensor)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{port}: {error}") from error

    @torch.no_grad()
    def forward(self):
        operator = self.get_operator()
        try:
            self._forward(operator)
        except (IndexError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(f"{self._kind}: Torch kernel failed: {error}") from error

    def _forward(self, operator):
        validate_layout(self._kind, operator.get_input(0))
        inputs = []
        for index in range(operator.nb_inputs()):
            tensor = operator.get_input(index)
            if tensor is None and operator.is_optional_input(index):
                inputs.append(None)
            else:
                inputs.append(self._view(tensor, f"input {index}").to(self._device))

        output_count = operator.nb_outputs()
        outputs = [
            self._view(operator.get_output(index), f"output {index}")
            for index in range(output_count)
        ]
        attrs = operator.attr.dict() if operator.attr is not None else {}
        kernel = bind(self._kind, attrs, output_count)
        results = result_tensors(self._kind, kernel(*inputs), output_count)
        for index, (result, output) in enumerate(zip(results, outputs)):
            if result.shape != output.shape or result.dtype != output.dtype:
                raise ValueError(
                    f"output {index} expects {output.shape} {output.dtype}, "
                    f"kernel returned {result.shape} {result.dtype}"
                )
        for result, output in zip(results, outputs):
            output.copy_(result)


def _factory(kind, backend, device):
    def make_impl(operator):
        return _TorchImplementation(operator, kind, backend, device)

    return make_impl


def _boolean_storage(_size, dims):
    # Aidge registers CPU bool storage but exposes no TensorImpl_cpu_boolean class.
    return ai.Tensor(np.empty(dims, dtype=bool)).impl


def register_backend(device):
    backend = BACKEND if device.type == "cpu" else f"{BACKEND}_cuda_{device.index}"
    with _registration_lock:
        if backend in _registered:
            return backend

        registrars = {kind: getattr(ai, f"register_{kind}Op") for kind in _OPERATOR_TYPES}
        storage = {
            name: _boolean_storage if name == "boolean" else getattr(ai, f"TensorImpl_cpu_{name}")
            for name in DTYPES
        }
        if backend in ai.Tensor.get_available_backends() or any(
            backend in getattr(ai, f"get_keys_{kind}Op")() for kind in _OPERATOR_TYPES
        ):
            raise RuntimeError(f"Aidge backend {backend!r} is already registered")

        for name, factory in storage.items():
            ai.register_Tensor((backend, getattr(ai.dtype, name)), factory)
        for kind, registrar in registrars.items():
            registrar(backend, _factory(kind, backend, device))
            ai.register_ProdConso([backend, kind], ai.ProdConso.default_model)
        _registered.add(backend)
        return backend
