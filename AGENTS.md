# Aidge Torch operator backend

- Keep kernels and attribute bindings aligned with aidge-export-torch-script. Keep kernel dispatch usable without registering an Aidge backend.
- Registration is explicit. Keep Aidge port storage on CPU and use scoped Torch views. Kernels must treat borrowed inputs as read-only. Check output shape and dtype before copying into Aidge buffers.
- Use explicit per-device registration for CUDA to avoid changing the device of existing schedules. Test buffer aliasing and native scheduler parity, including mixed dtypes and multiple outputs.
