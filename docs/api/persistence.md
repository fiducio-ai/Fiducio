# API: Persistence

Fiducio saves a single `torch.save` payload containing format metadata, the
Fiducio version, a stable calibrator id, the constructor configuration and the
learned state. Loading resolves the id through an internal **controlled
registry** and never imports an arbitrary module path stored in the file. By
default files are read with `weights_only=True` and onto CPU. Paths may be
`str`, `bytes` or `os.PathLike`; empty and directory paths raise a clear error.

Saving requires the calibrator's **exact class** to be registered. A subclass
that overrides the maths must be decorated with
`@fiducio.registry.register_calibrator("my_id")`, otherwise `save_calibrator`
raises instead of silently writing the parent's id (which would reload as the
parent class). Registering a class under a second id adds an alias; the first
id remains the one written to files.

!!! warning
    Only load calibrator files from sources you trust. See the project
    [security policy](https://github.com/fiducio-ai/Fiducio/blob/main/SECURITY.md).

::: fiducio.save_calibrator

::: fiducio.load_calibrator

## Registry

::: fiducio.registered_ids

::: fiducio.get_calibrator_class

::: fiducio.registry.register_calibrator
