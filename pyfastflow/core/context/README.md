# Context

The backend and value layer beneath `core.model`.

A `Parameter` is one named, typed value whose mode says where it lives:
`const` (a literal in the generated code), `scalar` (one device cell) or
`field` (one value per node). Templates read every mode as
`ctx.name.get(i)`, so a quantity can change mode without touching a kernel.
A `Backend` (`Backend.from_name("cupy" | "taichi" | "quadrants")`) supplies
the Parameter class, the pool, the dtypes and, on cupy, graph capture.

## Files

- `parameter.py` defines `Parameter` and its modes (the module docstring is
  the reference for the scheme).
- `backends.py` defines `Backend`, `require_backend` and the wrapping of
  caller-owned storage.
- `_closure_backend.py` provides the Taichi/Quadrants parameter device views.
- `taichi_backend.py` and `quadrants_backend.py` select it per backend.
- `cupy_backend.py` provides CuPy's parameter and the CUDA-source emission
  utilities `core.model.compile` uses.
- `contract.py` extracts the `ctx.*` chains a template reads.
- `ctx.py` names the reserved first template argument `ctx`.
- `bk.py` supplies the intrinsics available as `ctx.bk` in Taichi and
  Quadrants templates.
- `extent.py` defines `Extent`, a launch size set after compile (cupy).
- `errors.py` defines the exception hierarchy.
- `__init__.py` exports the public context API.
