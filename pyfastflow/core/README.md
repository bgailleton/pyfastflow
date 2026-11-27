# Core

Composition and runtime tools for PyFastFlow.

`core` is the framework beneath PyFastFlow's geomorphology modules. It does
not implement a flow-routing, flooding, or landscape-evolution method itself.
Instead, it provides the common machinery for assembling those building
blocks into a simulation: kernel and helper recipes, the parameters and
data their names resolve to, sequences of launches and host steps, and
models owning all of it, compiled for a chosen backend.

Most scientific workflows start in `grid`, `flow`, or `graphflood`. Come here
when you are composing those pieces into a custom simulation, or adding a
reusable building block of your own.

## Model, context and pool

**`model/`** describes a computation: `Kernel` / `Helper` / `Group` recipes
(a template plus named parts), `Sequence` (kernels, host steps and loops),
`Namespace` and `compile_sequence` (names resolved to Parameters and data,
compiled per backend) and `Model`, the base class of every stateful model
(declared dimensions, configs, parameters, data, groups, structures and
sequences).

**`context/`** is the backend and value layer: `Backend`, `Parameter` and its
`const` / `scalar` / `field` modes, backend intrinsics, template contracts,
run-time `Extent`s and the error hierarchy.

**`pool/`** manages backend array storage. It allocates and reuses typed,
shaped buffers, and tracks who owns them. The same pool serves long-lived
model data and temporary working arrays.
