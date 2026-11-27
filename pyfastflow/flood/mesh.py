"""Models on an adaptive mesh: the hosts every quadtree and Voronoi model
shares, over a geometry component.

``MeshHost`` is the host mixin of a ``Model`` (``pyfastflow.core.model``)
whose mesh is the structure ``tree``, built from the finest bed raster
``dem`` and the mesh options: the bed (``bed``, ``z``), the depth view
``h``, ``to_raster``, the cell areas (``area``), the source and hold maps
(``source_map``, ``hold_map``) and the update flags from the solution
(``indicator``, ``flags``, over the model's ``quantity``). Its constructor
takes the mesh arguments, the model configs and the values its parameters
take.

``MeshFlood`` is ``MeshHost`` and ``Model`` for a transient flood, its
group the model group ``grid``. It holds what does not depend
on the solver or on the geometry: the per-cell device views ``h`` and ``z``,
the clock (``time``, ``dt``, ``steps``), ``run``, ``reset``, the volume
balance (``volume``, ``outflow``, ``cut``, ``mass_error``), rain and
discharge sources over a changing active area (``set_rain``,
``set_source``, ``rain_total``, ``rain_volume``, ``source_total``,
``source_volume``), and refinement from the solution (``quantity``,
``indicator``, ``flags``, ``refine``).

A solver model sets the class attributes:

``geometry``
    ``TreeGeometry()`` or ``VoronoiGeometry()``; its ``declare(d)`` adds
    the dims, the structure and the group, so the solver's ``declare``
    calls ``super().declare(d)`` first.
``zeroed``
    The data filled with 0 at construction (with ``source``) and by
    ``reset``.
``C_TIME``, ``C_DT``, ``K_STEP``, ``B_OUT``, ``B_CUT``
    Indices of time and time step in the data ``clock``, of the step count
    in ``control``, of the outlet and floor volumes in ``budget``.
``rain_param``
    The parameter the rain rate (m/s) is written to.

It may override ``_put_rain(rain)`` (the rain from now on, default a
rate in ``rain_param``) and ``_mesh_changed()`` (after a tree update that
took place). On a Voronoi mesh it defines ``_regrid(level_map)`` (move the
state to the new grid through ``_regrid_water``; False when it does not
fit), which ``regrid`` and ``refine`` run. It defines ``velocity()`` (device arrays u, v per cell, used by the
quantities ``u``, ``v``, ``speed``, ``q``) and the sequence ``_step`` (one
time step). Its constructor calls ``MeshFlood.__init__`` with the mesh
arguments, its configs and the values its parameters take.

A geometry gives the structure options and build (``build``, ``options``;
``declare`` adds them with the dims and the group), the cell bed and
initial z (``bed``), the cell areas in units of dx^2 (``area``), the source
and hold maps (``maps``) and the per-cell discharge of the source map
(``source``), the cells a hold map keeps fine (``held``) and the mesh update
from per-cell flags (``update``, False when it does not fit, with the
model's ``stop_reason`` set): ``TreeGeometry`` splits and merges leaves
(``DynamicQuadtree.adapt``, moving the data of ``transfer_fields("tree")``);
``VoronoiGeometry`` rebuilds the grid from the level map the flags ask for,
through the model's ``_regrid(level_map)`` (``regrid_state`` moves the
water and per-cell vectors with ``Voronoi.regrid_water``). A leaf straddling the footprint is
active as a whole until it is refined, so the rain area changes at
refinements; the rain volume integrates it over time. A source is the sum
of the raster cells a cell covers (tree) or whose centre lies in it
(Voronoi), so its total does not change with the mesh.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.core.model import REQUIRED, BorrowedParams, Model
from pyfastflow.quadtree import (DynamicQuadtree, check_conditions, condition_flags, condition_names,
                                 footprint, hold_flags, split_priority, transfer)

MESH_OPTIONS = {"level_map": REQUIRED, "dx": REQUIRED, "max_level": None, "capacity": None,
                "outlet_mask": None, "nodata_mask": None}
"""Structure options of every mesh (``Declarations.structure``)."""


class _Geometry:
    options = MESH_OPTIONS

    def build(self, be, pool, **options):
        raise NotImplementedError

    def declare(self, d):
        d.dim("ny").dim("nx")
        d.config("ny").config("nx")
        d.structure("tree", self.build, options=self.options, dims=lambda tree: tree.dims)
        d.group("grid", lambda be, *, tree, **_: tree.group,
                lambda be, pool, *, tree, **_: BorrowedParams(tree.parameters))

    @staticmethod
    def _mesh(level_map, max_level, capacity, outlet_mask, nodata_mask):
        top = int(level_map.max()) if max_level is None else int(max_level)
        capacity = level_map.size // 2 if capacity is None else int(capacity)
        options = {} if outlet_mask is None else {"outlet_mask": outlet_mask}
        if nodata_mask is not None:
            options["nodata_mask"] = nodata_mask
        return top, capacity, options


class TreeGeometry(_Geometry):
    """D4 ``DynamicQuadtree`` mesh (module docstring); option ``bed_percentile``
    (a leaf's bed is this percentile of its finest cells, None: their mean)."""

    def build(self, be, pool, *, level_map, dx, max_level, capacity, outlet_mask, nodata_mask):
        top, capacity, options = self._mesh(level_map, max_level, capacity, outlet_mask, nodata_mask)
        return DynamicQuadtree(be, pool, level_map, dx, top, topology="D4", capacity=capacity, **options)

    def bed(self, model, dem, nodata, *, bed_percentile=None):
        bed = transfer.bed_raster(dem, nodata is not None, bed_percentile)
        tree = model.tree
        z = cp.zeros(tree.capacity, model.real)
        z[: tree.n] = bed.sample(tree, tree.level, tree.x, tree.y, model.real)
        return bed, z

    def area(self, tree):
        return 4.0 ** tree.level.astype(cp.float64)

    def maps(self, model, raster, hold):
        model.source_map = None if raster is None else transfer.FromRaster(np.asarray(raster, np.float32), "sum")
        model.hold_map = None if hold is None else transfer.FromRaster(np.asarray(hold, np.float32), "max")

    def source(self, model, dtype):
        tree = model.tree
        out = cp.zeros(tree.capacity, dtype)
        out[: tree.n] = model.source_map.sample(tree, tree.level, tree.x, tree.y, dtype)
        return out

    def held(self, model, flags):
        return flags if model.hold_map is None else hold_flags(model.tree, flags, model.hold_map)

    def update(self, model, flags):
        tree = model.tree
        flags, model.left_unsplit = tree.fit_flags(flags, lambda: split_priority(
            tree, model.quantity, model.criterion, model.threshold, model.hold_map))
        try:
            tree.adapt(flags, model.transfer_fields("tree"))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            model.stop_reason = str(error)
            return False
        return True


class VoronoiGeometry(_Geometry):
    """``Voronoi`` mesh with faces (module docstring); structure options
    ``jitter``, ``seed`` and ``slots`` (``pyfastflow.voronoi.Voronoi``, link
    slots per cell, default ``slots``); option ``bed_percentile`` (a cell's
    bed is this percentile of the finest cells it holds, None: their mean)."""

    def __init__(self, slots=32):
        self.options = {**MESH_OPTIONS, "jitter": 0.5, "seed": 0, "slots": int(slots)}

    def build(self, be, pool, *, level_map, dx, max_level, capacity, outlet_mask, nodata_mask, jitter, seed,
              slots):
        from pyfastflow.voronoi import Voronoi

        top, capacity, options = self._mesh(level_map, max_level, capacity, outlet_mask, nodata_mask)
        return Voronoi(be, pool, level_map, dx, top, jitter=jitter, seed=seed, capacity=capacity,
                       slots=slots, faces=True, **options)

    def bed(self, model, dem, nodata, *, bed_percentile=None):
        from pyfastflow.voronoi import FilledRaster

        if bed_percentile is not None:
            bed = transfer.FromRaster(dem, "percentile", q=float(bed_percentile))
        else:
            bed = transfer.FromRaster(dem, "mean") if nodata is None else FilledRaster(dem)
        return bed, model.tree.from_raster(dem, mode=bed.op, dtype=model.real, q=bed.q)

    def area(self, tree):
        return tree.area.astype(cp.float64)

    def maps(self, model, raster, hold):
        model.source_map = None if raster is None else transfer.FromRaster(np.asarray(raster, np.float32), "sum")
        model.hold_map = None if hold is None else np.asarray(hold, np.float32)

    def source(self, model, dtype):
        return model.tree.from_raster(model.source_map.raster, mode="sum", dtype=dtype)

    def held(self, model, flags):
        if model.hold_map is None:
            return flags
        tree = model.tree
        held = tree.from_raster(model.hold_map, mode="max", dtype=cp.float32)[: tree.n] != 0
        flags[held & (flags < 0)] = 0
        flags[held & (tree.level > 0) & tree.active] = 1
        return flags

    def level_map(self, tree, flags):
        """The level raster per-cell update flags ask for."""
        field = cp.zeros(tree.capacity, cp.int32)
        field[: tree.n] = tree.level.astype(cp.int32) - cp.asarray(flags).astype(cp.int32)
        return tree.leaf_raster(field).astype(np.int32)

    def update(self, model, flags):
        return model._regrid(self.level_map(model.tree, flags))

    def regrid_state(self, model, level_map, vectors=(), fields=()):
        """Move depth and per-cell ``vectors`` (and ``fields``) to the grid of
        ``level_map`` (``Voronoi.regrid_water``); returns ``(moved, lost)``."""
        return model.tree.regrid_water(model.h, model.z, model.bed, level_map, vectors=vectors, fields=fields)


class MeshHost:
    """Host of a model on an adaptive mesh (module docstring); mixed before
    ``Model``."""

    geometry = None
    source_map = None
    hold_map = None

    def __init__(self, be, dem, dx, *, levels, max_level, capacity, outlet_mask, nodata_mask, criterion,
                 threshold, coarsen_below, refine_neighbours, precision="f32", mesh=None, config=None,
                 params=None):
        mesh = dict(mesh or {})
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float64 if precision == "f64" else np.float32), nodata_mask)
        level_map = levels if isinstance(levels, np.ndarray) else np.full(dem.shape, levels, np.int32)
        structure = {k: mesh.pop(k) for k in tuple(mesh) if k in self.geometry.options}
        super().__init__(be, level_map=level_map, dx=dx, max_level=max_level, capacity=capacity,
                         outlet_mask=outlet_mask, nodata_mask=nodata, **structure, **(config or {}))
        self.criterion, self.threshold = criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below, self.dx = coarsen_below, float(dx)
        self.real = cp.float64 if precision == "f64" else cp.float32
        for name, value in (params or {}).items():
            self.accessor(name).set(value)
        self.bed, z = self.geometry.bed(self, dem, nodata, **mesh)
        self.z[...] = z
        self.stop_reason = None
        self.left_unsplit = 0

    def _field(self, name):
        return self._handle(name).array.reshape(-1)

    @property
    def h(self):
        """Water depth per cell, as a device array of ``capacity`` entries."""
        return self._field("h")

    @property
    def z(self):
        """Bed elevation per cell."""
        return self._field("z")

    def to_raster(self, field):
        """Return a per-cell field as a host array on the finest raster."""
        return self.tree.to_raster(field)

    def area(self):
        """Cell areas, ``n`` entries."""
        return (self.dx * self.dx) * self.geometry.area(self.tree)

    def indicator(self):
        """Return the first refinement quantity per current cell."""
        return self.quantity(condition_names(self.criterion)[0])

    def flags(self):
        """Return the per-cell update flags for the current state."""
        return self.geometry.held(self, condition_flags(self.tree, self.quantity, self.criterion, self.threshold,
                                                        self.coarsen_below, self.refine_neighbours))


class MeshFlood(MeshHost, Model):
    """Host of a flood on an adaptive mesh (module docstring)."""

    zeroed = ()
    rain_param = "rainfall"
    C_TIME, C_DT, K_STEP, B_OUT, B_CUT = 0, 1, 1, 0, 1

    @classmethod
    def declare(cls, d):
        if cls.geometry is not None:
            cls.geometry.declare(d)

    def __init__(self, be, dem, dx, rain, *, levels, max_level, capacity, outlet_mask, nodata_mask,
                 criterion, threshold, coarsen_below, refine_neighbours, precision, mesh=None,
                 config=None, params=None):
        super().__init__(be, dem, dx, levels=levels, max_level=max_level, capacity=capacity,
                         outlet_mask=outlet_mask, nodata_mask=nodata_mask, criterion=criterion,
                         threshold=threshold, coarsen_below=coarsen_below, refine_neighbours=refine_neighbours,
                         precision=precision, mesh=mesh, config={"precision": precision, **(config or {})},
                         params=params)
        self._put_rain(rain)
        for name in self.zeroed + ("source",):
            self._handle(name).array.fill(0)
        self._rain_reset()

    def set_time_step(self, dt=None, cfl=None, dt_max=None):
        """Change the time step's values, within the ``time_step`` the flood was made with."""
        for name, value in (("dt", dt), ("cfl", cfl), ("dt_max", dt_max)):
            if value is not None:
                self.accessor(name).set(float(value))

    def reset(self):
        """Back to dry at time zero on the current mesh; the balance restarts."""
        for name in self.zeroed:
            self._handle(name).array.fill(0)
        self.stop_reason = None
        self.left_unsplit = 0
        self._rain_reset()

    @property
    def time(self):
        """Simulated time, in s."""
        return float(self._field("clock")[self.C_TIME])

    @property
    def dt(self):
        """Last time step, in s."""
        return float(self._field("clock")[self.C_DT])

    @property
    def steps(self):
        """Time steps run."""
        return int(self._field("control")[self.K_STEP])

    def run(self, n=1):
        """Advance ``n`` time steps."""
        self._step(int(n))

    def volume(self):
        """Water volume on the domain, in m3."""
        return float((self.h[: self.tree.n].astype(cp.float64) * self.area()).sum())

    def outflow(self):
        """Volume gone through the outlets, in m3."""
        return float(self._field("budget")[self.B_OUT])

    def cut(self):
        """Volume removed by the depth floor, in m3 (negative: added to fill a deficit)."""
        return float(self._field("budget")[self.B_CUT])

    def mass_error(self):
        """Return ``volume - rain + outflow + cut``, in m3; zero for a closed balance."""
        return self.volume() - self.rain_volume() - self.source_volume() + self.outflow() + self.cut()

    # ------------------------------------------------------------ rain, sources

    def set_rain(self, rain):
        """Set the rain rate (m/s) from now on; the rain volume counts the old rate until now."""
        self._rain_tree_changed()
        self._put_rain(rain)
        self._rain_flux = self.rain_total()

    def _put_rain(self, rain):
        """Rain from now on, no budget."""
        self.rain_rate = float(rain)
        self.accessor(self.rain_param).set(self.rain_rate)

    def _mesh_changed(self):
        """Called after a tree update that took place, once the rain is counted."""

    def _structures_loaded(self):
        """``load_state`` replaced the tree: count the rain on it, then ``_mesh_changed``."""
        self._rain_tree_changed()
        self._mesh_changed()

    def _rain_reset(self):
        self._rained, self._rain_from, self._rain_flux = 0.0, 0.0, self.rain_total()
        self._sourced, self._source_rate = 0.0, self.source_total()

    def _rain_tree_changed(self):
        now = self.time
        self._rained += self._rain_flux * (now - self._rain_from)
        self._sourced += self._source_rate * (now - self._rain_from)
        self._rain_from, self._rain_flux = now, self.rain_total()
        self._source_rate = self.source_total()

    def set_source(self, raster=None, hold=None):
        """Set the discharge entering the domain, from now on.

        Parameters
        ----------
        raster : ndarray, shape (ny, nx), optional
            Discharge per finest cell, in m3/s. ``None``: no source.
        hold : ndarray, shape (ny, nx), optional
            Non-zero cells: the cells over them split down to level 0 at the
            next refinement and never merge.
        """
        self.geometry.maps(self, raster, hold)
        field = self._field("source")
        field[...] = 0 if self.source_map is None else self.geometry.source(self, self.real)
        self._rain_tree_changed()

    def source_total(self):
        """Discharge entering the domain now, in m3/s."""
        return float(self._field("source")[: self.tree.n][self.tree.active].astype(cp.float64).sum())

    def source_volume(self):
        """Volume brought in by the sources so far, in m3."""
        return self._sourced + self._source_rate * (self.time - self._rain_from)

    def active_area(self):
        """Area of the cells that are not no-data, in m2."""
        return float(self.area()[self.tree.active].sum())

    def rain_total(self):
        """Rain entering the domain now, in m3/s: the rate over the active area."""
        return self.rain_rate * self.active_area()

    def rain_volume(self):
        """Volume rained so far, in m3."""
        return self._rained + self._rain_flux * (self.time - self._rain_from)

    # ------------------------------------------------------------ refinement

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current cell."""
        n = self.tree.n
        if name == "h":
            return cp.abs(self.h[:n])
        u, v = self.velocity()
        if name == "u":
            return cp.abs(u[:n])
        if name == "v":
            return cp.abs(v[:n])
        speed = cp.sqrt(u[:n] ** 2 + v[:n] ** 2)
        return speed * cp.abs(self.h[:n]) if name == "q" else speed

    def refine(self, flags=None):
        """Update the mesh from ``flags`` (default: the criterion); return the cell count.

        On a tree, splits go by how far a leaf is over its conditions until the
        leaf capacity is full; ``left_unsplit`` counts those left out. When the
        update does not fit, the mesh stays as it is and ``stop_reason`` tells why.
        """
        applied = self.geometry.update(self, self.flags() if flags is None else flags)
        self._rain_tree_changed()
        if applied:
            self._mesh_changed()
        return self.tree.n

    def regrid(self, level_map):
        """Replace a Voronoi grid from a level map and move the state; return the cell count."""
        self._regrid(level_map)
        self._rain_tree_changed()
        return self.tree.n

    def _regrid_water(self, level_map, vectors):
        """``regrid_state`` with the lost volume into the floor volume; the
        moved ``vectors``, or None when the grid does not fit (``stop_reason``)."""
        try:
            moved, lost = self.geometry.regrid_state(self, level_map, vectors, self.transfer_fields("tree"))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            return None
        self._field("budget")[self.B_CUT] += lost
        return moved


__all__ = ["MESH_OPTIONS", "MeshFlood", "MeshHost", "TreeGeometry", "VoronoiGeometry"]
