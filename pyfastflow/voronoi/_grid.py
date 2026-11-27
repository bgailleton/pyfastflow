"""Host-side owner of a Voronoi grid.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from ..core import ArgumentError, require_backend
from ..core.model import BorrowedParams
from ..quadtree import DynamicQuadtree
from ..quadtree._ops import NODATA_BIT, OUT_BIT, linear_raster, side
from ..quadtree.transfer import FromRaster, Mean, resolve
from . import _build

_RASTER_MODES = ("mean", "sum", "min", "max", "nanmean", "leafmean", "percentile", "site")


def _raw(field):
    """Return the flat device array behind a cupy array, DataHandle or accessor."""
    return getattr(field, "array", field).reshape(-1)


class Conserved(Mean):
    """Mean over leaves for :meth:`Voronoi.regrid`, then a global rescale of the field.

    Its integral over cell polygons is the same after a regrid as before it. The
    correction is one factor over the whole grid: water still shifts locally.
    Meant for depth-like fields, not for elevations.
    """


class FilledRaster(FromRaster):
    """Raster rule for :meth:`Voronoi.regrid`: ``leafmean``, see :meth:`Voronoi.from_raster`."""

    def __init__(self, raster):
        super().__init__(raster, "nanmean")
        self.op = "leafmean"


class _Leaves(DynamicQuadtree):
    """Quadtree holding the sites, sized exactly unless told otherwise."""

    def _default_capacity(self, n):
        return n


class Voronoi:
    """Voronoi cells of one jittered site per leaf of a balanced quadtree.

    Parameters
    ----------
    be : Backend
        Target backend; must be ``cupy``.
    pool : Pool
        Pool that owns the topology storage.
    level_map : array, shape (ny, nx)
        Finest-resolution raster of the coarsest level allowed per cell. Level
        0 is the finest; a level ``l`` leaf has side ``dx * 2**l``. Values are
        clipped to ``[0, levels]``. See :class:`pyfastflow.quadtree.Quadtree`.
    dx : float
        Side of a level 0 leaf.
    levels : int
        Coarsest level.
    jitter : float, default=0.5
        Sites lie in the central ``jitter`` fraction of their leaf, per axis, in
        ``[0, 1)``. 0 keeps them at the centres: a uniform area is then a D4
        raster. Larger values remove the preferred flow directions, widen the
        range of cell shapes and bring sites closer: two sites may be as close
        as ``(1 - jitter)`` times the finest side.
    seed : int, default=0
        Seed of the site positions. A site depends on its leaf and the seed only.
    boundary : {"normal", "periodic_EW", "periodic_NS", "periodic_EW_NS"}
        Periodic axes must be a multiple of ``2**levels``.
    nodata_mask, outlet_mask : array, shape (ny, nx), optional
        Non-zero marks a finest cell. A cell is no-data when its whole leaf is,
        and an outlet when any cell of its leaf is. No-data cells still take
        part in the partition. Without ``outlet_mask``, cells with a face on a
        non-periodic domain edge are outlets.
    dx_mode : {"const", "scalar"}, default="const"
        Storage of ``dx``.
    capacity : int, optional
        Storage size in cells; defaults to the exact cell count.
    slots : int, optional
        Link slots per cell, at most 32; defaults to the exact slot count.
        :meth:`regrid` raises when the new grid needs more room than
        ``capacity`` or ``slots`` give.
    faces : bool, default=False
        Store the link normals and face midpoints and the cell scales that
        finite-volume kernels read: ``nbr_nx``, ``nbr_ny``, ``nbr_mx``, ``nbr_my``,
        ``border``, ``scale``, ``reach``. Adds 16 bytes per stored link and 12 per cell.

    Attributes
    ----------
    group : Group
        Device helpers; a kernel's part ``grid``.
    parameters : dict[str, Parameter]
        The parameters of ``group``, the namespace group ``grid``. The grid owns
        them: close every model and kernel using them before :meth:`close`.
    n, capacity : int
        Current and maximum cell count. Every per-cell field has ``capacity``
        entries. Entries from ``n`` on are isolated no-data outlets.
    n_links : int
        Stored directed links.
    topology : str
        ``"D8"``, the value models taking a tree expect for a grid walking its
        slots up to ``N_NEIGHBOURS``.
    stats : dict
        Facts about the last build: ``fallback_cells``, the cells needing more
        than two rings, and ``dropped_links``, tiny faces only one side reported.
    """

    dynamic = False
    topology = "D8"

    def __init__(self, be, pool, level_map, dx, levels, *, jitter=0.5, seed=0, boundary="normal",
                 nodata_mask=None, outlet_mask=None, dx_mode="const", capacity=None, slots=None, faces=False):
        be = require_backend(be)
        if be.family != "cupy":
            raise ArgumentError(f"Voronoi: cupy only, got backend family {be.family!r}")
        if not 0.0 <= float(jitter) < 1.0:
            raise ArgumentError(f"Voronoi: jitter must be in [0, 1), got {jitter}")
        if slots is not None and not 1 <= int(slots) <= 32:
            raise ArgumentError(f"Voronoi: slots must be in [1, 32], got {slots}")
        self._be, self._pool, self.faces = be, pool, bool(faces)
        self.jitter, self.seed = float(jitter), int(seed)
        self._levels, self.boundary, self.dx0 = int(levels), boundary, float(dx)
        self._dx_mode = dx_mode
        self._nodata_mask, self._outlet_mask = nodata_mask, outlet_mask
        self._has_nodata = nodata_mask is not None
        self._closed = False
        self._owner = None
        self._tree = self._leaves(level_map, capacity)
        try:
            built = self._geometry(self._tree)
            self.capacity = self._tree.capacity
            self.n_neighbours = built["colours"] if slots is None else int(slots)
            self._check_room(built)
            self._allocate()
            self._commit(self._tree, built)
        except Exception:
            self._tree.close()
            raise

        from . import make_voronoi_group

        self.group = make_voronoi_group(be, nodata=self._has_nodata)

    def _leaves(self, level_map, capacity):
        return _Leaves(self._be, self._pool, level_map, self.dx0, self._levels, topology="D8",
                       boundary=self.boundary, nodata_mask=self._nodata_mask, outlet_mask=self._outlet_mask,
                       dx_mode=self._dx_mode, capacity=capacity)

    def _sites(self, tree):
        """Return device f32 site offsets from each leaf's low corner."""
        level = tree.level.astype(cp.uint32)
        s = side(level).astype(cp.float32)

        def unit(salt):
            h = (tree.x.astype(cp.uint32) * cp.uint32(73856093)) ^ (tree.y.astype(cp.uint32) * cp.uint32(19349663))
            h = h ^ (level * cp.uint32(83492791)) ^ cp.uint32((self.seed * 2654435761 + salt) & 0xFFFFFFFF)
            h = (h ^ (h >> 15)) * cp.uint32(2246822519)
            h = (h ^ (h >> 13)) * cp.uint32(3266489917)
            h = h ^ (h >> 16)
            return (h >> 8).astype(cp.float32) / 16777216.0

        ox = s * (0.5 + self.jitter * (unit(0x9E37) - 0.5))
        oy = s * (0.5 + self.jitter * (unit(0x79B9) - 0.5))
        return ox, oy

    def _geometry(self, tree):
        """Return the cells and links of a leaf tree, on the device, without storing them."""
        n = tree.n
        ox, oy = self._sites(tree)
        table = 16
        while True:
            try:
                nb, length, mid_x, mid_y, area, border, stats = _build.build_cells(self._be, self._pool, tree, ox, oy, table)
                break
            except OverflowError as err:
                if table >= 32:
                    raise ArgumentError(f"Voronoi: {err}; lower jitter") from err
                table = 32
        u, v, width, mids, dropped = _build.links_from_cells(nb, length, mid_x, mid_y, table, n)
        x = tree.x.astype(cp.float64) + ox
        y = tree.y.astype(cp.float64) + oy
        dx, dy = x[u] - x[v], y[u] - y[v]
        dom = tree._dom
        if dom.periodic_x:
            dx = cp.where(cp.abs(dx) > dom.nx / 2, cp.abs(dx) - dom.nx, dx)
        if dom.periodic_y:
            dy = cp.where(cp.abs(dy) > dom.ny / 2, cp.abs(dy) - dom.ny, dy)
        dist = cp.sqrt(dx * dx + dy * dy)
        colour = _build.colour_edges(u, v, n)
        colours = int(colour.max()) + 1 if colour.size else 1
        if colours > 32:
            raise ArgumentError(f"Voronoi: {colours} slots needed, at most 32 fit; lower jitter")
        sided = ()
        if self.faces:
            sided = ((-dx / dist, dx / dist), (-dy / dist, dy / dist), (mids[0], mids[2]), (mids[1], mids[3]))
        ptr, adj, wid, dis, bits, *frames = _build.csr_from_links(u, v, width, dist, colour, n, sided)
        return {"frames": frames, "n": n, "ox": ox, "oy": oy, "area": area, "border": border, "ptr": ptr, "adj": adj,
                "width": wid, "dist": dis, "bits": bits, "colours": colours,
                "stats": {**stats, "dropped_links": dropped}}

    def _check_room(self, built):
        if built["n"] > self.capacity:
            raise ArgumentError(f"Voronoi: {built['n']} cells exceed capacity {self.capacity}; grid left unchanged")
        if built["colours"] > self.n_neighbours:
            raise ArgumentError(f"Voronoi: {built['colours']} slots exceed slots={self.n_neighbours}; grid left unchanged")

    def _allocate(self):
        cls = self._be.ParameterCls
        pool, cap = self._pool, self.capacity
        links = 6 * cap
        # A planar graph has fewer than 6 directed links per node.
        self.adj_capacity = links
        np_types = {"i32": "int32", "u8": "uint8", "u32": "uint32", "f32": "float32"}

        def field(name, dtype, size, fill=0):
            value = np.full(size, fill, dtype=np.dtype(np_types[dtype]))
            return cls(f"VOR_{name}", dtype=dtype, mode="field", value=value, pool=pool, shape=(size,))

        shared = self._tree.parameters
        self._owned = {
            "N_NEIGHBOURS": cls("VOR_NNEIGHBOURS", dtype="i32", mode="const", value=self.n_neighbours, pool=pool),
            "FLAGS": field("FLAGS", "u8", cap, OUT_BIT | NODATA_BIT),
            "SLOTS": field("SLOTS", "u32", cap),
            "PTR": field("PTR", "i32", cap + 1),
            "ADJ": field("ADJ", "i32", links),
            "OX": field("OX", "f32", cap),
            "OY": field("OY", "f32", cap),
            "WIDTH": field("WIDTH", "f32", links),
            "DIST": field("DIST", "f32", links),
            "AREA": field("AREA", "f32", cap, 1.0),
        }
        for name in ("NX", "NY", "MX", "MY"):
            self._owned[name] = field(name, "f32", links if self.faces else 1)
        for name in ("BORDER", "SCALE", "REACH"):
            self._owned[name] = field(name, "f32", cap if self.faces else 1)
        self.parameters = BorrowedParams({
            **{name: shared[name] for name in ("N", "CAPACITY", "DX0", "LEVEL", "X", "Y")},
            **self._owned,
        })

    def _array(self, name):
        return self.parameters[name].handle().array

    def _commit(self, tree, built):
        n, m = built["n"], int(built["adj"].size)
        flags = tree._flags
        if self._outlet_mask is None:
            flags = (flags & NODATA_BIT) | cp.where(built["border"] > 0.0, OUT_BIT, 0).astype(cp.uint8)
        self._array("FLAGS")[:n] = flags
        self._array("FLAGS")[n:] = OUT_BIT | NODATA_BIT
        self._array("SLOTS")[:n] = built["bits"].astype(cp.uint32)
        self._array("SLOTS")[n:] = 0
        self._array("PTR")[: n + 1] = built["ptr"].astype(cp.int32)
        self._array("PTR")[n + 1 :] = m
        self._array("ADJ")[:m] = built["adj"].astype(cp.int32)
        self._array("WIDTH")[:m] = built["width"].astype(cp.float32)
        self._array("DIST")[:m] = built["dist"].astype(cp.float32)
        self._array("OX")[:n] = built["ox"]
        self._array("OY")[:n] = built["oy"]
        self._array("AREA")[:n] = built["area"]
        self._array("AREA")[n:] = 1.0
        if self.faces:
            for name, values in zip(("NX", "NY", "MX", "MY"), built["frames"]):
                self._array(name)[:m] = values.astype(cp.float32)
            self._commit_scales(built, n)
        self.n, self.n_links = n, m
        self.stats = built["stats"]
        self._ox, self._oy = built["ox"], built["oy"]
        self._flags = flags
        self._owner = None

    def _commit_scales(self, built, n):
        """Store per cell the wet-perimeter scale and the wave reach of the links."""
        ptr, area = built["ptr"], built["area"].astype(cp.float64)

        def per_cell(values):
            total = cp.zeros(int(values.size) + 1, dtype=cp.float64)
            total[1:] = cp.cumsum(values)
            return total[ptr[1:]] - total[ptr[:-1]]

        border = built["border"].astype(cp.float64)
        wid, dis = built["width"].astype(cp.float64), built["dist"].astype(cp.float64)
        self._array("BORDER")[:] = 0.0
        self._array("BORDER")[:n] = border.astype(cp.float32)
        self._array("SCALE")[:] = 1.0
        self._array("SCALE")[:n] = (4.0 * area / cp.maximum(per_cell(wid) + border, 1.0e-30)).astype(cp.float32)
        self._array("REACH")[:] = 1.0
        conductance = per_cell(wid / dis) / area
        self._array("REACH")[:n] = (2.0 / cp.sqrt(cp.maximum(conductance, 1.0e-30))).astype(cp.float32)

    @property
    def dims(self):
        """Model dimensions of a per-cell field: ``capacity`` entries on one row."""
        return {"nx": self.capacity, "ny": 1}

    @property
    def nx(self):
        """Finest raster width."""
        return self._tree.nx

    @property
    def ny(self):
        """Finest raster height."""
        return self._tree.ny

    @property
    def levels(self):
        """Coarsest level."""
        return self._levels

    @property
    def level(self):
        """Level of the leaf holding each current site, as a device array."""
        return self._tree.level

    @property
    def x(self):
        """Low-corner x of the leaf holding each current site, in finest-cell units."""
        return self._tree.x

    @property
    def y(self):
        """Low-corner y of the leaf holding each current site, in finest-cell units."""
        return self._tree.y

    @property
    def site_x(self):
        """Site x of each current cell, in finest-cell units, as a device f64 array."""
        return self._tree.x.astype(cp.float64) + self._ox

    @property
    def site_y(self):
        """Site y of each current cell, in finest-cell units, as a device f64 array."""
        return self._tree.y.astype(cp.float64) + self._oy

    @property
    def n_face_slots(self):
        """Slots holding the cells sharing a face: all of them."""
        return self.n_neighbours

    @property
    def area(self):
        """Area of each current cell, in finest-cell units, as a device array."""
        return self._array("AREA")[: self.n]

    @property
    def active(self):
        """Device bool per current cell: False on a no-data cell."""
        return (self._flags & NODATA_BIT) == 0

    def neighbours_of(self, mask):
        """Return the device bool per current cell: linked to a cell of ``mask``."""
        ptr = self._array("PTR")[: self.n + 1]
        adj = self._array("ADJ")[: self.n_links]
        rows = cp.repeat(cp.arange(self.n, dtype=cp.int32), ptr[1:] - ptr[:-1])
        out = cp.zeros(self.n, dtype=bool)
        out[adj[mask[rows]]] = True
        return out

    def _pixel_owner(self):
        if self._owner is None:
            self._owner = _build.nearest_sites(self._be, self._pool, self._tree, self._ox, self._oy)
        return self._owner

    def from_raster(self, raster, *, mode="mean", dtype=None, q=None):
        """Return a ``capacity``-long device field sampled from a finest raster.

        ``mean``, ``sum``, ``min``, ``max`` and ``nanmean`` aggregate the pixels
        whose centre lies in each cell. A cell holding no pixel centre takes the
        pixel under its site, ``sum`` included, weighted by its area. ``nanmean``
        ignores NaN pixels and gives NaN over a cell with none. ``leafmean`` is
        ``nanmean``, except that such a cell takes the mean of the valid pixels of
        its leaf: no cell of a leaf holding a valid pixel is NaN. ``percentile``
        takes the ``q`` percentile of the valid pixels, likewise. ``site`` reads
        the raster bilinearly at the site, and the pixel under the site where
        that is not finite. Entries from ``n`` on are zero.
        """
        if mode not in _RASTER_MODES:
            raise ArgumentError(f"from_raster: unknown mode {mode!r}")
        arr = cp.asarray(raster)
        if arr.shape != (self.ny, self.nx):
            raise ArgumentError(f"from_raster: shape {arr.shape} differs from ({self.ny}, {self.nx})")
        dtype = arr.dtype if dtype is None else dtype
        n = self.n
        sx, sy = self.site_x, self.site_y
        under = arr[cp.clip(sy.astype(cp.int64), 0, self.ny - 1), cp.clip(sx.astype(cp.int64), 0, self.nx - 1)]
        if mode == "site":
            values = self._bilinear(arr, sx, sy)
            values = cp.where(cp.isfinite(values), values, under.astype(values.dtype))
        else:
            own = self._pixel_owner().astype(cp.int64)
            flat = arr.ravel().astype(cp.float64)
            if mode in ("nanmean", "leafmean", "percentile"):
                good = cp.isfinite(flat)
                own, flat = own[good], flat[good]
            count = cp.bincount(own, minlength=n).astype(cp.float64)
            if mode == "percentile":
                values = self._percentile(own, flat, count, q)
            elif mode in ("mean", "sum", "nanmean", "leafmean"):
                total = cp.zeros(n, dtype=cp.float64)
                cp.add.at(total, own, flat)
                values = total if mode == "sum" else total / cp.maximum(count, 1.0)
            else:
                init = cp.inf if mode == "min" else -cp.inf
                values = cp.full(n, init, dtype=cp.float64)
                (cp.minimum if mode == "min" else cp.maximum).at(values, own, flat)
            if mode == "nanmean":
                values = cp.where(count > 0, values, cp.nan)
            elif mode in ("leafmean", "percentile"):
                tree = self._tree
                rule = FromRaster(cp.asnumpy(arr), "nanmean") if mode == "leafmean" else FromRaster(cp.asnumpy(arr), mode, q=q)
                values = cp.where(count > 0, values, rule.sample(tree, tree.level, tree.x, tree.y, cp.float64))
            else:
                fill = under.astype(cp.float64)
                if mode == "sum":
                    fill = fill * self.area
                values = cp.where(count > 0, values, fill)
        out = cp.zeros(self.capacity, dtype=dtype)
        out[:n] = values.astype(dtype)
        return out

    @staticmethod
    def _percentile(own, flat, count, q):
        """Return the ``q`` percentile of ``flat`` per ``own`` group, between its two nearest ranks."""
        by_value = cp.argsort(flat)
        own, flat = own[by_value], flat[by_value]
        by_cell = cp.argsort(own, kind="stable")
        ordered = flat[by_cell]
        size = count.astype(cp.int64)
        first = cp.zeros(size.shape, dtype=cp.int64)
        first[1:] = cp.cumsum(size)[:-1]
        place = 0.01 * float(q) * cp.maximum(count - 1.0, 0.0)
        low = cp.floor(place).astype(cp.int64)
        high = cp.minimum(low + 1, cp.maximum(size - 1, 0))
        last = max(int(ordered.size) - 1, 0)
        at_low = ordered[cp.minimum(first + low, last)]
        return at_low + (place - low) * (ordered[cp.minimum(first + high, last)] - at_low)

    def _bilinear(self, arr, sx, sy):
        px = cp.clip(sx - 0.5, 0.0, max(self.nx - 1.0, 0.0))
        py = cp.clip(sy - 0.5, 0.0, max(self.ny - 1.0, 0.0))
        i0 = cp.minimum(px.astype(cp.int64), max(self.nx - 2, 0))
        j0 = cp.minimum(py.astype(cp.int64), max(self.ny - 2, 0))
        i1 = cp.minimum(i0 + 1, self.nx - 1)
        j1 = cp.minimum(j0 + 1, self.ny - 1)
        fx, fy = px - i0, py - j0
        a = arr.astype(cp.float64)
        return ((1 - fx) * (1 - fy) * a[j0, i0] + fx * (1 - fy) * a[j0, i1]
                + (1 - fx) * fy * a[j1, i0] + fx * fy * a[j1, i1])

    def to_raster(self, field, device=False):
        """Return a field on the finest raster, piecewise constant per cell: a device array if ``device``, else host."""
        raster = _raw(field)[self._pixel_owner()].reshape(self.ny, self.nx)
        return raster if device else cp.asnumpy(raster)

    def leaf_raster(self, field):
        """Return a field as a host array on the finest raster, piecewise constant per leaf square."""
        return self._tree.to_raster(_raw(field))

    def state(self):
        """The host copy of the grid: ``{"jitter", "seed", "leaves"}``, the
        leaves those of its quadtree (``DynamicQuadtree.state``); the cells
        follow from them."""
        return {"jitter": self.jitter, "seed": self.seed, "leaves": self._tree.state()}

    def load_state(self, payload):
        """Rebuild the grid from a ``state()`` payload of a grid with the same
        jitter, seed and domain; raises before anything is written when it
        does not fit."""
        if float(payload.get("jitter", -1)) != self.jitter or int(payload.get("seed", -1)) != self.seed:
            raise ArgumentError(f"Voronoi state: jitter/seed {payload.get('jitter')}/{payload.get('seed')} "
                                f"differ from {self.jitter}/{self.seed}")
        leaves = self._tree.check_state(payload["leaves"])
        previous = self._tree.state()
        self._tree._commit(*leaves)
        try:
            built = self._geometry(self._tree)
            self._check_room(built)
        except BaseException:
            self._tree.load_state(previous)
            raise
        self._commit(self._tree, built)

    def adapt(self, flags, fields=None):
        """Refine and coarsen leaves; unavailable on a Voronoi grid, see :meth:`regrid`."""
        raise NotImplementedError("Voronoi has no local refinement; use regrid")

    def regrid(self, level_map, fields=None):
        """Replace the whole grid from a level map and return the new cell count.

        Topology Parameters keep their storage, so compiled kernels stay valid.
        ``fields`` is a sequence of ``(field, rule)`` pairs, with ``"mean"``,
        ``"sum"``, ``Mean``, ``Sum``, :class:`Conserved` or ``FromRaster`` as the
        rule. ``FromRaster`` reads through :meth:`from_raster`. ``mean`` and
        ``sum`` move values through the leaves, conserving integrals over leaf
        squares: an integral over cell polygons changes, by 2 % on a sharp wet
        front. :class:`Conserved` rescales the field to keep it. An update
        needing more room raises and leaves the grid and fields unchanged.
        """
        pairs = [(_raw(field), resolve(rule)) for field, rule in (fields or ())]
        rasters, moved = [], []
        for arr, rule in pairs:
            if arr.size != self.capacity:
                raise ArgumentError(f"{type(rule).__name__}: field has {arr.size} entries, expected {self.capacity}")
            if isinstance(rule, FromRaster):
                if rule.op not in _RASTER_MODES:
                    raise ArgumentError(f"regrid: unknown raster op {rule.op!r}")
                rasters.append((arr, rule))
            elif not rule.regrid_ok:
                raise NotImplementedError(f"regrid: {type(rule).__name__} works with adapt only")
            else:
                moved.append((arr, rule))
        fresh = self._leaves(level_map, self.capacity)
        try:
            built = self._geometry(fresh)
            self._check_room(built)
            conserved = [arr for arr, rule in moved if isinstance(rule, Conserved)]
            before = [self._integral(arr) for arr in conserved]
            self._tree.regrid(level_map, moved)
            self._commit(fresh, built)
        finally:
            fresh.close()
        for arr, integral in zip(conserved, before):
            after = self._integral(arr)
            if after != 0.0:
                arr[: self.n] = (arr[: self.n].astype(cp.float64) * (integral / after)).astype(arr.dtype)
        for arr, rule in rasters:
            arr[:] = self.from_raster(rule.raster, mode=rule.op, dtype=arr.dtype, q=rule.q)
        return self.n

    def regrid_water(self, h, z, bed, level_map, *, vectors=(), fields=()):
        """Replace the grid and move depth over the new bed; return ``(moved, lost)``.

        The water surface is moved, not the depth, so a lake at rest stays at rest
        over the new bed. It is linear in each wet cell, from its wet neighbours and
        kept within their range, so a thin sheet on a slope keeps its depth too. A
        new cell takes the mean of the pixels it holds, over the wet ones for the
        surface. The volume this changes goes back as one height over all wet cells,
        which keeps a flat surface flat where a factor on the depth would not. Needs
        ``faces=True``.

        Parameters
        ----------
        h, z : device arrays of ``capacity`` entries
            Depth and bed, updated in place.
        bed : FromRaster
            The rule of the bed.
        level_map : array
            See :meth:`regrid`.
        vectors : sequence of device arrays of ``capacity`` entries
            Fields moved as the mean over each new cell's pixels.
        fields : sequence of ``(field, rule)``
            Other fields for :meth:`regrid`.

        Returns
        -------
        moved : list of device arrays
            ``vectors`` on the new grid.
        lost : float
            Volume in m3 the wet cells could not take back; zero to rounding
            unless nothing is wet.
        """
        n, scale = self.n, self.dx0 * self.dx0
        h_old = h[:n].astype(cp.float64)
        before = float((h_old * self.area.astype(cp.float64)).sum()) * scale
        surface = cp.zeros(self.capacity, h.dtype)
        surface[:n] = cp.where(h[:n] > 0, z[:n] + h[:n], cp.nan)
        moved = [(z, bed), (surface, FromRaster(self.linear_raster(surface), "nanmean")), *fields]
        out = []
        for vector in vectors:
            target = cp.zeros(self.capacity, vector.dtype)
            moved.append((target, FromRaster(self.to_raster(vector), "mean")))
            out.append(target)
        self.regrid(level_map, moved)
        n = self.n
        depth = cp.where(cp.isnan(surface[:n]), 0.0, surface[:n] - z[:n])
        depth = cp.where(self.active, cp.maximum(depth, 0.0), 0.0).astype(cp.float64)
        area = self.area.astype(cp.float64) * scale
        for _ in range(64):
            taking = depth > 0
            room = float(area[taking].sum())
            excess = before - float((depth * area).sum())
            if room == 0.0 or abs(excess) <= 1.0e-12 * max(before, 1.0e-30):
                break
            depth[taking] = cp.maximum(depth[taking] + excess / room, 0.0)
        h[...] = 0
        h[:n] = depth.astype(h.dtype)
        return out, before - float((h[:n].astype(cp.float64) * area).sum())

    def linear_raster(self, field, device=False):
        """Return a field on the finest raster, linear in each cell: a device array if ``device``, else host.

        Needs ``faces=True``. See :func:`pyfastflow.quadtree._ops.linear_raster`.
        NaN marks cells to leave out.
        """
        if not self.faces:
            raise ArgumentError("linear_raster: needs a grid built with faces=True")
        n, m = self.n, self.n_links
        ptr = self._array("PTR")[: n + 1].astype(cp.int64)
        rows = cp.repeat(cp.arange(n, dtype=cp.int64), ptr[1:] - ptr[:-1])
        cols = self._array("ADJ")[:m].astype(cp.int64)
        cells = self._pixel_owner().astype(cp.int64)
        px = cp.tile(cp.arange(self.nx, dtype=cp.float64) + 0.5, self.ny) - self.site_x[cells]
        py = cp.repeat(cp.arange(self.ny, dtype=cp.float64) + 0.5, self.nx) - self.site_y[cells]
        dom = self._tree._dom
        if dom.periodic_x:
            px = cp.where(cp.abs(px) > dom.nx / 2, px - cp.sign(px) * dom.nx, px)
        if dom.periodic_y:
            py = cp.where(cp.abs(py) > dom.ny / 2, py - cp.sign(py) * dom.ny, py)
        return linear_raster(_raw(field)[:n].astype(cp.float64), rows, cols, self._array("NX")[:m].astype(cp.float64),
                             self._array("NY")[:m].astype(cp.float64), self._array("DIST")[:m].astype(cp.float64),
                             cells, px, py, (self.ny, self.nx), device)

    def _integral(self, arr):
        return float((arr[: self.n].astype(cp.float64) * self.area.astype(cp.float64)).sum())

    def close(self):
        """Release the topology storage."""
        if self._closed:
            return
        for p in self._owned.values():
            p._assert_unbound("close")
        self._tree.close()
        for p in self._owned.values():
            p.destroy()
        self._closed = True
