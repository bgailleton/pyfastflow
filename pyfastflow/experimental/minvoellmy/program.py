"""MinVoellmyProgram: rapid mass movements (rock avalanches, debris and
snow avalanches, landslide runout) over a fixed bed, after the MinVoellmy
model (Hergarten, 2024, GMD 17, 781-794).

CuPy only. State on a flat row-major grid of square D4 cells (y grows with
the row index): bed b, vertical thickness h of the moving layer, momentum
(uh, vh, wh) along x, y and z (the velocity is three-dimensional, kept
parallel to the bed), flow status ``stat`` (u8: 0 at rest, 1 Coulomb
friction, 2 turbulent friction). ``precision`` f32 | f64 sets the type of
the state and of all the arithmetic (parameters stay f32, cast on read).
``math``: ``"exact"`` evaluates x / dx and pow(x, 1/3), ``"fast"``
x (1 / dx) and cbrt(x) (results differ at round-off).

Boundary: ``edges`` (four letters, north, east, south, west; default
``"WWWW"``) and ``segments`` (``(edge, start, stop, letter)`` overrides),
parsed as in ``pyfastflow.flood.fusw._edges`` with the letters ``W``
(wall: the face carries nothing), ``O`` (open: the outward part of the
cell velocity crosses it, the mass leaves, nothing enters) and ``P``
(periodic, with the opposite edge; ``P`` on both pairs is periodic in x
and y). A corner cell takes the letter of each of its two faces
separately.

Bed geometry, evaluated from b on the fly in every kernel (b may change
between steps): grad b by central differences, 0 along an axis where one
of the two neighbours is missing; cos(beta) = 1 / sqrt(1 + |grad b|^2);
bed normal n = cos(beta) (-grad b, 1).

One step:

  - ``cfl`` (``time_step="cfl"``): face velocities u_f = (u_a + u_b) / 2
    of the east and south faces of every cell (u = uh / max(h, 1e-10)),
    C = |u_E| / dx + |v_S| / dx (open west / north faces included), its
    maximum to ``control``;
  - ``dt`` (one thread): dt = ``dt_max``, reduced to ``cfl`` / C_max when
    ``cfl`` / C_max is smaller (``time_step="fixed"``: dt = ``dt_max``);
    time, dt and the step count to ``clock``;
  - ``step``: advection then sources, fused (below).

Advection: explicit upstream transport of the four quantities q,
    q1 = q - dt ((F_E - F_W) / dx + (F_S - F_N) / dx),
  F = q_up u_f per face, q_up the value of the cell the face velocity
  comes from (the west / north cell when u_f >= 0). A wall face carries
  nothing; an open face the outward part of the cell velocity (volume to
  ``outflow`` and to its unit in ``edge_outflow()``).

Sources, on the advected state (h1, m = (uh1, vh1, wh1)), |m|_a the norm
of m after advection:
      1. centripetal step: dt h c = (m . grad b - wh) cos(beta), the
         component of m normal to the bed, is removed,
         m <- m - dt h c n, then m rescaled to |m|_a;
      2. gravity: with grad s the surface gradient (s = b + h) and
         sigma = grad s . grad b, m <- m - dt p (grad s, sigma), the
         pressure p = g h cos(beta)^2 (``pressure="modified"``) or
         g h / max(1 + sigma, ``dmin``) (``"original"``: the bed-normal
         stress of a free surface, singular when s is normal to the bed).
         grad s per axis is the thickness-weighted mean of the one-sided
         differences d1 (west / north face) and d2 (east / south face),
         weights h_f + 1e-10 (h_f the mean thickness of the face, 0 beyond
         a missing neighbour, where d = 0 too); at a surface maximum
         (d1 > 0 > d2) the weight of the face with the smaller |d| drops
         to 1e-10 (one-sided difference towards the steeper side);
      3. friction (``rheology``) on |m| (after gravity), with
         gamma = xi h^2 cos(beta) / (2 g dt):
           turbulent: |m| <- max(sqrt(gamma^2 + 2 gamma |m|) - gamma, 0),
           the implicit solution of |m|' = |m| - g dt |m|'^2
           / (xi h^2 cos(beta)) (tau = rho g |v|^2 / xi);
           Coulomb: |m| <- |m| - mu p dt / cos(beta), p increased by the
           centripetal term, max(p + (dt h c) cos(beta) / dt, 0), with
           ``centripetal=True``;
         ``"min_voellmy"``: turbulent where |m|_a >= vc h (h cos(beta))^(1/3)
         (the velocity above vc (h cos(beta))^(1/3)), Coulomb elsewhere
         (stat 2 / 1); vc <= 0 in a cell gives the conventional law there;
         ``"voellmy"`` (conventional): both, stat 2 where the turbulent
         stress exceeds the Coulomb one (|m|^2 > mu p xi h^2 / g), else 1;
         ``"coulomb"``: Coulomb alone (stat 1);
      4. a cell with h <= ``hmin`` or |m| <= 0 stops: m = 0, stat 0;
         m is rescaled to the new |m|.

Layout. The grid is cut into tiles of TX x TY cells, one block of TX TY
threads per tile. The state ping-pongs between (h, uh, vh, wh) and a second
buffer (h1, uh1, vh1, wh1): ``_pair`` runs two steps, state -> second
buffer -> state; ``_single`` one step and a copy back (odd step counts).
``step`` loads the source state of its tile and 2 cells around it into
shared memory, computes the face velocities and the advected thickness on
the tile and 1 cell around it (all the sources need from the neighbours),
then advection and sources of its own cells, writing the destination
buffer. Each buffer has a wet flag per tile (``flag_a``, ``flag_b``: some
h != 0). A tile with no wet tile within 2 cells of it in the source, and
a dry destination tile, is skipped: its result would be h = m = 0, stat 0,
already in place, since every step leaves m = 0 where h = 0 (the stop at
h <= ``hmin``, ``hmin`` >= 0). ``cfl`` skips the same tiles and stores the
test to ``flag_near`` for the step after it. ``run`` first rebuilds
``flag_a`` from the state (any of h, uh, vh, wh != 0) and sets ``flag_b``,
so the state and b may be changed between calls.

Parameters (``auto``: a float is a compiled constant, a (ny, nx) array a
field): ``mu`` (Coulomb coefficient), ``xi`` (m/s^2, turbulent
coefficient; ``"voellmy"`` / ``"min_voellmy"``), ``vc`` (m^(2/3)/s,
crossover velocity at h cos(beta) = 1; ``"min_voellmy"``), ``hmin`` (m),
``dmin`` (``pressure="original"``), ``gravity``, ``cfl``, ``dt_max`` (s).

Usage: set ``b`` and ``h`` (or ``release``), ``initialize()``, then
``run(n)`` / ``run_until(t)``; ``time``, ``dt``, ``steps``, ``outflow``
(m3 out through open faces), ``edge_outflow()`` (m3 per edge unit),
``volume`` (m3 in the domain), ``speed`` (|v|, (ny, nx)).

Author: B.G (11/2026)
"""

import numpy as np

from pyfastflow.core.context.program import Dim, ProgramBuilder
from pyfastflow.flood.fusw._edges import EDGES, SIDE, parse_edges
from pyfastflow.flow._program_cupy import _cupy_only
from pyfastflow.grid import make_grid_group, make_grid_parameters

from . import _kernels as mk
from ._helpers import PRECISIONS, PRESSURES, RHEOLOGIES, outflow, tiles

TIME_STEPS = ("cfl", "fixed")
MATHS = ("exact", "fast")
STATE = ("h", "uh", "vh", "wh")
ALT = ("h1", "uh1", "vh1", "wh1")
BOUNDARIES = ("normal", "periodic_EW", "periodic_NS", "periodic_EW_NS")


def plan_edges(edges, segments, nx, ny):
    """The ``EdgePlan`` of ``edges`` / ``segments``, letters W, O, P only."""
    plan = parse_edges(edges, segments, nx, ny)
    bad = sorted(set(plan.letters) - set("WOP"))
    if bad:
        raise ValueError(f"MinVoellmyProgram edges take W, O, P only, got {bad}")
    return plan


def _edge_options(options):
    """Constructor options with ``edges`` / ``segments`` normalised and the
    grid ``boundary`` derived from them."""
    if "boundary" in options:
        raise ValueError("MinVoellmyProgram: the boundary is set by edges")
    out = dict(options)
    out["edges"] = str(options.get("edges", "WWWW")).upper()
    out["segments"] = tuple((str(s[0]).upper(), int(s[1]), int(s[2]), str(s[3]).upper())
                            for s in options.get("segments", ()))
    plan = plan_edges(out["edges"], out["segments"], int(out["nx"]), int(out["ny"]))
    out["boundary"] = plan.boundary
    return out


def open_face_bits(plan):
    """Per cell (flat u8), the bits of its open faces (1 N, 2 W, 4 E, 8 S)."""
    bits = np.zeros(plan.nx * plan.ny, dtype=np.uint8)
    for u, lt in enumerate(plan.letters):
        if lt != "O" or not len(plan.cells[u]):
            continue
        b = np.array([1 << SIDE[s] for s in plan.sides[u]], dtype=np.uint8)
        np.bitwise_or.at(bits, plan.cells[u], b)
    return bits


def build_minvoellmy_program() -> type:
    """Build the MinVoellmyProgram class (see the module docstring)."""
    b = ProgramBuilder("MinVoellmyProgram")
    b.dim("ny").dim("nx")
    b.config("ny").config("nx").config("dx", default=1.0)
    b.config("edges", default="WWWW")
    b.config("segments", default=())
    b.config("boundary", choices=BOUNDARIES, default="normal")
    b.config("precision", choices=tuple(PRECISIONS), default="f32")
    b.config("rheology", choices=RHEOLOGIES, default="min_voellmy")
    b.config("pressure", choices=PRESSURES, default="modified")
    b.config("centripetal", choices=(True, False), default=True)
    b.config("time_step", choices=TIME_STEPS, default="cfl")
    b.config("math", choices=MATHS, default="exact")

    shape = (Dim("ny"), Dim("nx"))
    turbulent = lambda c: c["rheology"] != "coulomb"
    b.param("mu", "auto", "f32", value=0.25, shape=shape)
    b.param("xi", "auto", "f32", value=500.0, shape=shape, when=turbulent)
    b.param("vc", "auto", "f32", value=4.0, shape=shape,
            when=lambda c: c["rheology"] == "min_voellmy")
    b.param("hmin", "auto", "f32", value=0.0)
    b.param("dmin", "auto", "f32", value=0.1,
            when=lambda c: c["pressure"] == "original")
    b.param("gravity", "auto", "f32", value=9.81)
    b.param("cfl", "auto", "f32", value=0.5,
            when=lambda c: c["time_step"] == "cfl")
    b.param("dt_max", "auto", "f32", value=1.0)

    real = lambda c: c["precision"]
    b.data("b", real, shape, role="state", shape_source=True)
    for name in STATE:
        b.data(name, real, shape, role="state")
    for name in ALT:
        b.data(name, real, shape, role="internal")
    b.data("stat", "u8", shape, role="state")
    ntile = lambda c: (tiles(c)[0] * tiles(c)[1],)
    b.data("flag_a", "u8", ntile, role="internal")
    b.data("flag_b", "u8", ntile, role="internal")
    b.data("flag_near", "u8", ntile, role="internal",
           when=lambda c: c["time_step"] == "cfl")
    b.data("clock", "f64", (mk.N_CLOCK,), role="internal")
    b.data("control", "i64", (1,), role="internal")
    b.data("open_faces", "u8", shape, role="internal", when=outflow)
    b.data("edge_index", "i32", lambda c: (2 * (int(c["nx"]) + int(c["ny"])),),
           role="internal", when=outflow)
    b.data("edge_out", "f64", lambda c: (4 + len(c["segments"]),), role="internal",
           when=outflow)

    def grid_structure(be, *, boundary, **_):
        _cupy_only(be)
        return make_grid_group(be, topology="D4", boundary=boundary, outlet="edge",
                               nodata=False)

    def grid_params(be, pool, *, nx, ny, dx, boundary):
        del boundary
        return make_grid_parameters(be, pool, nx, ny, dx, topology="D4", outlet="edge",
                                    nodata=False)

    b.bundle("grid", grid_structure, grid_params, dims=("nx", "ny"),
             config=("dx", "boundary"))
    b.add("_pair", mk.pair_factory)
    b.add("_single", mk.single_factory)
    b.add("_flags", mk.flags_factory)
    program = b.freeze()

    base_init = program.__init__

    def __init__(self, be, pool=None, **options):
        base_init(self, be, pool, **_edge_options(options))
        object.__setattr__(self, "_edge_plan",
                           plan_edges(self.edges, self.segments, self.nx, self.ny))

    def initialize(self):
        """Zero the momentum, the flow status, time and the counters (b and
        h are kept); open-face tables from the edges."""
        for name in ("uh", "vh", "wh", "stat", "clock", "control", "flag_a",
                     "flag_b") + ALT:
            self._handle(name).array.fill(0)
        if self.time_step == "cfl":
            self._handle("flag_near").array.fill(0)
        if outflow(self._config_values()):
            plan = self._edge_plan
            self._handle("open_faces").from_numpy(open_face_bits(plan))
            self._handle("edge_index").from_numpy(plan.index.astype(np.int32))
            self._handle("edge_out").array.fill(0)

    def release(self, depth):
        """Detach a layer of thickness ``depth`` ((ny, nx), m) from the bed
        and set it moving: b -= depth, h += depth (the surface b + h is
        unchanged, the scar stays in b)."""
        import cupy as cp
        d = cp.asarray(np.asarray(depth).ravel(), dtype=self._handle("b").array.dtype)
        self._handle("b").array[...] -= d
        self._handle("h").array[...] += d

    def run(self, n=1):
        """Advance ``n`` steps (the wet flags are first rebuilt from the
        state, so h, uh, vh, wh and b may be changed between calls)."""
        n = int(n)
        self._flags(1)
        if n // 2:
            self._pair(n // 2)
        if n % 2:
            self._single(1)

    def run_until(self, t, chunk=100):
        """Advance by chunks of ``chunk`` steps until time >= ``t`` (s)."""
        while self.time < float(t):
            self.run(chunk)

    def edge_outflow(self):
        """Volume (m3) out through the open faces of every unit (edge
        letter or segment number); 0 for W / P units."""
        plan = self._edge_plan
        vol = (self._handle("edge_out").to_numpy() if outflow(self._config_values())
               else np.zeros(plan.n_units))
        return {(EDGES[u] if u < 4 else u - 4): float(vol[u]) for u in range(plan.n_units)}

    def _config_values(self):
        return {"edges": self.edges, "segments": self.segments}

    def _clock(self, k):
        return float(self._handle("clock").to_numpy()[k])

    def speed(self):
        h = self.h.to_numpy()
        m = np.sqrt(self.uh.to_numpy() ** 2 + self.vh.to_numpy() ** 2
                    + self.wh.to_numpy() ** 2)
        return np.where(h > 0.0, m / np.maximum(h, 1e-10), 0.0)

    program.__init__ = __init__
    program.initialize = initialize
    program.release = release
    program.run = run
    program.run_until = run_until
    program.edge_outflow = edge_outflow
    program._config_values = _config_values
    program.time = property(lambda self: _clock(self, mk.C_TIME))
    program.dt = property(lambda self: _clock(self, mk.C_DT))
    program.steps = property(lambda self: int(_clock(self, mk.C_STEPS)))
    program.outflow = property(lambda self: _clock(self, mk.C_OUT))
    program.volume = property(lambda self: float(
        self._handle("h").array.sum(dtype=np.float64)) * self.dx * self.dx)
    program.speed = property(speed)
    return program


MinVoellmyProgram = build_minvoellmy_program()

__all__ = ["MinVoellmyProgram", "build_minvoellmy_program", "RHEOLOGIES", "PRESSURES",
           "TIME_STEPS"]
