"""CuPy kernels of FuswProgram and the sequence of one time step.

Faces: x faces (ny, nx + 1), face ``row (nx + 1) + col`` west of cell
(row, col); y faces (ny + 1, nx), face ``row nx + col`` north of it. A
periodic axis uses face 0 of the row (column) as the east (south) face of
its last cell and leaves the extra face at 0. Per face: mass flux f1,
x-momentum flux f2 and y-momentum flux f3 (m2/s, m3/s2) and, with order 2
or ``face_bed`` central (``_common.stored_face_bed``), the face bed z_f of
the states of its two sides (``zx``, ``zy``).

``bed_frame`` (order 2): ``absolute`` keeps the reconstructed and face beds
as beds; ``relative`` keeps them as offsets, the reconstructed beds from
the bed of their cell and z_f from the bed of the face's right (south)
cell, or of its only cell on a boundary face, neighbour beds entering as
differences z_j - z_i. In f32 the absolute beds round to the float spacing
of z (1.2e-4 m at 1300 m), enough to keep the order-2 steady state
oscillating at ~1e-5 m per step; the offsets do not. Same scheme, same
cost.

``flux`` (one thread per cell, its west and north faces, plus the east /
south face of the last column / row on a non-periodic axis): each side of a
face is the reconstruction of its cell (``_reconstruction.py``) or, beyond
a boundary face, the ghost state of the active cell (``_boundary.py``); with
order 2, beyond a wall or sink face, the mirror of the reconstructed face
state of the cell (h, -u_n, u_t, z), so no mass crosses it. The
hydrostatic reconstruction (Audusse et al. 2004) cuts the depths to the face
bed z_f (``face_bed``, ``_common.face_bed``: max(z_l, z_r), or central),
h_l <- max(h_l - (z_f - z_l), 0) and h_r <- max(h_r - (z_f - z_r), 0),
before the Riemann flux
(``_riemann.py``). With ``turbulence``, the momentum fluxes of every
interior face then carry the turbulent stress (``_turbulence.py``) from the
``nu`` written just before; with ``secondary_flow``, the dispersion stress
of the spiral motion and the face flux of h I (``fxi``, ``fyi``,
``_secondary.py``). The largest wave speed goes to a control slot.

``stage`` (one thread per cell) advances a state over dt (FullSWOF):

  h* = h - dt/dx (div f1) + (RAIN f_rain + SOURCE f_source / dx^2) dt,
  minus the ``infiltration`` slot,
  q*_x = h u - dt/dx (f2_E - f2_W + g/2 ((h_W' - h_l)(h_W' + h_l)
         + (h_r - h_E')(h_r + h_E') + (h_l + h_r) dzc)) - dt/dx (f2_S - f2_N),
  q*_y likewise along y,
  plus the ``momentum`` slot (q*_x += dt g h SLOPE_X, q*_y += dt g h
  SLOPE_Y, body force of a driving slope, h of the stage input state),

with h_l, h_r, dzc = z_r - z_l the cell's own reconstruction and h_W',
h_E' its hydrostatic depths on its west / east faces: its own reconstructed
depth cut to the face bed, max(h - (z_f - z_own), 0) (z_f stored by
``flux``, or with order 1 and ``face_bed`` max from z of the neighbour or
the ghost state), the same bits as in ``flux``; the
uncut depth on an inflow face. Then the divisors of the ``friction``
slot (input velocities) and of the ``bank`` slot (per discharge
component; the slots: ``_terms.py``), u = q / h above HE_CA, and
the cuts h <= HE_CA -> dry, |u| <= VE_CA -> 0; with ``secondary_flow`` the
spiral intensity I of the state (``spiral``, ``spiral_s``) is advanced with
the h I fluxes and relaxed (``_secondary.py``). Kinds:

  - ``euler`` (order 1): h, u, v in place;
  - ``first`` (order 2): h, u, v -> hs, us, vs;
  - ``second`` (order 2): hs, us, vs -> the Heun average with h, u, v,
    h <- (h + h*) / 2, q <- (h u + h* u*) / 2 (dry below HE_CA).

``euler`` and the ungated ``first`` take dt from the control: with
``time_step="cfl"`` dt = min(DT_MAX, CFL dx / (c_max g)) (DT_MAX <= 0 means
CFL dx, c_max the largest wave speed of the step-start fluxes, g = 1 for
``euler`` and for ``first`` the growth of the wave speed over the first
stage of the last step, at least 1, so that the intermediate state rarely
needs a smaller dt), with
``"fixed"`` dt = DT and a CFL error flag when c_max DT / dx > CFL; both
are cut at the end time. dt is evaluated in ``real`` by every thread and
stored by thread 0; ``check`` repeats the same expression so that equal
wave speeds give the same dt. Sinks absorb their water after ``euler`` and
``second``. Each stage adds its infiltrated and threshold volumes and its
boundary-face terms, weighted 1 / order, to the step budget (warp sums
skipped on warps where they are all zero); rain and source volumes, which
do not depend on the state, are added by ``finalize`` as dt times their
time factor times the rates of the active cells summed by ``prepare``.

``check`` (order 2, after the intermediate fluxes): with ``"cfl"``, when
dt2 = min(dt, CFL dx / c_max) of the intermediate state is below dt by
more than REDO_TOLERANCE, dt2 (1 + REDO_TOLERANCE) < dt, and fewer
than ``max_restarts`` redos ran in the step, it sets dt2, clears the
step budget and raises the redo flag; the gated ``flux`` / ``first`` /
``flux`` / ``check`` that follow then recompute the first stage from the
step-start state; otherwise it stores the growth c_max(intermediate) /
c_max(step start) of the step for the next one. With ``"fixed"`` it raises
the CFL error flag.

With ``edges``, after the stages: ``rp`` (``Rp`` edges, ``_rp_kernel``)
adds the water of the ``Rp`` units, outside the step budget (their edge
sums hold it), then ``edge_sums`` and ``edge_commit`` (``_edges.py``).
Across a periodic wrap with a bed drop, the bed of the other side is read
in the frame of the cell (``_common.zoff``) by the
side states, the hydrostatic depths and the face bed (stored in the frame
of the east / south cell of the face).

With ``secondary_flow`` / ``turbulence``, every flux evaluation is preceded
by ``secondary`` (the secondary-flow terms of its state) / ``turbulence``
(the eddy viscosity of its state).

Tiles (``tiles``, ``tile_size`` T; not with ``turbulence``,
``secondary_flow`` or an ``Rp`` edge): the grid is cut into T x T tiles,
tile ``t`` at tile row t / tx, column t % tx (``tile_geometry``). Every
flux and stage kernel of the step (first, intermediate and redo
evaluations) runs one block of T^2 threads per tile of the flux list F =
``tile_list[:tile_count[0]]``, whose first ``tile_count[1]`` entries are
the stage list S. The flux kernel evaluates the faces of the cells of F
as above; the stage kernel advances the cells of S only, on the tiles of
F outside S it keeps the stage-averaged mass flux (``fx1m`` / ``fy1m``)
of their faces and changes nothing else. The cells outside S keep their
state and their fluxes are those of their current state. With order 2
the intermediate flux reads the stage state of cells outside S, which must
equal their state: ``fusw_tile_sync`` (``_tile_sync``) copies h, u, v into
hs, us, vs over ``tile_sync[:tile_count[2]]``. The flux and stage kernels
are launched over the run-time extent "tiles" (``Extent``, the length of F
rounded up by quarter octaves, at least one block), the sync over
"tile_sync"; blocks past their list return at once. Every other kernel
runs over the whole grid. With every tile in S the step is the step without
tiles (same h, u, v, fluxes and dt; the budget atomics add in another
order).

``finalize`` (one thread per budget entry) commits the step budget plus the
rain and source volumes, then thread 0 advances time and the step counter,
clears the step flags and evaluates the time factors; ``record`` writes a
row (time, dt, probe h / u / v, budget) every RECORD_INTERVAL steps.

Author: B.G (10/2026)
Where the kernels are: ``_flux`` (flux), ``_stage`` (stage, wave),
``_lines`` (lines, rc, rp), ``_control`` (check, finalize, refresh,
record, prepare, codes), ``_tiles`` (tile sync, tile change); this module
builds the sequences.

Author: B.G (10/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core.model import Sequence

from ._boundary import make_ghost, make_inflow_face
from ._common import (K_CMAX0, K_CMAX1, K_REDO, SPIRAL, STAGE_STATE, STATE, cupy_only, local,
                      mean_flux, n_lines, real_type, relative, tile_geometry, zoff)
from ._control import (check_kernel, codes_kernel, finalize_kernel, prepare_kernel, record_kernel,
                       refresh_kernel)
from ._edges import edge_commit_kernel, edge_lines_kernel, edge_sums_kernel, has_edges, has_rc, has_rp
from ._flux import flux_kernel
from ._friction import make_uniform
from ._limiters import make_limiter
from ._lines import line_kernel, rc_kernel, rp_kernel
from ._reconstruction import make_axis, make_side
from ._riemann import make_flux
from ._secondary import secondary_kernel
from ._shear import cell_kernel, face_kernel
from ._stage import stage_kernel, wave_kernel
from ._terms import stage_helpers
from ._tiles import tile_change_kernel, tile_sync_kernel
from ._turbulence import turbulence_kernel

PARAM_ALIAS = {
    "FRICTION": "friction_coefficient", "LAMBDA": "elder_lambda", "CS": "smagorinsky_cs",
    "KAPPA": "karman", "CM": "mixing_cm", "CB": "mixing_cb", "SF_UMIN": "secondary_umin",
}
"""Model names of the kernel parameters not named by their lower case
(``Declarations.sequence`` alias; every other parameter resolves to the
model value of its name or lower-case name, those under ``grid`` to the
grid group)."""


def _helpers(view, config):
    """Ghost, side, axis, flux, inflow and uniform-flow helpers, and the
    stage term slots (``_terms.stage_helpers``)."""
    real = real_type(config)
    grid = view["grid"]
    ghost = make_ghost(real, config["inflow_unit"])
    side = make_side(grid, ghost, real, lambda i, j: zoff(config, real, i, j))
    limiter = make_limiter(config["limiter"], real)
    surface = (None if config["surface_limiter"] == "same"
               else make_limiter(config["surface_limiter"], real))
    axis = make_axis(int(config["order"]), grid, side, limiter, real, relative=relative(config),
                     surface=surface)
    return {
        "side": side, "axis": axis, "flux": make_flux(config["flux"], real),
        "inflow": make_inflow_face(real),
        "uniform": make_uniform(config["friction"], real),
        **stage_helpers(grid, config, real),
    }


def step_factory(be, view, config):
    """Sequence of one time step (see the module docstring)."""
    cupy_only(be)
    helpers = _helpers(view, config)
    seq = Sequence()
    edges = has_edges(config)
    viscous = config["turbulence"] != "none"
    secondary = config["secondary_flow"] != "none"
    gate = f"if (control[{K_REDO}] == 0u) return;"
    built = {}

    def flux(name, src, slot, gated):
        """Flux evaluation of the state ``src``, preceded by its
        secondary-flow terms and eddy viscosity; kernels built once per
        (state, slot, gate)."""
        key = (src, slot, gated)
        if key not in built:
            g = gate if gated else ""
            built[key] = (
                secondary_kernel(view, config, helpers, tuple(src) + (SPIRAL[src],), g)
                if secondary else None,
                turbulence_kernel(view, config, helpers, src, g) if viscous else None,
                flux_kernel(view, config, helpers, src, slot, gated))
        sf, nu, fk = built[key]
        if sf is not None:
            seq.add(f"{name}_sf", sf)
        if nu is not None:
            seq.add(f"{name}_nu", nu)
        seq.add(name, fk)

    if edges and n_lines(config) > 0:
        seq.add("edge_lines", edge_lines_kernel(config))
    if n_lines(config) > 0:
        seq.add("lines", line_kernel(view, config, helpers))
    if has_rc(config):
        seq.add("rc", rc_kernel(view, config, helpers))
    if int(config["order"]) == 1:
        flux("flux", STATE, K_CMAX0, False)
        if local(config):
            seq.add("wave", wave_kernel(view, config))
        seq.add("stage", stage_kernel(view, config, helpers, "euler", False))
    else:
        flux("flux", STATE, K_CMAX0, False)
        seq.add("first", stage_kernel(view, config, helpers, "first", False))
        flux("flux_stage", STAGE_STATE, K_CMAX1, False)
        seq.add("check", check_kernel(view, config, False))
        if config["time_step"] == "cfl" and int(config["max_restarts"]) > 0:
            redo_first = stage_kernel(view, config, helpers, "first", True)
            redo_check = check_kernel(view, config, True)
            for r in range(int(config["max_restarts"])):
                flux(f"redo{r}_flux", STATE, None, True)
                seq.add(f"redo{r}_first", redo_first)
                flux(f"redo{r}_flux_stage", STAGE_STATE, K_CMAX1, True)
                seq.add(f"redo{r}_check", redo_check)
        seq.add("second", stage_kernel(view, config, helpers, "second", False))
    if has_rp(config):
        seq.add("rp", rp_kernel(view, config))
    if edges:
        seq.add("edge_sums", edge_sums_kernel(view, config, real_type(config)))
        seq.add("edge_commit", edge_commit_kernel(config))
    seq.add("finalize", finalize_kernel(config))
    if int(config["record_capacity"]) > 0:
        seq.add("record", record_kernel(config))
    return seq


def prepare_factory(be, view, config):
    """Evaluate the time factors at the current time and clear the step flags
    and the rain / source rates, then cut h, u, v at HE_CA / VE_CA, dry the
    closed cells and sum the rain and source rates of the active cells."""
    cupy_only(be)
    return Sequence().add("refresh", refresh_kernel(config)).add("cells", prepare_kernel(view, config))


def tile_sync_factory(be, view, config):
    """The stage state set to the state over the ``tile_sync`` tiles
    (``tiles``, order 2)."""
    cupy_only(be)
    if tile_geometry(config) is None or int(config["order"]) != 2:
        raise ArgumentError("tile sync: needs tiles and order 2")
    return tile_sync_kernel(config)


def tile_change_factory(be, view, config):
    """Per-tile change of depth per step over ``tile_near`` (``tiles``)."""
    cupy_only(be)
    if tile_geometry(config) is None:
        raise ArgumentError("tile change: needs tiles")
    if int(config["order"]) == 2 and not mean_flux(config):
        raise ArgumentError("tile change: order 2 needs the stage-averaged flux (mass_flux_mean)")
    return tile_change_kernel(view, config)


def codes_factory(be, view, config):
    """Boundary codes from the grid: outlet cells take ``outlet_type`` (sink
    when they have no boundary face), every other cell wall."""
    cupy_only(be)
    return codes_kernel(view, config)


def shear_factory(location, method):
    """Factory of the shear stress kernel on ``location`` (cell | face) by
    ``method`` (``_shear.py``)."""
    def factory(be, view, config):
        cupy_only(be)
        kernel = cell_kernel if location == "cell" else face_kernel
        return kernel(view, config, _helpers(view, config), real_type(config), method)
    return factory


def diagnostic_factory(kernel):
    """Factory of one diagnostic kernel builder of ``_diagnostics.py``."""
    def factory(be, view, config):
        cupy_only(be)
        return kernel(view, config, _helpers(view, config), real_type(config))
    return factory
