"""FuswMorphoProgram: a river shaping its bed from the bed shear stress,
on the FullSWOF shallow-water solver (``pyfastflow.flood.fusw``). CuPy
only.

The flow is a FuswProgram: every config, parameter and method of
``pyfastflow.flood.fusw.program`` applies (``order``, ``limiter``,
``flux``, ``friction``, ``precision``, ``time_step``, series, probes,
diagnostics, ...), with the bed ``z`` evolving. ``face_bed`` defaults to
central here: with max (FullSWOF's face bed) the flow over a bed mode of
two cells gives a lower stress on its crests above Froude ~0.6, and any
exchange with a local capacity then grows the mode row by row. The boundary is given by
``edges`` (required) and ``segments`` (``pyfastflow.flood.fusw._edges``).

The sediment is a load hc (solid volume per unit area, m) carried by the
water and exchanged with the bed (``_kernels.py``):

  (1 - p) dz/dt = d - e,   dhc/dt + div(hc V) = e - d,

every bed change a rate times dt, the load conservative (finite volume:
fluxes on the faces, sources in the cells). The bed of a cell is a plane
(the minmod slope per axis); its plane carries the basal processes, the
step where two planes do not meet at a face (the jump) the lateral ones.
The forces come from the flow and gravity; each process is a law of them
(``_laws.py``):

  - basal erosion e_b of a wet cell, the force on a grain against its
    threshold, |tau b + (tau_c / mu) sin(beta) s| > tau_c cos(beta), tau
    the bed shear stress of the friction law of the flow at the cell's
    depth and velocity, b its direction (plus the secondary flow), gravity
    down the plane of slope angle beta in the direction s, mu =
    tan(``friction_angle``); E(t), t = |force| / cos(beta), by
    ``entrainment_law``: excess ``entrainment_rate`` (t / ``tau_c`` -
    1)_+^``entrainment_exponent``; into the cell's load;
  - lateral erosion of the submerged part of a jump, the same law at the
    force on the step: the drag of the flow along it (the riser drag of
    the flow) and gravity down a slope |jump| / dx, times
    ``lateral_factor`` of the higher cell, times the submerged height;
    from the bed of the higher cell into the load of the lower one;
  - avalanche (``avalanche``, default on): beds steeper than mu across a face move towards the lower
    one at the rate that removes the excess in ``avalanche_time`` (at most
    an eighth of it per side per step, the stability limit, also when
    ``avalanche_time`` is 0), wet or dry;
  - bank failure (``bank_failure``, default off): the jump J between the
    planes of two cells (a bank) stands while |J| < Hc, Hc =
    ``bank_height`` of the higher cell, ``bank_height_wet`` when the lower
    one is wet; past it the face fails and keeps failing until |J| is
    ``bank_residual`` Hc (state ``bfx`` / ``bfy``: +1 / -1 while a face
    fails, the sign of the higher side), an eighth of the excess per side
    per step, from the higher bed to the lower bed (a slump block), through
    the avalanche channel; with ``avalanche`` the excess over mu is then
    taken beyond the standing part of the jump, min(|J|, Hc), so a bank up to
    Hc stands above a repose slope;
  - deposition d = k hc, k by ``deposition_law``: settling
    ``settling_velocity`` / h, integrated exactly over the step; a dry
    cell deposits its load;
  - load velocity V = u + D, the drift D = f_b V_s + f_b G sin(beta) s, G
    = |u| min(tau_c / tau, 1) / mu (gravity over drag on a grain, at most
    as at the threshold), f_b the near-bed fraction of the load from the
    Rouse number P = ``settling_velocity`` / (``karman`` u*), 0 below P =
    0.8, 1 above 2.5, a smooth step in between (``_laws.fm_rouse``); on a
    face the load discharge is the water flux plus the mean of h D of the
    two cells when both are wet, at the concentration of the upwind cell;
  - the concentration leaving a cell is its mean plus the offset of the
    steady exponential profile along the flow path through it (from the
    inflow concentration, the sources and k): in a steady state the steady
    path solution, exact for any ratio of dx to the transport length;
  - with the FuswProgram config ``secondary_flow`` (spiral motion of
    bends, intensity I): V_s = ``spiral_weight`` A I e_n, the deviation
    tan(delta) = A I / |u| of the bed shear stress
    (``FuswProgram.secondary_angle``) times |u|, e_n = (-v, u) / |u|
    (``_laws.fm_spiral``), and b takes the direction of u + V_s; V_s = 0
    without it;
  - ``bank_friction``, ``turbulence``, ``slope_x`` / ``slope_y`` act on
    the flow only (the lateral drag is computed whatever
    ``bank_friction``);
  - with ``stress_adaptation`` (default off) the basal drag is the stress
    relaxed along the flow over ``adaptation_length`` depths (bed waves
    shorter than that hardly change it: the cutoff the shallow-water flow
    lacks, where a wave of the bed no longer moves the free surface);
  - with ``slope_flux`` (default off) the bed moves down its slope, the
    flux ``slope_diffusivity`` times the bed gradient across each face
    (D mf dt / dx^2 at most 1/8 per face, the stability limit);
  - positivity limits only: the load fluxes leaving a cell are scaled to
    what its load can give, and with ``bedrock`` the bed losses to the
    sediment above zb.

Configs (besides FuswProgram's): ``bedrock`` (False | True: an unerodible
surface ``zb`` under the sediment, erosion limited to the sediment above
it), ``outlet_bed`` (fixed | slope: outlet cells keep their bed, or take
their inner neighbour's minus ``outlet_slope`` dx), ``inlet_bed`` (fixed |
free: cells with an inflow face keep their bed and pass the entering load
on, or exchange with their bed like any cell), ``entrainment_law``
(excess), ``deposition_law`` (settling), ``stress_adaptation``,
``slope_flux`` (False | True, above), ``avalanche`` (True | False: beds
steeper than mu across a face collapse, wet or dry), ``bank_failure``
(False | True, above), ``sediment_model`` (generic | excess_only, below).

``sediment_model="excess_only"`` keeps the basal exchange alone: erosion
E(tau) of the bed shear stress tau alone (no gravity on the grains, no
cos(beta) of the plane), the load at the water velocity (V = u, no drift),
deposition as above, no lateral erosion; it needs ``avalanche``,
``bank_failure``, ``slope_flux``, ``stress_adaptation`` off and
``secondary_flow="none"`` (``ArgumentError`` otherwise).
``friction_angle``, ``lateral_factor`` and ``spiral_weight`` are then
unused. The concentration leaving a cell keeps its steady path profile.

Parameters (f32): ``tau_c`` (Pa), ``entrainment_rate`` (m/s, E at twice
tau_c), ``entrainment_exponent``, ``settling_velocity`` (m/s),
``friction_angle`` (degrees, default 32), ``lateral_factor`` (default 1),
``spiral_weight`` (default 1, used with ``secondary_flow``),
``avalanche_time`` (s, default 0), ``adaptation_length`` (depths, default
2), ``slope_diffusivity`` (m2/s, default 0), ``bank_height`` /
``bank_height_wet`` (m, default 1 / 0.5), ``bank_residual`` (fraction of
Hc, default 0.5), ``porosity``, ``morpho_factor``
(multiplies the bed changes only; sediment is conserved at 1);
FuswProgram's ``rho`` sets tau, ``karman`` the Rouse number
(``secondary_umin`` the spiral). ``tau_c``, ``entrainment_rate``,
``entrainment_exponent``, ``settling_velocity``, ``friction_angle``,
``lateral_factor``, ``spiral_weight``, ``adaptation_length``,
``slope_diffusivity``, ``bank_height``, ``bank_height_wet`` and
``bank_residual`` may be fields (one value per
cell); the others are scalars.

Sediment at the edges, per unit, ``set_sediment(unit, **options)``:
``I`` units ``qs`` (m3/s of solid, times the inflow time factor); ``R``
/ ``Rc`` units ``mode`` (``"factor"``: ``factor`` times the sediment that
left the water source of the unit during the previous step; ``"fixed"``:
``qs``), entering at one concentration over the faces of an ``R`` line,
and on an ``Rc`` line split as the sediment left the source at the same
position (the ``sigma`` / ``relax`` of the unit, ``_kernels.rc_kernel``).
``Rc`` cells keep a free bed whatever ``inlet_bed``, the bed beyond their
face continuing the slope over the unit's ``slope_cells`` cells. Sediment
leaves through ``O`` faces with the water. On ``Rp`` edges (a periodic axis
with the bed drop ``rp_drop_ns`` / ``rp_drop_ew``) the load crosses the
wrap with the water and the beds of both sides meet in the frame of
either; ``mode`` / ``factor`` / ``qs`` add to the cells of the edge
(f - 1) times the load entering through each wrap face (``_kernels.py``,
``fm_rp``), as ``set_edge`` does for the water; the bed of these cells is
free.

Use: construct with ``edges``, set ``z`` (and ``zb``), ``initialize()``,
``set_edge`` / ``set_sediment``, optionally set h, u, v, hc,
``run_flow(n)`` (flow alone), then ``run(n)`` / ``run_until(t)``.
Monitoring: FuswProgram's, plus ``sediment_flux()`` (per unit, out / in
solid discharge of the last step and cumulative volumes) and
``sediment_budget()``.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import numpy as np

from pyfastflow.core.model import Dim, Model
from pyfastflow.flood.fusw import _edges as fe
from pyfastflow.flood.fusw._common import FACE_BEDS
from pyfastflow.flood.fusw._kernels import PARAM_ALIAS
from pyfastflow.flood.fusw.program import FuswHost, declare_fusw

from . import _kernels as fk
from ._laws import DEPOSITION_LAWS, ENTRAINMENT_LAWS

SHAPE = (Dim("ny"), Dim("nx"))
PARAMS = {
    "tau_c": 1.0, "entrainment_rate": 1.0e-4, "entrainment_exponent": 1.5,
    "settling_velocity": 0.1, "friction_angle": 32.0, "lateral_factor": 1.0,
    "spiral_weight": 1.0, "avalanche_time": 0.0, "adaptation_length": 2.0,
    "slope_diffusivity": 0.0, "bank_height": 1.0, "bank_height_wet": 0.5,
    "bank_residual": 0.5, "porosity": 0.4, "morpho_factor": 1.0,
}
PER_CELL = ("tau_c", "entrainment_rate", "entrainment_exponent", "settling_velocity",
            "friction_angle", "lateral_factor", "spiral_weight", "adaptation_length",
            "slope_diffusivity", "bank_height", "bank_height_wet", "bank_residual")
def _real(config):
    return config["precision"]


class FuswMorphoProgram(FuswHost, Model):
    """Bed-stress morphodynamics on the FullSWOF solver (module docstring)."""

    @classmethod
    def declare(cls, d):
        declare_fusw(d)
        d.config("face_bed", choices=FACE_BEDS, default="central")
        d.config("bedrock", choices=(False, True), default=False)
        d.config("outlet_bed", choices=("fixed", "slope"), default="fixed")
        d.config("inlet_bed", choices=("fixed", "free"), default="fixed")
        d.config("entrainment_law", choices=tuple(ENTRAINMENT_LAWS), default="excess")
        d.config("deposition_law", choices=tuple(DEPOSITION_LAWS), default="settling")
        d.config("stress_adaptation", choices=(False, True), default=False)
        d.config("slope_flux", choices=(False, True), default=False)
        d.config("avalanche", choices=(False, True), default=True)
        d.config("bank_failure", choices=(False, True), default=False)
        d.config("sediment_model", choices=("generic", "excess_only"), default="generic")
        for name, value in PARAMS.items():
            if name in PER_CELL:
                d.param(name, "auto", "f32", value=value, shape=SHAPE)
            else:
                d.param(name, "auto", "f32", value=value)
        d.data("hc", _real, SHAPE, role="state")
        d.data("zb", _real, SHAPE, role="state", when=lambda c: bool(c["bedrock"]))
        d.data("rb", _real, SHAPE, role="internal", when=lambda c: bool(c["bedrock"]))
        d.data("tau_e", _real, SHAPE, role="state", when=fk.adapts)
        d.data("tau_s", _real, SHAPE, role="internal", when=fk.adapts)
        d.data("bfx", _real, (Dim("ny"), Dim("nx") + 1), role="state", when=fk.fails)
        d.data("bfy", _real, (Dim("ny") + 1, Dim("nx")), role="state", when=fk.fails)
        for name in fk.CELLS:
            d.data(name, _real, SHAPE, role="internal")
        for name in fk.X_FACES:
            d.data(name, _real, (Dim("ny"), Dim("nx") + 1), role="internal")
        for name in fk.Y_FACES:
            d.data(name, _real, (Dim("ny") + 1, Dim("nx")), role="internal")
        d.data("rc_cell", "u8", SHAPE, role="internal", when=fe.has_rc)
        d.data("rc_zg", _real, SHAPE, role="internal", when=fe.has_rc)
        d.data("rp_sed", _real, SHAPE, role="internal", when=fe.has_rp)
        for name in ("sed_out_pos", "sed_pattern", "sed_conc_pos"):
            d.data(name, "f64", lambda c: (2 * (int(c["nx"]) + int(c["ny"])),), role="internal",
                   when=fe.has_rc)
        d.data("sed_param", "f64", lambda c: (fe.n_units(c) * fk.N_SED_PARAM,), role="internal")
        d.data("sed_state", "f64", lambda c: (fe.n_units(c) * fk.N_SED_STATE,), role="internal")
        d.sequence("_step", fk.step_factory, alias=PARAM_ALIAS)
        d.sequence("_flow", fk.flow_factory, alias=PARAM_ALIAS)

    def __init__(self, be, pool=None, **options):
        if options.get("edges") is None:
            raise ArgumentError("FuswMorphoProgram needs edges")
        if options.get("tiles", False):
            raise ArgumentError("FuswMorphoProgram: tiles not available (the sediment kernels run on every cell)")
        if options.get("time_stepping", "global") != "global":
            raise ArgumentError("FuswMorphoProgram: time_stepping must be global (the bed evolves in real time)")
        if options.get("sediment_model", "generic") == "excess_only":
            on = [k for k, default in (("avalanche", True), ("bank_failure", False), ("slope_flux", False),
                                       ("stress_adaptation", False)) if options.get(k, default)]
            if options.get("secondary_flow", "none") != "none":
                on.append("secondary_flow")
            if on:
                raise ArgumentError(f"FuswMorphoProgram: sediment_model='excess_only' needs {', '.join(on)} off")
        super().__init__(be, pool, **options)
        opts = []
        for lt in self._edge_plan.letters:
            opts.append({"I": {"qs": 0.0}, "R": {"mode": "factor", "factor": 1.0, "qs": 0.0},
                         "Rc": {"mode": "factor", "factor": 1.0, "qs": 0.0},
                         "Rp": {"mode": "factor", "factor": 1.0, "qs": 0.0}}.get(lt, {}))
        object.__setattr__(self, "_sed_opts", opts)
        object.__setattr__(self, "_bed0", None)

    def _push_sediment(self):
        table = np.zeros((self._edge_plan.n_units, fk.N_SED_PARAM), dtype=np.float64)
        for u, o in enumerate(self._sed_opts):
            if o:
                table[u, fk.Q_QS] = float(o["qs"])
                table[u, fk.Q_FACTOR] = float(o.get("factor", 0.0))
                table[u, fk.Q_MODE] = 1.0 if o.get("mode") == "factor" else 0.0
        self.handle("sed_param").from_numpy(table.ravel())

    def initialize(self):
        """FuswProgram ``initialize``, then zero the load, its fluxes and
        the sediment sums (``tau_e`` unset: the local stress at the first
        step); the bed volume of the budget is taken now."""
        super().initialize()
        for name in ("hc", "sed_state") + fk.CELLS + fk.X_FACES + fk.Y_FACES:
            self.handle(name).array.fill(0)
        if fe.has_rc(self.config):
            plan = self._edge_plan
            mask = np.zeros(self.nx * self.ny, dtype=np.uint8)
            for u, lt in enumerate(plan.letters):
                if lt == "Rc":
                    np.bitwise_or.at(mask, plan.cells[u], np.uint8(1 << fe.SIDE[plan.sides[u][0]]))
            self.handle("rc_cell").from_numpy(mask.reshape(self.handle("rc_cell").array.shape))
            self.handle("rc_zg").from_numpy(self.handle("z").to_numpy())
            for name in ("sed_out_pos", "sed_pattern"):
                self.handle(name).array.fill(0)
            self.handle("sed_conc_pos").array.fill(-1)
        if fe.has_rp(self.config):
            self.handle("rp_sed").array.fill(0)
        if fk.adapts(self.config):
            self.handle("tau_e").array.fill(-1)
            self.handle("tau_s").array.fill(0)
        if fk.fails(self.config):
            self.handle("bfx").array.fill(0)
            self.handle("bfy").array.fill(0)
        self._push_sediment()
        object.__setattr__(self, "_bed0", self._bed_volume())

    def set_sediment(self, unit, **options):
        """Sediment options of an ``I`` (``qs``) or ``R`` / ``Rc`` / ``Rp``
        (``mode``, ``factor``, ``qs``) unit (module docstring)."""
        plan = self._edge_plan
        u = plan.unit(unit)
        lt = plan.letters[u]
        allowed = {"I": ("qs",), "R": ("mode", "factor", "qs"),
                   "Rc": ("mode", "factor", "qs"), "Rp": ("mode", "factor", "qs")}.get(lt, ())
        bad = set(options) - set(allowed)
        if bad:
            raise ArgumentError(f"set_sediment: unit {plan.name(u)} ({lt}) takes {allowed}, "
                             f"got {sorted(bad)}")
        new = dict(self._sed_opts[u])
        new.update(options)
        if lt in ("R", "Rc", "Rp") and new["mode"] not in ("factor", "fixed"):
            raise ArgumentError("set_sediment: mode must be 'factor' or 'fixed'")
        self._sed_opts[u] = new
        self._push_sediment()

    def sediment_flux(self):
        """Per unit: ``out`` / ``in`` solid discharge of the last step
        (m3/s), ``volume_out`` / ``volume_in`` (m3, cumulative)."""
        plan = self._edge_plan
        st = self.handle("sed_state").to_numpy().reshape(plan.n_units, fk.N_SED_STATE)
        return {plan.name(u): {"letter": lt, "out": float(st[u, fk.T_OUT]),
                               "in": float(st[u, fk.T_IN]),
                               "volume_out": float(st[u, fk.T_VOL_OUT]),
                               "volume_in": float(st[u, fk.T_VOL_IN])}
                for u, lt in enumerate(plan.letters)}

    def _bed_volume(self):
        z = self.handle("z").array.astype("float64")
        return float(z.sum()) * (1.0 - float(self.porosity.read())) * self.dx * self.dx

    def sediment_budget(self):
        """Solid volumes (m3): ``bed`` change since ``initialize`` ((1 - p)
        sum z dx^2), ``load`` (sum hc dx^2), cumulative ``in`` / ``out``
        through the edges and ``error`` = bed + load - in + out (0 up to
        rounding with ``morpho_factor`` 1 and ``outlet_bed="fixed"``)."""
        flux = self.sediment_flux()
        bed = self._bed_volume() - self._bed0
        load = float(self.handle("hc").array.sum(dtype="float64")) * self.dx * self.dx
        vin = sum(f["volume_in"] for f in flux.values())
        vout = sum(f["volume_out"] for f in flux.values())
        return {"bed": bed, "load": load, "in": vin, "out": vout,
                "error": bed + load - vin + vout}

    def run_flow(self, n=1):
        """Advance ``n`` steps of the flow alone (bed and load frozen)."""
        self._prepare()
        self._flow(int(n))



__all__ = ["FuswMorphoProgram"]
