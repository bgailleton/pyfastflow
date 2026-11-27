"""Edge letters: the boundary of the grid as four edges and segments.

``edges`` (config, four letters for the north, east, south and west edges)
and ``segments`` (config, a tuple of ``(edge, start, stop, letter)``: cells
``start`` to ``stop - 1`` of ``edge``, counted west to east along N / S and
north to south along E / W) declare the boundary. Letters:

  - ``W`` wall;
  - ``O`` open: the faces act by an outlet law (``law``: neumann, stage,
    critical, normal_depth, rating; default ``outlet_type``);
  - ``P`` periodic (whole edge, the opposite edge ``P`` too): sets the grid
    ``boundary``;
  - ``I`` inflow: an inflow line (``_boundary.py``) of discharge ``q``
    (m3/s) times the inflow time factor;
  - ``R`` recirculated inflow: an inflow line of discharge ``factor`` times
    the water that left through its ``source`` (an ``O`` unit, default the
    opposite edge) during the previous step (``mode="factor"``), ``q``
    times the inflow time factor while that outflow is 0 or with
    ``mode="fixed"``;
  - ``Rc`` column-wise recirculated inflow: the discharge of ``R``, split
    over the faces of the line as the water left its source (which must lie
    on the opposite edge) at the same position along the edge, smoothed
    across positions by a Gaussian of ``sigma`` cells (truncated at 3
    sigma, wrapped when that axis is periodic) and relaxed over ``relax``
    seconds (kernel ``fusw_rc``, after the line split; the line split of
    ``R`` until water has left the source);
  - ``Rp`` periodic recirculation (whole edge, the opposite edge ``Rp``
    too): a periodic axis (as ``P``) whose bed drops by ``rp_drop_ns`` /
    ``rp_drop_ew`` (configs, m; ``_common.zoff``) across the wrap, so
    the bed of every cell is read in the frame of its neighbour on the
    other side and the water and sediment cross by the fluxes of the
    solver. Each ``Rp`` unit adds to the cells of its edge, after the step,
    (f - 1) times the water that entered through its face this step (the
    wrap face, column by column), f = ``factor`` (``mode="factor"``,
    default 1: nothing added) or, with ``mode="fixed"``, ``q`` times the
    inflow time factor over the water that entered through the whole edge
    this step (``q`` spread evenly over the edge while none entered), so
    ``q`` enters (kernel ``fusw_rp``); a cell keeps its velocity and its
    depth is at least 0.

A letter is one capital and its lower-case modifiers: ``edges="RcPOP"`` is
north Rc, east P, south O, west P; an all lower-case string reads as
capitals (``"rpop"``).

Units: the four edges are units 0 to 3 (N, E, S, W), segment k is unit
4 + k. A face belongs to the last unit declared over it (the edge, then the
segments in order); every unit keeps its options (``set_edge``). A corner
cell may join two faces of different units only when one is ``W``, or both
are ``O`` with one law (``boundary_type`` holds one code per cell). The
energy slope of an inflow line is ``slope`` when positive, else the mean
over its faces of the water-surface slope (z + h, the bed where dry) from
the cell to the cell ``slope_cells`` inward, measured every step; a
measured slope below ``slope_min`` keeps the last one at least
``slope_min`` (``slope_min`` before any).

Device data (unit u):

  - ``edge_index`` (i32, 2 (nx + ny)): unit of every edge position, edges
    N, E, S, W one after the other (-1 on a ``P`` edge);
  - ``edge_meta`` (i32, U x 5): letter, mode (0 fixed, 1 factor), source
    unit, inflow line, slope_cells;
  - ``edge_param`` (f64, U x 4): q, factor, slope, slope_min;
  - ``edge_state`` (f64, U x 10): accumulated out / in discharge of the
    current step (m3/s), last step's out / in, cumulative out / in volume
    (m3), slope sum and count, slope used, discharge imposed on the line
    (on an ``Rp`` unit, the discharge that entered with the added water).

On an ``Rp`` unit the out / in sums count the wrap faces of its edge
(water leaving / entering the domain through that edge, so the out of one
``Rp`` edge is the in of the opposite one) plus the added water (in when
positive, out when negative): the in less the out of all units is the
volume the edges added.

With an ``Rc`` unit: ``edge_out_pos`` (f64, 2 (nx + ny)), the outward
water discharge of every edge face during the last step (m3/s), and
``rc_pattern`` (f64, 2 (nx + ny)), the relaxed smoothed pattern of every
``Rc`` face.

Kernels: ``edge_lines`` (one thread, start of the step) sets the discharge
and slope of every inflow line from the last step's sums and clears the
slope sums; ``edge_sums`` (one thread per edge position, end of the step)
sums the outward and inward mass flux of every face (the stage-averaged
flux with order 2) and the slopes of the inflow faces; ``edge_commit`` (one
thread, end of the step) moves the sums to the last step and adds them,
times dt, to the cumulative volumes; ``fusw_rp`` (``_kernels.py``, one
block per unit, after the stages) adds the water of the ``Rp`` units.
``initialize`` runs ``edge_sums`` once (zero fluxes) to measure the first
slopes.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from dataclasses import dataclass

import numpy as np

from pyfastflow.core.model import Kernel, Sequence

from ._common import BOUNDARY_CODES, C_DT, C_INFLOW, real_type

EDGES = "NESW"
LETTERS = ("W", "O", "P", "I", "R", "Rc", "Rp")
INFLOW = ("I", "R", "Rc")
RECIRC = ("R", "Rc")
CODE = {"W": 0, "O": 1, "I": 2, "R": 3, "Rc": 4, "Rp": 5}
PERIODIC = ("P", "Rp")
EDGE_LAWS = ("neumann", "stage", "critical", "normal_depth", "rating")
LAW_PARAMS = ("stage", "outlet_slope", "outlet_manning", "rating_a", "rating_b",
              "rating_eta0")
SIDE = {"N": 0, "W": 1, "E": 2, "S": 3}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}

(M_LETTER, M_MODE, M_SOURCE, M_LINE, M_CELLS, M_SIDE) = range(6)
N_META = 6
(P_Q, P_FACTOR, P_SLOPE, P_SLOPE_MIN, P_SIGMA, P_RELAX) = range(6)
N_PARAM = 6
(S_ACC_OUT, S_ACC_IN, S_OUT, S_IN, S_VOL_OUT, S_VOL_IN, S_SLOPE_SUM, S_SLOPE_N,
 S_SLOPE, S_Q) = range(10)
N_STATE = 10


@dataclass(frozen=True)
class EdgePlan:
    """Host description of the edges: ``letters`` per unit, ``index`` (the
    unit of every edge position), per unit its ``cells`` and ``sides`` (flat
    cell index and side letter of each face), ``lines`` (inflow line of
    every unit, -1 if none), ``boundary`` (grid boundary config)."""
    nx: int
    ny: int
    letters: tuple
    index: np.ndarray
    cells: tuple
    sides: tuple
    lines: tuple
    boundary: str

    @property
    def n_units(self):
        return len(self.letters)

    @property
    def n_lines(self):
        return sum(1 for line in self.lines if line >= 0)

    @property
    def line_faces(self):
        return sum(len(self.cells[u]) for u, line in enumerate(self.lines) if line >= 0)

    def unit(self, key):
        """Unit index of an edge letter or a segment number."""
        if isinstance(key, str):
            if key.upper() not in EDGES:
                raise ArgumentError(f"edge must be one of {tuple(EDGES)}, got {key!r}")
            return EDGES.index(key.upper())
        k = int(key)
        if not 0 <= k < self.n_units - 4:
            raise ArgumentError(f"segment must be in [0, {self.n_units - 4})")
        return 4 + k

    def name(self, u):
        return EDGES[u] if u < 4 else u - 4


def edge_letters(text):
    """The letters of an edge string (module docstring)."""
    t = str(text)
    if t == t.lower():
        t = t.upper()
    out = []
    for ch in t:
        if ch.isupper():
            out.append(ch)
        elif ch.islower() and out:
            out[-1] += ch
        else:
            raise ArgumentError(f"edges {text!r}: a letter is a capital and its lower-case "
                             "modifiers")
    bad = [x for x in out if x not in LETTERS]
    if bad:
        raise ArgumentError(f"edges {text!r}: unknown letters {bad}; letters {LETTERS}")
    return out


def has_rp(config):
    """``edges`` hold an ``Rp`` edge."""
    if config.get("edges") is None:
        return False
    return "Rp" in edge_letters(config["edges"])


def has_rc(config):
    """``edges`` or ``segments`` hold an ``Rc`` unit."""
    if config.get("edges") is None:
        return False
    return "Rc" in edge_letters(config["edges"]) + [
        edge_letters(s[3])[0] for s in config.get("segments", ())]


def _length(edge, nx, ny):
    return nx if edge in "NS" else ny


def _cell(edge, p, nx, ny):
    return {"N": p, "S": (ny - 1) * nx + p, "W": p * nx, "E": p * nx + nx - 1}[edge]


def parse_edges(edges, segments, nx, ny) -> EdgePlan:
    """Validate ``edges`` and ``segments`` (module docstring) on an nx x ny
    grid."""
    e = edge_letters(edges)
    if len(e) != 4:
        raise ArgumentError(f"edges={edges!r}: four letters among {LETTERS} "
                         "(north, east, south, west)")
    letter = dict(zip(EDGES, e))
    for a, b in (("N", "S"), ("E", "W")):
        for lt in PERIODIC:
            if (letter[a] == lt) != (letter[b] == lt):
                raise ArgumentError(f"edges={edges!r}: a {lt} edge needs the opposite "
                                 f"edge {lt} ({a}{b})")
    units = list(e)
    owner = {k: np.full(_length(k, nx, ny), EDGES.index(k), dtype=np.int64) for k in EDGES}
    for k, seg in enumerate(segments):
        try:
            edge, start, stop, lt = seg
        except (TypeError, ValueError):
            raise ArgumentError(f"segment {k}: expected (edge, start, stop, letter), got {seg!r}")
        edge = str(edge).upper()
        if edge not in EDGES:
            raise ArgumentError(f"segment {k}: edge must be one of {tuple(EDGES)}")
        lt = edge_letters(lt)
        if len(lt) != 1 or lt[0] not in ("W", "O", "I", "R", "Rc"):
            raise ArgumentError(f"segment {k}: letter must be one of W, O, I, R, Rc")
        lt = lt[0]
        if letter[edge] in PERIODIC:
            raise ArgumentError(f"segment {k}: edge {edge} is periodic")
        length = _length(edge, nx, ny)
        start, stop = int(start), int(stop)
        if not 0 <= start < stop <= length:
            raise ArgumentError(f"segment {k}: need 0 <= start < stop <= {length}")
        owner[edge][start:stop] = 4 + k
        units.append(lt)
    cells = [[] for _ in units]
    sides = [[] for _ in units]
    index = []
    for edge in EDGES:
        if letter[edge] == "P":
            index.append(np.full(_length(edge, nx, ny), -1, dtype=np.int64))
            continue
        index.append(owner[edge])
        for p, u in enumerate(owner[edge]):
            cells[u].append(_cell(edge, p, nx, ny))
            sides[u].append(edge)
    for edge_a, pa, edge_b, pb in (("N", 0, "W", 0), ("N", nx - 1, "E", 0),
                                   ("S", nx - 1, "E", ny - 1), ("S", 0, "W", ny - 1)):
        if letter[edge_a] in PERIODIC or letter[edge_b] in PERIODIC:
            continue
        ua, ub = owner[edge_a][pa], owner[edge_b][pb]
        la, lb = units[ua], units[ub]
        if "W" in (la, lb) or (la == lb == "O"):
            continue
        raise ArgumentError(f"corner {edge_a}{edge_b}: letters {la} and {lb} meet on one "
                         "cell; make one of them W with a segment")
    lines = []
    for u, lt in enumerate(units):
        if lt in INFLOW:
            if not cells[u]:
                raise ArgumentError(f"unit {EDGES[u] if u < 4 else u - 4} ({lt}) has no face")
            lines.append(sum(1 for x in lines if x >= 0))
        else:
            lines.append(-1)
    ew, ns = letter["E"] in PERIODIC, letter["N"] in PERIODIC
    boundary = ("periodic_EW_NS" if ew and ns else "periodic_EW" if ew
                else "periodic_NS" if ns else "normal")
    return EdgePlan(nx, ny, tuple(units), np.concatenate(index).astype(np.int32),
                    tuple(np.asarray(c, dtype=np.int64) for c in cells),
                    tuple(tuple(s) for s in sides), tuple(lines), boundary)


def edge_options(config, options):
    """Constructor options with the grid configs derived from ``edges``."""
    if options.get("edges") is None:
        if options.get("segments"):
            raise ArgumentError("segments needs edges")
        for name in ("rp_drop_ns", "rp_drop_ew"):
            if float(options.get(name, 0.0)) != 0.0:
                raise ArgumentError(f"{name} needs Rp edges")
        return options
    for name in ("boundary", "inflow_lines", "inflow_line_faces", "outlet"):
        if name in options:
            raise ArgumentError(f"edges and {name} are exclusive")
    plan = parse_edges(options["edges"], options.get("segments", ()),
                       int(options["nx"]), int(options["ny"]))
    for name, edge in (("rp_drop_ns", 0), ("rp_drop_ew", 1)):
        if float(options.get(name, 0.0)) != 0.0 and plan.letters[edge] != "Rp":
            raise ArgumentError(f"{name} needs Rp edges on that axis")
    out = dict(options)
    out["edges"] = "".join(edge_letters(options["edges"]))
    out["segments"] = tuple((str(s[0]).upper(), int(s[1]), int(s[2]),
                             edge_letters(s[3])[0]) for s in options.get("segments", ()))
    out["boundary"] = plan.boundary
    out["outlet"] = "mask"
    out["inflow_lines"] = plan.n_lines
    out["inflow_line_faces"] = plan.line_faces
    return out


def has_edges(config):
    return config.get("edges") is not None


def n_units(config):
    return 4 + len(config.get("segments", ()))


def default_options(plan, outlet_type):
    """Options of every unit before any ``set_edge``."""
    law = outlet_type if outlet_type in EDGE_LAWS else "neumann"
    out = []
    for u, lt in enumerate(plan.letters):
        opt = {}
        if lt == "O":
            opt["law"] = law
        if lt in INFLOW:
            opt.update(q=0.0, slope=None, slope_cells=10, slope_min=1.0e-5)
        if lt == "Rc":
            opt.update(sigma=2.0, relax=5.0)
        if lt == "Rp":
            opt.update(mode="factor", factor=1.0, q=0.0)
        if lt in RECIRC:
            src = EDGES.index(OPPOSITE[EDGES[u]]) if u < 4 else EDGES.index(
                OPPOSITE[plan.sides[u][0]])
            opt.update(mode="factor", factor=1.0, source=src)
        out.append(opt)
    return out


def update_options(plan, opts, u, kw):
    """Check and merge ``kw`` into the options of unit ``u``; returns the
    law parameters (per-cell fields) to write."""
    lt = plan.letters[u]
    fields = {k: kw.pop(k) for k in tuple(kw) if k in LAW_PARAMS}
    if fields and lt != "O":
        raise ArgumentError(f"{sorted(fields)}: outlet law parameters need an O unit")
    allowed = {"W": (), "P": (), "O": ("law",),
               "I": ("q", "slope", "slope_cells", "slope_min"),
               "R": ("q", "slope", "slope_cells", "slope_min", "mode", "factor", "source"),
               "Rc": ("q", "slope", "slope_cells", "slope_min", "mode", "factor", "source",
                      "sigma", "relax"),
               "Rp": ("mode", "factor", "q")}[lt]
    bad = set(kw) - set(allowed)
    if bad:
        raise ArgumentError(f"unit {plan.name(u)} ({lt}): unknown options {sorted(bad)}; "
                         f"allowed {allowed + (LAW_PARAMS if lt == 'O' else ())}")
    new = dict(opts[u])
    new.update(kw)
    if lt == "O" and new["law"] not in EDGE_LAWS:
        raise ArgumentError(f"law must be one of {EDGE_LAWS}")
    if lt == "Rp":
        if new["mode"] not in ("factor", "fixed"):
            raise ArgumentError("mode must be 'factor' or 'fixed'")
        if not float(new["factor"]) >= 0.0 or not float(new["q"]) >= 0.0:
            raise ArgumentError("factor and q must be >= 0")
    if lt in RECIRC:
        if new["mode"] not in ("factor", "fixed"):
            raise ArgumentError("mode must be 'factor' or 'fixed'")
        if "source" in kw:
            new["source"] = plan.unit(kw["source"])
        if plan.letters[new["source"]] != "O":
            raise ArgumentError(f"source {plan.name(new['source'])} of unit {plan.name(u)} "
                             "is not an O unit")
    if lt == "Rc":
        own = set(plan.sides[u])
        src = set(plan.sides[new["source"]])
        if len(own) != 1 or src != {OPPOSITE[next(iter(own))]}:
            raise ArgumentError(f"unit {plan.name(u)} (Rc): its faces must lie on one edge and "
                             "its source on the opposite edge")
        if not float(new["sigma"]) >= 0.0 or not float(new["relax"]) >= 0.0:
            raise ArgumentError("sigma and relax must be >= 0")
    if lt in INFLOW:
        if int(new["slope_cells"]) < 1:
            raise ArgumentError("slope_cells must be >= 1")
        if not float(new["slope_min"]) > 0.0:
            raise ArgumentError("slope_min must be > 0")
    opts[u] = new
    return fields


def device_tables(plan, opts):
    """``edge_meta`` (i32) and ``edge_param`` (f64) of the options."""
    meta = np.zeros((plan.n_units, N_META), dtype=np.int32)
    param = np.zeros((plan.n_units, N_PARAM), dtype=np.float64)
    for u, lt in enumerate(plan.letters):
        meta[u, M_LETTER] = CODE.get(lt, 0)
        meta[u, M_SOURCE] = -1
        meta[u, M_LINE] = plan.lines[u]
        o = opts[u]
        if len(plan.sides[u]):
            meta[u, M_SIDE] = EDGES.index(plan.sides[u][0])
        if lt in INFLOW:
            meta[u, M_CELLS] = int(o["slope_cells"])
            param[u, P_Q] = float(o["q"])
            param[u, P_SLOPE] = float(o["slope"]) if o["slope"] is not None else 0.0
            param[u, P_SLOPE_MIN] = float(o["slope_min"])
        if lt in RECIRC:
            meta[u, M_MODE] = 1 if o["mode"] == "factor" else 0
            meta[u, M_SOURCE] = int(o["source"])
            param[u, P_FACTOR] = float(o["factor"])
        if lt == "Rp":
            meta[u, M_MODE] = 1 if o["mode"] == "factor" else 0
            param[u, P_Q] = float(o["q"])
            param[u, P_FACTOR] = float(o["factor"])
        if lt == "Rc":
            param[u, P_SIGMA] = float(o["sigma"])
            param[u, P_RELAX] = float(o["relax"])
    return meta.ravel(), param.ravel()


def boundary_tables(plan, opts, codes, faces):
    """Write the codes and face bits of the edge cells into ``codes`` and
    ``faces`` (flat u8 arrays, modified in place)."""
    touched = np.zeros(codes.size, dtype=bool)
    bits = np.zeros(codes.size, dtype=np.uint8)
    law = np.full(codes.size, -1, dtype=np.int64)
    for u, lt in enumerate(plan.letters):
        if lt in ("W",) + PERIODIC or not len(plan.cells[u]):
            if lt == "W":
                touched[plan.cells[u]] = True
            continue
        code = BOUNDARY_CODES[opts[u]["law"]] if lt == "O" else BOUNDARY_CODES["inflow"]
        cells = plan.cells[u]
        clash = (law[cells] >= 0) & (law[cells] != code)
        if np.any(clash):
            raise ArgumentError(f"unit {plan.name(u)}: a corner cell would take two "
                             "different boundary codes")
        law[cells] = code
        touched[cells] = True
        b = np.array([1 << SIDE[s] for s in plan.sides[u]], dtype=np.uint8)
        np.bitwise_or.at(bits, cells, b)
    codes[touched] = BOUNDARY_CODES["wall"]
    faces[touched] = 0
    set_ = law >= 0
    codes[set_] = law[set_].astype(np.uint8)
    faces[set_] = bits[set_]


def line_tables(plan, capacity, n_lines):
    """``line_cells`` and ``line_offsets`` of the inflow units."""
    cells = np.zeros(max(capacity, 1), dtype=np.int32)
    offsets = np.zeros(n_lines + 1, dtype=np.int32)
    pos = 0
    for u, line in enumerate(plan.lines):
        if line < 0:
            continue
        c = plan.cells[u]
        cells[pos:pos + c.size] = c
        pos += c.size
        offsets[line + 1] = pos
    return cells[:capacity] if capacity else cells[:0], offsets


# ----------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------

def _flux_names(config):
    mean = int(config["order"]) == 2
    return ("fx1m", "fy1m") if mean else ("fx1", "fy1")


def edge_sums_kernel(view, config, real):
    nx, ny = int(config["nx"]), int(config["ny"])
    ne = 2 * (nx + ny)
    fx, fy = _flux_names(config)
    rc = has_rc(config)
    text = f'''
extern "C" __global__ void fusw_edge_sums(
        const {real}* {fx}, const {real}* {fy}, const {real}* z, const {real}* h,
        const int* edge_index,
        const int* edge_meta, const double* edge_param, double* edge_state{", double* edge_out_pos" if rc else ""}) {{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= {ne}) return;
    int u = edge_index[t];
    if (u < 0) return;
    int lt = edge_meta[u * {N_META} + {M_LETTER}];
    bool wrap = lt == {CODE["Rp"]};
    int i, f, di, span;
    double s;
    bool xf;
    if (t < {nx}) {{ int p = t; i = p; f = p; s = -1.0; xf = false; di = {nx}; span = {ny}; }}
    else if (t < {nx + ny}) {{ int p = t - {nx}; i = p * {nx} + {nx - 1};
                              f = wrap ? p * {nx + 1} : p * {nx + 1} + {nx};
                              s = 1.0; xf = true; di = -1; span = {nx}; }}
    else if (t < {2 * nx + ny}) {{ int p = t - {nx + ny}; i = {(ny - 1) * nx} + p;
                                  f = wrap ? p : {ny * nx} + p;
                                  s = 1.0; xf = false; di = -{nx}; span = {ny}; }}
    else {{ int p = t - {2 * nx + ny}; i = p * {nx}; f = p * {nx + 1}; s = -1.0; xf = true;
           di = 1; span = {nx}; }}
    if (!$ctx.grid.is_active(i)$) return;
    double dx = (double)$ctx.grid.DX.get(0)$;
    double q = s * (double)(xf ? {fx}[f] : {fy}[f]) * dx;{chr(10) + "    edge_out_pos[t] = fmax(q, 0.0);" if rc else ""}
    double* st = edge_state + u * {N_STATE};
    if (q > 0.0) atomicAdd(&st[{S_ACC_OUT}], q);
    else if (q < 0.0) atomicAdd(&st[{S_ACC_IN}], -q);
    if ((lt == {CODE["I"]} || lt == {CODE["R"]} || lt == {CODE["Rc"]})
            && !(edge_param[u * {N_PARAM} + {P_SLOPE}] > 0.0)) {{
        int n = min(edge_meta[u * {N_META} + {M_CELLS}], span - 1);
        if (n > 0) {{
            int k = i + n * di;
            atomicAdd(&st[{S_SLOPE_SUM}], ((double)z[i] + (double)h[i] - (double)z[k] - (double)h[k])
                                          / ((double)n * dx));
            atomicAdd(&st[{S_SLOPE_N}], 1.0);
        }}
    }}
}}
'''
    return Kernel(text, domain=ne, grid=view["grid"])


def edge_commit_kernel(config):
    units = n_units(config)
    text = f'''
extern "C" __global__ void fusw_edge_commit(double* edge_state, const double* clock) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    double dt = clock[{C_DT}];
    for (int u = 0; u < {units}; ++u) {{
        double* st = edge_state + u * {N_STATE};
        st[{S_OUT}] = st[{S_ACC_OUT}];
        st[{S_IN}] = st[{S_ACC_IN}];
        st[{S_VOL_OUT}] += dt * st[{S_OUT}];
        st[{S_VOL_IN}] += dt * st[{S_IN}];
        st[{S_ACC_OUT}] = 0.0;
        st[{S_ACC_IN}] = 0.0;
    }}
}}
'''
    return Kernel(text, domain=1)


def edge_lines_kernel(config):
    units = n_units(config)
    text = f'''
extern "C" __global__ void fusw_edge_lines(
        const int* edge_meta, const double* edge_param, double* edge_state,
        double* line_q, double* line_slope, double* line_last, const double* clock) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    for (int u = 0; u < {units}; ++u) {{
        const int* m = edge_meta + u * {N_META};
        const double* p = edge_param + u * {N_PARAM};
        double* st = edge_state + u * {N_STATE};
        int l = m[{M_LINE}];
        if (l < 0) continue;
        double slope = p[{P_SLOPE}];
        if (!(slope > 0.0)) {{
            slope = st[{S_SLOPE_N}] > 0.0 ? st[{S_SLOPE_SUM}] / st[{S_SLOPE_N}] : st[{S_SLOPE}];
            st[{S_SLOPE_SUM}] = 0.0;
            st[{S_SLOPE_N}] = 0.0;
            if (!(slope >= p[{P_SLOPE_MIN}])) slope = st[{S_SLOPE}];
        }}
        slope = fmax(slope, p[{P_SLOPE_MIN}]);
        st[{S_SLOPE}] = slope;
        double q = p[{P_Q}] * clock[{C_INFLOW}];
        if ((m[{M_LETTER}] == {CODE["R"]} || m[{M_LETTER}] == {CODE["Rc"]}) && m[{M_MODE}] == 1) {{
            double qo = edge_state[m[{M_SOURCE}] * {N_STATE} + {S_OUT}];
            if (qo > 0.0) q = p[{P_FACTOR}] * qo;
        }}
        st[{S_Q}] = q;
        line_q[l] = q;
        if (line_slope[l] != slope) {{
            line_slope[l] = slope;
            line_last[l] = -1.0;
        }}
    }}
}}
'''
    return Kernel(text, domain=1)


def rp_geometry_text(config):
    """Device function ``fusw_rp_at(side, p, &f, &xf, &sgn, &cell)``: on
    the ``Rp`` edge ``side`` (0 N, 1 E, 2 S, 3 W), at position ``p``, the
    wrap face ``f`` (an x face when ``xf``), the sign ``sgn`` of a flux
    entering the domain through that edge (sgn F > 0) and the cell it
    enters. Guarded, like ``fusw_zoff``."""
    nx, ny = int(config["nx"]), int(config["ny"])
    return f'''
#ifndef FUSW_RP_AT
#define FUSW_RP_AT
__device__ __forceinline__ void fusw_rp_at(int side, int p, int* f, bool* xf, double* sgn,
                                           int* cell) {{
    if (side == 0) {{ *f = p; *xf = false; *sgn = 1.0; *cell = p; }}
    else if (side == 2) {{ *f = p; *xf = false; *sgn = -1.0; *cell = {(ny - 1) * nx} + p; }}
    else if (side == 1) {{ *f = p * {nx + 1}; *xf = true; *sgn = -1.0; *cell = p * {nx} + {nx - 1}; }}
    else {{ *f = p * {nx + 1}; *xf = true; *sgn = 1.0; *cell = p * {nx}; }}
}}
#endif
'''


def edge_prime_factory(be, view, config):
    """``edge_sums`` alone (the first slopes, at ``initialize``)."""
    return Sequence().add("edge_sums", edge_sums_kernel(view, config, real_type(config)))
