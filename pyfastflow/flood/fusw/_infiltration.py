"""Infiltration laws of the shallow-water update (FullSWOF).

``make_infiltration(law, real)`` returns a helper

    real fusw_infiltration(real h, real infiltrated, real dt, int i)

giving the depth infiltrated over dt from a cell of depth h whose
cumulative infiltrated depth is ``infiltrated`` (at most h):

  - ``none``: 0;
  - ``green_ampt``: min(h, min(I_c, IMAX) dt) with the Green-Ampt capacity
    of the cumulative depth V = max(infiltrated, IE_CA),
      I_c = K + K (PSI + h) DTHETA / V,
    K = KS without crust (ZCRUST < EPSILON), K = KC while V <= ZCRUST
    DTHETA + IE_CA, else the series conductivity
    1 / ((1 - ZCRUST DTHETA / V) / KS + (ZCRUST DTHETA / V) / KC).

``declare(b, shape)`` declares on ``b`` (a model's ``Declarations``) the config
``infiltration`` and, with a law, the per-cell parameters ``ks``, ``kc``,
``dtheta``, ``psi``, ``zcrust``, ``imax`` (``shape``: the cell shape), the
scalar ``ie_ca`` and the cumulative infiltrated depth
``infiltrated`` (output) and its order-2 stage copy ``infiltrated_stage``
(both (0, 0) without).

Author: B.G (10/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core.model import Helper

from ._common import literal

INFILTRATIONS = ("none", "green_ampt")


def declare(b, shape):
    b.config("infiltration", choices=INFILTRATIONS, default="none")
    on = lambda c: c["infiltration"] != "none"
    for name in ("ks", "kc", "dtheta", "psi", "zcrust", "imax"):
        b.param(name, "auto", "f32", value=0.0, shape=shape, when=on)
    b.param("ie_ca", "auto", "f32", value=1.0e-8, when=on)
    cells = lambda flag: lambda c: (c["ny"], c["nx"]) if flag(c) else (0, 0)
    real = lambda c: c["precision"]
    b.data("infiltrated", real, cells(on), role="output", reset=0)
    b.data("infiltrated_stage", real, cells(lambda c: on(c) and int(c["order"]) == 2),
           role="internal", reset=0)


def make_infiltration(law: str, real: str) -> Helper:
    if law not in INFILTRATIONS:
        raise ArgumentError(f"infiltration must be one of {INFILTRATIONS}, got {law!r}")
    c = literal(real)
    if law == "none":
        body = f"(void)h; (void)infiltrated; (void)dt; (void)i; return {c(0)};"
    else:
        body = f'''{real} ks = ({real})$ctx.KS.get(i)$;
    {real} kc = ({real})$ctx.KC.get(i)$;
    {real} dtheta = ({real})$ctx.DTHETA.get(i)$;
    {real} psi = ({real})$ctx.PSI.get(i)$;
    {real} zcrust = ({real})$ctx.ZCRUST.get(i)$;
    {real} v = fmax(infiltrated, ({real})$ctx.IE_CA.get(0)$);
    {real} k;
    if (zcrust < ({real})$ctx.EPSILON.get(0)$) {{
        k = ks;
    }} else if (v <= zcrust * dtheta + ({real})$ctx.IE_CA.get(0)$) {{
        k = kc;
    }} else {{
        {real} f = zcrust * dtheta / v;
        k = {c(1)} / (({c(1)} - f) / ks + f / kc);
    }}
    {real} capacity = fmin(k + k * (psi + h) * dtheta / v, ({real})$ctx.IMAX.get(i)$);
    return fmin(h, capacity * dt);'''
    return Helper(
        f"__device__ {real} fusw_infiltration({real} h, {real} infiltrated, {real} dt, int i) {{\n    {body}\n}}\n")


def infiltration_text(config, kind, real, weight):
    """Stage arguments and text of the ``infiltration`` slot: the depth
    infiltrated over dt taken from hn, its volume into ``vol_inf``, the
    cumulative depth advanced (Heun average on ``second``)."""
    if config["infiltration"] == "none":
        return "", ""
    c = literal(real)
    args = {
        "euler": f", {real}* infiltrated",
        "first": f", const {real}* infiltrated, {real}* infiltrated_stage",
        "second": f", {real}* infiltrated, const {real}* infiltrated_stage",
    }[kind]
    base = "infiltrated_stage[i]" if kind == "second" else "infiltrated[i]"
    store = {
        "euler": "infiltrated[i] = base + inf;",
        "first": "infiltrated_stage[i] = base + inf;",
        "second": f"infiltrated[i] = {c(0.5)} * (infiltrated[i] + base + inf);",
    }[kind]
    return args, f'''
        {real} base = {base};
        {real} inf = $ctx.infiltration(hn, base, dt, i)$;
        hn -= inf;
        vol_inf += {weight} * (double)inf * (double)area;
        {store}'''
