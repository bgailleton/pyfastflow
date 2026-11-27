"""Assembly of the CuPy-only, graph-based sediment GOLEM model.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Dim, Model, Sequence
from pyfastflow.flow._program_cupy import noop
from pyfastflow.grid._mask import GridMaskAccessor

from ._sediment_hillslope import SEDIMENT_HILLSLOPE_NAMES
from ._sediment import SEDIMENT_NAMES, sediment_factory
from ._sediment_hillslope import sediment_hillslope_factory
from ._shared_stream_power import SHARED_NAMES, shared_stream_power_factory
from .program import declare_common, declare_pipelines, declare_steps


def _fluvial(be, view, config):
    if config["fluvial_model"] == "space":
        return Sequence().add("space", sediment_factory(be, view, config), **SEDIMENT_NAMES)
    return Sequence().add("shared", shared_stream_power_factory(be, view, config), **SHARED_NAMES)


def _hillslope(be, view, config):
    if config["hillslope_model"] == "none":
        return noop()
    return sediment_hillslope_factory(be, view, config)


class GolemSedProgram(Model):
    """The SFD, SPACE-style sediment GOLEM model.

    ``z`` is the exposed surface and ``sediment_thickness`` is its alluvial
    cover. Bedrock elevation is therefore ``z - sediment_thickness`` without
    an additional persistent field. Fluvial transport follows the current SFD
    receiver graph and deposits by an exponential transport-length survival
    fraction. Set ``hillslope_model="linear_implicit"`` to enable the
    sediment-first implicit surface-diffusion closure. Select
    ``fluvial_model="shared_stream_power"`` for the direct linear ``n=1``
    solve with ``detachment_erodibility`` (Kd) and
    ``transport_erodibility`` (Kt). ``n`` and ``transport_length`` apply to
    the default SPACE mode only. Sequences as GolemNoSedProgram's.

    Author: B.G (11/2026)
    """

    outlet_mask = property(lambda self: GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))

    @classmethod
    def declare(cls, d):
        declare_common(d, tree=False)
        d.config("hillslope_model", choices=("none", "linear_implicit"), default="none")
        d.config("fluvial_model", choices=("space", "shared_stream_power"), default="space")
        shape = (Dim("ny"), Dim("nx"))
        flat = (Dim("ny") * Dim("nx"),)
        for name, value in (("rock_erodibility", 0.0), ("sediment_erodibility", 0.0), ("cover_scale", 1.0),
                            ("transport_length", 1.0e6), ("detachment_erodibility", 0.0),
                            ("transport_erodibility", 1.0)):
            d.param(name, "auto", "f32", value=value, shape=shape)
        d.data("sediment_thickness", "f32", shape, role="state")
        for name in ("rock_erosion_rate", "sediment_entrainment_rate", "sediment_source_rate",
                     "sediment_flux", "deposition_rate"):
            d.data(name, "f32", shape, role="output")
        d.data("sediment_export_rate", "f32", (1,), role="output")
        for name in ("sediment_rec_a", "sediment_rec_b", "shared_remaining", "shared_queue"):
            d.data(name, "i32", flat, lifetime="temp")
        d.data("shared_count", "i32", (4,), lifetime="temp")
        for name in ("sediment_q_alt", "sediment_survival", "sediment_path_a", "sediment_path_b",
                     "shared_phi", "shared_psi", "shared_old_z"):
            d.data(name, "f32", flat, lifetime="temp")
        declare_steps(d, "golem_sed")
        d.sequence("fluvial", _fluvial)
        d.sequence("hillslope", _hillslope, alias=SEDIMENT_HILLSLOPE_NAMES)
        declare_pipelines(d)


def build_golem_sed_program() -> type:
    """The sediment GOLEM model class."""
    return GolemSedProgram


__all__ = ["GolemSedProgram", "build_golem_sed_program"]
