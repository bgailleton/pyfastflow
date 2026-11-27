"""Device-free contract checks for experimental Program recipes."""

from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.graphflood import (
    GraphFloodParticles, GraphFloodRelax, GraphFloodVanilla,
)
from pyfastflow.flow import MFDFlowProgram, SFDFlowProgram
from pyfastflow.visu import HillshadeProgram
from pyfastflow.experimental.golem import GolemNoSedProgram, GolemSedProgram


def test_perlin_program_public_recipe():
    d = PerlinNoiseProgram._decl
    assert set(d._dims) == {"nx", "ny"}
    assert set(d._sequences) == {"generate", "add_southward_slope"}
    assert d._data["noise"].role == "output"


def test_sfd_program_high_level_choices():
    d = SFDFlowProgram._decl
    assert d._config["local_minima"].choices == (
        "none", "reconstruct_epsilon", "cordonnier_carve", "cordonnier_jump",
    )
    assert d._config["accumulation"].choices == (
        "rake_compress", "pointer_jump_push", "pj",
    )
    assert {"route", "resolve_minima", "accumulate"} <= set(d._sequences)
    assert d._data["z"].shape_source
    assert {"nx", "ny"} <= set(d._config)
    assert d._data["rec"].role == "output"
    assert d._data["drainage"].role == "output"


def test_mfd_program_high_level_choices():
    d = MFDFlowProgram._decl
    minima = (
        "none", "reconstruct_epsilon", "cordonnier_carve",
        "fill_cordonnier",
    )
    assert d._config["local_minima"].choices == minima
    assert d._data["z"].shape_source
    assert d._data["drainage"].role == "output"
    assert d._config["quantized_weight"].default is True
    assert set(d._sequences) == {
        "route", "snapshot_receivers", "compute_rank", "compute_cordonnier_fill",
        "resolve_minima", "prepare_mfd_surface", "build_topology", "accumulate",
    }


def test_hillshade_program_public_recipe():
    d = HillshadeProgram._decl
    assert d._config["method"].choices == ("hillshade", "multishade")
    assert set(d._sequences) == {"render"}
    assert d._data["z"].role == "input"
    assert d._data["image"].role == "output"


_TOPOLOGY = (
    "make_surface", "route_local_minima", "snapshot_local_minima",
    "resolve_minima", "prepare_mfd_surface", "refresh_hydraulic_surface",
    "build_topology", "prepare_frontier", "accumulate",
)


def test_graphflood_programs_share_recipe():
    for program in (GraphFloodVanilla, GraphFloodRelax, GraphFloodParticles):
        recipe = program._decl
        assert recipe.name == program.__name__
        assert {"dx", "topology", "boundary", "outlet", "nodata",
                "friction_law", "mfd_local_minima"} <= set(recipe._config)
        assert recipe._config["mfd_local_minima"].choices == (
            "rank_cordonnier", "fill_cordonnier", "carve_cordonnier",
            "reconstruct_epsilon",
        )
        assert recipe._config["mfd_local_minima"].default == "carve_cordonnier"
        assert "quantized_weight" not in recipe._config
        assert recipe._params["precipitation"].mode == "auto"
        assert {"friction_coefficient", "friction_exponent",
                "carve_slope_min"} <= set(recipe._params)
        assert recipe._data["z"].shape_source
        assert recipe._data["h"].role == "state"
        assert recipe._data["Qi"].role == recipe._data["Qo"].role == "output"


def test_graphflood_vanilla_recipe():
    recipe = GraphFloodVanilla._decl
    assert recipe._params["dt"].mode == "auto"
    assert recipe._pipelines["run"] == _TOPOLOGY + ("update_depth",)
    assert recipe._pipelines["run_transient"] == (
        "make_surface", "transport_transient",
    )


def test_graphflood_relax_recipe():
    recipe = GraphFloodRelax._decl
    assert recipe._config["analytical_solver"].choices == ("local", "bottom_up")
    assert {"relaxation", "warmup_relaxation", "depth_cap"} <= set(
        recipe._params)
    assert recipe._pipelines["run"] == _TOPOLOGY + ("update_depth",)
    assert recipe._pipelines["_warmup_pass"] == _TOPOLOGY + (
        "update_depth_capped",
    )


def test_graphflood_particles_recipe():
    recipe = GraphFloodParticles._decl
    assert {"n_particles", "relaxation", "propagate", "spawn_pad",
            "walk_steps", "source_percentile", "warmup_relaxation",
            "depth_cap"} <= set(recipe._params)
    assert recipe._params["propagate"].value == 0.5


def test_golem_nosed_program_public_recipe():
    recipe = GolemNoSedProgram._decl
    assert recipe.name == "GolemNoSedProgram"
    assert recipe._config["topology"].choices == ("D4", "D8")
    assert recipe._config["local_minima"].choices == (
        "none", "reconstruct_epsilon", "cordonnier_carve", "cordonnier_jump",
    )
    assert recipe._data["z"].role == "state"
    assert recipe._data["z"].shape_source
    assert {"rec", "drainage_area", "erosion_rate"} <= set(recipe._data)
    assert recipe._pipelines["run_n_step"] == (
        "apply_uplift", "restore_outlet_z", "route", "resolve_minima",
        "accumulate", "scale_drainage_area", "fluvial", "restore_outlet_z",
        "hillslope", "restore_outlet_z",
    )


def test_golem_sed_program_public_recipe():
    recipe = GolemSedProgram._decl
    assert recipe.name == "GolemSedProgram"
    assert recipe._config["topology"].choices == ("D4", "D8")
    assert recipe._config["hillslope_model"].choices == ("none", "linear_implicit")
    assert recipe._config["hillslope_model"].default == "none"
    assert recipe._config["fluvial_model"].choices == (
        "space", "shared_stream_power",
    )
    assert {"detachment_erodibility", "transport_erodibility"} <= set(recipe._params)
    assert recipe._data["z"].role == "state"
    assert recipe._data["sediment_thickness"].role == "state"
    assert {
        "rock_erosion_rate", "sediment_entrainment_rate",
        "sediment_source_rate", "sediment_flux", "deposition_rate",
        "sediment_export_rate",
    } <= set(recipe._data)
