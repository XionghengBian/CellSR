import numpy as np
import pandas as pd

from cellsr.adapters import BouncingBallAdapter, DropletInterfaceAdapter, SPHFluidSolidAdapter
from main import print_report
from cellsr.coupling import (
    LawCandidate,
    LawEvidenceLink,
    PhysicalLawSpec,
    PhysicalProcessSpec,
    ProcessCandidate,
    SharedParameterLink,
    SharedParameterSpec,
    TaskGroupSpec,
    apply_group_feedback,
    apply_law_feedback,
    measure_process_harmony,
    score_physical_law,
    score_physical_process,
    score_task_group,
)
from cellsr.ecology import EcosystemConfig, SymbolicEcosystem
from cellsr.expression import ExpressionGenome, ExpressionNode
from cellsr.population import SymbolicPlasticityConfig
from cellsr.search import EquationCandidate
from cellsr.tasks import TaskFactory


def _assert_math_metadata(task):
    assert task.metadata["relation_family"]
    assert task.metadata["structure_role"]
    assert task.metadata["source_structure"]



def _candidate(task_name, expr, mse=1.0, fitness=1.0):
    genome = ExpressionGenome(ExpressionNode.constant(0.0))
    return EquationCandidate(task_name, genome, mse, 1, fitness, coefficients=np.asarray([1.0]), metadata={"fitted_expr": expr, "window_id": 0})


def _process_candidate(parameter_value=9.8, expr=-9.8, process_fitness=2.0):
    member = _candidate("gravity_derivative", expr, fitness=process_fitness)
    law = LawCandidate(
        "gravity_law",
        "gravity law",
        "continuous_force",
        {"gravity_derivative": member},
        {},
        {"g": parameter_value},
        {},
        process_fitness,
        0.0,
        0.0,
        0.0,
        0.0,
        process_fitness,
        {"law_key": "gravity_law", "window_id": 0},
    )
    return ProcessCandidate("bouncing_ball_process", "bouncing ball", {"gravity_law": law}, {"g": parameter_value}, process_fitness, 0.0)


def test_core_and_validation_evidence_are_separate_law_layers():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    derivative = factory.static_relation("gravity_derivative", data, ["x"], "y")
    trajectory = factory.static_relation("free_fall_trajectory", data, ["x"], "y")
    law = PhysicalLawSpec(
        "gravity_law",
        "gravity law",
        "continuous_force",
        {"g": SharedParameterSpec("g", lower=0.0, scale=9.8)},
        [
            LawEvidenceLink("g", "gravity_derivative", lambda candidate, task: 9.8, role="core"),
            LawEvidenceLink("g", "free_fall_trajectory", lambda candidate, task: float(candidate.metadata["g"]), role="validation"),
        ],
    )
    derivative_candidate = _candidate("gravity_derivative", -9.8, fitness=1.0)
    trajectory_candidate = _candidate("free_fall_trajectory", -4.9, fitness=1.1)
    trajectory_candidate.metadata["g"] = 9.7

    ranked = score_physical_law(
        law,
        {"gravity_derivative": derivative, "free_fall_trajectory": trajectory},
        {"gravity_derivative": [derivative_candidate], "free_fall_trajectory": [trajectory_candidate]},
    )

    assert ranked[0].core_members == {"gravity_derivative": derivative_candidate}
    assert ranked[0].auxiliary_members == {"free_fall_trajectory": trajectory_candidate}
    assert ranked[0].estimates["g"][0].role == "core"
    assert ranked[0].estimates["g"][1].role == "validation"


def test_validation_evidence_penalty_does_not_replace_core_law_member():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    derivative = factory.static_relation("gravity_derivative", data, ["x"], "y")
    trajectory = factory.static_relation("free_fall_trajectory", data, ["x"], "y")
    law = PhysicalLawSpec(
        "gravity_law",
        "gravity law",
        "continuous_force",
        {"g": SharedParameterSpec("g", lower=0.0, scale=9.8)},
        [
            LawEvidenceLink("g", "gravity_derivative", lambda candidate, task: 9.8, role="core"),
            LawEvidenceLink("g", "free_fall_trajectory", lambda candidate, task: float(candidate.metadata["g"]), role="validation"),
        ],
    )
    derivative_candidate = _candidate("gravity_derivative", -9.8, fitness=1.0)
    consistent = _candidate("free_fall_trajectory", -4.9, fitness=0.9)
    consistent.metadata["g"] = 9.7
    inconsistent = _candidate("free_fall_trajectory", -1.5, fitness=1.5)
    inconsistent.metadata["g"] = 3.0

    ranked = score_physical_law(
        law,
        {"gravity_derivative": derivative, "free_fall_trajectory": trajectory},
        {"gravity_derivative": [derivative_candidate], "free_fall_trajectory": [inconsistent, consistent]},
    )

    assert ranked[0].core_members["gravity_derivative"] is derivative_candidate
    assert ranked[0].auxiliary_members["free_fall_trajectory"] is consistent
    assert ranked[0].evidence_penalty < 0.01


def test_parameter_range_penalty_lowers_legacy_group_joint_fitness():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    bounce = factory.static_relation("bounce_map", data, ["x"], "y")
    group = TaskGroupSpec(
        "physics",
        ["bounce_map"],
        {"e": SharedParameterSpec("e", lower=0.0, upper=1.2, scale=1.0)},
        [SharedParameterLink("e", "bounce_map", lambda candidate, task: float(candidate.metadata["e"]))],
    )
    valid = _candidate("bounce_map", -0.8, fitness=1.0)
    valid.metadata["e"] = 0.8
    invalid = _candidate("bounce_map", -2.0, fitness=1.1)
    invalid.metadata["e"] = 2.0

    ranked = score_task_group(group, {"bounce_map": bounce}, {"bounce_map": [invalid, valid]}, range_weight=2.0)

    invalid_group = next(item for item in ranked if item.members["bounce_map"] is invalid)
    assert invalid_group.range_penalty > 0.0
    assert ranked[0].members["bounce_map"] is valid


def test_physical_process_supports_non_bouncing_law_types():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    curvature_task = factory.static_relation("curvature_pressure", data, ["x"], "y")
    transport_task = factory.static_relation("interface_flux", data, ["x"], "y")
    curvature_candidate = _candidate("curvature_pressure", 0.072, fitness=1.0)
    transport_candidate = _candidate("interface_flux", 3.5, fitness=0.9)
    process = PhysicalProcessSpec(
        "droplet_interface_process",
        "droplet interface process",
        [
            PhysicalLawSpec(
                "young_laplace_law",
                "Young-Laplace pressure balance",
                "interfacial_balance",
                {"surface_tension": SharedParameterSpec("surface_tension", lower=0.0, scale=0.1)},
                [LawEvidenceLink("surface_tension", "curvature_pressure", lambda candidate, task: 0.072, role="core")],
            ),
            PhysicalLawSpec(
                "interface_transport_law",
                "interface transport law",
                "transport_flux",
                {"mobility": SharedParameterSpec("mobility", lower=0.0, scale=1.0)},
                [LawEvidenceLink("mobility", "interface_flux", lambda candidate, task: 3.5, role="core")],
            ),
        ],
    )

    ranked = score_physical_process(
        process,
        {"curvature_pressure": curvature_task, "interface_flux": transport_task},
        {"curvature_pressure": [curvature_candidate], "interface_flux": [transport_candidate]},
    )

    assert ranked
    assert ranked[0].process_key == "droplet_interface_process"
    assert ranked[0].laws["young_laplace_law"].law_type == "interfacial_balance"
    assert ranked[0].laws["interface_transport_law"].law_type == "transport_flux"


def test_identical_process_candidates_have_full_ecological_harmony():
    previous = _process_candidate(parameter_value=9.8, expr=-9.8)
    current = _process_candidate(parameter_value=9.8, expr=-9.8)

    metric = measure_process_harmony(previous, current)

    assert metric.parameter_drift == 0.0
    assert metric.structure_drift == 0.0
    assert metric.equation_drift == 0.0
    assert metric.ecological_harmony_score == 1.0
    assert metric.stability_penalty == 0.0


def test_parameter_change_reduces_ecological_harmony():
    previous = _process_candidate(parameter_value=9.8, expr=-9.8)
    current = _process_candidate(parameter_value=11.0, expr=-9.8)

    metric = measure_process_harmony(previous, current)

    assert metric.parameter_drift > 0.0
    assert metric.equation_drift > 0.0
    assert metric.ecological_harmony_score < 1.0


def test_expression_change_adds_structure_drift():
    previous = _process_candidate(parameter_value=9.8, expr=-9.8)
    # A scalar coefficient change is not a structure change. Change the actual
    # functional dependence while holding the extracted parameter fixed.
    current = _process_candidate(parameter_value=9.8, expr="x**2")

    metric = measure_process_harmony(previous, current)

    assert metric.structure_drift > 0.0
    assert metric.equation_drift > 0.0


def test_missing_previous_process_marks_harmony_comparison_unavailable():
    current = _process_candidate(parameter_value=9.8, expr=-9.8)

    metric = measure_process_harmony(None, current)

    assert metric.comparison_available is False
    assert metric.equation_drift is None
    assert metric.ecological_harmony_score == 1.0


def test_law_feedback_writes_core_and_validation_metadata():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    derivative = factory.static_relation("gravity_derivative", data, ["x"], "y")
    trajectory = factory.static_relation("free_fall_trajectory", data, ["x"], "y")
    law = PhysicalLawSpec(
        "gravity_law",
        "gravity law",
        "continuous_force",
        {"g": SharedParameterSpec("g", lower=0.0, scale=9.8)},
        [
            LawEvidenceLink("g", "gravity_derivative", lambda candidate, task: 9.8, role="core"),
            LawEvidenceLink("g", "free_fall_trajectory", lambda candidate, task: 9.7, role="validation"),
        ],
    )
    derivative_candidate = _candidate("gravity_derivative", -9.8, fitness=1.0)
    trajectory_candidate = _candidate("free_fall_trajectory", -4.85, fitness=1.0)
    candidates = score_physical_law(
        law,
        {"gravity_derivative": derivative, "free_fall_trajectory": trajectory},
        {"gravity_derivative": [derivative_candidate], "free_fall_trajectory": [trajectory_candidate]},
    )

    apply_law_feedback(candidates)

    assert derivative_candidate.metadata["physical_law"] == "gravity_law"
    assert derivative_candidate.metadata["evidence_role"] == "core"
    assert "law_fitness" in derivative_candidate.metadata
    assert trajectory_candidate.metadata["physical_law"] == "gravity_law"
    assert trajectory_candidate.metadata["evidence_role"] == "validation"
    assert "law_fitness" not in trajectory_candidate.metadata


def test_group_feedback_writes_candidate_metadata_for_legacy_groups():
    factory = TaskFactory()
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    task = factory.static_relation("gravity_derivative", data, ["x"], "y")
    group = TaskGroupSpec(
        "physics",
        ["gravity_derivative"],
        {"g": SharedParameterSpec("g", lower=0.0, scale=9.8)},
        [SharedParameterLink("g", "gravity_derivative", lambda candidate, task: 9.8)],
    )
    candidate = _candidate("gravity_derivative", -9.8, fitness=1.0)
    candidates = score_task_group(group, {"gravity_derivative": task}, {"gravity_derivative": [candidate]})

    apply_group_feedback(candidates)

    assert "joint_fitness" in candidate.metadata
    assert "joint_consistency_penalty" in candidate.metadata
    assert candidate.metadata["shared_parameters"]["g"] == 9.8
    assert candidate.metadata["task_group"] == "physics"


def test_bouncing_ball_adapter_builds_physical_processes():
    adapter = BouncingBallAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    tasks = adapter.build_tasks(prepared)
    processes = adapter.build_physical_processes(prepared, tasks)

    assert processes
    assert processes[0].process_key == "bouncing_ball_process"
    laws = {law.law_key: law for law in processes[0].law_specs}
    assert {"gravity_law", "rebound_law"}.issubset(laws)
    gravity_links = {link.task_name: link.role for link in laws["gravity_law"].evidence_links}
    assert gravity_links["gravity_derivative"] == "core"
    assert gravity_links["free_fall_trajectory"] == "validation"


def test_bouncing_ball_demo_does_not_expose_truth_columns():
    adapter = BouncingBallAdapter()
    data = adapter.generate_demo(seed=1)

    assert "true_g" not in data.columns
    assert "true_restitution" not in data.columns


def test_changing_bouncing_ball_demo_does_not_expose_truth_columns():
    adapter = BouncingBallAdapter(changing_g=True, changing_restitution=True)
    data = adapter.generate_demo_sequence(seed=1)

    assert "true_g" not in data.columns
    assert "true_restitution" not in data.columns


def test_gravity_parameter_scale_comes_from_observations_not_demo_truth():
    adapter = BouncingBallAdapter(g=99.0)
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    prepared["signals"]["d2y_dt2"] = -3.0
    tasks = adapter.build_tasks(prepared)
    processes = adapter.build_physical_processes(prepared, tasks)
    gravity_law = next(law for law in processes[0].law_specs if law.law_key == "gravity_law")

    assert gravity_law.parameter_specs["g"].scale == 3.0


def test_prepare_does_not_replace_acceleration_with_true_g_column():
    adapter = BouncingBallAdapter(g=9.8)
    data = adapter.generate_demo(seed=1)
    data["true_g"] = 123.0
    prepared = adapter.prepare(data, generate_demo=False, seed=1)

    assert prepared["signals"]["d2y_dt2"].abs().median() < 123.0


def test_legacy_bouncing_ball_group_excludes_trajectory_as_core_member():
    adapter = BouncingBallAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    tasks = adapter.build_tasks(prepared)
    groups = adapter.build_task_groups(prepared, tasks)

    assert groups
    assert groups[0].name == "bouncing_ball_physics_core"
    assert "free_fall_trajectory" not in groups[0].task_names


def test_ecosystem_report_contains_physical_process_ecology():
    adapter = BouncingBallAdapter(duration=1.5, n_tracks=3)
    ecosystem = SymbolicEcosystem(EcosystemConfig(population_size=40, generations=1, top_k=3, seed=1))
    report = ecosystem.evolve(adapter, generate_demo=True)

    assert report.process_candidates
    assert report.best_by_process
    assert report.best_by_law
    assert report.law_metrics
    assert report.process_metrics
    assert "ecological_harmony_score" in report.process_metrics[0]
    assert "equation_drift" in report.process_metrics[0]
    assert 0.0 <= report.process_metrics[0]["ecological_harmony_score"] <= 1.0
    assert "physical_process" in report.interpreted_laws
    assert "trajectory_evidence" not in report.interpreted_laws
    assert "gravity" not in report.interpreted_laws
    assert "bounce" not in report.interpreted_laws
    assert "free_fall" not in report.interpreted_laws
    law_cells = report.interpreted_laws["physical_process"]["law_cells"]
    gravity_law = law_cells["gravity_law"]
    assert "gravity_derivative" in gravity_law["core_evidence"]
    assert "free_fall_trajectory" in gravity_law["validation_evidence"]
    estimate_roles = {estimate["role"] for estimate in gravity_law["estimates"]["g"]}
    assert {"core", "validation"}.issubset(estimate_roles)


def test_print_report_names_process_law_cells_and_validation_evidence(capsys):
    adapter = BouncingBallAdapter(duration=1.5, n_tracks=3)
    ecosystem = SymbolicEcosystem(EcosystemConfig(population_size=40, generations=1, top_k=3, seed=1))
    report = ecosystem.evolve(adapter, generate_demo=True)

    print_report(report)
    output = capsys.readouterr().out

    assert "物理过程生态" in output
    assert "law_cells:" in output
    assert "core_evidence:" in output
    assert "validation_evidence:" in output
    assert "parameter_estimates:" in output
    assert "ecological_harmony_score" in output


def test_droplet_interface_adapter_builds_tasks_and_processes():
    adapter = DropletInterfaceAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    tasks = adapter.build_tasks(prepared)
    task_names = {task.name for task in tasks}

    assert {"interface_curvature_pressure", "interface_normal_motion", "droplet_height_evolution"}.issubset(task_names)
    assert all(not task.clean_data().empty for task in tasks)
    for task in tasks:
        _assert_math_metadata(task)
    tasks_by_name = {task.name: task for task in tasks}
    assert tasks_by_name["interface_curvature_pressure"].metadata["relation_family"] == "univariate_linear_relation"
    assert tasks_by_name["droplet_height_evolution"].metadata["structure_role"] == "validation_projection"
    processes = adapter.build_physical_processes(prepared, tasks)
    assert processes
    assert processes[0].process_key == "droplet_interface_process"
    laws = {law.law_key: law for law in processes[0].law_specs}
    assert {"young_laplace_law", "interface_transport_law"}.issubset(laws)
    assert all(law.law_type not in {"continuous_force", "event_force"} for law in laws.values())


def test_droplet_interface_windows_preserve_task_identity():
    adapter = DropletInterfaceAdapter(changing_interface=True)
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    windows = adapter.build_task_windows(prepared)

    assert len(windows) == 2
    first_names = {task.name for task in windows[0]}
    second_names = {task.name for task in windows[1]}
    assert first_names == second_names
    assert {task.window_id for task in windows[0]} == {0}
    assert {task.window_id for task in windows[1]} == {1}
    assert {task.population_key for task in windows[0]} == {task.population_key for task in windows[1]}


def test_sph_fluid_solid_demo_does_not_expose_truth_columns():
    adapter = SPHFluidSolidAdapter()
    data = adapter.generate_demo(seed=1)

    assert not any(column.startswith("true_") for column in data.columns)


def test_sph_fluid_solid_adapter_builds_tasks_and_processes():
    adapter = SPHFluidSolidAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    tasks = adapter.build_tasks(prepared)
    task_names = {task.name for task in tasks}

    assert {
        "pressure_density_relation",
        "viscosity_velocity_laplacian",
        "surface_tension_curvature_force",
        "solid_boundary_force",
        "trajectory_shape_validation",
    }.issubset(task_names)
    assert all(not task.clean_data().empty for task in tasks)
    for task in tasks:
        _assert_math_metadata(task)
    tasks_by_name = {task.name: task for task in tasks}
    assert tasks_by_name["viscosity_velocity_laplacian"].metadata["relation_family"] == "univariate_linear_derivative_relation"
    assert tasks_by_name["trajectory_shape_validation"].metadata["structure_role"] == "validation_projection"
    processes = adapter.build_physical_processes(prepared, tasks)
    assert processes
    assert processes[0].process_key == "fluid_solid_coupling_process"
    laws = {law.law_key: law for law in processes[0].law_specs}
    assert {"pressure_law", "viscosity_law", "surface_tension_law", "boundary_coupling_law"}.issubset(laws)
    boundary_links = {link.task_name: link.role for link in laws["boundary_coupling_law"].evidence_links}
    assert boundary_links["solid_boundary_force"] == "core"
    assert boundary_links["trajectory_shape_validation"] == "validation"


def test_sph_fluid_solid_windows_preserve_task_identity():
    adapter = SPHFluidSolidAdapter(changing_coupling=True)
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    windows = adapter.build_task_windows(prepared)

    assert len(windows) == 2
    first_names = {task.name for task in windows[0]}
    second_names = {task.name for task in windows[1]}
    assert first_names == second_names
    assert {task.window_id for task in windows[0]} == {0}
    assert {task.window_id for task in windows[1]} == {1}
    assert {task.population_key for task in windows[0]} == {task.population_key for task in windows[1]}


def test_sph_fluid_solid_ecosystem_builds_process_report():
    adapter = SPHFluidSolidAdapter(n_samples=80)
    ecosystem = SymbolicEcosystem(EcosystemConfig(population_size=40, generations=1, top_k=3, seed=1))
    report = ecosystem.evolve(adapter, generate_demo=True)

    assert report.best_by_process
    assert "physical_process" in report.interpreted_laws
    law_cells = report.interpreted_laws["physical_process"]["law_cells"]
    assert {"pressure_law", "viscosity_law", "surface_tension_law", "boundary_coupling_law"}.issubset(law_cells)


def test_changing_demo_keeps_process_metrics_and_plasticity_stats():
    adapter = BouncingBallAdapter(changing_g=True, duration=1.5, n_tracks=3)
    ecosystem = SymbolicEcosystem(
        EcosystemConfig(
            population_size=40,
            generations=1,
            top_k=3,
            seed=2,
            plasticity=SymbolicPlasticityConfig(replacement_rate=0.5, maturity_threshold=1, elite_protection=1),
        )
    )
    report = ecosystem.evolve(adapter, generate_demo=True)

    assert any(metric["window_id"] == 1 for metric in report.process_metrics)
    assert any(metric["window_id"] == 1 for metric in report.law_metrics)
    assert report.plasticity_stats
