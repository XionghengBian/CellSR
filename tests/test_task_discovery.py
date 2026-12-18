import pandas as pd

from cellsr.adapters import BouncingBallAdapter
from cellsr.task_discovery import TaskDiscoverer, TaskDiscoveryContext, TaskTemplate


def _raw_trajectory(data):
    return data[["track_id", "window_id", "series_id", "t", "y"]].copy()


def test_task_template_preserves_math_and_arbitrary_metadata():
    prepared = {"observations": pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 3.0]})}
    template = TaskTemplate(
        "linear_probe",
        "observations",
        "static_relation",
        input_columns=("x",),
        target_column="y",
        metadata={"population_key": "shared_linear_probe", "custom_tag": "kept"},
        relation_family="functional_map",
        structure_role="primary_scalar_relation",
        source_structure="sample_table",
    )

    tasks = TaskDiscoverer([template]).discover(TaskDiscoveryContext(prepared))

    assert len(tasks) == 1
    assert tasks[0].population_key == "shared_linear_probe"
    assert tasks[0].metadata["custom_tag"] == "kept"
    assert tasks[0].metadata["relation_family"] == "functional_map"
    assert tasks[0].metadata["structure_role"] == "primary_scalar_relation"
    assert tasks[0].metadata["source_structure"] == "sample_table"
    assert not tasks[0].clean_data().empty



def test_bouncing_ball_discovers_tasks_from_raw_trajectory():
    adapter = BouncingBallAdapter(noise=0.0)
    raw = _raw_trajectory(adapter.generate_demo(seed=1))

    prepared = adapter.prepare(raw, generate_demo=False, seed=1)
    tasks = adapter.build_tasks(prepared)
    task_names = {task.name for task in tasks}

    assert {"gravity_derivative", "free_fall_trajectory", "bounce_map"}.issubset(task_names)
    assert all(not task.clean_data().empty for task in tasks)


def test_bouncing_ball_infers_events_from_raw_trajectory():
    adapter = BouncingBallAdapter(noise=0.0)
    raw = _raw_trajectory(adapter.generate_demo(seed=1))

    prepared = adapter.prepare(raw, generate_demo=False, seed=1)
    events = prepared["events"]

    assert not events.empty
    assert {"dy_dt_before", "dy_dt_after"}.issubset(events.columns)
    assert ((events["dy_dt_before"] < 0.0) & (events["dy_dt_after"] > 0.0)).any()


def test_discovered_bouncing_ball_task_metadata_is_stable():
    adapter = BouncingBallAdapter(noise=0.0)
    raw = _raw_trajectory(adapter.generate_demo(seed=1))
    prepared = adapter.prepare(raw, generate_demo=False, seed=1)
    tasks = {task.name: task for task in adapter.build_tasks(prepared)}

    assert tasks["gravity_derivative"].metadata["law_key"] == "gravity_law"
    assert tasks["gravity_derivative"].metadata["evidence_role"] == "core"
    assert tasks["gravity_derivative"].metadata["relation_family"] == "constant_derivative_relation"
    assert tasks["gravity_derivative"].metadata["structure_role"] == "primary_differential_component"
    assert tasks["gravity_derivative"].metadata["source_structure"] == "time_series_segment"
    assert tasks["gravity_derivative"].population_key == "gravity_derivative"
    assert tasks["free_fall_trajectory"].metadata["law_key"] == "gravity_law"
    assert tasks["free_fall_trajectory"].metadata["evidence_role"] == "validation"
    assert tasks["free_fall_trajectory"].metadata["relation_family"] == "polynomial_trajectory_relation"
    assert tasks["free_fall_trajectory"].metadata["structure_role"] == "trajectory_validation_projection"
    assert tasks["free_fall_trajectory"].metadata["source_structure"] == "time_series_segment_initial_conditions"
    assert tasks["free_fall_trajectory"].population_key == "free_fall_trajectory"
    assert tasks["bounce_map"].metadata["law_key"] == "rebound_law"
    assert tasks["bounce_map"].metadata["evidence_role"] == "core"
    assert tasks["bounce_map"].metadata["relation_family"] == "event_transition_relation"
    assert tasks["bounce_map"].metadata["structure_role"] == "primary_event_map"
    assert tasks["bounce_map"].metadata["source_structure"] == "event_pair_samples"
    assert tasks["bounce_map"].population_key == "bounce_map"


def test_raw_bouncing_ball_windows_preserve_task_identity():
    adapter = BouncingBallAdapter(changing_g=True, changing_restitution=True, noise=0.0)
    raw = _raw_trajectory(adapter.generate_demo_sequence(seed=1))

    prepared = adapter.prepare(raw, generate_demo=False, seed=1)
    windows = adapter.build_task_windows(prepared)

    assert len(windows) == 2
    first_names = {task.name for task in windows[0]}
    second_names = {task.name for task in windows[1]}
    assert first_names == second_names
    assert {task.window_id for task in windows[0]} == {0}
    assert {task.window_id for task in windows[1]} == {1}
    assert {task.population_key for task in windows[0]} == {task.population_key for task in windows[1]}
