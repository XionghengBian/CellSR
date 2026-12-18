import numpy as np
import pandas as pd

from cellsr.adapters import BouncingBallAdapter, DropletInterfaceAdapter, SPHFluidSolidAdapter
from main import SCENARIOS
from cellsr.ecology import EcosystemConfig, SymbolicEcosystem
from cellsr.search import SymbolicSearchConfig, SymbolicSearcher
from cellsr.tasks import TaskFactory


def test_searcher_recovers_quadratic_relation():
    x = np.linspace(-2, 2, 80)
    data = pd.DataFrame({"x": x, "y": 3 * x * x - 2})
    task = TaskFactory().static_relation("quadratic", data, ["x"], "y")
    candidates = SymbolicSearcher(SymbolicSearchConfig(population_size=40, generations=1, top_k=3)).fit(task)
    assert candidates
    assert candidates[0].mse < 1e-8


def test_bouncing_ball_adapter_builds_tasks():
    adapter = BouncingBallAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    tasks = adapter.build_tasks(prepared)
    task_names = {task.name for task in tasks}
    assert "gravity_derivative" in task_names
    assert "free_fall_trajectory" in task_names
    assert "bounce_map" in task_names


def test_droplet_interface_scenario_is_registered_and_builds_tasks():
    assert "droplet_interface" in SCENARIOS
    adapter = DropletInterfaceAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    assert adapter.build_tasks(prepared)


def test_sph_fluid_solid_scenario_is_registered_and_builds_tasks():
    assert "sph_fluid_solid" in SCENARIOS
    adapter = SPHFluidSolidAdapter()
    prepared = adapter.prepare(None, generate_demo=True, seed=1)
    task_names = {task.name for task in adapter.build_tasks(prepared)}

    assert "pressure_density_relation" in task_names
    assert "viscosity_velocity_laplacian" in task_names
    assert "surface_tension_curvature_force" in task_names
    assert "solid_boundary_force" in task_names


def test_ecosystem_runs_bouncing_ball_demo():
    adapter = BouncingBallAdapter()
    ecosystem = SymbolicEcosystem(EcosystemConfig(population_size=40, generations=1, top_k=3, seed=1))
    report = ecosystem.evolve(adapter, generate_demo=True)
    assert report.task_candidates
    assert report.interpreted_laws
