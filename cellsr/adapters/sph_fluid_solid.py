from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from ..coupling import LawEvidenceLink, PhysicalLawSpec, PhysicalProcessSpec, SharedParameterSpec, summarize_process_candidate
from ..task_discovery import TaskDiscoverer, TaskDiscoveryContext, TaskTemplate
from ..tasks import DiscoveryTask


@dataclass
class SPHFluidSolidAdapter:
    name: str = "sph_fluid_solid"
    n_samples: int = 160
    noise: float = 0.0
    include_trajectory_validation: bool = True
    changing_coupling: bool = False

    def prepare(self, data: pd.DataFrame | None, generate_demo: bool = False, seed: int = 42) -> dict[str, Any]:
        if data is None:
            if not generate_demo:
                raise ValueError("sph_fluid_solid requires data or --generate-demo")
            data = self.generate_demo(seed=seed)
        observations = self._standardize(data)
        return {"observations": observations}

    def build_tasks(self, prepared: dict[str, Any]) -> list[DiscoveryTask]:
        return self._build_tasks_for_window(prepared, None)

    def build_task_windows(self, prepared: dict[str, Any]) -> list[list[DiscoveryTask]]:
        observations = prepared["observations"]
        if "window_id" not in observations.columns:
            return [self.build_tasks(prepared)]
        windows: list[list[DiscoveryTask]] = []
        for window_id in sorted(observations["window_id"].dropna().unique()):
            tasks = self._build_tasks_for_window(prepared, int(window_id))
            if tasks:
                windows.append(tasks)
        return windows

    def build_physical_processes(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[PhysicalProcessSpec]:
        task_names = {task.name for task in tasks}
        window_id = tasks[0].window_id if tasks else 0
        law_specs: list[PhysicalLawSpec] = []
        if "pressure_density_relation" in task_names:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="pressure_law",
                    name="SPH pressure-density equation of state",
                    law_type="equation_of_state",
                    parameter_specs={"gas_stiffness": SharedParameterSpec("gas_stiffness", lower=0.0, scale=self._estimate_scale(prepared, window_id, "pressure"))},
                    evidence_links=[LawEvidenceLink("gas_stiffness", "pressure_density_relation", self._extract_gas_stiffness, role="core")],
                    window_id=window_id,
                )
            )
        if "viscosity_velocity_laplacian" in task_names:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="viscosity_law",
                    name="SPH viscosity diffusion law",
                    law_type="viscous_diffusion",
                    parameter_specs={"viscosity": SharedParameterSpec("viscosity", lower=0.0, scale=self._estimate_scale(prepared, window_id, "viscous_acceleration"))},
                    evidence_links=[LawEvidenceLink("viscosity", "viscosity_velocity_laplacian", self._extract_viscosity, role="core")],
                    window_id=window_id,
                )
            )
        if "surface_tension_curvature_force" in task_names:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="surface_tension_law",
                    name="SPH surface tension curvature force",
                    law_type="interfacial_force",
                    parameter_specs={"surface_tension": SharedParameterSpec("surface_tension", lower=0.0, scale=self._estimate_scale(prepared, window_id, "surface_force"))},
                    evidence_links=[LawEvidenceLink("surface_tension", "surface_tension_curvature_force", self._extract_surface_tension, role="core")],
                    window_id=window_id,
                )
            )
        if "solid_boundary_force" in task_names:
            links = [LawEvidenceLink("boundary_stiffness", "solid_boundary_force", self._extract_boundary_stiffness, role="core")]
            if "trajectory_shape_validation" in task_names:
                links.append(
                    LawEvidenceLink(
                        "boundary_stiffness",
                        "trajectory_shape_validation",
                        self._extract_boundary_stiffness_from_validation,
                        role="validation",
                        weight=0.25,
                    )
                )
            law_specs.append(
                PhysicalLawSpec(
                    law_key="boundary_coupling_law",
                    name="SPH solid boundary coupling force",
                    law_type="fluid_solid_boundary_coupling",
                    parameter_specs={"boundary_stiffness": SharedParameterSpec("boundary_stiffness", lower=0.0, scale=self._estimate_scale(prepared, window_id, "boundary_force"))},
                    evidence_links=links,
                    window_id=window_id,
                )
            )
        if not law_specs:
            return []
        return [PhysicalProcessSpec("fluid_solid_coupling_process", "SPH fluid-solid coupling physical process", law_specs, window_id=window_id)]

    def interpret(self, report, prepared: dict[str, Any]) -> dict[str, Any]:
        process_key = self._process_key_from_report(report)
        process_candidate = report.best_by_process.get(process_key) if process_key else None
        if process_candidate is None:
            return {"scenario": self.name, "fallback": "no_physical_process_candidate"}
        pressure = process_candidate.laws.get("pressure_law")
        viscosity = process_candidate.laws.get("viscosity_law")
        surface = process_candidate.laws.get("surface_tension_law")
        boundary = process_candidate.laws.get("boundary_coupling_law")
        return {
            "scenario": self.name,
            "physical_process": summarize_process_candidate(process_candidate),
            "scenario_parameters": {
                "source": "physical_process_ecology",
                "process_key": process_candidate.metadata.get("process_key"),
                "gas_stiffness": pressure.shared_parameters.get("gas_stiffness") if pressure else None,
                "viscosity": viscosity.shared_parameters.get("viscosity") if viscosity else None,
                "surface_tension": surface.shared_parameters.get("surface_tension") if surface else None,
                "boundary_stiffness": boundary.shared_parameters.get("boundary_stiffness") if boundary else None,
                "process_fitness": process_candidate.process_fitness,
                "coupling_penalty": process_candidate.coupling_penalty,
            },
        }

    def generate_demo(self, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        frames = [
            self._simulate_window(
                rng,
                window_id=0,
                gas_stiffness=2.2,
                viscosity=0.35,
                surface_tension=0.75,
                boundary_stiffness=4.0,
            )
        ]
        if self.changing_coupling:
            frames.append(
                self._simulate_window(
                    rng,
                    window_id=1,
                    gas_stiffness=1.4,
                    viscosity=0.55,
                    surface_tension=0.45,
                    boundary_stiffness=2.5,
                )
            )
        return pd.concat(frames, ignore_index=True)

    def _simulate_window(
        self,
        rng: np.random.Generator,
        window_id: int,
        gas_stiffness: float,
        viscosity: float,
        surface_tension: float,
        boundary_stiffness: float,
    ) -> pd.DataFrame:
        rho_error = rng.uniform(-0.25, 0.25, self.n_samples)
        rho = 1.0 + rho_error
        velocity_laplacian = rng.uniform(-2.0, 2.0, self.n_samples)
        curvature = rng.uniform(0.05, 2.0, self.n_samples)
        boundary_penetration = rng.uniform(0.0, 0.4, self.n_samples)
        pressure = gas_stiffness * rho_error + rng.normal(0.0, self.noise, self.n_samples)
        viscous_acceleration = viscosity * velocity_laplacian + rng.normal(0.0, self.noise, self.n_samples)
        surface_force = surface_tension * curvature + rng.normal(0.0, self.noise, self.n_samples)
        boundary_force = boundary_stiffness * boundary_penetration + rng.normal(0.0, self.noise, self.n_samples)
        boundary_position_delta = boundary_stiffness * boundary_penetration + rng.normal(0.0, self.noise, self.n_samples)
        return pd.DataFrame(
            {
                "sample_id": np.arange(self.n_samples),
                "particle_id": np.arange(self.n_samples),
                "window_id": window_id,
                "rho": rho,
                "rho_error": rho_error,
                "pressure": pressure,
                "velocity_laplacian": velocity_laplacian,
                "viscous_acceleration": viscous_acceleration,
                "curvature": curvature,
                "surface_force": surface_force,
                "boundary_penetration": boundary_penetration,
                "boundary_force": boundary_force,
                "boundary_position_delta": boundary_position_delta,
            }
        )

    def _standardize(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        if "window_id" not in result.columns:
            result["window_id"] = 0
        result["window_id"] = result["window_id"].astype(int)
        if "sample_id" not in result.columns:
            result["sample_id"] = np.arange(len(result))
        if "particle_id" not in result.columns:
            result["particle_id"] = result["sample_id"]
        return result.sort_values(["window_id", "sample_id"]).reset_index(drop=True)

    def _build_tasks_for_window(self, prepared: dict[str, Any], window_id: int | None) -> list[DiscoveryTask]:
        context = TaskDiscoveryContext(prepared, window_id)
        return TaskDiscoverer(self._task_templates()).discover(context)

    def _task_templates(self) -> list[TaskTemplate]:
        templates = [
            TaskTemplate(
                "pressure_density_relation",
                "observations",
                "static_relation",
                input_columns=("rho_error",),
                target_column="pressure",
                operator_profile="linear_map",
                metadata={
                    "population_key": "pressure_density_relation",
                    "description": "discover SPH pressure-density equation of state",
                    "law_key": "pressure_law",
                    "evidence_role": "core",
                    "mechanism": "equation_of_state",
                    "shared_parameters": ["gas_stiffness"],
                },
                relation_family="univariate_linear_relation",
                structure_role="primary_scalar_relation",
                source_structure="particle_sample_field",
            ),
            TaskTemplate(
                "viscosity_velocity_laplacian",
                "observations",
                "derivative_law",
                input_columns=("velocity_laplacian",),
                target_column="viscous_acceleration",
                operator_profile="linear_map",
                metadata={
                    "population_key": "viscosity_velocity_laplacian",
                    "description": "discover viscous acceleration from velocity Laplacian",
                    "law_key": "viscosity_law",
                    "evidence_role": "core",
                    "mechanism": "viscous_diffusion",
                    "shared_parameters": ["viscosity"],
                },
                relation_family="univariate_linear_derivative_relation",
                structure_role="primary_differential_component",
                source_structure="particle_sample_field",
            ),
            TaskTemplate(
                "surface_tension_curvature_force",
                "observations",
                "static_relation",
                input_columns=("curvature",),
                target_column="surface_force",
                operator_profile="linear_map",
                metadata={
                    "population_key": "surface_tension_curvature_force",
                    "description": "discover surface tension curvature force",
                    "law_key": "surface_tension_law",
                    "evidence_role": "core",
                    "mechanism": "interfacial_force",
                    "shared_parameters": ["surface_tension"],
                },
                relation_family="univariate_linear_relation",
                structure_role="primary_scalar_relation",
                source_structure="particle_sample_field",
            ),
            TaskTemplate(
                "solid_boundary_force",
                "observations",
                "static_relation",
                input_columns=("boundary_penetration",),
                target_column="boundary_force",
                operator_profile="linear_map",
                metadata={
                    "population_key": "solid_boundary_force",
                    "description": "discover solid boundary penalty force",
                    "law_key": "boundary_coupling_law",
                    "evidence_role": "core",
                    "mechanism": "fluid_solid_boundary_coupling",
                    "shared_parameters": ["boundary_stiffness"],
                },
                relation_family="univariate_linear_relation",
                structure_role="primary_boundary_relation",
                source_structure="particle_sample_field",
            ),
        ]
        if self.include_trajectory_validation:
            templates.append(
                TaskTemplate(
                    "trajectory_shape_validation",
                    "observations",
                    "static_relation",
                    input_columns=("boundary_penetration",),
                    target_column="boundary_position_delta",
                    operator_profile="linear_map",
                    metadata={
                        "population_key": "trajectory_shape_validation",
                        "description": "validate boundary-induced trajectory or shape response",
                        "law_key": "boundary_coupling_law",
                        "evidence_role": "validation",
                        "mechanism": "trajectory_shape_evidence",
                        "shared_parameters": ["boundary_stiffness"],
                    },
                    relation_family="univariate_linear_relation",
                    structure_role="validation_projection",
                    source_structure="particle_sample_field",
                )
            )
        return templates

    def _filter_window(self, data: pd.DataFrame, window_id: int | None) -> pd.DataFrame:
        if window_id is None or "window_id" not in data.columns:
            return data
        return data[data["window_id"] == window_id].copy()

    def _process_key_from_report(self, report) -> str | None:
        keys = [key for key in report.best_by_process if key.startswith("fluid_solid_coupling_process/")]
        if not keys:
            return None
        return max(keys, key=lambda key: int(report.best_by_process[key].metadata.get("window_id", 0)))

    def _estimate_scale(self, prepared: dict[str, Any], window_id: int | None, column: str) -> float:
        observations = self._filter_window(prepared["observations"], window_id)
        if column not in observations.columns:
            return 1.0
        values = observations[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) == 0:
            return 1.0
        return max(float(np.nanmedian(np.abs(values))), 1.0)

    def _extract_gas_stiffness(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("rho_error"))

    def _extract_viscosity(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("velocity_laplacian"))

    def _extract_surface_tension(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("curvature"))

    def _extract_boundary_stiffness(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("boundary_penetration"))

    def _extract_boundary_stiffness_from_validation(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("boundary_penetration"))

    def _linear_coefficient(self, expr: sp.Expr, symbol: sp.Symbol) -> float | None:
        try:
            derivative = sp.diff(expr, symbol)
            if symbol in derivative.free_symbols:
                return None
            return float(derivative)
        except Exception:
            return None
