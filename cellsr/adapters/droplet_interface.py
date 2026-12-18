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
class DropletInterfaceAdapter:
    name: str = "droplet_interface"
    n_samples: int = 120
    noise: float = 0.0
    changing_interface: bool = False

    def prepare(self, data: pd.DataFrame | None, generate_demo: bool = False, seed: int = 42) -> dict[str, Any]:
        if data is None:
            if not generate_demo:
                raise ValueError("droplet_interface requires data or --generate-demo")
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
        young_laplace_links: list[LawEvidenceLink] = []
        if "interface_curvature_pressure" in task_names:
            young_laplace_links.append(
                LawEvidenceLink("surface_tension", "interface_curvature_pressure", self._extract_surface_tension, role="core")
            )
        if "droplet_height_evolution" in task_names and young_laplace_links:
            young_laplace_links.append(
                LawEvidenceLink("surface_tension", "droplet_height_evolution", self._extract_surface_tension_from_height, role="validation", weight=0.25)
            )
        if young_laplace_links:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="young_laplace_law",
                    name="Young-Laplace interfacial balance",
                    law_type="interfacial_balance",
                    parameter_specs={"surface_tension": SharedParameterSpec("surface_tension", lower=0.0, scale=1.0)},
                    evidence_links=young_laplace_links,
                    window_id=window_id,
                )
            )
        if "interface_normal_motion" in task_names:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="interface_transport_law",
                    name="interface transport or viscous relaxation law",
                    law_type="transport_or_viscous_relaxation",
                    parameter_specs={"mobility": SharedParameterSpec("mobility", lower=0.0, scale=1.0)},
                    evidence_links=[LawEvidenceLink("mobility", "interface_normal_motion", self._extract_mobility, role="core")],
                    window_id=window_id,
                )
            )
        if not law_specs:
            return []
        return [PhysicalProcessSpec("droplet_interface_process", "droplet interface physical process", law_specs, window_id=window_id)]

    def interpret(self, report, prepared: dict[str, Any]) -> dict[str, Any]:
        process_key = self._process_key_from_report(report)
        process_candidate = report.best_by_process.get(process_key) if process_key else None
        if process_candidate is None:
            return {"scenario": self.name, "fallback": "no_physical_process_candidate"}
        young_laplace = process_candidate.laws.get("young_laplace_law")
        transport = process_candidate.laws.get("interface_transport_law")
        return {
            "scenario": self.name,
            "physical_process": summarize_process_candidate(process_candidate),
            "scenario_parameters": {
                "source": "physical_process_ecology",
                "process_key": process_candidate.metadata.get("process_key"),
                "surface_tension": young_laplace.shared_parameters.get("surface_tension") if young_laplace else None,
                "mobility": transport.shared_parameters.get("mobility") if transport else None,
                "process_fitness": process_candidate.process_fitness,
                "coupling_penalty": process_candidate.coupling_penalty,
            },
        }

    def generate_demo(self, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        frames = [self._simulate_window(rng, 0, surface_tension=0.75, mobility=0.35)]
        if self.changing_interface:
            frames.append(self._simulate_window(rng, 1, surface_tension=0.45, mobility=0.6))
        return pd.concat(frames, ignore_index=True)

    def _simulate_window(self, rng: np.random.Generator, window_id: int, surface_tension: float, mobility: float) -> pd.DataFrame:
        curvature = rng.uniform(0.15, 2.0, self.n_samples)
        pressure_jump = surface_tension * curvature + rng.normal(0.0, self.noise, self.n_samples)
        normal_velocity = mobility * pressure_jump + rng.normal(0.0, self.noise, self.n_samples)
        height = 1.0 - surface_tension * curvature + rng.normal(0.0, self.noise, self.n_samples)
        return pd.DataFrame(
            {
                "sample_id": np.arange(self.n_samples),
                "window_id": window_id,
                "curvature": curvature,
                "pressure_jump": pressure_jump,
                "normal_velocity": normal_velocity,
                "height": height,
            }
        )

    def _standardize(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        if "window_id" not in result.columns:
            result["window_id"] = 0
        result["window_id"] = result["window_id"].astype(int)
        if "sample_id" not in result.columns:
            result["sample_id"] = np.arange(len(result))
        return result.sort_values(["window_id", "sample_id"]).reset_index(drop=True)

    def _build_tasks_for_window(self, prepared: dict[str, Any], window_id: int | None) -> list[DiscoveryTask]:
        context = TaskDiscoveryContext(prepared, window_id)
        return TaskDiscoverer(self._task_templates()).discover(context)

    def _task_templates(self) -> list[TaskTemplate]:
        return [
            TaskTemplate(
                "interface_curvature_pressure",
                "observations",
                "static_relation",
                input_columns=("curvature",),
                target_column="pressure_jump",
                operator_profile="linear_map",
                metadata={
                    "population_key": "interface_curvature_pressure",
                    "description": "discover curvature-pressure interfacial balance",
                    "law_key": "young_laplace_law",
                    "evidence_role": "core",
                    "mechanism": "interfacial_balance",
                    "shared_parameters": ["surface_tension"],
                },
                relation_family="univariate_linear_relation",
                structure_role="primary_scalar_relation",
                source_structure="sampled_scalar_field",
            ),
            TaskTemplate(
                "interface_normal_motion",
                "observations",
                "static_relation",
                input_columns=("pressure_jump",),
                target_column="normal_velocity",
                operator_profile="linear_map",
                metadata={
                    "population_key": "interface_normal_motion",
                    "description": "discover interface transport response",
                    "law_key": "interface_transport_law",
                    "evidence_role": "core",
                    "mechanism": "transport_or_viscous_relaxation",
                    "shared_parameters": ["mobility"],
                },
                relation_family="univariate_linear_relation",
                structure_role="primary_scalar_relation",
                source_structure="sampled_scalar_field",
            ),
            TaskTemplate(
                "droplet_height_evolution",
                "observations",
                "static_relation",
                input_columns=("curvature",),
                target_column="height",
                operator_profile="linear_map",
                metadata={
                    "population_key": "droplet_height_evolution",
                    "description": "validate interface shape evolution",
                    "law_key": "young_laplace_law",
                    "evidence_role": "validation",
                    "mechanism": "shape_evidence",
                    "shared_parameters": ["surface_tension"],
                },
                relation_family="univariate_linear_relation",
                structure_role="validation_projection",
                source_structure="sampled_scalar_field",
            ),
        ]

    def _filter_window(self, data: pd.DataFrame, window_id: int | None) -> pd.DataFrame:
        if window_id is None or "window_id" not in data.columns:
            return data
        return data[data["window_id"] == window_id].copy()

    def _process_key_from_report(self, report) -> str | None:
        keys = [key for key in report.best_by_process if key.startswith("droplet_interface_process/")]
        if not keys:
            return None
        return max(keys, key=lambda key: int(report.best_by_process[key].metadata.get("window_id", 0)))

    def _extract_surface_tension(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("curvature"))

    def _extract_mobility(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("pressure_jump"))

    def _extract_surface_tension_from_height(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._linear_coefficient(candidate.expr, sp.Symbol("curvature"))
        return None if coefficient is None else abs(coefficient)

    def _linear_coefficient(self, expr: sp.Expr, symbol: sp.Symbol) -> float | None:
        try:
            derivative = sp.diff(expr, symbol)
            if symbol in derivative.free_symbols:
                return None
            return float(derivative)
        except Exception:
            return None
