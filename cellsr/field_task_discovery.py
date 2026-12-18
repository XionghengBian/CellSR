"""
Automated Navier-Stokes task proposal from prepared field feature DataFrames.

FieldTaskProposer inspects which derivative columns are present and proposes:

  1. One momentum task per velocity component where du_i/dt is available.
     Target: du_i/dt
     Inputs: convective acceleration conv_i, pressure gradient dp/dx_i, Laplacian lap_i
     Physics: du/dt = -conv_u - dpdx + nu*lap_u  (for incompressible NS with rho=1)

  2. A divergence-free validation task (incompressibility constraint).
     Target: constant zero
     Inputs: dudx, dvdy, [dwdz]

Correlation-based pruning removes candidate features with |corr(feat, target)| below
`corr_threshold`, reducing noise in the symbolic search without discarding physics
features that are weakly correlated due to turbulent cancellation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .tasks import DiscoveryTask, TaskFactory


# Axis descriptors: (time-deriv col, convective col, pressure-grad col, Laplacian col, law key)
_AXES: list[tuple[str, str, str, str, str]] = [
    ("dudt", "conv_u", "dpdx", "lap_u", "x_momentum"),
    ("dvdt", "conv_v", "dpdy", "lap_v", "y_momentum"),
    ("dwdt", "conv_w", "dpdz", "lap_w", "z_momentum"),
]


@dataclass
class FieldTaskProposer:
    """Proposes DiscoveryTask objects from a prepared field-derivative DataFrame.

    Typical usage::

        proposer = FieldTaskProposer()
        tasks = proposer.propose(df, window_id=0)
    """
    max_points: int = 2000
    corr_threshold: float = 0.01   # very permissive; turbulence terms can be weakly correlated
    seed: int = 42
    operator_profile: str = "polynomial_simple"
    force_include: tuple[str, ...] = ("conv_u", "conv_v", "conv_w",
                                       "dpdx", "dpdy", "dpdz", "lap_u", "lap_v", "lap_w")

    def propose(
        self,
        df: pd.DataFrame,
        window_id: int | None = None,
    ) -> list[DiscoveryTask]:
        factory = TaskFactory()
        tasks: list[DiscoveryTask] = []

        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) > self.max_points:
            df = df.sample(n=self.max_points, random_state=self.seed,
                           replace=False).reset_index(drop=True)

        tasks.extend(self._momentum_tasks(df, factory, window_id))
        div_task = self._divergence_task(df, factory, window_id)
        if div_task is not None:
            tasks.append(div_task)

        return tasks

    # ------------------------------------------------------------------
    # Momentum tasks
    # ------------------------------------------------------------------

    def _momentum_tasks(
        self,
        df: pd.DataFrame,
        factory: TaskFactory,
        window_id: int | None,
    ) -> list[DiscoveryTask]:
        tasks: list[DiscoveryTask] = []
        for tdiff, conv, pgrad, lap, law_key in _AXES:
            if tdiff not in df.columns:
                continue
            # Operator magnitude is not coefficient magnitude: a large Laplacian
            # with small viscosity remains a canonical, identifiable term.
            candidates = [c for c in [conv, pgrad, lap] if c in df.columns]
            if len(candidates) < 1:
                continue

            kept = self._prune_by_correlation(df, candidates, tdiff)
            if not kept:
                kept = candidates

            task_data = df[kept + [tdiff]].dropna().copy()
            if len(task_data) < 10:
                continue

            axis = law_key[0]
            tasks.append(factory.static_relation(
                f"{law_key}_ns",
                task_data,
                kept,
                tdiff,
                operator_profile=self.operator_profile,
                window_id=window_id,
                population_key=f"{law_key}_ns",
                description=(
                    f"NS {axis}-momentum: d{axis}/dt = -conv - dp/d{axis}/rho + nu*lap"
                ),
                law_key=law_key,
                evidence_role="core",
                mechanism=f"ns_momentum_{axis}",
                evidence_mode="full_rhs",
                shared_parameters=["rho", "nu"],
                include_linear_basis=True,
                include_pairwise_basis=False,
                relation_family="multifeature_rhs_component_relation",
                structure_role="primary_rhs_component",
                source_structure="turbulence_3d_field",
            ))
        return tasks

    # ------------------------------------------------------------------
    # Divergence-free validation task
    # ------------------------------------------------------------------

    def _divergence_task(
        self,
        df: pd.DataFrame,
        factory: TaskFactory,
        window_id: int | None,
    ) -> DiscoveryTask | None:
        div_cols = [c for c in ["dudx", "dvdy", "dwdz"] if c in df.columns]
        if len(div_cols) < 2 or "div" not in df.columns:
            return None
        task_data = df[div_cols + ["div"]].dropna().copy()
        if len(task_data) < 10:
            return None
        # Target is identically zero (incompressibility)
        task_data = task_data.copy()
        task_data["_zero"] = 0.0
        return factory.static_relation(
            "divergence_free",
            task_data,
            div_cols,
            "_zero",
            operator_profile="linear_map",
            window_id=window_id,
            population_key="divergence_free",
            description="Incompressibility: dudx + dvdy [+ dwdz] = 0",
            law_key="x_momentum",   # attaches as validation to x-momentum law
            evidence_role="validation",
            mechanism="incompressibility_constraint",
            evidence_mode="constraint_validation",
            shared_parameters=[],
            fixed_constraint=True,
            include_linear_basis=True,
            include_pairwise_basis=False,
            relation_family="conservation_constraint",
            structure_role="divergence_free_validation",
            source_structure="turbulence_3d_field",
        )

    # ------------------------------------------------------------------
    # Correlation pruning
    # ------------------------------------------------------------------

    def _prune_by_correlation(
        self,
        df: pd.DataFrame,
        features: list[str],
        target: str,
    ) -> list[str]:
        kept: list[str] = []
        for feat in features:
            # always keep physically essential terms
            if feat in self.force_include:
                kept.append(feat)
                continue
            sub = df[[feat, target]].dropna()
            if len(sub) < 5 or sub[feat].std() < 1e-12:
                continue
            if abs(sub[feat].corr(sub[target])) >= self.corr_threshold:
                kept.append(feat)
        return kept
