from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from ..coupling import LawEvidenceLink, PhysicalLawSpec, PhysicalProcessSpec, SharedParameterLink, SharedParameterSpec, TaskGroupSpec, summarize_process_candidate
from ..events import detect_derivative_sign_change, detect_local_extrema, combine_event_rules
from ..signals import estimate_derivatives, make_initial_condition_features
from ..task_discovery import TaskDiscoverer, TaskDiscoveryContext, TaskTemplate
from ..tasks import DiscoveryTask


@dataclass
class BouncingBallAdapter:
    name: str = "bouncing_ball"
    g: float = 9.8
    restitution: float = 0.8
    dt: float = 0.02
    duration: float = 3.0
    n_tracks: int = 6
    noise: float = 0.0
    changing_g: bool = False
    changing_restitution: bool = False
    second_g: float = 3.7
    second_restitution: float = 0.45

    def prepare(self, data: pd.DataFrame | None, generate_demo: bool = False, seed: int = 42) -> dict[str, Any]:
        # 场景适配器第一步：把观测数据整理成 signals/events/segments 三类中间数据。
        if data is None or generate_demo:
            if self.changing_g or self.changing_restitution:
                data = self.generate_demo_sequence(seed=seed)
            else:
                data = self.generate_demo(seed=seed)
        data = self._standardize(data)
        # series_id = window_id + track_id，避免变化环境中跨窗口计算速度/加速度。
        value_cols = ["y"] + (["v"] if "v" in data.columns else [])
        signals = estimate_derivatives(data, "series_id", "t", value_cols, max_order=2)
        if "v" in signals.columns:
            signals["dy_dt"] = signals["v"]
            if "dv_dt" in signals.columns:
                signals["d2y_dt2"] = signals["dv_dt"]
        events = self._detect_bounces(signals)
        segments = self._make_segments(signals, events)
        return {"observations": data, "signals": signals, "events": events, "segments": segments}

    def build_tasks(self, prepared: dict[str, Any]) -> list[DiscoveryTask]:
        return self._build_tasks_for_data(prepared, None)

    def build_task_windows(self, prepared: dict[str, Any]) -> list[list[DiscoveryTask]]:
        # 每个 window 表示一个环境阶段；同名任务共享 population_key，才能跨阶段持续学习。
        observations = prepared["observations"]
        if "window_id" not in observations.columns:
            return [self.build_tasks(prepared)]
        windows: list[list[DiscoveryTask]] = []
        for window_id in sorted(observations["window_id"].dropna().unique()):
            tasks = self._build_tasks_for_data(prepared, int(window_id))
            if tasks:
                windows.append(tasks)
        return windows

    def build_task_groups(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[TaskGroupSpec]:
        task_names = [task.name for task in tasks if task.name in {"gravity_derivative", "bounce_map"}]
        if not task_names:
            return []
        window_id = tasks[0].window_id if tasks else 0
        gravity_scale = self._estimate_parameter_scale(prepared, window_id, "d2y_dt2")
        return [
            TaskGroupSpec(
                name="bouncing_ball_physics_core",
                task_names=task_names,
                parameter_specs={
                    "g": SharedParameterSpec("g", lower=0.0, scale=gravity_scale, weight=1.0),
                    "e": SharedParameterSpec("e", lower=0.0, upper=1.2, scale=1.0, weight=1.0),
                },
                links=[
                    SharedParameterLink("g", "gravity_derivative", self._extract_g_from_derivative),
                    SharedParameterLink("e", "bounce_map", self._extract_e_from_bounce),
                ],
                window_id=window_id,
            )
        ]

    def build_physical_processes(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[PhysicalProcessSpec]:
        task_names = {task.name for task in tasks}
        window_id = tasks[0].window_id if tasks else 0
        law_specs: list[PhysicalLawSpec] = []
        if "gravity_derivative" in task_names:
            gravity_scale = self._estimate_parameter_scale(prepared, window_id, "d2y_dt2")
            evidence_links = [LawEvidenceLink("g", "gravity_derivative", self._extract_g_from_derivative, role="core")]
            if "free_fall_trajectory" in task_names:
                evidence_links.append(LawEvidenceLink("g", "free_fall_trajectory", self._extract_g_from_trajectory, role="validation", weight=0.5))
            law_specs.append(
                PhysicalLawSpec(
                    law_key="gravity_law",
                    name="gravity law",
                    law_type="continuous_force",
                    parameter_specs={"g": SharedParameterSpec("g", lower=0.0, scale=gravity_scale, weight=1.0)},
                    evidence_links=evidence_links,
                    window_id=window_id,
                )
            )
        if "bounce_map" in task_names:
            law_specs.append(
                PhysicalLawSpec(
                    law_key="rebound_law",
                    name="rebound law",
                    law_type="event_force",
                    parameter_specs={"e": SharedParameterSpec("e", lower=0.0, upper=1.2, scale=1.0, weight=1.0)},
                    evidence_links=[LawEvidenceLink("e", "bounce_map", self._extract_e_from_bounce, role="core")],
                    window_id=window_id,
                )
            )
        if not law_specs:
            return []
        return [PhysicalProcessSpec("bouncing_ball_process", "bouncing ball physical process", law_specs, window_id=window_id)]

    def _build_tasks_for_data(self, prepared: dict[str, Any], window_id: int | None) -> list[DiscoveryTask]:
        context = TaskDiscoveryContext(prepared, window_id)
        return TaskDiscoverer(self._task_templates()).discover(context)

    def _task_templates(self) -> list[TaskTemplate]:
        return [
            TaskTemplate(
                "gravity_derivative",
                "segments",
                "derivative_law",
                operator_profile="linear_map",
                required_columns=("t", "y", "d2y_dt2"),
                metadata={
                    "population_key": "gravity_derivative",
                    "description": "discover acceleration law",
                    "group_key": "bouncing_ball_physics_core",
                    "law_key": "gravity_law",
                    "evidence_role": "core",
                    "mechanism": "continuous_force",
                    "shared_parameters": ["g"],
                },
                row_filter=self._non_event_rows,
                column_resolver=self._gravity_columns,
                relation_family="constant_derivative_relation",
                structure_role="primary_differential_component",
                source_structure="time_series_segment",
            ),
            TaskTemplate(
                "free_fall_trajectory",
                "segments",
                "trajectory_solution",
                operator_profile="polynomial_simple",
                required_columns=("tau", "y0", "y"),
                metadata={
                    "population_key": "free_fall_trajectory",
                    "description": "discover trajectory solution",
                    "group_key": "bouncing_ball_physics_core",
                    "law_key": "gravity_law",
                    "evidence_role": "validation",
                    "mechanism": "trajectory_evidence",
                    "shared_parameters": ["g"],
                },
                column_resolver=self._trajectory_columns,
                relation_family="polynomial_trajectory_relation",
                structure_role="trajectory_validation_projection",
                source_structure="time_series_segment_initial_conditions",
            ),
            TaskTemplate(
                "bounce_map",
                "events",
                "event_map",
                input_columns=("dy_dt_before",),
                target_column="dy_dt_after",
                operator_profile="linear_map",
                metadata={
                    "population_key": "bounce_map",
                    "description": "discover event transition map",
                    "group_key": "bouncing_ball_physics_core",
                    "law_key": "rebound_law",
                    "evidence_role": "core",
                    "mechanism": "event_force",
                    "shared_parameters": ["e"],
                },
                relation_family="event_transition_relation",
                structure_role="primary_event_map",
                source_structure="event_pair_samples",
            ),
        ]

    def _gravity_columns(self, data: pd.DataFrame) -> tuple[list[str], str] | None:
        velocity_column = "v" if "v" in data.columns else "dy_dt"
        return ["t", "y", velocity_column], "d2y_dt2"

    def _trajectory_columns(self, data: pd.DataFrame) -> tuple[list[str], str] | None:
        velocity_initial = "v0" if "v0" in data.columns else "dy_dt0"
        return ["tau", "y0", velocity_initial], "y"

    def _non_event_rows(self, data: pd.DataFrame) -> pd.DataFrame:
        if "near_event" not in data.columns:
            return data
        return data[~data["near_event"]]

    def interpret(self, report, prepared: dict[str, Any]) -> dict[str, Any]:
        # 搜索器输出的是通用表达式；这里把表达式翻译成小球场景下的物理过程生态。
        process_key = self._process_key_from_report(report)
        process_candidate = report.best_by_process.get(process_key) if process_key else None
        if process_candidate is not None:
            gravity_law = process_candidate.laws.get("gravity_law")
            rebound_law = process_candidate.laws.get("rebound_law")
            return {
                "scenario": self.name,
                "physical_process": self._process_summary(process_candidate),
                "scenario_parameters": {
                    "source": "physical_process_ecology",
                    "process_key": process_candidate.metadata.get("process_key"),
                    "g_consensus": gravity_law.shared_parameters.get("g") if gravity_law else None,
                    "restitution": rebound_law.shared_parameters.get("e") if rebound_law else None,
                    "process_fitness": process_candidate.process_fitness,
                    "coupling_penalty": process_candidate.coupling_penalty,
                },
            }

        laws: dict[str, Any] = {"scenario": self.name, "fallback": "task_level_estimates"}
        gravity = report.best_by_task.get("gravity_derivative")
        trajectory = report.best_by_task.get("free_fall_trajectory")
        bounce = report.best_by_task.get("bounce_map")

        if gravity is not None:
            constant = self._constant_from_expr(gravity.expr, ["t", "y", "dy_dt", "v"])
            if constant is not None:
                laws["gravity"] = {
                    "equation": "d2y/dt2 = -g",
                    "g": -constant,
                    "source_expr": str(gravity.expr),
                    "mse": gravity.mse,
                    "window_id": gravity.metadata.get("window_id"),
                }
            else:
                laws["gravity"] = {"equation": f"d2y/dt2 = {gravity.expr}", "mse": gravity.mse, "window_id": gravity.metadata.get("window_id")}

        trajectory_evidence: dict[str, Any] | None = None
        if trajectory is not None:
            tau = sp.Symbol("tau")
            coefficient = self._poly_coefficient(trajectory.expr, tau, 2)
            trajectory_evidence = {
                "role": "validation",
                "supports_law": "gravity_law",
                "equation": f"y = {trajectory.expr}",
                "mse": trajectory.mse,
                "window_id": trajectory.metadata.get("window_id"),
                "velocity_symbol": "v0 or dy_dt0",
            }
            if coefficient is not None:
                trajectory_evidence["g_from_trajectory"] = -2.0 * coefficient
                trajectory_evidence["standard_form"] = "y = y0 + v0*t - 0.5*g*t^2"
            laws["trajectory_evidence"] = trajectory_evidence

        if bounce is not None:
            variable = sp.Symbol("dy_dt_before")
            coefficient = self._linear_coefficient(bounce.expr, variable)
            item = {"equation": f"dy_dt_after = {bounce.expr}", "mse": bounce.mse, "window_id": bounce.metadata.get("window_id")}
            if coefficient is not None:
                item["restitution"] = -coefficient
                item["standard_form"] = "v_after = -e*v_before"
            laws["bounce"] = item

        if "gravity" in laws and trajectory_evidence and "g_from_trajectory" in trajectory_evidence:
            g_values = [laws["gravity"].get("g"), trajectory_evidence.get("g_from_trajectory")]
            g_values = [float(value) for value in g_values if value is not None and np.isfinite(value)]
            if g_values:
                laws["shared_parameters"] = {"source": "task_level_average", "g_consensus": float(np.mean(g_values)), "g_values": g_values}
        return laws

    def generate_demo(self, seed: int = 42) -> pd.DataFrame:
        return self._simulate_window(seed, self.g, self.restitution, 0)

    def generate_demo_sequence(self, seed: int = 42) -> pd.DataFrame:
        # 两个窗口模拟环境突变，用来观察旧符号细胞能否快速适应新 g/e。
        g_values = [self.g, self.second_g if self.changing_g else self.g]
        restitution_values = [self.restitution, self.second_restitution if self.changing_restitution else self.restitution]
        frames = [
            self._simulate_window(seed + window_id * 101, g_value, restitution_value, window_id)
            for window_id, (g_value, restitution_value) in enumerate(zip(g_values, restitution_values))
        ]
        return pd.concat(frames, ignore_index=True)

    def _simulate_window(self, seed: int, g: float, restitution: float, window_id: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = []
        for track_id in range(self.n_tracks):
            y = float(rng.uniform(1.5, 3.5))
            v = float(rng.uniform(-0.5, 1.5))
            t = 0.0
            event_before: float | None = None
            event_after: float | None = None
            for _ in range(int(self.duration / self.dt)):
                rows.append(
                    {
                        "track_id": track_id,
                        "series_id": f"{window_id}:{track_id}",
                        "window_id": window_id,
                        "t": t,
                        "y": y + rng.normal(0.0, self.noise),
                        "v": v,
                        "v_before_event": event_before,
                        "v_after_event": event_after,
                    }
                )
                event_before = None
                event_after = None
                y_next = y + v * self.dt - 0.5 * g * self.dt * self.dt
                v_next = v - g * self.dt
                if y_next <= 0.0 and v_next < 0.0:
                    tau = (v + float(np.sqrt(max(v * v + 2.0 * g * y, 0.0)))) / g if g > 0.0 else self.dt
                    tau = float(np.clip(tau, 0.0, self.dt))
                    v_impact = v - g * tau
                    v_rebound = -restitution * v_impact
                    remaining = self.dt - tau
                    y_next = max(0.0, v_rebound * remaining - 0.5 * g * remaining * remaining)
                    v_next = v_rebound - g * remaining
                    event_before = v_impact
                    event_after = v_rebound
                y = y_next
                v = v_next
                t += self.dt
        return pd.DataFrame(rows)

    def _standardize(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        if "track_id" not in result.columns:
            result["track_id"] = 0
        if "window_id" not in result.columns:
            result["window_id"] = 0
        result["window_id"] = result["window_id"].astype(int)
        if "series_id" not in result.columns:
            result["series_id"] = result["window_id"].astype(str) + ":" + result["track_id"].astype(str)
        missing = {"t", "y"} - set(result.columns)
        if missing:
            raise ValueError(f"bouncing_ball data missing columns: {sorted(missing)}")
        return result.sort_values(["window_id", "track_id", "t"]).reset_index(drop=True)

    def _filter_window(self, data: pd.DataFrame, window_id: int | None) -> pd.DataFrame:
        if window_id is None or "window_id" not in data.columns:
            return data
        return data[data["window_id"] == window_id].copy()

    def _estimate_parameter_scale(self, prepared: dict[str, Any], window_id: int | None, column: str) -> float:
        data = self._filter_window(prepared["signals"], window_id)
        if column not in data.columns:
            return 1.0
        values = data[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) == 0:
            return 1.0
        scale = float(np.nanmedian(np.abs(values)))
        return max(scale, 1.0)

    def _detect_bounces(self, signals: pd.DataFrame) -> pd.DataFrame:
        if {"v_before_event", "v_after_event"}.issubset(signals.columns):
            event_rows = signals.dropna(subset=["v_before_event", "v_after_event"])
            if not event_rows.empty:
                return pd.DataFrame(
                    [
                        {
                            "track_id": int(row["track_id"]),
                            "series_id": row["series_id"],
                            "window_id": int(row.get("window_id", 0)),
                            "event_id": int(event_id),
                            "index": int(index),
                            "t": float(row["t"]),
                            "y": float(row["y"]),
                            "dy_dt_before": float(row["v_before_event"]),
                            "dy_dt_after": float(row["v_after_event"]),
                        }
                        for event_id, (index, row) in enumerate(event_rows.iterrows())
                    ]
                )
        # 反弹事件同时满足位置局部最小和速度由负转正；若采样点没有正好落在反弹处，再退回到低位局部最小。
        minima = detect_local_extrema(signals, "series_id", "y", mode="min")
        sign_changes = detect_derivative_sign_change(signals, "series_id", "dy_dt", "neg_to_pos")
        combined = combine_event_rules(minima, sign_changes, index_tolerance=2)
        if combined.empty:
            combined = self._low_minima_events(signals, minima)
        if combined.empty:
            return pd.DataFrame(columns=["track_id", "series_id", "window_id", "event_id", "index", "t", "y", "dy_dt_before", "dy_dt_after"])
        rows = []
        for event_id, event in combined.iterrows():
            index = int(event["index"])
            series_id = event["group"]
            part = signals[signals["series_id"] == series_id]
            before_row = part[part.index < index].tail(1)
            after_row = part[part.index > index].head(1)
            before = before_row["v"].iloc[0] if "v" in part.columns and not before_row.empty else part[part.index < index].tail(3)["dy_dt"].median()
            after = after_row["v"].iloc[0] if "v" in part.columns and not after_row.empty else part[part.index > index].head(3)["dy_dt"].median()
            if pd.isna(before) or pd.isna(after):
                continue
            row = signals.loc[index]
            rows.append(
                {
                    "track_id": int(row["track_id"]),
                    "series_id": row["series_id"],
                    "window_id": int(row.get("window_id", 0)),
                    "event_id": int(event_id),
                    "index": index,
                    "t": float(row["t"]),
                    "y": float(row["y"]),
                    "dy_dt_before": float(before),
                    "dy_dt_after": float(after),
                }
            )
        return pd.DataFrame(rows)

    def _low_minima_events(self, signals: pd.DataFrame, minima: pd.DataFrame) -> pd.DataFrame:
        if minima.empty:
            return minima
        rows = []
        for series_id, part in signals.groupby("series_id"):
            part_minima = minima[minima["group"] == series_id]
            if part_minima.empty:
                continue
            y_values = part["y"].replace([np.inf, -np.inf], np.nan).dropna()
            if y_values.empty:
                continue
            threshold = float(y_values.quantile(0.2))
            for _, event in part_minima.iterrows():
                index = int(event["index"])
                if index not in part.index:
                    continue
                row = part.loc[index]
                if float(row["y"]) > threshold:
                    continue
                before = part[part.index < index].tail(3)["dy_dt"].median()
                after = part[part.index > index].head(3)["dy_dt"].median()
                if pd.isna(before) or pd.isna(after) or before >= 0.0 or after <= 0.0:
                    continue
                rows.append({"group": series_id, "index": index})
        return pd.DataFrame(rows)

    def _make_segments(self, signals: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        # 反弹点附近不适合拟合自由落体，因此切成远离事件的自由飞行片段。
        result = signals.copy()
        result["near_event"] = False
        result["segment_id"] = -1
        segment_id = 0
        for series_id, part in result.groupby("series_id"):
            event_indexes = events.loc[events["series_id"] == series_id, "index"].astype(int).to_list() if not events.empty else []
            boundaries = [-1] + event_indexes + [int(part.index.max()) + 1]
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                indexes = [idx for idx in part.index.to_list() if left < idx < right]
                indexes = [idx for idx in indexes if all(abs(idx - event_index) > 2 for event_index in event_indexes)]
                if len(indexes) >= 5:
                    result.loc[indexes, "segment_id"] = segment_id
                    segment_id += 1
            for event_index in event_indexes:
                near = [idx for idx in part.index.to_list() if abs(idx - event_index) <= 2]
                result.loc[near, "near_event"] = True
        segments = result[result["segment_id"] >= 0].copy()
        if segments.empty:
            return segments
        initial_columns = ["y", "dy_dt"]
        if "v" in segments.columns:
            initial_columns.append("v")
        return make_initial_condition_features(segments, "segment_id", initial_columns, time_col="t")

    def _group_key_from_report(self, report) -> str | None:
        keys = [key for key in report.best_by_group if key.startswith("bouncing_ball_physics")]
        if not keys:
            return None
        return max(keys, key=lambda key: int(report.best_by_group[key].metadata.get("window_id", 0)))

    def _process_key_from_report(self, report) -> str | None:
        keys = [key for key in report.best_by_process if key.startswith("bouncing_ball_process/")]
        if not keys:
            return None
        return max(keys, key=lambda key: int(report.best_by_process[key].metadata.get("window_id", 0)))

    def _process_summary(self, process_candidate) -> dict[str, Any]:
        summary = summarize_process_candidate(process_candidate)
        gravity_law = process_candidate.laws.get("gravity_law")
        if gravity_law and "gravity_law" in summary["law_cells"]:
            self._add_gravity_validation_error(summary["law_cells"]["gravity_law"], gravity_law)
        return summary

    def _add_gravity_validation_error(self, gravity_summary: dict[str, Any], gravity_law) -> None:
        g = gravity_law.shared_parameters.get("g")
        if g is None:
            return
        for estimate in gravity_summary.get("estimates", {}).get("g", []):
            if estimate.get("role") == "validation":
                estimate["validation_error"] = float(estimate["value"] - g)

    def _extract_g_from_derivative(self, candidate, task: DiscoveryTask) -> float | None:
        constant = self._constant_from_expr(candidate.expr, task.input_columns)
        return None if constant is None else -constant

    def _extract_g_from_trajectory(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._poly_coefficient(candidate.expr, sp.Symbol("tau"), 2)
        return None if coefficient is None else -2.0 * coefficient

    def _extract_e_from_bounce(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._linear_coefficient(candidate.expr, sp.Symbol("dy_dt_before"))
        return None if coefficient is None else -coefficient

    def _constant_from_expr(self, expr: sp.Expr, variables: list[str]) -> float | None:
        symbols = [sp.Symbol(variable) for variable in variables]
        if any(symbol in expr.free_symbols for symbol in symbols):
            return None
        try:
            return float(expr)
        except Exception:
            return None

    def _poly_coefficient(self, expr: sp.Expr, symbol: sp.Symbol, degree: int) -> float | None:
        try:
            poly = sp.Poly(sp.expand(expr), symbol)
            return float(poly.coeff_monomial(symbol**degree))
        except Exception:
            return None

    def _linear_coefficient(self, expr: sp.Expr, symbol: sp.Symbol) -> float | None:
        try:
            derivative = sp.diff(expr, symbol)
            if symbol in derivative.free_symbols:
                return None
            return float(derivative)
        except Exception:
            return None
