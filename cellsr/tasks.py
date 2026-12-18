from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class DiscoveryTask:
    name: str
    data: pd.DataFrame
    input_columns: list[str]
    target_column: str
    task_type: str = "static_relation"
    operator_profile: str = "polynomial_simple"
    constraints: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def population_key(self) -> str:
        return str(self.metadata.get("population_key", self.name))

    @property
    def window_id(self) -> int:
        return int(self.metadata.get("window_id", 0))

    def clean_data(self) -> pd.DataFrame:
        columns = self.input_columns + [self.target_column]
        return self.data.loc[:, columns].replace([float("inf"), -float("inf")], pd.NA).dropna()


OPERATOR_PROFILES: dict[str, list[str]] = {
    "scientific": ["add", "sub", "mul", "div", "sin", "cos", "exp", "log_abs", "sqrt_abs", "abs", "neg"],
    "linear_map": ["add", "sub", "mul"],
    "polynomial_simple": ["add", "sub", "mul", "square"],
    "ratio": ["add", "sub", "mul", "div"],
    "smooth_nonlinear": ["add", "sub", "mul", "div", "square", "sin", "cos", "exp", "log_abs"],
    # physics: smooth_nonlinear + sqrt_abs for power-law / inverse-square / Alfven-type laws
    "physics": ["add", "sub", "mul", "div", "square", "sqrt_abs", "log_abs", "exp"],
    "event_piecewise": ["add", "sub", "mul", "abs", "neg"],
}


class TaskFactory:
    def __init__(self, default_operator_profile: str = "polynomial_simple"):
        self.default_operator_profile = default_operator_profile

    def _metadata(self, metadata: dict[str, Any], window_id: int | None, population_key: str | None) -> dict[str, Any]:
        result = dict(metadata)
        if window_id is not None:
            result["window_id"] = window_id
        if population_key is not None:
            result["population_key"] = population_key
        return result

    def static_relation(
        self,
        name: str,
        data: pd.DataFrame,
        inputs: list[str],
        target: str,
        operator_profile: str | None = None,
        constraints: list[Any] | None = None,
        window_id: int | None = None,
        population_key: str | None = None,
        **metadata: Any,
    ) -> DiscoveryTask:
        return DiscoveryTask(
            name=name,
            data=data,
            input_columns=inputs,
            target_column=target,
            task_type="static_relation",
            operator_profile=operator_profile or self.default_operator_profile,
            constraints=constraints or [],
            metadata=self._metadata(metadata, window_id, population_key),
        )

    def derivative_law(
        self,
        name: str,
        data: pd.DataFrame,
        inputs: list[str],
        target: str,
        operator_profile: str = "polynomial_simple",
        constraints: list[Any] | None = None,
        window_id: int | None = None,
        population_key: str | None = None,
        **metadata: Any,
    ) -> DiscoveryTask:
        return DiscoveryTask(
            name,
            data,
            inputs,
            target,
            "derivative_law",
            operator_profile,
            constraints or [],
            self._metadata(metadata, window_id, population_key),
        )

    def trajectory_solution(
        self,
        name: str,
        data: pd.DataFrame,
        inputs: list[str],
        target: str,
        operator_profile: str = "polynomial_simple",
        constraints: list[Any] | None = None,
        window_id: int | None = None,
        population_key: str | None = None,
        **metadata: Any,
    ) -> DiscoveryTask:
        return DiscoveryTask(
            name,
            data,
            inputs,
            target,
            "trajectory_solution",
            operator_profile,
            constraints or [],
            self._metadata(metadata, window_id, population_key),
        )

    def event_map(
        self,
        name: str,
        data: pd.DataFrame,
        inputs: list[str],
        target: str,
        operator_profile: str = "linear_map",
        constraints: list[Any] | None = None,
        window_id: int | None = None,
        population_key: str | None = None,
        **metadata: Any,
    ) -> DiscoveryTask:
        return DiscoveryTask(
            name,
            data,
            inputs,
            target,
            "event_map",
            operator_profile,
            constraints or [],
            self._metadata(metadata, window_id, population_key),
        )
