from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from .tasks import DiscoveryTask, TaskFactory


RELATION_FAMILY = "relation_family"
STRUCTURE_ROLE = "structure_role"
SOURCE_STRUCTURE = "source_structure"

TaskRowFilter = Callable[[pd.DataFrame], pd.DataFrame]
TaskColumnResolver = Callable[[pd.DataFrame], tuple[list[str], str] | None]


@dataclass(frozen=True)
class TaskDiscoveryContext:
    prepared: dict[str, Any]
    window_id: int | None = None
    factory: TaskFactory = field(default_factory=TaskFactory)

    def source_frame(self, source: str) -> pd.DataFrame:
        frame = self.prepared.get(source)
        if frame is None:
            return pd.DataFrame()
        if self.window_id is None or "window_id" not in frame.columns:
            return frame.copy()
        return frame[frame["window_id"] == self.window_id].copy()


@dataclass(frozen=True)
class TaskTemplate:
    name: str
    source: str
    task_type: str
    input_columns: tuple[str, ...] = ()
    target_column: str | None = None
    operator_profile: str = "polynomial_simple"
    required_columns: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    row_filter: TaskRowFilter | None = None
    column_resolver: TaskColumnResolver | None = None
    relation_family: str | None = None
    structure_role: str | None = None
    source_structure: str | None = None

    def resolve_columns(self, data: pd.DataFrame) -> tuple[list[str], str] | None:
        if self.column_resolver is not None:
            return self.column_resolver(data)
        if self.target_column is None:
            return None
        return list(self.input_columns), self.target_column

    def discovery_metadata(self) -> dict[str, Any]:
        result = dict(self.metadata)
        if self.relation_family is not None:
            result[RELATION_FAMILY] = self.relation_family
        if self.structure_role is not None:
            result[STRUCTURE_ROLE] = self.structure_role
        if self.source_structure is not None:
            result[SOURCE_STRUCTURE] = self.source_structure
        return result


class TaskDiscoverer:
    def __init__(self, templates: list[TaskTemplate] | tuple[TaskTemplate, ...]):
        self.templates = list(templates)

    def discover(self, context: TaskDiscoveryContext) -> list[DiscoveryTask]:
        tasks: list[DiscoveryTask] = []
        for template in self.templates:
            task = self._discover_one(template, context)
            if task is not None:
                tasks.append(task)
        return tasks

    def _discover_one(self, template: TaskTemplate, context: TaskDiscoveryContext) -> DiscoveryTask | None:
        data = context.source_frame(template.source)
        if data.empty:
            return None
        resolved = template.resolve_columns(data)
        if resolved is None:
            return None
        inputs, target = resolved
        required = set(template.required_columns) | set(inputs) | {target}
        if not required.issubset(data.columns):
            return None
        if template.row_filter is not None:
            data = template.row_filter(data.copy())
            if data.empty:
                return None
        columns = inputs + [target]
        task_data = data.replace([float("inf"), -float("inf")], pd.NA).dropna(subset=columns).copy()
        if task_data.empty:
            return None
        metadata = template.discovery_metadata()
        population_key = metadata.pop("population_key", template.name)
        if template.task_type == "derivative_law":
            return context.factory.derivative_law(
                template.name,
                task_data,
                inputs,
                target,
                operator_profile=template.operator_profile,
                window_id=context.window_id,
                population_key=population_key,
                **metadata,
            )
        if template.task_type == "trajectory_solution":
            return context.factory.trajectory_solution(
                template.name,
                task_data,
                inputs,
                target,
                operator_profile=template.operator_profile,
                window_id=context.window_id,
                population_key=population_key,
                **metadata,
            )
        if template.task_type == "event_map":
            return context.factory.event_map(
                template.name,
                task_data,
                inputs,
                target,
                operator_profile=template.operator_profile,
                window_id=context.window_id,
                population_key=population_key,
                **metadata,
            )
        return context.factory.static_relation(
            template.name,
            task_data,
            inputs,
            target,
            operator_profile=template.operator_profile,
            window_id=context.window_id,
            population_key=population_key,
            **metadata,
        )
