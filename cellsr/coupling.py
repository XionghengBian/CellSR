from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable

import numpy as np

try:
    import sympy as _sympy
    def _canonical_expr(expr_str: str) -> str:
        """Return a canonical sympy string so algebraically equal expressions match."""
        try:
            return str(_sympy.sympify(expr_str))
        except Exception:
            return expr_str
except ImportError:
    def _canonical_expr(expr_str: str) -> str:  # type: ignore[misc]
        return expr_str

from .search import EquationCandidate
from .tasks import DiscoveryTask


ParameterExtractor = Callable[[EquationCandidate, DiscoveryTask], float | None]
EvidenceRole = str
CORE_EVIDENCE: EvidenceRole = "core"
AUXILIARY_EVIDENCE: EvidenceRole = "auxiliary"
VALIDATION_EVIDENCE: EvidenceRole = "validation"


@dataclass
class SharedParameterSpec:
    name: str
    lower: float | None = None
    upper: float | None = None
    scale: float = 1.0
    weight: float = 1.0


@dataclass
class SharedParameterLink:
    parameter: str
    task_name: str
    extractor: ParameterExtractor
    weight: float = 1.0


@dataclass
class TaskGroupSpec:
    name: str
    task_names: list[str]
    parameter_specs: dict[str, SharedParameterSpec]
    links: list[SharedParameterLink]
    window_id: int = 0
    max_candidates_per_task: int = 5

    @property
    def key(self) -> str:
        return f"{self.name}/window={self.window_id}"


@dataclass
class ParameterEstimate:
    parameter: str
    task_name: str
    value: float
    candidate_expr: str
    weight: float = 1.0
    role: EvidenceRole = CORE_EVIDENCE


@dataclass
class GroupCandidate:
    group_name: str
    members: dict[str, EquationCandidate]
    shared_parameters: dict[str, float]
    estimates: dict[str, list[ParameterEstimate]]
    base_fitness: float
    consistency_penalty: float
    range_penalty: float
    missing_penalty: float
    joint_fitness: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def short(self) -> str:
        params = ", ".join(f"{name}={value:.4g}" for name, value in self.shared_parameters.items())
        return (
            f"{self.group_name}({params}) | joint={self.joint_fitness:.3f}, "
            f"consistency={self.consistency_penalty:.3g}, range={self.range_penalty:.3g}"
        )


@dataclass
class LawEvidenceLink:
    parameter: str
    task_name: str
    extractor: ParameterExtractor
    role: EvidenceRole = CORE_EVIDENCE
    weight: float = 1.0


@dataclass
class PhysicalLawSpec:
    law_key: str
    name: str
    law_type: str
    parameter_specs: dict[str, SharedParameterSpec]
    evidence_links: list[LawEvidenceLink]
    window_id: int = 0
    max_candidates_per_task: int = 5

    @property
    def key(self) -> str:
        return f"{self.law_key}/window={self.window_id}"


@dataclass
class LawCandidate:
    law_key: str
    name: str
    law_type: str
    core_members: dict[str, EquationCandidate]
    auxiliary_members: dict[str, EquationCandidate]
    shared_parameters: dict[str, float]
    estimates: dict[str, list[ParameterEstimate]]
    core_fitness: float
    evidence_penalty: float
    consistency_penalty: float
    range_penalty: float
    missing_penalty: float
    law_fitness: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def short(self) -> str:
        params = ", ".join(f"{name}={value:.4g}" for name, value in self.shared_parameters.items())
        return (
            f"{self.law_key}({params}) | law={self.law_fitness:.3f}, "
            f"evidence={self.evidence_penalty:.3g}, range={self.range_penalty:.3g}"
        )


@dataclass
class PhysicalProcessSpec:
    process_key: str
    name: str
    law_specs: list[PhysicalLawSpec]
    window_id: int = 0

    @property
    def key(self) -> str:
        return f"{self.process_key}/window={self.window_id}"


@dataclass
class ProcessCandidate:
    process_key: str
    name: str
    laws: dict[str, LawCandidate]
    shared_parameters: dict[str, float]
    process_fitness: float
    coupling_penalty: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def short(self) -> str:
        params = ", ".join(f"{name}={value:.4g}" for name, value in self.shared_parameters.items())
        return f"{self.process_key}({params}) | process={self.process_fitness:.3f}, coupling={self.coupling_penalty:.3g}"


@dataclass
class ProcessHarmonyMetric:
    parameter_drift: float | None
    structure_drift: float | None
    fitness_drift: float | None
    equation_drift: float | None
    ecological_harmony_score: float
    stability_penalty: float
    harmony_adjusted_process_fitness: float
    comparison_available: bool

    def to_metadata(self) -> dict[str, Any]:
        return {
            "parameter_drift": self.parameter_drift,
            "structure_drift": self.structure_drift,
            "fitness_drift": self.fitness_drift,
            "equation_drift": self.equation_drift,
            "ecological_harmony_score": self.ecological_harmony_score,
            "stability_penalty": self.stability_penalty,
            "harmony_adjusted_process_fitness": self.harmony_adjusted_process_fitness,
            "harmony_comparison_available": self.comparison_available,
        }


# 生态方程组稳定性：在代码里，一个 ProcessCandidate 就是一组 law cells 组成的生态方程组。
# 这里比较相邻两次选出的 ProcessCandidate，衡量参数、结构和整体适应度是否发生突变。
def measure_process_harmony(
    previous: ProcessCandidate | None,
    current: ProcessCandidate,
    parameter_weight: float = 0.65,
    structure_weight: float = 0.30,
    fitness_weight: float = 0.05,
    target: float = 0.20,
    penalty_weight: float = 0.25,
) -> ProcessHarmonyMetric:
    if previous is None:
        return ProcessHarmonyMetric(
            parameter_drift=None,
            structure_drift=None,
            fitness_drift=None,
            equation_drift=None,
            ecological_harmony_score=1.0,
            stability_penalty=0.0,
            harmony_adjusted_process_fitness=current.process_fitness,
            comparison_available=False,
        )

    parameter_drift = _relative_parameter_drift(_process_parameter_signature(previous), _process_parameter_signature(current))
    structure_drift = _structure_drift(previous, current)
    fitness_drift = _relative_fitness_drift(previous, current)
    total_weight = max(parameter_weight + structure_weight + fitness_weight, 1e-8)
    equation_drift = float((parameter_weight * parameter_drift + structure_weight * structure_drift + fitness_weight * fitness_drift) / total_weight)
    harmony_score = float(1.0 / (1.0 + equation_drift))
    # 只惩罚超过 target 的漂移；target 内的变化视为生态正常适应，而不是不和谐。
    stability_penalty = float(max(0.0, equation_drift - target))
    adjusted_fitness = float(current.process_fitness - penalty_weight * stability_penalty)
    return ProcessHarmonyMetric(
        parameter_drift=parameter_drift,
        structure_drift=structure_drift,
        fitness_drift=fitness_drift,
        equation_drift=equation_drift,
        ecological_harmony_score=harmony_score,
        stability_penalty=stability_penalty,
        harmony_adjusted_process_fitness=adjusted_fitness,
        comparison_available=True,
    )


def _process_parameter_signature(candidate: ProcessCandidate) -> dict[str, float]:
    signature: dict[str, float] = {}
    for law_key, law_candidate in candidate.laws.items():
        for name, value in law_candidate.shared_parameters.items():
            signature[f"{law_key}.{name}"] = float(value)
    return signature


def _process_expression_signature(candidate: ProcessCandidate) -> dict[str, str]:
    signature: dict[str, str] = {}
    for law_key, law_candidate in candidate.laws.items():
        for task_name, member in law_candidate.core_members.items():
            # Compare additive support, excluding fitted scalar coefficients.
            expression = _sympy.expand(member.expr)
            support = sorted({str(term.as_coeff_Mul()[1])
                              for term in _sympy.Add.make_args(expression)})
            signature[f"{law_key}.{task_name}"] = "|".join(support)
    return signature


def _relative_parameter_drift(previous: dict[str, float], current: dict[str, float]) -> float:
    keys = set(previous) | set(current)
    if not keys:
        return 0.0
    drifts = []
    for key in keys:
        if key not in previous or key not in current:
            drifts.append(1.0)
            continue
        left = previous[key]
        right = current[key]
        # 参数漂移使用相对变化量，避免 g、viscosity 等不同量纲直接相加。
        drifts.append(abs(right - left) / max(abs(right), abs(left), 1e-8))
    return float(np.mean(drifts))


def _structure_drift(previous: ProcessCandidate, current: ProcessCandidate) -> float:
    previous_laws = set(previous.laws)
    current_laws = set(current.laws)
    law_union = previous_laws | current_laws
    law_drift = 0.0 if not law_union else 1.0 - len(previous_laws & current_laws) / len(law_union)
    previous_exprs = _process_expression_signature(previous)
    current_exprs = _process_expression_signature(current)
    expr_keys = set(previous_exprs) | set(current_exprs)
    if expr_keys:
        changed = sum(1 for key in expr_keys if previous_exprs.get(key) != current_exprs.get(key))
        expression_drift = changed / len(expr_keys)
    else:
        expression_drift = 0.0
    return float(0.5 * law_drift + 0.5 * expression_drift)


def _relative_fitness_drift(previous: ProcessCandidate, current: ProcessCandidate) -> float:
    scale = max(abs(previous.process_fitness), abs(current.process_fitness), 1.0)
    return float(abs(current.process_fitness - previous.process_fitness) / scale)


def summarize_law_candidate(law_candidate: LawCandidate) -> dict[str, Any]:
    return {
        "law_key": law_candidate.metadata.get("law_key", law_candidate.law_key),
        "name": law_candidate.name,
        "type": law_candidate.law_type,
        "window_id": law_candidate.metadata.get("window_id"),
        "parameters": dict(law_candidate.shared_parameters),
        "metrics": {
            "law_fitness": law_candidate.law_fitness,
            "core_fitness": law_candidate.core_fitness,
            "evidence_penalty": law_candidate.evidence_penalty,
            "consistency_penalty": law_candidate.consistency_penalty,
            "range_penalty": law_candidate.range_penalty,
            "missing_penalty": law_candidate.missing_penalty,
        },
        "core_evidence": _candidate_summary_by_task(law_candidate.core_members),
        "validation_evidence": _candidate_summary_by_task(law_candidate.auxiliary_members),
        "estimates": _estimate_summary(law_candidate.estimates),
    }


def summarize_process_candidate(process_candidate: ProcessCandidate) -> dict[str, Any]:
    return {
        "process_key": process_candidate.metadata.get("process_key", process_candidate.process_key),
        "name": process_candidate.name,
        "window_id": process_candidate.metadata.get("window_id"),
        "process_fitness": process_candidate.process_fitness,
        "coupling_penalty": process_candidate.coupling_penalty,
        "coupling_available": process_candidate.metadata.get("coupling_available", False),
        "coupling_participant_counts": process_candidate.metadata.get("coupling_participant_counts", {}),
        "constraint_penalty": process_candidate.metadata.get("constraint_penalty", 0.0),
        "constraint_residuals": process_candidate.metadata.get("constraint_residuals", {}),
        "ecological_harmony_score": process_candidate.metadata.get("ecological_harmony_score"),
        "equation_drift": process_candidate.metadata.get("equation_drift"),
        "stability_penalty": process_candidate.metadata.get("stability_penalty"),
        "harmony_adjusted_process_fitness": process_candidate.metadata.get("harmony_adjusted_process_fitness"),
        "shared_parameters": dict(process_candidate.shared_parameters),
        "law_cells": {law_key: summarize_law_candidate(law_candidate) for law_key, law_candidate in process_candidate.laws.items()},
    }


def _candidate_summary_by_task(candidates: dict[str, EquationCandidate]) -> dict[str, dict[str, Any]]:
    return {
        task_name: {
            "expr": str(candidate.expr),
            "mse": candidate.mse,
            "complexity": candidate.complexity,
            "fitness": candidate.fitness,
            "window_id": candidate.metadata.get("window_id"),
            "evidence_role": candidate.metadata.get("evidence_role"),
        }
        for task_name, candidate in candidates.items()
    }


def _estimate_summary(estimates: dict[str, list[ParameterEstimate]]) -> dict[str, list[dict[str, Any]]]:
    return {
        parameter: [
            {
                "parameter": estimate.parameter,
                "task_name": estimate.task_name,
                "role": estimate.role,
                "value": estimate.value,
                "candidate_expr": estimate.candidate_expr,
                "weight": estimate.weight,
            }
            for estimate in parameter_estimates
        ]
        for parameter, parameter_estimates in estimates.items()
    }


def score_task_group(
    group: TaskGroupSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    candidates_by_task: dict[str, list[EquationCandidate]],
    consistency_weight: float = 1.0,
    range_weight: float = 1.0,
    missing_weight: float = 1.0,
    limit: int = 8,
) -> list[GroupCandidate]:
    available_task_names = [name for name in group.task_names if candidates_by_task.get(name)]
    if not available_task_names:
        return []
    candidate_lists = [candidates_by_task[name][: group.max_candidates_per_task] for name in available_task_names]
    scored: list[GroupCandidate] = []
    for combo in product(*candidate_lists):
        members = dict(zip(available_task_names, combo))
        estimates = _extract_estimates(group, tasks_by_name, members)
        shared_parameters, consistency_penalty, missing_penalty = _parameter_consensus(group, estimates)
        range_penalty = _range_penalty(group, shared_parameters)
        base_fitness = float(np.mean([candidate.fitness for candidate in members.values()]))
        joint_fitness = base_fitness - consistency_weight * consistency_penalty - range_weight * range_penalty - missing_weight * missing_penalty
        scored.append(
            GroupCandidate(
                group.name,
                members,
                shared_parameters,
                estimates,
                base_fitness,
                consistency_penalty,
                range_penalty,
                missing_penalty,
                float(joint_fitness),
                {
                    "group_key": group.key,
                    "window_id": group.window_id,
                    "task_names": available_task_names,
                },
            )
        )
    scored.sort(key=lambda item: (-item.joint_fitness, item.consistency_penalty, item.range_penalty))
    return scored[:limit]


def apply_group_feedback(group_candidates: list[GroupCandidate]) -> None:
    best_by_candidate: dict[int, tuple[GroupCandidate, str, EquationCandidate]] = {}
    for group_candidate in group_candidates:
        for task_name, candidate in group_candidate.members.items():
            key = id(candidate)
            old = best_by_candidate.get(key)
            if old is None or group_candidate.joint_fitness > old[0].joint_fitness:
                best_by_candidate[key] = (group_candidate, task_name, candidate)
    for group_candidate, task_name, candidate in best_by_candidate.values():
        penalty = group_candidate.consistency_penalty + group_candidate.range_penalty + group_candidate.missing_penalty
        raw_fitness = float(candidate.metadata.get("raw_fitness", candidate.fitness))
        candidate.metadata.update(
            {
                "raw_fitness": raw_fitness,
                "joint_fitness": group_candidate.joint_fitness,
                "joint_consistency_penalty": group_candidate.consistency_penalty,
                "joint_range_penalty": group_candidate.range_penalty,
                "joint_missing_penalty": group_candidate.missing_penalty,
                "shared_parameters": dict(group_candidate.shared_parameters),
                "task_group": group_candidate.group_name,
                "task_group_key": group_candidate.metadata.get("group_key"),
                "group_member_task": task_name,
            }
        )
        candidate.fitness = raw_fitness - penalty


def score_physical_law(
    law: PhysicalLawSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    candidates_by_task: dict[str, list[EquationCandidate]],
    consistency_weight: float = 1.0,
    range_weight: float = 1.0,
    missing_weight: float = 1.0,
    evidence_weight: float = 0.5,
    limit: int = 8,
) -> list[LawCandidate]:
    core_links = [link for link in law.evidence_links if link.role == CORE_EVIDENCE]
    auxiliary_links = [link for link in law.evidence_links if link.role != CORE_EVIDENCE]
    core_task_names = _unique_task_names(core_links)
    candidate_lists: list[list[EquationCandidate]] = []
    available_core_task_names: list[str] = []
    for task_name in core_task_names:
        task_candidates = candidates_by_task.get(task_name, [])[: law.max_candidates_per_task]
        if task_candidates:
            available_core_task_names.append(task_name)
            candidate_lists.append(task_candidates)
    if not candidate_lists:
        return []

    scored: list[LawCandidate] = []
    for combo in product(*candidate_lists):
        core_members = dict(zip(available_core_task_names, combo))
        core_estimates = _extract_law_estimates(law, tasks_by_name, core_members, core_links)
        shared_parameters, consistency_penalty, missing_penalty = _parameter_consensus_for_specs(law.parameter_specs, core_estimates)
        range_penalty = _range_penalty_for_specs(law.parameter_specs, shared_parameters)
        auxiliary_members, auxiliary_estimates = _select_auxiliary_members(law, tasks_by_name, candidates_by_task, auxiliary_links, shared_parameters)
        estimates = _merge_estimates(core_estimates, auxiliary_estimates)
        evidence_penalty = _evidence_penalty(law.parameter_specs, auxiliary_estimates, shared_parameters)
        core_fitness = float(np.mean([candidate.fitness for candidate in core_members.values()]))
        law_fitness = (
            core_fitness
            - consistency_weight * consistency_penalty
            - range_weight * range_penalty
            - missing_weight * missing_penalty
            - evidence_weight * evidence_penalty
        )
        scored.append(
            LawCandidate(
                law.law_key,
                law.name,
                law.law_type,
                core_members,
                auxiliary_members,
                shared_parameters,
                estimates,
                core_fitness,
                evidence_penalty,
                consistency_penalty,
                range_penalty,
                missing_penalty,
                float(law_fitness),
                {
                    "law_key": law.key,
                    "window_id": law.window_id,
                    "core_task_names": available_core_task_names,
                    "auxiliary_task_names": sorted(auxiliary_members),
                },
            )
        )
    scored.sort(key=lambda item: (-item.law_fitness, item.evidence_penalty, item.range_penalty, item.missing_penalty))
    return scored[:limit]


def score_physical_process(
    process: PhysicalProcessSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    candidates_by_task: dict[str, list[EquationCandidate]],
    consistency_weight: float = 1.0,
    range_weight: float = 1.0,
    missing_weight: float = 1.0,
    evidence_weight: float = 0.5,
    coupling_weight: float = 1.0,
    law_candidate_limit: int = 4,
    limit: int = 8,
) -> list[ProcessCandidate]:
    law_candidate_lists: list[list[LawCandidate]] = []
    law_keys: list[str] = []
    for law in process.law_specs:
        law_candidates = score_physical_law(
            law,
            tasks_by_name,
            candidates_by_task,
            consistency_weight=consistency_weight,
            range_weight=range_weight,
            missing_weight=missing_weight,
            evidence_weight=evidence_weight,
            limit=law_candidate_limit,
        )
        if law_candidates:
            law_keys.append(law.law_key)
            law_candidate_lists.append(law_candidates)
    if not law_candidate_lists:
        return []

    scored: list[ProcessCandidate] = []
    for combo in product(*law_candidate_lists):
        laws = dict(zip(law_keys, combo))
        shared_parameters, coupling_penalty = _process_shared_parameters(list(laws.values()))
        participants = {name: sum(name in law.shared_parameters for law in laws.values())
                        for name in shared_parameters}
        constraints = {}
        for task_name, task in tasks_by_name.items():
            if not task.metadata.get("fixed_constraint"):
                continue
            candidates = candidates_by_task.get(task_name, [])
            constraints[task_name] = (float(candidates[0].metadata["constraint_normalized_mse"])
                                      if candidates else 1.0)
        constraint_penalty = float(sum(constraints.values()))
        base_fitness = float(np.mean([law_candidate.law_fitness for law_candidate in laws.values()]))
        missing_laws = [law.law_key for law in process.law_specs if law.law_key not in laws]
        process_fitness = (base_fitness - coupling_weight * coupling_penalty
                           - evidence_weight * constraint_penalty - missing_weight * len(missing_laws))
        scored.append(
            ProcessCandidate(
                process.process_key,
                process.name,
                laws,
                shared_parameters,
                float(process_fitness),
                coupling_penalty,
                {
                    "process_key": process.key,
                    "window_id": process.window_id,
                    "law_keys": list(laws),
                    "coupling_participant_counts": participants,
                    "coupling_available": any(n >= 2 for n in participants.values()),
                    "constraint_penalty": constraint_penalty,
                    "constraint_residuals": constraints,
                    "missing_laws": missing_laws,
                },
            )
        )
    scored.sort(key=lambda item: (-item.process_fitness, item.coupling_penalty))
    return scored[:limit]


def apply_law_feedback(law_candidates: list[LawCandidate], *,
    consistency_weight: float = 1.0, range_weight: float = 1.0,
    missing_weight: float = 1.0, evidence_weight: float = 0.0) -> None:
    best_core_by_candidate: dict[int, tuple[LawCandidate, str, EquationCandidate]] = {}
    best_aux_by_candidate: dict[int, tuple[LawCandidate, str, EquationCandidate]] = {}
    for law_candidate in law_candidates:
        for task_name, candidate in law_candidate.core_members.items():
            key = id(candidate)
            old = best_core_by_candidate.get(key)
            if old is None or law_candidate.law_fitness > old[0].law_fitness:
                best_core_by_candidate[key] = (law_candidate, task_name, candidate)
        for task_name, candidate in law_candidate.auxiliary_members.items():
            key = id(candidate)
            old = best_aux_by_candidate.get(key)
            if old is None or law_candidate.law_fitness > old[0].law_fitness:
                best_aux_by_candidate[key] = (law_candidate, task_name, candidate)

    for law_candidate, task_name, candidate in best_core_by_candidate.values():
        raw_fitness = float(candidate.metadata.get("raw_fitness", candidate.fitness))
        penalty = (consistency_weight * law_candidate.consistency_penalty
                   + range_weight * law_candidate.range_penalty
                   + missing_weight * law_candidate.missing_penalty
                   + evidence_weight * law_candidate.evidence_penalty)
        candidate.metadata.update(
            {
                "raw_fitness": raw_fitness,
                "law_fitness": law_candidate.law_fitness,
                "physical_law": law_candidate.law_key,
                "physical_law_key": law_candidate.metadata.get("law_key"),
                "law_type": law_candidate.law_type,
                "evidence_role": CORE_EVIDENCE,
                "law_evidence_penalty": law_candidate.evidence_penalty,
                "law_consistency_penalty": law_candidate.consistency_penalty,
                "law_range_penalty": law_candidate.range_penalty,
                "law_missing_penalty": law_candidate.missing_penalty,
                "shared_parameters": dict(law_candidate.shared_parameters),
                "law_member_task": task_name,
            }
        )
        candidate.fitness = raw_fitness - penalty

    for law_candidate, task_name, candidate in best_aux_by_candidate.values():
        if id(candidate) in best_core_by_candidate:
            continue
        candidate.metadata.update(
            {
                "validation_law_fitness": law_candidate.law_fitness,
                "physical_law": law_candidate.law_key,
                "physical_law_key": law_candidate.metadata.get("law_key"),
                "law_type": law_candidate.law_type,
                "evidence_role": candidate.metadata.get("evidence_role", VALIDATION_EVIDENCE),
                "law_evidence_penalty": law_candidate.evidence_penalty,
                "shared_parameters": dict(law_candidate.shared_parameters),
                "law_member_task": task_name,
            }
        )


def _extract_estimates(
    group: TaskGroupSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    members: dict[str, EquationCandidate],
) -> dict[str, list[ParameterEstimate]]:
    estimates: dict[str, list[ParameterEstimate]] = {name: [] for name in group.parameter_specs}
    for link in group.links:
        candidate = members.get(link.task_name)
        task = tasks_by_name.get(link.task_name)
        if candidate is None or task is None:
            continue
        value = _safe_extract(link.extractor, candidate, task)
        if value is None:
            continue
        estimates.setdefault(link.parameter, []).append(
            ParameterEstimate(link.parameter, link.task_name, float(value), str(candidate.expr), link.weight, CORE_EVIDENCE)
        )
    return estimates


def _extract_law_estimates(
    law: PhysicalLawSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    members: dict[str, EquationCandidate],
    links: list[LawEvidenceLink],
) -> dict[str, list[ParameterEstimate]]:
    estimates: dict[str, list[ParameterEstimate]] = {name: [] for name in law.parameter_specs}
    for link in links:
        candidate = members.get(link.task_name)
        task = tasks_by_name.get(link.task_name)
        if candidate is None or task is None:
            continue
        value = _safe_extract(link.extractor, candidate, task)
        if value is None:
            continue
        estimates.setdefault(link.parameter, []).append(
            ParameterEstimate(link.parameter, link.task_name, float(value), str(candidate.expr), link.weight, link.role)
        )
    return estimates


def _select_auxiliary_members(
    law: PhysicalLawSpec,
    tasks_by_name: dict[str, DiscoveryTask],
    candidates_by_task: dict[str, list[EquationCandidate]],
    links: list[LawEvidenceLink],
    shared_parameters: dict[str, float],
) -> tuple[dict[str, EquationCandidate], dict[str, list[ParameterEstimate]]]:
    members: dict[str, EquationCandidate] = {}
    estimates: dict[str, list[ParameterEstimate]] = {name: [] for name in law.parameter_specs}
    for link in links:
        task = tasks_by_name.get(link.task_name)
        if task is None:
            continue
        candidates = candidates_by_task.get(link.task_name, [])[: law.max_candidates_per_task]
        best: tuple[float, float, EquationCandidate, float] | None = None
        for candidate in candidates:
            value = _safe_extract(link.extractor, candidate, task)
            if value is None:
                continue
            penalty = _single_evidence_penalty(law.parameter_specs.get(link.parameter), link.parameter, value, shared_parameters)
            rank = (penalty, -float(candidate.fitness), candidate, float(value))
            if best is None or rank[:2] < best[:2]:
                best = rank
        if best is None:
            continue
        _, _, candidate, value = best
        members[link.task_name] = candidate
        estimates.setdefault(link.parameter, []).append(
            ParameterEstimate(link.parameter, link.task_name, float(value), str(candidate.expr), link.weight, link.role)
        )
    return members, estimates


def _safe_extract(extractor: ParameterExtractor, candidate: EquationCandidate, task: DiscoveryTask) -> float | None:
    key = getattr(extractor, "__qualname__", type(extractor).__name__)
    statuses = candidate.metadata.setdefault("extraction_status", {})
    try:
        value = extractor(candidate, task)
        if value is None:
            statuses[key] = "unavailable"
            return None
        if not np.isfinite(value):
            statuses[key] = "nonfinite"
            return None
    except Exception as exc:
        statuses[key] = f"error:{type(exc).__name__}"
        return None
    statuses[key] = "ok"
    return float(value)


def _parameter_consensus(
    group: TaskGroupSpec,
    estimates: dict[str, list[ParameterEstimate]],
) -> tuple[dict[str, float], float, float]:
    return _parameter_consensus_for_specs(group.parameter_specs, estimates)


def _parameter_consensus_for_specs(
    parameter_specs: dict[str, SharedParameterSpec],
    estimates: dict[str, list[ParameterEstimate]],
) -> tuple[dict[str, float], float, float]:
    shared_parameters: dict[str, float] = {}
    consistency_penalty = 0.0
    missing_penalty = 0.0
    for name, spec in parameter_specs.items():
        parameter_estimates = estimates.get(name, [])
        if not parameter_estimates:
            missing_penalty += spec.weight
            continue
        weights = np.asarray([estimate.weight for estimate in parameter_estimates], dtype=float)
        values = np.asarray([estimate.value for estimate in parameter_estimates], dtype=float)
        total_weight = float(np.sum(weights)) or 1.0
        consensus = float(np.sum(values * weights) / total_weight)
        shared_parameters[name] = consensus
        scale = max(abs(consensus), abs(spec.scale), 1e-8)
        errors = ((values - consensus) / scale) ** 2
        consistency_penalty += spec.weight * float(np.sum(errors * weights) / total_weight)
    return shared_parameters, consistency_penalty, missing_penalty


def _range_penalty(group: TaskGroupSpec, shared_parameters: dict[str, float]) -> float:
    return _range_penalty_for_specs(group.parameter_specs, shared_parameters)


def _range_penalty_for_specs(parameter_specs: dict[str, SharedParameterSpec], shared_parameters: dict[str, float]) -> float:
    penalty = 0.0
    for name, value in shared_parameters.items():
        spec = parameter_specs[name]
        scale = max(abs(spec.scale), 1e-8)
        if spec.lower is not None and value < spec.lower:
            penalty += spec.weight * ((spec.lower - value) / scale) ** 2
        if spec.upper is not None and value > spec.upper:
            penalty += spec.weight * ((value - spec.upper) / scale) ** 2
    return float(penalty)


def _evidence_penalty(
    parameter_specs: dict[str, SharedParameterSpec],
    estimates: dict[str, list[ParameterEstimate]],
    shared_parameters: dict[str, float],
) -> float:
    penalty = 0.0
    for name, parameter_estimates in estimates.items():
        spec = parameter_specs.get(name)
        if spec is None:
            continue
        for estimate in parameter_estimates:
            penalty += spec.weight * estimate.weight * _single_evidence_penalty(spec, name, estimate.value, shared_parameters)
    return float(penalty)


def _single_evidence_penalty(
    spec: SharedParameterSpec | None,
    parameter: str,
    value: float,
    shared_parameters: dict[str, float],
) -> float:
    if spec is None or parameter not in shared_parameters:
        return 0.0
    scale = max(abs(shared_parameters[parameter]), abs(spec.scale), 1e-8)
    return float(((value - shared_parameters[parameter]) / scale) ** 2)


def _process_shared_parameters(law_candidates: list[LawCandidate]) -> tuple[dict[str, float], float]:
    values_by_parameter: dict[str, list[float]] = {}
    for law_candidate in law_candidates:
        for name, value in law_candidate.shared_parameters.items():
            values_by_parameter.setdefault(name, []).append(float(value))
    shared_parameters: dict[str, float] = {}
    coupling_penalty = 0.0
    for name, values in values_by_parameter.items():
        array = np.asarray(values, dtype=float)
        consensus = float(np.mean(array))
        shared_parameters[name] = consensus
        if len(values) > 1:
            scale = max(abs(consensus), 1e-8)
            coupling_penalty += float(np.mean(((array - consensus) / scale) ** 2))
    return shared_parameters, float(coupling_penalty)


def _merge_estimates(
    left: dict[str, list[ParameterEstimate]],
    right: dict[str, list[ParameterEstimate]],
) -> dict[str, list[ParameterEstimate]]:
    merged = {name: list(values) for name, values in left.items()}
    for name, values in right.items():
        merged.setdefault(name, []).extend(values)
    return merged


def _unique_task_names(links: list[LawEvidenceLink]) -> list[str]:
    names: list[str] = []
    for link in links:
        if link.task_name not in names:
            names.append(link.task_name)
    return names
