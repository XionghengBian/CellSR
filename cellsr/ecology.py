from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Protocol
import copy
import numpy as np

import pandas as pd

from .coupling import (
    GroupCandidate,
    LawCandidate,
    PhysicalProcessSpec,
    ProcessCandidate,
    TaskGroupSpec,
    apply_group_feedback,
    apply_law_feedback,
    measure_process_harmony,
    score_physical_process,
    score_task_group,
)
from .concise_search import ConciseSearchConfig, ConciseSearcher
from .population import CellPopulation, SymbolicPlasticityConfig
from .search import EquationCandidate, SymbolicSearchConfig, SymbolicSearcher
from .expression import ExpressionGenome, ExpressionNode
from .tasks import DiscoveryTask
from .validation import validate_candidates
from .candidate_coupling import couple_candidates
from .temporal_memory import MemoryConfig, TemporalMemory


class ScenarioAdapter(Protocol):
    name: str

    def prepare(self, data: pd.DataFrame | None, generate_demo: bool = False, seed: int = 42) -> dict[str, Any]:
        ...

    def build_tasks(self, prepared: dict[str, Any]) -> list[DiscoveryTask]:
        ...

    def build_task_windows(self, prepared: dict[str, Any]) -> list[list[DiscoveryTask]]:
        ...

    def build_physical_processes(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[PhysicalProcessSpec]:
        ...

    def build_task_groups(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[TaskGroupSpec]:
        ...

    def interpret(self, report: EcosystemReport, prepared: dict[str, Any]) -> dict[str, Any]:
        ...


@dataclass
class EcosystemConfig:
    population_size: int = 120
    generations: int = 4
    max_depth: int = 3
    top_k: int = 8
    seed: int = 42
    niche_size: int = 16
    plasticity: SymbolicPlasticityConfig | None = None
    reset_state_each_evolve: bool = False
    reset_population_each_window: bool = False
    search_generations: int = 2
    warm_start_cells: int | None = None
    track_recovery: bool = True
    diversity_injection_rate: float = 0.1
    joint_consistency_weight: float = 1.0
    joint_range_weight: float = 1.0
    joint_missing_weight: float = 1.0
    joint_evidence_weight: float = 0.5
    joint_coupling_weight: float = 1.0
    group_candidate_limit: int = 8
    group_task_candidate_limit: int = 5
    law_candidate_limit: int = 8
    process_candidate_limit: int = 8
    ecological_harmony_weight: float = 0.25
    ecological_harmony_target: float = 0.20
    harmony_parameter_weight: float = 0.65
    harmony_structure_weight: float = 0.30
    harmony_fitness_weight: float = 0.05
    search_mode: str = "standard"
    selective_coupling: bool = False
    select_process_structures_independently: bool = False
    selective_coupling_options: dict[str, Any] = field(default_factory=dict)
    temporal_memory: MemoryConfig | None = None
    charge_retrieval_refits_to_search: bool = False


@dataclass
class EcosystemReport:
    task_candidates: dict[str, list[EquationCandidate]] = field(default_factory=dict)
    best_by_task: dict[str, EquationCandidate] = field(default_factory=dict)
    ecology_log: list[str] = field(default_factory=list)
    interpreted_laws: dict[str, Any] = field(default_factory=dict)
    plasticity_stats: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    window_metrics: list[dict[str, Any]] = field(default_factory=list)
    group_candidates: dict[str, list[GroupCandidate]] = field(default_factory=dict)
    best_by_group: dict[str, GroupCandidate] = field(default_factory=dict)
    shared_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    joint_metrics: list[dict[str, Any]] = field(default_factory=list)
    law_candidates: dict[str, list[LawCandidate]] = field(default_factory=dict)
    best_by_law: dict[str, LawCandidate] = field(default_factory=dict)
    process_candidates: dict[str, list[ProcessCandidate]] = field(default_factory=dict)
    best_by_process: dict[str, ProcessCandidate] = field(default_factory=dict)
    law_metrics: list[dict[str, Any]] = field(default_factory=list)
    process_metrics: list[dict[str, Any]] = field(default_factory=list)

    def add_task(self, task_name: str, candidates: list[EquationCandidate]) -> None:
        self.task_candidates[task_name] = candidates
        if candidates:
            self.best_by_task[task_name] = candidates[0]

    def add_group(self, group_key: str, candidates: list[GroupCandidate]) -> None:
        self.group_candidates[group_key] = candidates
        if candidates:
            self.best_by_group[group_key] = candidates[0]

    def add_law(self, law_key: str, candidates: list[LawCandidate]) -> None:
        self.law_candidates[law_key] = candidates
        if candidates:
            self.best_by_law[law_key] = candidates[0]

    def add_process(self, process_key: str, candidates: list[ProcessCandidate]) -> None:
        self.process_candidates[process_key] = candidates
        if candidates:
            self.best_by_process[process_key] = candidates[0]

    def add_plasticity_stats(self, task_key: str, stats: dict[str, Any]) -> None:
        self.plasticity_stats.setdefault(task_key, []).append(stats)


@dataclass
class TaskSearchResult:
    task: DiscoveryTask
    candidates: list[EquationCandidate]
    before_mse: float | None
    after_mse: float | None
    search_stats: dict[str, Any] = field(default_factory=dict)


class SymbolicEcosystem:
    def __init__(self, config: EcosystemConfig | None = None):
        self.config = config or EcosystemConfig()
        # populations 是长期记忆：同一个 population_key 在不同窗口之间复用同一批符号细胞。
        self.populations: dict[str, CellPopulation] = {}
        self.previous_processes: dict[str, ProcessCandidate] = {}
        self.iteration_processes: dict[str, ProcessCandidate] = {}
        self.temporal_memory = TemporalMemory(self.config.temporal_memory) if self.config.temporal_memory else None

    def reset_state(self) -> None:
        self.populations.clear()
        self.previous_processes.clear()
        self.iteration_processes.clear()
        self.temporal_memory = TemporalMemory(self.config.temporal_memory) if self.config.temporal_memory else None

    def evolve(self, adapter: ScenarioAdapter, data: pd.DataFrame | None = None, generate_demo: bool = False) -> EcosystemReport:
        if self.config.reset_state_each_evolve:
            self.reset_state()
        prepared = adapter.prepare(data, generate_demo=generate_demo, seed=self.config.seed)
        # adapter 负责把原始观测转换成一个或多个时间窗口，每个窗口里有若干发现任务。
        task_windows = self._task_windows(adapter, prepared)
        report = EcosystemReport()
        total_tasks = sum(len(tasks) for tasks in task_windows)
        report.ecology_log.append(f"感知环境: scenario={adapter.name}, windows={len(task_windows)}, tasks={total_tasks}")
        # latest_process_by_key 保存每个物理过程上一轮选出的生态方程组。
        # 它让同一窗口的相邻 generation、以及跨 window 的连续演化都能计算和谐度。
        latest_process_by_key = copy.deepcopy(self.previous_processes)

        # 连续学习按窗口顺序推进：先适应旧环境，再把存活细胞带到新环境。
        for window_index, tasks in enumerate(task_windows):
            if self.config.reset_population_each_window:
                self.populations.clear()
            self.iteration_processes.clear()
            if len(task_windows) > 1:
                report.ecology_log.append(f"窗口 {window_index}: tasks={len(tasks)}")
            for generation in range(self.config.generations):
                if len(task_windows) > 1:
                    report.ecology_log.append(f"  窗口 {window_index} 第 {generation + 1} 代: 长期记忆唤醒与表达式搜索")
                else:
                    report.ecology_log.append(f"第 {generation + 1} 代: 任务细胞分化、长期记忆唤醒与表达式搜索")
                # Try to revive dormant cells that match current data
                self._try_revive_dormant(tasks)
                search_results = {task.name: self._search_task(task, generation) for task in tasks}
                scored_processes = self._score_physical_processes(report, adapter, prepared, tasks, search_results, generation, latest_process_by_key)
                if not scored_processes:
                    self._score_task_groups(report, adapter, prepared, tasks, search_results, generation)
                for task in tasks:
                    self._update_task_from_candidates(report, search_results[task.name], generation)
            # Freeze the final previous-window reference for the whole next window.
            latest_process_by_key = copy.deepcopy(self.iteration_processes)
            self.previous_processes = copy.deepcopy(latest_process_by_key)

        report.interpreted_laws = adapter.interpret(report, prepared)
        return report

    def _task_windows(self, adapter: ScenarioAdapter, prepared: dict[str, Any]) -> list[list[DiscoveryTask]]:
        builder = getattr(adapter, "build_task_windows", None)
        if callable(builder):
            windows = builder(prepared)
            if windows:
                return windows
        return [adapter.build_tasks(prepared)]

    def _physical_processes(self, adapter: ScenarioAdapter, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[PhysicalProcessSpec]:
        builder = getattr(adapter, "build_physical_processes", None)
        if not callable(builder):
            return []
        processes = builder(prepared, tasks)
        return list(processes) if processes else []

    def _task_groups(self, adapter: ScenarioAdapter, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[TaskGroupSpec]:
        builder = getattr(adapter, "build_task_groups", None)
        if not callable(builder):
            return []
        groups = builder(prepared, tasks)
        return list(groups) if groups else []

    def _search_task(self, task: DiscoveryTask, generation: int) -> TaskSearchResult:
        if task.metadata.get("fixed_constraint"):
            data = task.clean_data()
            residual = data[task.input_columns].sum(axis=1).to_numpy(dtype=float)
            mse = float(np.mean(residual ** 2))
            # Observed residual, never a learned mapping to a constant-zero target.
            root = ExpressionNode.variable(task.input_columns[0])
            for column in task.input_columns[1:]:
                root = ExpressionNode.op("add", [root, ExpressionNode.variable(column)])
            scale = max(float(np.mean(data[task.input_columns].to_numpy(dtype=float) ** 2)), 1e-12)
            candidate = EquationCandidate(task.name, ExpressionGenome(root), mse,
                root.complexity(), -mse / scale,
                metadata={**task.metadata, "constraint_normalized_mse": mse / scale})
            return TaskSearchResult(task, [candidate], None, mse, {"evaluations": 0})
        mode = task.metadata.get("search_mode", self.config.search_mode)
        if mode == "concise":
            return self._concise_search_task(task, generation)
        population = self.populations.setdefault(task.population_key, CellPopulation(task.population_key))
        seed_limit = self.config.warm_start_cells if self.config.warm_start_cells is not None else self.config.niche_size
        # 旧细胞作为 warm-start seeds 进入新一轮搜索，这是"生态记忆"进入"持续学习"的接口。
        seeds = population.make_seeds(seed_limit)
        memory_stats = {}
        archived_coefficients = []
        if self.temporal_memory is not None and generation == 0:
            retrieved, archived_coefficients, memory_stats = self.temporal_memory.retrieve(task)
            replacement = int(np.ceil(len(seeds)*memory_stats.get('replacement_fraction',0.)))
            if replacement:
                seeds = seeds[:-replacement]
            seeds = (retrieved + seeds)[:seed_limit]
        search_config = SymbolicSearchConfig(
            max_depth=self.config.max_depth,
            population_size=self.config.population_size,
            generations=max(2, self.config.search_generations),
            top_k=self.config.top_k,
            random_seed=self.config.seed + generation + len(task.name) + task.window_id * 997,
            include_linear_basis=bool(task.metadata.get("include_linear_basis", task.task_type in {"trajectory_solution", "event_map", "static_relation"})),
            include_pairwise_basis=bool(task.metadata.get("include_pairwise_basis", task.task_type in {"trajectory_solution", "static_relation"})),
            diversity_injection_rate=max(self.config.diversity_injection_rate,
                                         memory_stats.get('replacement_fraction', 0.)),
            max_evaluations=(self.config.population_size*max(2,self.config.search_generations)
                -memory_stats.get('structure_refits',0)
                -(len(seeds) if self.config.track_recovery else 0)) if self.config.charge_retrieval_refits_to_search else None,
        )
        searcher = SymbolicSearcher(search_config)
        before_candidates = searcher.evaluate_seeds(task, seeds) if self.config.track_recovery and seeds else []
        before_mse = min((candidate.mse for candidate in before_candidates), default=None)
        candidates = searcher.fit(task, seeds=seeds)
        candidates.extend(archived_coefficients)
        validation = task.metadata.get("inner_validation_data")
        validation_records = []
        if validation is not None:
            candidates, validation_records = validate_candidates(candidates, task, validation,
                overrides=task.metadata.get("validation_domain"),
                amplification_limit=task.metadata.get("domain_amplification_limit", 100.0))
        after_mse = min((candidate.mse for candidate in candidates), default=None)
        return TaskSearchResult(task, candidates, before_mse, after_mse,
            {**searcher.last_stats, **memory_stats, "warm_start_seed_count": len(seeds),
             "validation_candidate_count": len(validation_records),
             "validation_rejected_count": sum(not row["domain_accepted"] for row in validation_records),
             "validation_records": validation_records,
             "diagnostic_seed_evaluations": len(before_candidates)})

    def _concise_search_task(self, task: DiscoveryTask, generation: int) -> TaskSearchResult:
        concise_config = ConciseSearchConfig(
            max_depth=max(self.config.max_depth + 1, 4),
            population_size=self.config.population_size,
            generations=max(self.config.generations * 10, 40),
            top_k=self.config.top_k,
            seed=self.config.seed + generation + len(task.name) + task.window_id * 997,
        )
        searcher = ConciseSearcher(concise_config)
        candidates = searcher.fit(task)
        before_mse = None
        after_mse = min((c.mse for c in candidates), default=None)
        return TaskSearchResult(task, candidates, before_mse, after_mse)

    def _score_physical_processes(
        self,
        report: EcosystemReport,
        adapter: ScenarioAdapter,
        prepared: dict[str, Any],
        tasks: list[DiscoveryTask],
        search_results: dict[str, TaskSearchResult],
        generation: int,
        latest_process_by_key: dict[str, ProcessCandidate],
    ) -> bool:
        processes = self._physical_processes(adapter, prepared, tasks)
        if not processes:
            return False
        tasks_by_name = {task.name: task for task in tasks}
        candidates_by_task = {task_name: result.candidates for task_name, result in search_results.items()}
        scored_any = False
        for process in processes:
            coupling_decision = None
            process_candidates_by_task = candidates_by_task
            if self.config.selective_coupling or self.config.select_process_structures_independently:
                # Select structures independently before the coefficient gate.
                # One selected candidate per core task avoids unrecorded reuse of
                # the validation set to search arbitrary joint combinations.
                names = list(dict.fromkeys(link.task_name for law in process.law_specs
                    for link in law.evidence_links if link.role == "core"))
                if names and all(candidates_by_task.get(name) for name in names):
                    selected = {name: candidates_by_task[name][0] for name in names}
                    revised = selected
                    if self.config.selective_coupling:
                        revised, coupling_decision = couple_candidates(
                            [tasks_by_name[name] for name in names], selected,
                            **self.config.selective_coupling_options)
                    process_candidates_by_task = dict(candidates_by_task)
                    for name in names:
                        process_candidates_by_task[name] = [revised[name]]
                        # Population and task reports must receive the same
                        # predictor that was scored by the physical process.
                        search_results[name].candidates = [revised[name]]
                    if coupling_decision is not None:
                        report.ecology_log.append(f"  selective coupling {process.key}: {coupling_decision.status}")
            process_candidates = score_physical_process(
                process,
                tasks_by_name,
                process_candidates_by_task,
                consistency_weight=self.config.joint_consistency_weight,
                range_weight=self.config.joint_range_weight,
                missing_weight=self.config.joint_missing_weight,
                evidence_weight=self.config.joint_evidence_weight,
                coupling_weight=self.config.joint_coupling_weight,
                law_candidate_limit=self.config.law_candidate_limit,
                limit=self.config.process_candidate_limit,
            )
            if not process_candidates:
                continue
            scored_any = True
            previous_process = latest_process_by_key.get(process.process_key)
            previous_iteration = self.iteration_processes.get(process.process_key)
            for candidate in process_candidates:
                harmony = measure_process_harmony(
                    previous_process,
                    candidate,
                    parameter_weight=self.config.harmony_parameter_weight,
                    structure_weight=self.config.harmony_structure_weight,
                    fitness_weight=self.config.harmony_fitness_weight,
                    target=self.config.ecological_harmony_target,
                    penalty_weight=self.config.ecological_harmony_weight,
                )
                candidate.metadata.update(harmony.to_metadata())
                candidate.metadata["raw_process_fitness"] = candidate.process_fitness
                candidate.metadata["harmony_reference_window_id"] = (
                    previous_process.metadata.get("window_id") if previous_process else None)
                within = measure_process_harmony(previous_iteration, candidate)
                candidate.metadata["within_window_harmony"] = within.ecological_harmony_score
                candidate.metadata["within_window_comparison_available"] = within.comparison_available
            # 不覆盖原始 process_fitness：原始分数表示拟合/耦合质量，调整后分数只用于偏好更稳定的生态方程组。
            process_candidates.sort(
                key=lambda item: (
                    -float(item.metadata.get("harmony_adjusted_process_fitness", item.process_fitness)),
                    float(item.metadata.get("stability_penalty", 0.0)),
                    item.coupling_penalty,
                )
            )
            best_process = process_candidates[0]
            if coupling_decision is not None:
                best_process.metadata['selective_coupling_status'] = coupling_decision.status
                best_process.metadata['selective_coupling_diagnostics'] = coupling_decision.diagnostics
            self.iteration_processes[process.process_key] = copy.deepcopy(best_process)
            for law_key, law_candidate in best_process.laws.items():
                report.add_law(law_candidate.metadata.get("law_key", law_key), [law_candidate])
                report.law_metrics.append(
                    {
                        "generation": generation + 1,
                        "process_key": process.key,
                        "law_key": law_candidate.metadata.get("law_key", law_key),
                        "law_name": law_candidate.name,
                        "law_type": law_candidate.law_type,
                        "window_id": law_candidate.metadata.get("window_id", process.window_id),
                        "law_fitness": law_candidate.law_fitness,
                        "core_fitness": law_candidate.core_fitness,
                        "evidence_penalty": law_candidate.evidence_penalty,
                        "consistency_penalty": law_candidate.consistency_penalty,
                        "range_penalty": law_candidate.range_penalty,
                        "missing_penalty": law_candidate.missing_penalty,
                        "shared_parameters": dict(law_candidate.shared_parameters),
                    }
                )
            apply_law_feedback(list(best_process.laws.values()),
                consistency_weight=self.config.joint_consistency_weight,
                range_weight=self.config.joint_range_weight,
                missing_weight=self.config.joint_missing_weight,
                evidence_weight=self.config.joint_evidence_weight)
            report.add_process(process.key, process_candidates)
            report.process_metrics.append(
                {
                    "generation": generation + 1,
                    "process_key": process.key,
                    "process_name": process.name,
                    "window_id": process.window_id,
                    "process_fitness": best_process.process_fitness,
                    "selective_coupling_status": best_process.metadata.get('selective_coupling_status'),
                    "selective_coupling_diagnostics": best_process.metadata.get('selective_coupling_diagnostics'),
                    "coupling_penalty": best_process.coupling_penalty,
                    "coupling_available": best_process.metadata.get("coupling_available", False),
                    "coupling_participant_counts": best_process.metadata.get("coupling_participant_counts", {}),
                    "constraint_penalty": best_process.metadata.get("constraint_penalty", 0.0),
                    "harmony_reference_window_id": best_process.metadata.get("harmony_reference_window_id"),
                    "within_window_harmony": best_process.metadata.get("within_window_harmony"),
                    "within_window_comparison_available": best_process.metadata.get("within_window_comparison_available"),
                    "shared_parameters": dict(best_process.shared_parameters),
                    "law_keys": list(best_process.laws),
                    "parameter_drift": best_process.metadata.get("parameter_drift"),
                    "structure_drift": best_process.metadata.get("structure_drift"),
                    "fitness_drift": best_process.metadata.get("fitness_drift"),
                    "equation_drift": best_process.metadata.get("equation_drift"),
                    "ecological_harmony_score": best_process.metadata.get("ecological_harmony_score"),
                    "stability_penalty": best_process.metadata.get("stability_penalty"),
                    "raw_process_fitness": best_process.metadata.get("raw_process_fitness"),
                    "harmony_adjusted_process_fitness": best_process.metadata.get("harmony_adjusted_process_fitness"),
                    "harmony_comparison_available": best_process.metadata.get("harmony_comparison_available"),
                }
            )
            harmony_score = best_process.metadata.get("ecological_harmony_score")
            equation_drift = best_process.metadata.get("equation_drift")
            report.ecology_log.append(f"  物理过程 {process.key}: {best_process.short()} | harmony={harmony_score:.3f}, drift={equation_drift if equation_drift is not None else 'n/a'}")
        return scored_any

    def _score_task_groups(
        self,
        report: EcosystemReport,
        adapter: ScenarioAdapter,
        prepared: dict[str, Any],
        tasks: list[DiscoveryTask],
        search_results: dict[str, TaskSearchResult],
        generation: int,
    ) -> None:
        groups = self._task_groups(adapter, prepared, tasks)
        if not groups:
            return
        tasks_by_name = {task.name: task for task in tasks}
        candidates_by_task = {task_name: result.candidates for task_name, result in search_results.items()}
        for group in groups:
            configured_group = replace(group, max_candidates_per_task=self.config.group_task_candidate_limit)
            candidates = score_task_group(
                configured_group,
                tasks_by_name,
                candidates_by_task,
                consistency_weight=self.config.joint_consistency_weight,
                range_weight=self.config.joint_range_weight,
                missing_weight=self.config.joint_missing_weight,
                limit=self.config.group_candidate_limit,
            )
            if not candidates:
                continue
            apply_group_feedback(candidates)
            report.add_group(configured_group.key, candidates)
            best = candidates[0]
            report.shared_parameters[configured_group.key] = {
                "group_name": configured_group.name,
                "window_id": configured_group.window_id,
                "parameters": dict(best.shared_parameters),
                "estimates": self._estimate_summary(best),
                "joint_fitness": best.joint_fitness,
                "consistency_penalty": best.consistency_penalty,
                "range_penalty": best.range_penalty,
                "missing_penalty": best.missing_penalty,
            }
            report.joint_metrics.append(
                {
                    "generation": generation + 1,
                    "group_name": configured_group.name,
                    "group_key": configured_group.key,
                    "window_id": configured_group.window_id,
                    "joint_fitness": best.joint_fitness,
                    "base_fitness": best.base_fitness,
                    "consistency_penalty": best.consistency_penalty,
                    "range_penalty": best.range_penalty,
                    "missing_penalty": best.missing_penalty,
                    "shared_parameters": dict(best.shared_parameters),
                }
            )
            report.ecology_log.append(f"  任务组 {configured_group.key}: {best.short()}")

    def _update_task_from_candidates(self, report: EcosystemReport, result: TaskSearchResult, generation: int) -> None:
        task = result.task
        population = self.populations.setdefault(task.population_key, CellPopulation(task.population_key))
        # 搜索器只产生候选公式；是否保留、老化或重置，由 CellPopulation 的可塑性规则决定。
        stats = population.update(result.candidates, self.config.niche_size, self.config.plasticity, task.window_id)
        previous = [
            candidate
            for candidate in report.task_candidates.get(task.name, [])
            if int(candidate.metadata.get("window_id", task.window_id)) == task.window_id
        ]
        if self.config.selective_coupling or self.config.select_process_structures_independently:
            # A previous-generation independent predictor must not silently
            # replace the selected process's accepted joint predictor.
            previous = []
        merged = self._merge_candidates(previous + result.candidates)
        report.add_task(task.name, merged[: self.config.top_k])
        if self.temporal_memory is not None and generation == self.config.generations - 1 and result.candidates:
            self.temporal_memory.remember(task, result.candidates[0])
        stats_dict = stats.to_dict()
        stats_dict.update({"generation": generation + 1, "window_id": task.window_id, "task_name": task.name})
        stats_dict.update(result.search_stats)
        report.add_plasticity_stats(task.population_key, stats_dict)
        if result.before_mse is not None or result.after_mse is not None:
            report.window_metrics.append(
                {
                    "generation": generation + 1,
                    "task_name": task.name,
                    "population_key": task.population_key,
                    "window_id": task.window_id,
                    "warm_start_mse": result.before_mse,
                    "after_search_mse": result.after_mse,
                    "recovery_gain": None if result.before_mse is None or result.after_mse is None else result.before_mse - result.after_mse,
                }
            )
        if merged:
            report.ecology_log.append(
                f"  {task.name}: born={stats['born']}, died={stats['died']}, replaced={stats['replaced']}, "
                f"mature={stats['mature']}, dormant={stats['dormant']}, alive={stats['alive']}, "
                f"budget={float(stats['replacement_budget']):.2f}, best={merged[0].short()}"
            )
        else:
            report.ecology_log.append(f"  {task.name}: 未形成稳定候选")

    def _merge_candidates(self, candidates: list[EquationCandidate]) -> list[EquationCandidate]:
        unique: dict[str, EquationCandidate] = {}
        for candidate in candidates:
            key = str(candidate.expr)
            old = unique.get(key)
            if old is None or self._is_better_candidate(candidate, old):
                unique[key] = candidate
        merged = list(unique.values())
        merged.sort(key=self._candidate_rank_key)
        return merged

    def _is_better_candidate(self, candidate: EquationCandidate, old: EquationCandidate) -> bool:
        return self._candidate_rank_key(candidate) < self._candidate_rank_key(old)

    def _candidate_rank_key(self, candidate: EquationCandidate) -> tuple[float, int, float]:
        fitness = float(candidate.metadata.get("law_fitness", candidate.metadata.get("joint_fitness", candidate.fitness)))
        return (-fitness, candidate.complexity, candidate.mse)

    def _estimate_summary(self, group_candidate: GroupCandidate) -> dict[str, list[dict[str, Any]]]:
        return {
            name: [
                {
                    "parameter": estimate.parameter,
                    "task_name": estimate.task_name,
                    "value": estimate.value,
                    "candidate_expr": estimate.candidate_expr,
                    "weight": estimate.weight,
                    "role": estimate.role,
                }
                for estimate in estimates
            ]
            for name, estimates in group_candidate.estimates.items()
        }

    def _try_revive_dormant(self, tasks: list[DiscoveryTask]) -> None:
        """Attempt to revive dormant cells that match current task data."""
        if self.config.plasticity is None or not self.config.plasticity.dormancy_enabled:
            return
        for task in tasks:
            population = self.populations.get(task.population_key)
            if population is None or not population.graveyard:
                continue
            population.try_revive(task, self.config.plasticity, max_revive=2)
