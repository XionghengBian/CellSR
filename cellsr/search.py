from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Iterable

import numpy as np
import sympy as sp

from .constraints import constraint_penalty, fitness_from_scores
from .expression import (
    OPERATORS,
    ExpressionGenome,
    ExpressionNode,
    crossover_expression,
    mutate_expression,
    random_expression,
)
from .tasks import DiscoveryTask, OPERATOR_PROFILES


@dataclass
class EquationCandidate:
    task_name: str
    genome: ExpressionGenome
    mse: float
    complexity: int
    fitness: float
    coefficients: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def expr(self) -> sp.Expr:
        """Sympy expression.  Triggers simplify on first call if needed."""
        if self.coefficients is None:
            return self.genome.to_sympy()
        fe = self.metadata.get("fitted_expr")
        basis = self.metadata.get("fitted_basis")
        if basis is not None:
            if not self.metadata.get("exact_expr_cached"):
                fe = sum((sp.Float(float(coef)) * node.to_sympy()
                          for coef, node in zip(self.coefficients, basis)
                          if abs(float(coef)) >= 1e-8), sp.Integer(0))
                self.metadata["fitted_expr"] = fe
                self.metadata["exact_expr_cached"] = True
            return self.metadata["fitted_expr"]
        if fe is None:
            return self.genome.to_sympy()
        if isinstance(fe, str):
            # Lazily convert raw string to sympy (only when .expr is accessed)
            try:
                sympy_expr = sp.sympify(fe, locals={name: op.sympy_func for name, op in OPERATORS.items()})
                self.metadata["fitted_expr"] = sympy_expr   # cache result
                return sympy_expr
            except Exception:
                return self.genome.to_sympy()
        return fe  # already a sympy Expr

    @property
    def expr_str(self) -> str:
        """Fast string representation, no sympy.  Use inside search loops."""
        fe = self.metadata.get("fitted_expr")
        if isinstance(fe, str):
            return fe
        if fe is not None:
            return str(fe)
        return self.genome.raw_str()

    def short(self) -> str:
        return f"{self.expr_str[:60]} | mse={self.mse:.4g}, complexity={self.complexity}, fitness={self.fitness:.3f}"

    def predict(self, data: dict[str, np.ndarray]) -> np.ndarray:
        """Evaluate the fitted model using the same protected operators as training."""
        basis = self.metadata.get("fitted_basis")
        if self.coefficients is not None and basis is not None:
            matrix = np.column_stack([node.evaluate(data) for node in basis])
            return np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6) @ self.coefficients
        if self.coefficients is None:
            return self.genome.evaluate(data)
        symbols = [sp.Symbol(name) for name in data]
        output = sp.lambdify(symbols, self.expr, "numpy")(*data.values())
        return np.broadcast_to(np.asarray(output, dtype=float), (len(next(iter(data.values()))),))


@dataclass
class SearchSeed:
    genome: ExpressionGenome
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchIndividual:
    genome: ExpressionGenome
    metadata: dict = field(default_factory=dict)


@dataclass
class SymbolicSearchConfig:
    max_depth: int = 3
    population_size: int = 120
    generations: int = 4
    mutation_rate: float = 0.45
    crossover_rate: float = 0.25
    elite_size: int = 12
    top_k: int = 8
    constant_range: tuple[float, float] = (-5.0, 5.0)
    random_seed: int = 42
    include_linear_basis: bool = True
    include_pairwise_basis: bool = True
    diversity_injection_rate: float = 0.1
    min_random_injections: int = 1
    max_warm_start_fraction: float = 0.7
    track_feature_activity: bool = True
    constraint_penalty_weight: float = 1.0
    max_evaluations: int | None = None


class SymbolicSearcher:
    # 搜索器负责“产生候选公式”，不保存长期状态；长期状态在 CellPopulation 中。
    def __init__(self, config: SymbolicSearchConfig | None = None):
        self.config = config or SymbolicSearchConfig()
        self.rng = random.Random(self.config.random_seed)
        self.last_stats: dict = {}

    def fit(self, task: DiscoveryTask, seeds: list[SearchSeed] | None = None) -> list[EquationCandidate]:
        if self.config.max_evaluations is not None and self.config.max_evaluations < 1:
            raise ValueError('max_evaluations must be positive')
        data = task.clean_data()
        if data.empty:
            return []
        variables = task.metadata.get('evolution_variables',task.input_columns)
        if not variables or not set(variables).issubset(task.input_columns):
            raise ValueError('evolution_variables must be a nonempty subset of observed inputs')
        x = {column: data[column].to_numpy(dtype=float) for column in task.input_columns}
        y = data[task.target_column].to_numpy(dtype=float)
        operators = OPERATOR_PROFILES.get(task.operator_profile, OPERATOR_PROFILES["polynomial_simple"])

        # 初始种群 = 历史 warm-start + 固定基础表达式 + 随机表达式。
        population = self._initial_population(variables, operators, seeds)
        hall: list[EquationCandidate] = []
        injected: list[EquationCandidate] = []
        origins: dict[str, int] = {}
        for step in range(self.config.generations):
            if self.config.max_evaluations is not None:
                remaining=self.config.max_evaluations-sum(origins.values())
                if remaining<=0:break
                population=population[:remaining]
            for individual in population:
                origin = individual.metadata.get("origin", "unknown")
                origins[origin] = origins.get(origin, 0) + 1
            evaluated = [self._evaluate(task, individual, x, y) for individual in population]
            evaluated = [candidate for candidate in evaluated if np.isfinite(candidate.mse)]
            # random_injection 保证每代都有新结构，避免长期 warm-start 后只在旧公式附近搜索。
            injected.extend(candidate for candidate in evaluated if candidate.metadata.get("origin") == "random_injection")
            hall = self._pareto(hall + evaluated, self.config.top_k * 3)
            # Never create an unevaluated final offspring population.
            if step == self.config.generations - 1 or not evaluated or (self.config.max_evaluations is not None and sum(origins.values())>=self.config.max_evaluations):
                break
            elites = evaluated[:]
            elites.sort(key=lambda item: (-item.fitness, item.complexity))
            injection_count = min(self.config.population_size, max(
                self.config.min_random_injections,
                int(self.config.population_size * self.config.diversity_injection_rate)))
            elite_count = min(max(2, self.config.elite_size),
                              max(1, (self.config.population_size - injection_count) // 2))
            elites = elites[:elite_count]
            next_population = [SearchIndividual(candidate.genome.copy(), self._child_metadata(candidate, "elite")) for candidate in elites]

            injection_count = max(
                self.config.min_random_injections,
                int(self.config.population_size * self.config.diversity_injection_rate),
            )
            injection_count = min(injection_count, self.config.population_size)
            while len(next_population) < self.config.population_size - injection_count:
                roll = self.rng.random()
                if roll < self.config.crossover_rate and len(elites) >= 2:
                    left, right = self.rng.sample(elites, 2)
                    child_root = crossover_expression(left.genome.root, right.genome.root, self.rng)
                    metadata = self._child_metadata(left, "crossover")
                    next_population.append(SearchIndividual(ExpressionGenome(child_root, left.genome.lineage + ("crossover",)), metadata))
                elif roll < self.config.crossover_rate + self.config.mutation_rate and elites:
                    parent = self.rng.choice(elites)
                    child_root = mutate_expression(
                        parent.genome.root,
                        variables,
                        operators,
                        self.config.max_depth,
                        self.config.constant_range,
                        self.rng,
                    )
                    metadata = self._child_metadata(parent, "mutate")
                    next_population.append(SearchIndividual(ExpressionGenome(child_root, parent.genome.lineage + ("mutate",)), metadata))
                else:
                    next_population.append(self._random_individual(variables, operators, "random"))
            while len(next_population) < self.config.population_size:
                next_population.append(self._random_individual(variables, operators, "random_injection"))
            population = next_population
        result = self._pareto(hall, self.config.top_k)
        if injected and not any(candidate.metadata.get("origin") == "random_injection" for candidate in result):
            injected_best = min(injected, key=lambda candidate: candidate.mse)
            if len(result) >= self.config.top_k:
                result = result[: self.config.top_k - 1] + [injected_best]
            else:
                result.append(injected_best)
        self.last_stats = {"evaluations": sum(origins.values()), "evaluated_origins": origins}
        return result

    def evaluate_seeds(self, task: DiscoveryTask, seeds: list[SearchSeed]) -> list[EquationCandidate]:
        data = task.clean_data()
        if data.empty or not seeds:
            return []
        x = {column: data[column].to_numpy(dtype=float) for column in task.input_columns}
        y = data[task.target_column].to_numpy(dtype=float)
        return [self._evaluate(task, SearchIndividual(seed.genome.copy(), dict(seed.metadata)), x, y) for seed in seeds]

    def _initial_population(
        self,
        variables: list[str],
        operators: list[str],
        seeds: list[SearchSeed] | None = None,
    ) -> list[SearchIndividual]:
        injection_count = max(
            self.config.min_random_injections,
            int(self.config.population_size * self.config.diversity_injection_rate),
        )
        injection_count = min(injection_count, self.config.population_size)
        regular_size = self.config.population_size - injection_count
        individuals: list[SearchIndividual] = []
        if seeds:
            max_warm = min(int(self.config.population_size * self.config.max_warm_start_fraction), regular_size)
            for seed in seeds[:max_warm]:
                metadata = dict(seed.metadata)
                metadata.setdefault("origin", "warm_start")
                individuals.append(SearchIndividual(seed.genome.copy(), metadata))

        roots: list[ExpressionNode] = [ExpressionNode.constant(0.0), ExpressionNode.constant(1.0), ExpressionNode.constant(-1.0)]
        for variable in variables:
            node = ExpressionNode.variable(variable)
            roots.append(node)
            roots.append(ExpressionNode.op("square", [node.copy()]))
        for index, left in enumerate(variables):
            for right in variables[index:]:
                roots.append(ExpressionNode.op("mul", [ExpressionNode.variable(left), ExpressionNode.variable(right)]))
        for root in roots:
            if len(individuals) >= regular_size:
                break
            individuals.append(SearchIndividual(ExpressionGenome(root, ("seed",)), {"origin": "seed"}))
        while len(individuals) < regular_size:
            individuals.append(self._random_individual(variables, operators, "random"))
        while len(individuals) < self.config.population_size:
            individuals.append(self._random_individual(variables, operators, "random_injection"))
        return individuals[: self.config.population_size]

    def _random_individual(self, variables: list[str], operators: list[str], origin: str) -> SearchIndividual:
        return SearchIndividual(
            ExpressionGenome(
                random_expression(variables, operators, self.config.max_depth, self.config.constant_range, self.rng),
                (origin,),
            ),
            {"origin": origin},
        )

    def _evaluate(self, task: DiscoveryTask, individual: SearchIndividual, x: dict[str, np.ndarray], y: np.ndarray) -> EquationCandidate:
        try:
            genome_output = individual.genome.evaluate(x)
            basis, genome_basis_index = self._basis_outputs(individual.genome, x, genome_output)
            # 先把表达式当成一个特征，再和常数/线性/二次基一起做最小二乘拟合。
            fitted, coefficients, fitted_expr = self._fit_linear_combination(individual.genome, basis, y)
            residual = fitted - y
            mse = float(np.mean(residual * residual))
            complexity = individual.genome.complexity() + int(np.count_nonzero(np.abs(coefficients) > 1e-8))
            feature_activity = float(np.std(genome_output))
            metadata = dict(task.metadata)
            metadata.update(individual.metadata)
            # 这些 metadata 会被种群层用来计算 utility、判断 dormant、追踪来源细胞。
            metadata.update(
                {
                    "fitted_expr": fitted_expr,          # raw string, fast
                    "fitted_basis": [node.copy() for node, _ in basis],
                    "feature_activity": feature_activity,
                    "feature_variance": float(np.var(genome_output)),
                    "genome_coefficient": float(coefficients[genome_basis_index]) if genome_basis_index is not None and len(coefficients) else 0.0,
                    "current_mse": mse,
                    "genome_signature": individual.genome.raw_str(),  # was: str(to_sympy())
                    "window_id": task.window_id,
                    "input_columns": list(task.input_columns),
                }
            )
            candidate = EquationCandidate(task.name, individual.genome, mse, complexity, 0.0, coefficients, metadata)
            penalty = constraint_penalty(candidate, task.constraints) * self.config.constraint_penalty_weight
            candidate.metadata["constraint_penalty"] = penalty
            candidate.fitness = fitness_from_scores(mse, complexity, constraint_penalty=penalty)
            return candidate
        except Exception:
            return EquationCandidate(task.name, individual.genome, float("inf"), 10**6, -float("inf"), metadata=dict(individual.metadata))

    def _basis_outputs(
        self,
        genome: ExpressionGenome,
        x: dict[str, np.ndarray],
        genome_output: np.ndarray,
    ) -> tuple[list[tuple[ExpressionNode, np.ndarray]], int | None]:
        outputs: list[tuple[ExpressionNode, np.ndarray]] = [(ExpressionNode.constant(1.0), np.ones(len(next(iter(x.values())))))]
        signature_indexes = {str(outputs[0][0].to_sympy()): 0}
        variables = list(x.keys())
        if self.config.include_linear_basis:
            for variable in variables:
                node = ExpressionNode.variable(variable)
                signature = str(node.to_sympy())
                if signature not in signature_indexes:
                    signature_indexes[signature] = len(outputs)
                    outputs.append((node, node.evaluate(x)))
            if self.config.include_pairwise_basis:
                for index, left in enumerate(variables):
                    for right in variables[index:]:
                        if left == right:
                            node = ExpressionNode.op("square", [ExpressionNode.variable(left)])
                        else:
                            node = ExpressionNode.op("mul", [ExpressionNode.variable(left), ExpressionNode.variable(right)])
                        signature = str(node.to_sympy())
                        if signature not in signature_indexes:
                            signature_indexes[signature] = len(outputs)
                            outputs.append((node, node.evaluate(x)))
        genome_signature = str(genome.root.to_sympy())
        genome_basis_index: int | None = signature_indexes.get(genome_signature)
        if genome_basis_index is None:
            genome_basis_index = len(outputs)
            signature_indexes[genome_signature] = genome_basis_index
            outputs.append((genome.root, genome_output))
        return outputs, genome_basis_index

    def _fit_linear_combination(
        self,
        genome: ExpressionGenome,
        basis: list[tuple[ExpressionNode, np.ndarray]],
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        matrix = np.column_stack([values for _, values in basis])
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)
        coefficients, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        fitted = matrix @ coefficients
        # Build a fast raw-string representation (no sympy.simplify).
        # Full sympy simplification is deferred to final output / display.
        parts = []
        for coef, (node, _) in zip(coefficients, basis):
            if abs(float(coef)) < 1e-8:
                continue
            parts.append(f"{float(coef):.6g}*{node.raw_str()}")
        fitted_expr_str = " + ".join(parts) if parts else "0"
        return fitted, coefficients, fitted_expr_str

    def _pareto(self, candidates: Iterable[EquationCandidate], limit: int) -> list[EquationCandidate]:
        unique: dict[str, EquationCandidate] = {}
        for candidate in candidates:
            if not np.isfinite(candidate.mse):
                continue
            # Use raw_str for dedup key: fast, no sympy, structurally unique
            key = candidate.genome.raw_str()
            current = unique.get(key)
            if current is None or candidate.mse < current.mse:
                unique[key] = candidate
        items = list(unique.values())
        front: list[EquationCandidate] = []
        for candidate in items:
            dominated = False
            for other in items:
                if other is candidate:
                    continue
                if other.mse <= candidate.mse and other.complexity <= candidate.complexity:
                    if other.mse < candidate.mse or other.complexity < candidate.complexity:
                        dominated = True
                        break
            if not dominated:
                front.append(candidate)
        best_mse = min((item.mse for item in front), default=float("inf"))
        front.sort(key=lambda item: (0 if item.mse <= best_mse * 1.05 + 1e-10 else 1, item.complexity, item.mse, -float(item.metadata.get("feature_activity", 0.0))))
        if len(front) < limit:
            front_keys = {c.genome.raw_str() for c in front}
            extras = sorted(items, key=lambda item: (0 if item.mse <= best_mse * 1.05 + 1e-10 else 1, item.complexity, item.mse, -float(item.metadata.get("feature_activity", 0.0))))
            for extra in extras:
                key = extra.genome.raw_str()
                if key not in front_keys:
                    front.append(extra)
                    front_keys.add(key)
                if len(front) >= limit:
                    break
        return front[:limit]

    def _child_metadata(self, candidate: EquationCandidate, origin: str) -> dict:
        metadata = {"origin": origin}
        if origin == "elite" and "source_cell_id" in candidate.metadata:
            metadata["source_cell_id"] = candidate.metadata["source_cell_id"]
        elif "source_cell_id" in candidate.metadata:
            metadata["parent_cell_id"] = candidate.metadata["source_cell_id"]
        return metadata
