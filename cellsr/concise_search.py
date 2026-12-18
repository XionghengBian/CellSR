"""
ConciseSearcher: Symbolic regression focused on discovering simple, interpretable laws.

Key differences from SymbolicSearcher:
  - Evaluates expressions DIRECTLY (no polynomial wrapper)
  - Optimizes constants via L-BFGS-B
  - Strong complexity penalty (weight=0.8 vs 0.05)
  - Hard complexity cap (12 vs 40)
  - Pareto front survival (complexity vs MSE)
  - Shrink/hoist mutations for simplification
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .constraints import fitness_from_scores
from .expression import (
    ExpressionGenome,
    ExpressionNode,
    constant_perturbation,
    crossover_expression,
    depth_limited_crossover,
    hoist_mutation,
    mutate_expression,
    random_expression,
    shrink_mutation,
    tree_depth,
)
from .search import EquationCandidate
from .tasks import DiscoveryTask, OPERATOR_PROFILES


@dataclass
class ConciseSearchConfig:
    max_depth: int = 4
    population_size: int = 80
    generations: int = 40
    elite_size: int = 10
    top_k: int = 12
    constant_range: tuple[float, float] = (-5.0, 5.0)
    seed: int = 42
    complexity_weight: float = 0.8
    max_complexity: int = 12
    shrink_rate: float = 0.12
    hoist_rate: float = 0.10
    constant_perturb_rate: float = 0.20
    crossover_rate: float = 0.20
    subtree_mutation_rate: float = 0.18
    diversity_rate: float = 0.20
    optimize_constants: bool = True
    constant_opt_maxiter: int = 40
    optimize_top_n: int = 20


def optimize_constants(
    root: ExpressionNode,
    x: dict[str, np.ndarray],
    y: np.ndarray,
    maxiter: int = 40,
) -> tuple[ExpressionNode, float]:
    """Optimize all constant nodes in-place via L-BFGS-B to minimize MSE."""
    root = root.copy()
    consts: list[ExpressionNode] = []

    def _collect(node: ExpressionNode) -> None:
        if node.kind == "const":
            consts.append(node)
        for child in node.children:
            _collect(child)

    _collect(root)
    if not consts:
        try:
            pred = root.evaluate(x)
            mse = float(np.mean((pred - y) ** 2))
        except Exception:
            mse = 1e12
        return root, mse

    x0 = np.array([float(c.value) for c in consts], dtype=float)

    # Scale-aware optimization: try multiple initial scales
    y_scale = float(np.std(y)) + 1e-12

    def loss(params: np.ndarray) -> float:
        for i, c in enumerate(consts):
            c.value = float(params[i])
        try:
            pred = root.evaluate(x)
            pred = np.asarray(pred, dtype=float)
            if not np.isfinite(pred).all():
                return 1e12
            return float(np.mean((pred - y) ** 2))
        except Exception:
            return 1e12

    # Try original x0 first
    best_mse = loss(x0)
    best_params = x0.copy()

    # Also try scaled versions if constants are all small
    if np.all(np.abs(x0) < 10):
        for scale in [y_scale, y_scale * 0.1, y_scale * 10]:
            x0_scaled = x0 * scale
            try:
                result = minimize(loss, x0_scaled, method="L-BFGS-B",
                                  options={"maxiter": maxiter, "ftol": 1e-12})
                if np.isfinite(result.fun) and result.fun < best_mse:
                    best_mse = float(result.fun)
                    best_params = result.x.copy()
            except Exception:
                pass

    # Standard optimization from original x0
    try:
        result = minimize(loss, x0, method="L-BFGS-B",
                          options={"maxiter": maxiter, "ftol": 1e-12})
        if np.isfinite(result.fun) and result.fun < best_mse:
            best_mse = float(result.fun)
            best_params = result.x.copy()
    except Exception:
        pass

    for i, c in enumerate(consts):
        c.value = float(best_params[i])
    return root, best_mse


class ConciseSearcher:
    def __init__(self, config: ConciseSearchConfig | None = None):
        self.config = config or ConciseSearchConfig()
        self.rng = random.Random(self.config.seed)

    def fit(self, task: DiscoveryTask, seeds: list[Any] | None = None) -> list[EquationCandidate]:
        data = task.clean_data()
        if data.empty:
            return []

        variables = task.input_columns
        x = {col: data[col].to_numpy(dtype=float) for col in variables}
        y = data[task.target_column].to_numpy(dtype=float)

        profile = task.operator_profile
        operators = OPERATOR_PROFILES.get(profile, OPERATOR_PROFILES["polynomial_simple"])

        cfg = self.config
        hall: dict[int, EquationCandidate] = {}

        # Initialize population
        population = self._init_population(variables, operators, seeds)

        for gen in range(cfg.generations):
            # Evaluate all
            evaluated: list[EquationCandidate] = []
            for genome in population:
                cand = self._evaluate(task.name, genome, x, y)
                if cand is not None:
                    evaluated.append(cand)

            if not evaluated:
                population = self._random_pop(variables, operators)
                continue

            # Optimize constants: on first generation optimize ALL, thereafter top-N
            if cfg.optimize_constants:
                evaluated.sort(key=lambda c: c.mse)
                opt_count = len(evaluated) if gen == 0 else cfg.optimize_top_n
                for cand in evaluated[: opt_count]:
                    opt_root, opt_mse = optimize_constants(
                        cand.genome.root, x, y, cfg.constant_opt_maxiter
                    )
                    if opt_mse < cand.mse:
                        cand.genome = ExpressionGenome(opt_root, cand.genome.lineage)
                        cand.mse = opt_mse
                        cand.complexity = opt_root.complexity()
                        cand.fitness = fitness_from_scores(
                            opt_mse, cand.complexity,
                            complexity_weight=cfg.complexity_weight,
                        )

            # Update hall of fame (Pareto by complexity)
            for cand in evaluated:
                c = cand.complexity
                if c > cfg.max_complexity:
                    continue
                existing = hall.get(c)
                if existing is None or cand.mse < existing.mse:
                    hall[c] = cand

            # Selection pool = evaluated + hall
            pool = evaluated + list(hall.values())
            pool.sort(key=lambda c: (-c.fitness, c.complexity))
            elites = pool[: cfg.elite_size]

            # Breed next generation
            next_pop: list[ExpressionGenome] = [e.genome.copy() for e in elites]
            while len(next_pop) < cfg.population_size:
                roll = self.rng.random()
                if roll < cfg.shrink_rate:
                    parent = self.rng.choice(elites).genome
                    new_root = shrink_mutation(parent.root.copy(), x, y, self.rng)
                elif roll < cfg.shrink_rate + cfg.hoist_rate:
                    parent = self.rng.choice(elites).genome
                    new_root = hoist_mutation(parent.root.copy(), self.rng)
                elif roll < cfg.shrink_rate + cfg.hoist_rate + cfg.constant_perturb_rate:
                    parent = self.rng.choice(elites).genome
                    new_root = constant_perturbation(parent.root.copy(), self.rng)
                elif roll < cfg.shrink_rate + cfg.hoist_rate + cfg.constant_perturb_rate + cfg.crossover_rate:
                    p1 = self.rng.choice(elites).genome
                    p2 = self.rng.choice(elites).genome
                    new_root = depth_limited_crossover(
                        p1.root.copy(), p2.root, cfg.max_depth, self.rng
                    )
                elif roll < 1.0 - cfg.diversity_rate:
                    parent = self.rng.choice(elites).genome
                    new_root = mutate_expression(
                        parent.root.copy(), variables, operators,
                        cfg.max_depth, cfg.constant_range, self.rng,
                    )
                else:
                    new_root = random_expression(
                        variables, operators, cfg.max_depth,
                        cfg.constant_range, self.rng,
                    )
                next_pop.append(ExpressionGenome(new_root, ("concise",)))

            population = next_pop

        # Return Pareto front
        return self._pareto_front(list(hall.values()))

    def _evaluate(
        self,
        task_name: str,
        genome: ExpressionGenome,
        x: dict[str, np.ndarray],
        y: np.ndarray,
    ) -> EquationCandidate | None:
        complexity = genome.complexity()
        if complexity > self.config.max_complexity:
            return None
        try:
            pred = genome.evaluate(x)
            pred = np.asarray(pred, dtype=float)
            if not np.isfinite(pred).all():
                return None
            mse = float(np.mean((pred - y) ** 2))
            if not np.isfinite(mse):
                return None
        except Exception:
            return None

        fitness = fitness_from_scores(
            mse, complexity, complexity_weight=self.config.complexity_weight
        )
        return EquationCandidate(
            task_name=task_name,
            genome=genome,
            mse=mse,
            complexity=complexity,
            fitness=fitness,
            coefficients=None,
            metadata={
                "fitted_expr": genome.raw_str(),
                "feature_activity": float(np.std(pred)),
                "genome_coefficient": 1.0,
                "genome_signature": genome.raw_str(),
            },
        )

    def _pareto_front(self, candidates: list[EquationCandidate]) -> list[EquationCandidate]:
        if not candidates:
            return []
        sorted_by_c = sorted(candidates, key=lambda c: c.complexity)
        front: list[EquationCandidate] = []
        best_mse = float("inf")
        for cand in sorted_by_c:
            if cand.mse < best_mse:
                front.append(cand)
                best_mse = cand.mse
        return front

    def _init_population(
        self,
        variables: list[str],
        operators: list[str],
        seeds: list[Any] | None,
    ) -> list[ExpressionGenome]:
        pop: list[ExpressionGenome] = []
        cfg = self.config
        # Seed with common physical templates: c*x, c*x^2, c*sqrt(x), c/x, c*x*y
        for var in variables:
            # c*x (linear)
            pop.append(ExpressionGenome(
                ExpressionNode.op("mul", [ExpressionNode.constant(1.0), ExpressionNode.variable(var)])
            ))
            # x alone
            pop.append(ExpressionGenome(ExpressionNode.variable(var)))
            # c*x^2
            pop.append(ExpressionGenome(
                ExpressionNode.op("mul", [ExpressionNode.constant(1.0),
                                          ExpressionNode.op("square", [ExpressionNode.variable(var)])])
            ))
            if "sqrt_abs" in operators:
                # c*sqrt(x)
                pop.append(ExpressionGenome(
                    ExpressionNode.op("mul", [ExpressionNode.constant(1.0),
                                              ExpressionNode.op("sqrt_abs", [ExpressionNode.variable(var)])])
                ))
                # c * x * sqrt(x) = c * x^1.5
                pop.append(ExpressionGenome(
                    ExpressionNode.op("mul", [
                        ExpressionNode.op("sqrt_abs", [ExpressionNode.variable(var)]),
                        ExpressionNode.variable(var),
                    ])
                ))
            if "div" in operators:
                # c/x
                pop.append(ExpressionGenome(
                    ExpressionNode.op("div", [ExpressionNode.constant(1.0), ExpressionNode.variable(var)])
                ))
            if "exp" in operators and "log_abs" in operators:
                # exp(c * log(x)) = x^c (power law template!)
                pop.append(ExpressionGenome(
                    ExpressionNode.op("exp", [
                        ExpressionNode.op("mul", [
                            ExpressionNode.constant(0.5),
                            ExpressionNode.op("log_abs", [ExpressionNode.variable(var)]),
                        ])
                    ])
                ))
                # c * exp(c2 * log(x)) = c * x^c2 (scaled power law)
                pop.append(ExpressionGenome(
                    ExpressionNode.op("mul", [
                        ExpressionNode.constant(1.0),
                        ExpressionNode.op("exp", [
                            ExpressionNode.op("mul", [
                                ExpressionNode.constant(0.5),
                                ExpressionNode.op("log_abs", [ExpressionNode.variable(var)]),
                            ])
                        ]),
                    ])
                ))
        # x*y products for multi-variable
        if len(variables) >= 2:
            for i in range(min(len(variables), 3)):
                for j in range(i + 1, min(len(variables), 3)):
                    pop.append(ExpressionGenome(
                        ExpressionNode.op("mul", [
                            ExpressionNode.variable(variables[i]),
                            ExpressionNode.variable(variables[j]),
                        ])
                    ))
        # Fill rest with random
        while len(pop) < cfg.population_size:
            root = random_expression(
                variables, operators, cfg.max_depth,
                cfg.constant_range, self.rng,
            )
            pop.append(ExpressionGenome(root, ("random",)))
        return pop[: cfg.population_size]

    def _random_pop(self, variables: list[str], operators: list[str]) -> list[ExpressionGenome]:
        return [
            ExpressionGenome(
                random_expression(variables, operators, self.config.max_depth,
                                  self.config.constant_range, self.rng)
            )
            for _ in range(self.config.population_size)
        ]
