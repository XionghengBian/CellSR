from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np


class CandidateLike(Protocol):
    mse: float
    complexity: int
    metadata: dict


class Constraint:
    name: str

    def penalty(self, candidate: CandidateLike) -> float:
        return 0.0


@dataclass
class ComplexityConstraint(Constraint):
    max_complexity: int
    name: str = "complexity"

    def penalty(self, candidate: CandidateLike) -> float:
        return max(0.0, float(candidate.complexity - self.max_complexity))


@dataclass
class ParameterRangeConstraint(Constraint):
    parameter: str
    lower: float | None = None
    upper: float | None = None
    name: str = "parameter_range"

    def penalty(self, candidate: CandidateLike) -> float:
        value = candidate.metadata.get(self.parameter)
        if value is None or not np.isfinite(value):
            return 1.0
        penalty = 0.0
        if self.lower is not None and value < self.lower:
            penalty += self.lower - value
        if self.upper is not None and value > self.upper:
            penalty += value - self.upper
        return float(penalty)


@dataclass
class FinitePredictionConstraint(Constraint):
    name: str = "finite_prediction"

    def penalty(self, candidate: CandidateLike) -> float:
        return 0.0 if np.isfinite(candidate.mse) else 1e6


@dataclass
class FeatureActivityConstraint(Constraint):
    min_activity: float = 1e-8
    penalty_value: float = 1.0
    name: str = "feature_activity"

    def penalty(self, candidate: CandidateLike) -> float:
        activity = float(candidate.metadata.get("feature_activity", 0.0))
        return 0.0 if activity >= self.min_activity else self.penalty_value


def constraint_penalty(candidate: CandidateLike, constraints: Iterable[Constraint] | None) -> float:
    if not constraints:
        return 0.0
    return float(sum(constraint.penalty(candidate) for constraint in constraints))


def fitness_from_scores(
    mse: float,
    complexity: int,
    constraint_penalty: float = 0.0,
    complexity_weight: float = 0.05,
    novelty_bonus: float = 0.0,
) -> float:
    return float(-np.log(float(mse) + 1e-12) - complexity_weight * complexity - constraint_penalty + novelty_bonus)
