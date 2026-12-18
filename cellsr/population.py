from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np

from .expression import ExpressionGenome
from .search import EquationCandidate, SearchSeed


_id_counter = itertools.count(1)


@dataclass
class DormantCell:
    """A cell that died but retains memory for potential revival."""
    genome: ExpressionGenome
    last_fitness: float
    last_mse: float
    death_age: int
    death_window_id: int
    cause: str  # "low_energy", "high_complexity", "replaced"
    niche_signature: str  # expression structure when alive
    dormant_since: int = 0  # generations in graveyard

    def make_seed(self) -> SearchSeed:
        return SearchSeed(
            self.genome.copy(),
            {"origin": "revival", "dormant_generations": self.dormant_since},
        )


@dataclass
class SymbolicPlasticityConfig:
    # 可塑性参数来自 loss-of-plasticity 思想：成熟后才允许低效特征被小比例替换。
    enabled: bool = True
    decay_rate: float = 0.99
    replacement_rate: float = 0.02
    maturity_threshold: int = 5
    elite_protection: int = 2
    max_reset_fraction: float = 0.2
    initial_energy: float = 1.0
    dormant_activity_threshold: float = 1e-8
    reset_mode: str = "random_rebirth"
    # Dormancy (death-with-memory)
    dormancy_enabled: bool = True
    graveyard_max_size: int = 20
    graveyard_max_age: int = 50          # max generations in graveyard before true death
    revival_r2_threshold: float = 0.5    # min R² on new data to revive


@dataclass
class PlasticityStats:
    born: int = 0
    died: int = 0
    replaced: int = 0
    mature: int = 0
    dormant: int = 0
    alive: int = 0
    revived: int = 0
    graveyard_size: int = 0
    replacement_budget: float = 0.0
    best_mse: float | None = None
    operator_entropy: float = 0.0

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "born": self.born,
            "died": self.died,
            "replaced": self.replaced,
            "mature": self.mature,
            "dormant": self.dormant,
            "alive": self.alive,
            "revived": self.revived,
            "graveyard_size": self.graveyard_size,
            "replacement_budget": self.replacement_budget,
            "best_mse": self.best_mse,
            "operator_entropy": self.operator_entropy,
        }

    def __getitem__(self, key: str) -> float | int | None:
        return self.to_dict()[key]

    def get(self, key: str, default: float | int | None = None) -> float | int | None:
        return self.to_dict().get(key, default)


@dataclass
class SymbolicCell:
    candidate: EquationCandidate
    age: int = 0
    energy: float = 1.0
    id: int = field(default_factory=lambda: next(_id_counter))
    lineage: tuple[int, ...] = field(default_factory=tuple)
    utility_ema: float = 0.0
    bias_corrected_utility: float = 0.0
    activity_ema: float = 0.0
    utility_steps: int = 0
    last_mse: float = math.inf
    last_fitness: float = -math.inf
    last_window_id: int = 0
    reset_count: int = 0
    origin: str = "seed"

    @classmethod
    def from_candidate(cls, candidate: EquationCandidate, config: SymbolicPlasticityConfig | None = None) -> SymbolicCell:
        plasticity = config or SymbolicPlasticityConfig()
        cell = cls(
            candidate=candidate,
            energy=plasticity.initial_energy,
            origin=str(candidate.metadata.get("origin", "candidate")),
            last_window_id=int(candidate.metadata.get("window_id", 0)),
        )
        cell._attach_identity()
        cell.update_utility(candidate, plasticity)
        return cell

    def _attach_identity(self) -> None:
        self.candidate.metadata["source_cell_id"] = self.id
        self.candidate.metadata["cell_age"] = self.age
        self.candidate.metadata["cell_reset_count"] = self.reset_count
        self.candidate.metadata["cell_utility"] = self.bias_corrected_utility

    def absorb_score(self) -> None:
        self.energy += self.candidate.fitness - 0.1 * self.age
        self.age += 1
        self._attach_identity()

    def update_utility(self, candidate: EquationCandidate, config: SymbolicPlasticityConfig) -> None:
        self.candidate = candidate
        coefficient = abs(float(candidate.metadata.get("genome_coefficient", 0.0)))
        activity = abs(float(candidate.metadata.get("feature_activity", 0.0)))
        # utility 越高表示“这个表达式特征既活跃，又真的被最终公式使用”。
        raw_utility = coefficient * activity / max(1.0, float(candidate.complexity + 1))
        decay = min(max(config.decay_rate, 0.0), 0.999999)
        self.utility_ema = decay * self.utility_ema + (1.0 - decay) * raw_utility
        self.activity_ema = decay * self.activity_ema + (1.0 - decay) * activity
        self.utility_steps += 1
        correction = 1.0 - decay**self.utility_steps
        self.bias_corrected_utility = self.utility_ema / correction if correction > 0.0 else self.utility_ema
        self.last_mse = float(candidate.mse)
        self.last_fitness = float(candidate.fitness)
        self.last_window_id = int(candidate.metadata.get("window_id", self.last_window_id))
        self.origin = str(candidate.metadata.get("origin", self.origin))
        self.energy += candidate.fitness
        self.age += 1
        self._attach_identity()

    def is_mature(self, config: SymbolicPlasticityConfig) -> bool:
        return self.age >= config.maturity_threshold

    def is_dormant(self, config: SymbolicPlasticityConfig) -> bool:
        activity = max(self.activity_ema, float(self.candidate.metadata.get("feature_activity", 0.0)))
        return activity < config.dormant_activity_threshold

    def reset_from_candidate(self, candidate: EquationCandidate, config: SymbolicPlasticityConfig, window_id: int | None = None) -> None:
        self.candidate = candidate
        self.age = 0
        self.energy = config.initial_energy
        self.utility_ema = 0.0
        self.bias_corrected_utility = 0.0
        self.activity_ema = 0.0
        self.utility_steps = 0
        self.last_mse = float(candidate.mse)
        self.last_fitness = float(candidate.fitness)
        self.last_window_id = int(candidate.metadata.get("window_id", window_id if window_id is not None else self.last_window_id))
        self.reset_count += 1
        self.origin = str(candidate.metadata.get("origin", "rebirth"))
        self.lineage = self.lineage + (self.id,)
        self.update_utility(candidate, config)
        self.age = 0
        self._attach_identity()

    def make_seed(self) -> SearchSeed:
        return SearchSeed(
            self.candidate.genome.copy(),
            {
                "origin": "warm_start",
                "source_cell_id": self.id,
                "cell_age": self.age,
                "cell_reset_count": self.reset_count,
                "cell_utility": self.bias_corrected_utility,
            },
        )

    def should_divide(self) -> bool:
        return self.energy > 5.0 and self.candidate.mse < 1e-3

    def should_die(self) -> bool:
        return self.energy < -8.0 or self.candidate.complexity > 40


@dataclass
class TaskCell:
    task_name: str
    operator_profile: str
    age: int = 0
    energy: float = 1.0

    def divide(self, operator_profile: str) -> TaskCell:
        return TaskCell(self.task_name, operator_profile, 0, max(0.5, self.energy / 2))


@dataclass
class ConstraintCell:
    name: str
    strength: float = 1.0


@dataclass
class CellPopulation:
    task_name: str
    cells: list[SymbolicCell] = field(default_factory=list)
    replacement_accumulator: float = 0.0
    graveyard: list[DormantCell] = field(default_factory=list)

    def make_seeds(self, limit: int | None = None) -> list[SearchSeed]:
        # 存活细胞会变成下一轮搜索的 warm-start，形成跨窗口的长期记忆。
        ranked = sorted(self.cells, key=self._rank_key)
        if limit is not None:
            ranked = ranked[:limit]
        return [cell.make_seed() for cell in ranked]

    def update(
        self,
        candidates: list[EquationCandidate],
        max_size: int,
        plasticity_config: SymbolicPlasticityConfig | None = None,
        window_id: int | None = None,
    ) -> PlasticityStats:
        config = plasticity_config or SymbolicPlasticityConfig(enabled=False)
        stats = PlasticityStats()
        if not candidates:
            self._age_existing_cells(config)
            self._trim(max_size, config, window_id)
            stats.alive = len(self.cells)
            stats.replacement_budget = self.replacement_accumulator
            stats.operator_entropy = self._operator_entropy()
            return stats

        candidates = sorted(candidates, key=lambda candidate: (-candidate.fitness, candidate.complexity, candidate.mse))
        # 随机注入候选优先作为“重生材料”，用于替换成熟低 utility 细胞。
        random_rebirth_candidates = [candidate for candidate in candidates if candidate.metadata.get("origin") == "random_injection"]
        matched_ids: set[int] = set()
        born_ids: set[int] = set()
        born_signatures: set[str] = {self._signature(cell.candidate) for cell in self.cells}

        for candidate in candidates:
            source_id = candidate.metadata.get("source_cell_id")
            cell = self._cell_by_id(source_id) if source_id is not None else None
            if cell is not None:
                if cell.id in matched_ids:
                    continue
                cell.update_utility(candidate, config)
                matched_ids.add(cell.id)
                continue
            if config.enabled and candidate.metadata.get("origin") == "random_injection":
                continue
            signature = self._signature(candidate)
            if signature in born_signatures:
                continue
            cell = SymbolicCell.from_candidate(candidate, config)
            self.cells.append(cell)
            born_ids.add(cell.id)
            born_signatures.add(signature)
            stats.born += 1

        for cell in self.cells:
            if cell.id not in matched_ids and cell.id not in born_ids:
                cell.age += 1
                cell.energy -= 0.1
                cell._attach_identity()

        self.cells.sort(key=self._rank_key)
        deaths = [cell for cell in self.cells if cell.should_die()]
        if deaths:
            dead_ids = {cell.id for cell in deaths}
            self.cells = [cell for cell in self.cells if cell.id not in dead_ids]
            stats.died = len(deaths)
            # Archive to graveyard instead of forgetting
            if config.dormancy_enabled:
                self._archive_to_graveyard(deaths, config, window_id)

        if config.enabled:
            # 只替换成熟且低 utility 的细胞，新生细胞受 maturity_threshold 保护。
            stats.replaced = self._replace_low_utility(random_rebirth_candidates, config, window_id)

        self._trim(max_size, config, window_id)
        # Age graveyard and record stats
        if config.dormancy_enabled:
            self.age_graveyard(config)
        stats.alive = len(self.cells)
        stats.mature = sum(cell.is_mature(config) for cell in self.cells)
        stats.dormant = sum(cell.is_dormant(config) for cell in self.cells)
        stats.graveyard_size = len(self.graveyard)
        stats.replacement_budget = self.replacement_accumulator
        stats.best_mse = min((cell.candidate.mse for cell in self.cells), default=None)
        stats.operator_entropy = self._operator_entropy()
        return stats

    def best(self) -> EquationCandidate | None:
        if not self.cells:
            return None
        self.cells.sort(key=self._rank_key)
        return self.cells[0].candidate

    def _age_existing_cells(self, config: SymbolicPlasticityConfig) -> None:
        for cell in self.cells:
            cell.age += 1
            cell.energy -= 0.1
            decay = min(max(config.decay_rate, 0.0), 0.999999)
            cell.utility_ema *= decay
            cell.activity_ema *= decay
            cell.bias_corrected_utility *= decay
            cell._attach_identity()

    def _replace_low_utility(
        self,
        rebirth_candidates: list[EquationCandidate],
        config: SymbolicPlasticityConfig,
        window_id: int | None,
    ) -> int:
        replaceable = self._replaceable_cells(config)
        if not replaceable:
            return 0
        # accumulator 允许 0.02 这类小替换率跨多代累积，够 1 个名额才真正 reset。
        self.replacement_accumulator += config.replacement_rate * len(replaceable)
        reset_count = int(self.replacement_accumulator)
        max_resets = max(1, int(math.ceil(len(self.cells) * config.max_reset_fraction)))
        reset_count = min(reset_count, max_resets, len(replaceable), len(rebirth_candidates))
        if reset_count <= 0:
            return 0
        used_candidates = rebirth_candidates[:reset_count]
        for cell, candidate in zip(replaceable[:reset_count], used_candidates):
            cell.reset_from_candidate(candidate, config, window_id)
        self.replacement_accumulator -= reset_count
        return reset_count

    def _replaceable_cells(self, config: SymbolicPlasticityConfig) -> list[SymbolicCell]:
        protected = {cell.id for cell in sorted(self.cells, key=self._rank_key)[: config.elite_protection]}
        candidates = [cell for cell in self.cells if cell.id not in protected and cell.is_mature(config)]
        candidates.sort(key=lambda cell: (cell.bias_corrected_utility, cell.activity_ema, -cell.age))
        return candidates

    def _trim(self, max_size: int, config: SymbolicPlasticityConfig | None = None,
              window_id: int | None = None) -> None:
        self.cells.sort(key=self._rank_key)
        if len(self.cells) > max_size:
            trimmed = self.cells[max_size:]
            self.cells = self.cells[:max_size]
            if config and config.dormancy_enabled:
                self._archive_to_graveyard(trimmed, config, window_id)

    def _cell_by_id(self, source_id: object) -> SymbolicCell | None:
        try:
            numeric_id = int(source_id)
        except (TypeError, ValueError):
            return None
        for cell in self.cells:
            if cell.id == numeric_id:
                return cell
        return None

    def _rank_key(self, cell: SymbolicCell) -> tuple[float, int, float]:
        return (-cell.candidate.fitness, cell.candidate.complexity, cell.candidate.mse)

    def _signature(self, candidate: EquationCandidate) -> str:
        return str(candidate.metadata.get("genome_signature", candidate.expr))

    def _operator_entropy(self) -> float:
        counts: dict[str, int] = {}
        for cell in self.cells:
            self._count_operators(cell.candidate.genome, counts)
        total = sum(counts.values())
        if total <= 0:
            return 0.0
        probabilities = np.asarray([count / total for count in counts.values()], dtype=float)
        return float(-np.sum(probabilities * np.log(probabilities + 1e-12)))

    def _count_operators(self, genome: ExpressionGenome, counts: dict[str, int]) -> None:
        for node in genome.root.nodes():
            if node.kind == "op":
                key = str(node.value)
                counts[key] = counts.get(key, 0) + 1

    # ------------------------------------------------------------------
    # Dormancy: death-with-memory
    # ------------------------------------------------------------------

    def _archive_to_graveyard(
        self,
        dead_cells: list[SymbolicCell],
        config: SymbolicPlasticityConfig,
        window_id: int | None,
    ) -> None:
        """Move dead cells to the graveyard for potential future revival."""
        for cell in dead_cells:
            cause = "high_complexity" if cell.candidate.complexity > 40 else "low_energy"
            dormant = DormantCell(
                genome=cell.candidate.genome.copy(),
                last_fitness=cell.last_fitness,
                last_mse=cell.last_mse,
                death_age=cell.age,
                death_window_id=window_id or 0,
                cause=cause,
                niche_signature=self._signature(cell.candidate),
            )
            self.graveyard.append(dormant)

        # Trim graveyard: keep best by fitness, drop oldest beyond max
        if len(self.graveyard) > config.graveyard_max_size:
            self.graveyard.sort(key=lambda d: -d.last_fitness)
            self.graveyard = self.graveyard[: config.graveyard_max_size]

    def age_graveyard(self, config: SymbolicPlasticityConfig) -> int:
        """Age dormant cells; truly delete those past max dormant age.
        Returns number of permanently deleted cells."""
        permanent_deaths = 0
        surviving = []
        for d in self.graveyard:
            d.dormant_since += 1
            if d.dormant_since > config.graveyard_max_age:
                permanent_deaths += 1
            else:
                surviving.append(d)
        self.graveyard = surviving
        return permanent_deaths

    def try_revive(
        self,
        task: "DiscoveryTask",
        config: SymbolicPlasticityConfig,
        max_revive: int = 2,
    ) -> list[SymbolicCell]:
        """
        Check dormant cells against new task data.
        Revive those that achieve R² >= threshold on the current data.
        """
        if not self.graveyard:
            return []

        revived: list[SymbolicCell] = []
        still_dormant: list[DormantCell] = []

        clean_data = task.clean_data()
        if clean_data.empty or task.target_column not in clean_data.columns:
            return []

        y = clean_data[task.target_column].values
        y_var = float(np.var(y))
        if y_var < 1e-12:
            return []

        for dormant in self.graveyard:
            if len(revived) >= max_revive:
                still_dormant.append(dormant)
                continue

            try:
                genome_copy = dormant.genome.copy()
                data_map = {col: clean_data[col].values for col in task.input_columns
                            if col in clean_data.columns}
                y_pred = genome_copy.evaluate(data_map)
                if y_pred is None or len(y_pred) != len(y):
                    still_dormant.append(dormant)
                    continue
                if not np.all(np.isfinite(y_pred)):
                    still_dormant.append(dormant)
                    continue
                mse = float(np.mean((y - y_pred) ** 2))
                r2 = 1.0 - mse / y_var
                if r2 >= config.revival_r2_threshold:
                    # Revival!
                    from .search import EquationCandidate
                    candidate = EquationCandidate(
                        task_name=self.task_name,
                        genome=genome_copy,
                        fitness=float(np.log(max(1.0 / max(mse, 1e-10), 1.0))),
                        mse=mse,
                        complexity=genome_copy.complexity(),
                        metadata={
                            "origin": "revival",
                            "dormant_generations": dormant.dormant_since,
                            "death_cause": dormant.cause,
                        },
                    )
                    cell = SymbolicCell.from_candidate(candidate, config)
                    cell.origin = "revival"
                    revived.append(cell)
                else:
                    still_dormant.append(dormant)
            except Exception:
                still_dormant.append(dormant)

        self.graveyard = still_dormant
        # Add revived cells back to population
        self.cells.extend(revived)
        return revived
