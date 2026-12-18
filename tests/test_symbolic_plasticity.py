import numpy as np
import pandas as pd

from cellsr.adapters import BouncingBallAdapter
from cellsr.constraints import FeatureActivityConstraint
from cellsr.ecology import EcosystemConfig, SymbolicEcosystem
from cellsr.expression import ExpressionGenome, ExpressionNode
from cellsr.population import CellPopulation, SymbolicCell, SymbolicPlasticityConfig
from cellsr.search import EquationCandidate, SearchSeed, SymbolicSearchConfig, SymbolicSearcher
from cellsr.tasks import TaskFactory


def _candidate(expr, mse=1.0, fitness=1.0, coefficient=0.0, activity=0.0, origin="seed", window_id=0):
    genome = ExpressionGenome(expr)
    return EquationCandidate(
        "task",
        genome,
        mse,
        genome.complexity(),
        fitness,
        metadata={
            "genome_coefficient": coefficient,
            "feature_activity": activity,
            "origin": origin,
            "window_id": window_id,
            "genome_signature": str(genome.to_sympy()),
        },
    )


def test_maturity_protection_keeps_young_low_utility_cell():
    config = SymbolicPlasticityConfig(replacement_rate=1.0, maturity_threshold=5, elite_protection=0)
    population = CellPopulation("task")
    low = _candidate(ExpressionNode.variable("x"), coefficient=0.0, activity=0.0)
    replacement = _candidate(ExpressionNode.op("square", [ExpressionNode.variable("x")]), coefficient=1.0, activity=1.0, origin="random_injection")
    population.cells.append(SymbolicCell.from_candidate(low, config))
    original_id = population.cells[0].id
    stats = population.update([replacement], max_size=4, plasticity_config=config)
    assert stats.replaced == 0
    assert population.cells[0].id == original_id
    assert population.cells[0].reset_count == 0


def test_replacement_accumulator_eventually_resets_mature_cell():
    config = SymbolicPlasticityConfig(replacement_rate=0.5, maturity_threshold=1, elite_protection=0)
    population = CellPopulation("task")
    low = SymbolicCell.from_candidate(_candidate(ExpressionNode.variable("x"), coefficient=0.0, activity=0.0), config)
    low.age = 3
    population.cells.append(low)
    replacements = [
        _candidate(ExpressionNode.constant(1.0), coefficient=1.0, activity=1.0, origin="random_injection"),
        _candidate(ExpressionNode.constant(2.0), coefficient=1.0, activity=1.0, origin="random_injection"),
    ]
    first = population.update([replacements[0]], max_size=4, plasticity_config=config)
    second = population.update([replacements[1]], max_size=4, plasticity_config=config)
    assert first.replaced + second.replaced >= 1
    assert any(cell.reset_count >= 1 for cell in population.cells)


def test_warm_start_metadata_reaches_searcher_candidates():
    x = np.linspace(-1, 1, 30)
    data = pd.DataFrame({"x": x, "y": 2 * x})
    task = TaskFactory().static_relation("linear", data, ["x"], "y")
    seed = SearchSeed(ExpressionGenome(ExpressionNode.variable("x")), {"source_cell_id": 123})
    candidates = SymbolicSearcher(SymbolicSearchConfig(population_size=12, generations=1, top_k=5)).fit(task, seeds=[seed])
    assert any(candidate.metadata.get("source_cell_id") == 123 for candidate in candidates)


def test_random_injection_candidates_are_tagged():
    x = np.linspace(-1, 1, 30)
    data = pd.DataFrame({"x": x, "y": x * x})
    task = TaskFactory().static_relation("quadratic", data, ["x"], "y")
    config = SymbolicSearchConfig(population_size=18, generations=1, top_k=18, diversity_injection_rate=0.5)
    candidates = SymbolicSearcher(config).fit(task)
    assert any(candidate.metadata.get("origin") == "random_injection" for candidate in candidates)


def test_feature_activity_constraint_lowers_dormant_fitness():
    x = np.linspace(-1, 1, 30)
    data = pd.DataFrame({"x": x, "y": x})
    constrained = TaskFactory().static_relation(
        "linear",
        data,
        ["x"],
        "y",
        constraints=[FeatureActivityConstraint(min_activity=0.1, penalty_value=5.0)],
    )
    unconstrained = TaskFactory().static_relation("linear", data, ["x"], "y")
    seed = SearchSeed(ExpressionGenome(ExpressionNode.constant(1.0)))
    searcher = SymbolicSearcher(SymbolicSearchConfig(population_size=8, generations=1, top_k=3))
    constrained_candidate = searcher.evaluate_seeds(constrained, [seed])[0]
    unconstrained_candidate = searcher.evaluate_seeds(unconstrained, [seed])[0]
    assert constrained_candidate.metadata["constraint_penalty"] > 0
    assert constrained_candidate.fitness < unconstrained_candidate.fitness


def test_changing_restitution_demo_records_replacements():
    adapter = BouncingBallAdapter(changing_restitution=True, duration=2.0, n_tracks=4)
    ecosystem = SymbolicEcosystem(
        EcosystemConfig(
            population_size=50,
            generations=2,
            top_k=4,
            seed=2,
            plasticity=SymbolicPlasticityConfig(replacement_rate=0.5, maturity_threshold=1, elite_protection=1),
        )
    )
    report = ecosystem.evolve(adapter, generate_demo=True)
    assert report.interpreted_laws
    assert "bounce_map" in report.plasticity_stats
    assert any(item["window_id"] == 1 for item in report.plasticity_stats["bounce_map"])


def test_changing_gravity_demo_reaches_second_window():
    adapter = BouncingBallAdapter(changing_g=True, duration=2.0, n_tracks=4)
    ecosystem = SymbolicEcosystem(
        EcosystemConfig(
            population_size=50,
            generations=2,
            top_k=4,
            seed=3,
            plasticity=SymbolicPlasticityConfig(replacement_rate=0.5, maturity_threshold=1, elite_protection=1),
        )
    )
    report = ecosystem.evolve(adapter, generate_demo=True)
    assert report.interpreted_laws
    assert any(metric["window_id"] == 1 for metric in report.window_metrics)
