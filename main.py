from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from cellsr.adapters import BouncingBallAdapter, DropletInterfaceAdapter, PDEBenchmarkAdapter, SPHFluidSolidAdapter
from cellsr.ecology import EcosystemConfig, SymbolicEcosystem
from cellsr.population import SymbolicPlasticityConfig


# 入口层只负责选择场景；具体物理数据怎么拆成任务，交给 adapters 中的场景适配器。
SCENARIOS = {
    "bouncing_ball": BouncingBallAdapter,
    "droplet_interface": DropletInterfaceAdapter,
    "pde_benchmark": PDEBenchmarkAdapter,
    "sph_fluid_solid": SPHFluidSolidAdapter,
}


def load_data(path: str | None) -> pd.DataFrame | None:
    # 没传数据时返回 None，后面由场景适配器生成 demo 数据。
    if not path:
        return None
    data_path = Path(path)
    if data_path.is_dir():
        frames = []
        for index, csv_path in enumerate(sorted(data_path.glob("*.csv"))):
            frame = pd.read_csv(csv_path)
            if "track_id" not in frame.columns:
                frame["track_id"] = index
            frames.append(frame)
        if not frames:
            raise ValueError(f"No csv files found in {data_path}")
        return pd.concat(frames, ignore_index=True)
    return pd.read_csv(data_path)


def build_adapter(name: str, args: argparse.Namespace) -> Any:
    # 适配器把“通用符号生态”和“具体物理场景”隔开。
    if name not in SCENARIOS:
        raise ValueError(f"Unsupported scenario: {name}. Available: {', '.join(SCENARIOS)}")
    if name == "bouncing_ball":
        return BouncingBallAdapter(
            g=args.demo_g,
            restitution=args.demo_e,
            noise=args.demo_noise,
            changing_g=args.demo_changing_g,
            changing_restitution=args.demo_changing_e,
            second_g=args.demo_second_g,
            second_restitution=args.demo_second_e,
        )
    return SCENARIOS[name]()


def build_plasticity_config(args: argparse.Namespace) -> SymbolicPlasticityConfig:
    # 默认普通 demo 不开可塑性；环境变化 demo 会自动打开持续学习可塑性。
    if args.no_plasticity:
        enabled = False
    elif args.plasticity:
        enabled = True
    else:
        enabled = args.demo_changing_g or args.demo_changing_e
    return SymbolicPlasticityConfig(
        enabled=enabled,
        decay_rate=args.decay_rate,
        replacement_rate=args.replacement_rate,
        maturity_threshold=args.maturity_threshold,
    )


def print_report(report) -> None:
    # 报告分三层：演化过程、候选公式、最终解释成物理参数的规律。
    print("\n=== 符号生态演化日志 ===")
    for line in report.ecology_log:
        print(line)

    print("\n=== 各任务稳定候选 ===")
    for task_name, candidates in report.task_candidates.items():
        print(f"\n[{task_name}]")
        for rank, candidate in enumerate(candidates[:5], 1):
            print(f"{rank}. {candidate.short()}")

    if report.plasticity_stats:
        print("\n=== 持续可塑性统计 ===")
        for task_key, stats_items in report.plasticity_stats.items():
            latest = stats_items[-1]
            print(
                f"{task_key}: alive={latest['alive']}, mature={latest['mature']}, dormant={latest['dormant']}, "
                f"replaced={latest['replaced']}, budget={latest['replacement_budget']:.2f}, entropy={latest['operator_entropy']:.3f}"
            )

    if report.best_by_process:
        print("\n=== 物理过程生态 ===")
        for process_key, process_candidate in report.best_by_process.items():
            print(f"\n[{process_key}]")
            print(f"process_fitness: {process_candidate.process_fitness:.4f}")
            print(f"coupling_penalty: {process_candidate.coupling_penalty:.4g}")
            # 生态和谐度衡量当前生态方程组相对上一轮是否突变；score 越接近 1 越稳定，drift 越小越好。
            if "ecological_harmony_score" in process_candidate.metadata:
                print(f"ecological_harmony_score: {process_candidate.metadata['ecological_harmony_score']:.4f}")
                drift = process_candidate.metadata.get("equation_drift")
                print(f"equation_drift: {drift:.4g}" if drift is not None else "equation_drift: n/a")
                print(f"stability_penalty: {process_candidate.metadata.get('stability_penalty', 0.0):.4g}")
                print(f"harmony_adjusted_process_fitness: {process_candidate.metadata.get('harmony_adjusted_process_fitness', process_candidate.process_fitness):.4f}")
            if process_candidate.shared_parameters:
                print("shared_parameters:")
                for key, value in process_candidate.shared_parameters.items():
                    print(f"  {key}: {value}")
            print("law_cells:")
            for law_key, law_candidate in process_candidate.laws.items():
                print(f"  {law_key}:")
                print(f"    type: {law_candidate.law_type}")
                print(f"    law_fitness: {law_candidate.law_fitness:.4f}")
                if law_candidate.shared_parameters:
                    print("    parameters:")
                    for key, value in law_candidate.shared_parameters.items():
                        print(f"      {key}: {value}")
                print("    core_evidence:")
                if law_candidate.core_members:
                    for task_name, candidate in law_candidate.core_members.items():
                        print(f"      {task_name}: {candidate.short()}")
                else:
                    print("      none")
                print("    validation_evidence:")
                if law_candidate.auxiliary_members:
                    for task_name, candidate in law_candidate.auxiliary_members.items():
                        print(f"      {task_name}: {candidate.short()}")
                else:
                    print("      none")
                if law_candidate.estimates:
                    print("    parameter_estimates:")
                    for parameter, estimates in law_candidate.estimates.items():
                        print(f"      {parameter}:")
                        for estimate in estimates:
                            print(f"        [{estimate.role}] {estimate.task_name}: {estimate.value:.6g} from {estimate.candidate_expr}")
    elif report.best_by_group:
        print("\n=== 耦合任务组 ===")
        for group_key, group_candidate in report.best_by_group.items():
            print(f"\n[{group_key}]")
            print(f"joint_fitness: {group_candidate.joint_fitness:.4f}")
            print(f"consistency_penalty: {group_candidate.consistency_penalty:.4g}")
            print(f"range_penalty: {group_candidate.range_penalty:.4g}")
            print(f"missing_penalty: {group_candidate.missing_penalty:.4g}")
            if group_candidate.shared_parameters:
                print("shared_parameters:")
                for key, value in group_candidate.shared_parameters.items():
                    print(f"  {key}: {value}")
            print("members:")
            for task_name, candidate in group_candidate.members.items():
                print(f"  {task_name}: {candidate.short()}")

    print("\n=== 解释后的物理规律 ===")
    if not report.interpreted_laws:
        print("未形成可解释规律，请增加 generations/population-size 或检查数据质量。")
        return
    for name, law in report.interpreted_laws.items():
        print(f"\n{name}:")
        _print_nested(law, indent=2)


def _print_nested(value: Any, indent: int = 0) -> None:
    prefix = " " * indent
    if isinstance(value, dict):
        if not value:
            print(f"{prefix}{{}}")
            return
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                print(f"{prefix}{key}:")
                _print_nested(item, indent + 2)
            else:
                print(f"{prefix}{key}: {item}")
        return
    if isinstance(value, list):
        if not value:
            print(f"{prefix}[]")
            return
        for item in value:
            if isinstance(item, (dict, list)):
                print(f"{prefix}-")
                _print_nested(item, indent + 2)
            else:
                print(f"{prefix}- {item}")
        return
    print(f"{prefix}{value}")


def  parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CellSR lightweight symbolic ecology")
    parser.add_argument("--scenario", default="bouncing_ball", choices=sorted(SCENARIOS.keys()))
    parser.add_argument("--data", default=None, help="CSV file or directory of CSV files")
    parser.add_argument("--generate-demo", action="store_true", help="Generate demo data for the selected scenario")
    parser.add_argument("--population-size", type=int, default=160)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo-g", type=float, default=9.8)
    parser.add_argument("--demo-e", type=float, default=0.8)
    parser.add_argument("--demo-second-g", type=float, default=3.7)
    parser.add_argument("--demo-second-e", type=float, default=0.45)
    parser.add_argument("--demo-noise", type=float, default=0.0)
    parser.add_argument("--demo-changing-g", action="store_true", help="Generate a second demo window with changed gravity")
    parser.add_argument("--demo-changing-e", action="store_true", help="Generate a second demo window with changed restitution")
    parser.add_argument("--plasticity", action="store_true", help="Enable symbolic continual plasticity")
    parser.add_argument("--no-plasticity", action="store_true", help="Disable symbolic continual plasticity")
    parser.add_argument("--replacement-rate", type=float, default=0.02)
    parser.add_argument("--maturity-threshold", type=int, default=5)
    parser.add_argument("--decay-rate", type=float, default=0.99)
    parser.add_argument("--diversity-injection-rate", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    # 主流程：参数 -> 数据/场景适配器 -> 符号生态演化 -> 打印物理规律。
    args = parse_args()
    data = load_data(args.data)
    adapter = build_adapter(args.scenario, args)
    config = EcosystemConfig(
        population_size=args.population_size,
        generations=args.generations,
        max_depth=args.max_depth,
        top_k=args.top_k,
        seed=args.seed,
        plasticity=build_plasticity_config(args),
        diversity_injection_rate=args.diversity_injection_rate,
    )
    ecosystem = SymbolicEcosystem(config)
    report = ecosystem.evolve(adapter, data=data, generate_demo=args.generate_demo or data is None)
    print_report(report)


if __name__ == "__main__":
    main()
