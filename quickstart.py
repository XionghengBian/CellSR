"""最小示例。用训练集搜索公式，在未参与搜索的区间上评估外推误差。"""
import numpy as np
import pandas as pd

from cellsr.search import SymbolicSearchConfig, SymbolicSearcher
from cellsr.tasks import TaskFactory


def target(x):
    return 3 * x**2 - 2


def main():
    x = np.linspace(-2, 2, 80)
    train = pd.DataFrame({"x": x, "y": target(x)})
    task = TaskFactory().static_relation("quadratic", train, ["x"], "y")
    config = SymbolicSearchConfig(population_size=40, generations=1, top_k=3, random_seed=1)
    candidates = SymbolicSearcher(config).fit(task)
    if not candidates:
        raise RuntimeError("没有找到候选公式，请检查数据或增大搜索预算。")

    # 按训练阶段的排序选模型，测试数据只用于最终评估。
    best = candidates[0]
    x_test = np.linspace(2.1, 3, 20)
    prediction = best.predict({"x": x_test})
    print("最优候选", best.short())
    print(f"外推 MSE = {np.mean((prediction - target(x_test))**2):.4g}")


if __name__ == "__main__":
    main()
