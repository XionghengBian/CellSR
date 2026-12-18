from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_derivatives(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_cols: list[str],
    max_order: int = 2,
) -> pd.DataFrame:
    result = df.copy().sort_values([group_col, time_col]).reset_index(drop=True)
    for _, indexes in result.groupby(group_col).groups.items():
        group_index = list(indexes)
        t = result.loc[group_index, time_col].to_numpy(dtype=float)
        if len(t) < 3:
            continue
        for value_col in value_cols:
            values = result.loc[group_index, value_col].to_numpy(dtype=float)
            first = np.gradient(values, t, edge_order=1)
            result.loc[group_index, f"d{value_col}_dt"] = first
            if max_order >= 2:
                second = np.gradient(first, t, edge_order=1)
                result.loc[group_index, f"d2{value_col}_dt2"] = second
    return result


def make_lag_features(
    df: pd.DataFrame,
    group_col: str,
    value_cols: list[str],
    lags: list[int],
) -> pd.DataFrame:
    result = df.copy()
    for value_col in value_cols:
        for lag in lags:
            result[f"{value_col}_lag{lag}"] = result.groupby(group_col)[value_col].shift(lag)
    return result


def make_initial_condition_features(
    df: pd.DataFrame,
    segment_col: str,
    value_cols: list[str],
    time_col: str = "t",
) -> pd.DataFrame:
    result = df.copy()
    for _, indexes in result.groupby(segment_col).groups.items():
        group_index = list(indexes)
        first_index = group_index[0]
        t0 = float(result.loc[first_index, time_col])
        result.loc[group_index, "tau"] = result.loc[group_index, time_col].to_numpy(dtype=float) - t0
        for value_col in value_cols:
            result.loc[group_index, f"{value_col}0"] = float(result.loc[first_index, value_col])
    return result


def normalize_columns(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    result = df.copy()
    stats: dict[str, tuple[float, float]] = {}
    for column in columns:
        mean = float(result[column].mean())
        std = float(result[column].std()) or 1.0
        result[column] = (result[column] - mean) / std
        stats[column] = (mean, std)
    return result, stats
