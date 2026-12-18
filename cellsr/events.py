from __future__ import annotations

import numpy as np
import pandas as pd


def detect_local_extrema(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    mode: str = "min",
) -> pd.DataFrame:
    events = []
    for group, part in df.sort_values([group_col]).groupby(group_col):
        values = part[value_col].to_numpy(dtype=float)
        indexes = part.index.to_list()
        for i in range(1, len(values) - 1):
            is_event = values[i] <= values[i - 1] and values[i] <= values[i + 1]
            if mode == "max":
                is_event = values[i] >= values[i - 1] and values[i] >= values[i + 1]
            if is_event:
                events.append({"group": group, "index": indexes[i], "event_type": f"local_{mode}", "value": values[i]})
    return pd.DataFrame(events)


def detect_derivative_sign_change(
    df: pd.DataFrame,
    group_col: str,
    derivative_col: str,
    direction: str = "neg_to_pos",
) -> pd.DataFrame:
    events = []
    for group, part in df.sort_values([group_col]).groupby(group_col):
        values = part[derivative_col].to_numpy(dtype=float)
        indexes = part.index.to_list()
        for i in range(1, len(values)):
            if direction == "neg_to_pos":
                is_event = values[i - 1] < 0 <= values[i]
            else:
                is_event = values[i - 1] > 0 >= values[i]
            if is_event:
                events.append({"group": group, "index": indexes[i], "event_type": direction, "before": values[i - 1], "after": values[i]})
    return pd.DataFrame(events)


def detect_threshold_crossing(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    threshold: float,
) -> pd.DataFrame:
    events = []
    for group, part in df.sort_values([group_col]).groupby(group_col):
        values = part[value_col].to_numpy(dtype=float)
        indexes = part.index.to_list()
        shifted = values - threshold
        for i in range(1, len(values)):
            if shifted[i - 1] == 0 or shifted[i] == 0 or np.sign(shifted[i - 1]) != np.sign(shifted[i]):
                events.append({"group": group, "index": indexes[i], "event_type": "threshold_crossing", "value": values[i]})
    return pd.DataFrame(events)


def combine_event_rules(*event_frames: pd.DataFrame, index_tolerance: int = 2) -> pd.DataFrame:
    frames = [frame for frame in event_frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["group", "index", "event_type"])
    base = frames[0].copy()
    for frame in frames[1:]:
        keep = []
        for _, event in base.iterrows():
            candidates = frame[frame["group"] == event["group"]]
            close = (candidates["index"] - event["index"]).abs() <= index_tolerance
            keep.append(bool(close.any()))
        base = base.loc[keep]
    return base.reset_index(drop=True)
