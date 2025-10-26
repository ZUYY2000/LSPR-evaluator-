# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 19:01:33 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# services/pump_plan_timechain.py

from __future__ import annotations
import numpy as np
import pandas as pd


def recompute_time_chain(df: pd.DataFrame) -> pd.DataFrame:
    """
    根据 duration_s 计算 start_s / end_s（链式累加）。
    规则与原实现一致：
      - 仅计算到最后一个非空(非NaN)的 duration 为止；
      - 第 1 行 start=0；
      - 空行写回 ""（保持 GUI 约定）。
    返回新的 DataFrame 副本（不修改入参）。
    """
    if df is None or df.empty:
        return df.copy()

    out = df.copy()
    dur = pd.to_numeric(out.get("duration_s", 0.0), errors="coerce")
    valid_idx = np.where(~dur.isna())[0]
    last = int(valid_idx.max()) if valid_idx.size else -1

    start = np.full(len(out), np.nan, dtype=float)
    end = np.full(len(out), np.nan, dtype=float)

    if last >= 0:
        start[0] = 0.0
        for i in range(1, last + 1):
            prev_dur = float(dur.iloc[i - 1]) if pd.notna(dur.iloc[i - 1]) else 0.0
            prev_start = 0.0 if np.isnan(start[i - 1]) else start[i - 1]
            start[i] = prev_start + prev_dur
        for i in range(0, last + 1):
            if pd.notna(dur.iloc[i]) and not np.isnan(start[i]):
                end[i] = start[i] + float(dur.iloc[i])

    out.loc[:, "start_s"] = [("" if np.isnan(v) else v) for v in start]
    out.loc[:, "end_s"] = [("" if np.isnan(v) else v) for v in end]
    return out.astype(object)


def renumber_steps(df: pd.DataFrame) -> pd.DataFrame:
    """
    生成 step=1..N 的副本（不修改入参）。
    """
    if df is None or df.empty:
        return df.copy()
    out = df.copy()
    out["step"] = np.arange(1, len(out) + 1, dtype=int)
    return out.astype(object)
