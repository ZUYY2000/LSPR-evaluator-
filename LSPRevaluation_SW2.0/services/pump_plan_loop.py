# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 19:02:38 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# services/pump_plan_loop.py

from __future__ import annotations
import pandas as pd


def apply_loop(df: pd.DataFrame, frm: int, to: int, rep: int) -> pd.DataFrame:
    """
    将 [frm, to]（基于 0 的闭区间）这个区块重复 rep 次插入（保留原始一次 + 追加 rep-1 次），
    再拼接后半段。
    参数会被边界保护；返回副本，不改入参。
    """
    if df is None or df.empty:
        return df.copy()

    n = len(df)
    frm = max(0, min(int(frm), n - 1))
    to = max(0, min(int(to), n - 1))
    if to < frm:
        # 无效范围，直接回传原表
        return df.copy()
    rep = max(1, int(rep))

    block = df.iloc[frm:to + 1].copy()
    pieces = [df.iloc[:to + 1]]
    for _ in range(rep - 1):
        pieces.append(block.copy())
    pieces.append(df.iloc[to + 1:])
    new_df = pd.concat(pieces, ignore_index=True)
    return new_df.astype(object)
