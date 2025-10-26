# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 19:03:10 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# services/pump_plan_viewfold.py

from __future__ import annotations
from typing import Dict, List
import pandas as pd
from PyQt5.QtWidgets import QTableView


def apply_view_folding(
    tv: QTableView,
    df: pd.DataFrame,
    key_only: bool,
    hide_zero: bool,
    ch_visible: Dict[int, bool],
    internal_cols: List[str],
) -> None:
    """
    将列显隐逻辑独立出来，直接操作传入的 QTableView：
      - key_only=True: 仅显示 ('step','duration_s','color','description','valve')
      - ch_visible[i]=False: 隐藏对应 ch{i}_flow_ul_min / ch{i}_direction / ch{i}_tube_mm
      - hide_zero=True: 若某通道全为 flow==0 且 direction==OFF，则隐藏该通道三列
    """
    if tv is None or df is None:
        return

    # 全部先显示
    for c, _name in enumerate(internal_cols):
        tv.setColumnHidden(c, False)

    # 关键列模式
    if key_only:
        for c, name in enumerate(internal_cols):
            if name not in ("step", "duration_s", "color", "description", "valve"):
                tv.setColumnHidden(c, True)

    # 通道组显隐
    for i, vis in ch_visible.items():
        if not vis:
            for name in (f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"):
                if name in internal_cols:
                    tv.setColumnHidden(internal_cols.index(name), True)

    # 零流 + OFF 自动隐藏
    if hide_zero and not df.empty:
        for i in ch_visible.keys():
            fcol = f"ch{i}_flow_ul_min"
            dcol = f"ch{i}_direction"
            try:
                is_zero = pd.to_numeric(df.get(fcol, 0.0), errors="coerce").fillna(0.0).eq(0.0)
                is_off = df.get(dcol, "OFF").astype(str).str.upper().eq("OFF")
                if len(is_zero) and len(is_off) and (is_zero & is_off).all():
                    for name in (f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"):
                        if name in internal_cols:
                            tv.setColumnHidden(internal_cols.index(name), True)
            except Exception:
                # 数据异常时，不强制隐藏
                pass
