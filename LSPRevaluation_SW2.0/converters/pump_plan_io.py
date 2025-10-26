# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 18:47:28 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# converters/pump_plan_io.py
from typing import Any
import pandas as pd
import numpy as np

def _compute_internal_cols(channel_count: int = 6):
    common = ["step", "duration_s", "start_s", "end_s", "color", "valve", "description"]
    ch_cols = sum([[f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"] for i in range(1, channel_count+1)], [])
    return common + ch_cols

def std_to_internal(df_std: pd.DataFrame, channel_count: int = 6) -> pd.DataFrame:
    """
    标准CSV(列名包含: Step, Chk Flow [ml/min], Direction, Tubesize [mm], Time(s), Valve, Color, Description)
    -> 内部 DataFrame(列：step,duration_s,start_s,end_s,color,valve,description + 每通道 flow/dir/tube)
    统一单位：
      - Flow: ml/min → µL/min
      - Time(s) → duration_s
      - Direction: CW / CCW / OFF
      - Tubesize 保持 mm
    """
    INTERNAL_COLS = _compute_internal_cols(channel_count)

    # 统一列名去空格
    cols = [str(c).strip() for c in df_std.columns]
    df_std = df_std.copy()
    df_std.columns = cols

    # 公共列
    out = pd.DataFrame(columns=INTERNAL_COLS)
    out["step"] = pd.to_numeric(df_std.get("Step"), errors="coerce").fillna(method="ffill").fillna(0).astype(int)

    # duration_s
    out["duration_s"] = pd.to_numeric(df_std.get("Time(s)"), errors="coerce").fillna(0.0)

    # 默认 start=0 链式累加
    start = [0.0]
    for i in range(1, len(out)):
        start.append(float(start[i-1]) + float(out.loc[i-1, "duration_s"]))
    out["start_s"] = start
    out["end_s"] = out["start_s"] + out["duration_s"]

    # 其它公共
    out["valve"] = df_std.get("Valve", "")
    out["color"] = df_std.get("Color", "")
    out["description"] = df_std.get("Description", "")

    # 通道列
    def _norm_dir(v: Any) -> str:
        s = str(v).strip().upper()
        if s in ("CW", "CLOCKWISE", "C"):   return "CW"
        if s in ("CCW", "COUNTERCLOCKWISE", "CC"): return "CCW"
        if s in ("OFF", "", "0", "NONE"):   return "OFF"
        return "OFF"

    for k in range(1, channel_count+1):
        flow_col = [c for c in cols if c.lower() == f"ch{k} flow [ml/min]".lower()]
        dir_col  = [c for c in cols if c.lower() == f"ch{k} direction".lower()]
        tub_col  = [c for c in cols if c.lower() == f"ch{k} tubesize [mm]".lower()]
        f = pd.to_numeric(df_std[flow_col[0]] if flow_col else 0.0, errors="coerce").fillna(0.0)
        # ml/min -> µL/min
        out[f"ch{k}_flow_ul_min"] = (f * 1000.0).astype(float)
        out[f"ch{k}_direction"]   = (df_std[dir_col[0]] if dir_col else "").apply(_norm_dir)
        out[f"ch{k}_tube_mm"]     = pd.to_numeric(df_std[tub_col[0]] if tub_col else np.nan, errors="coerce")

    # 颜色兜底
    try:
        import matplotlib.colors as mcolors
        def ok_hex(s):
            try: mcolors.to_rgba(s); return True
            except Exception: return False
        out["color"] = out["color"].apply(lambda s: s if ok_hex(s) else "#CCCCCC")
    except Exception:
        pass

    return out[INTERNAL_COLS].astype(object)

def internal_to_std(df_int: pd.DataFrame, channel_count: int = 6,
                    flow_decimals: int = 3, tube_decimals: int = 3) -> pd.DataFrame:
    """
    内部 DataFrame -> 标准CSV
    Flow: µL/min → ml/min；Time(s)=duration_s
    """
    df_int = df_int.copy()
    out_cols = ["Step"]
    for k in range(1, channel_count+1):
        out_cols += [f"Ch{k} Flow [ml/min]", f"Ch{k} Direction", f"Ch{k} Tubesize [mm]"]
    out_cols += ["Time(s)", "Valve", "Color", "Description"]

    out = pd.DataFrame(columns=out_cols)
    out["Step"] = pd.to_numeric(df_int.get("step"), errors="coerce").fillna(0).astype(int)

    for k in range(1, channel_count+1):
        f_ul = pd.to_numeric(df_int.get(f"ch{k}_flow_ul_min"), errors="coerce").fillna(0.0)
        out[f"Ch{k} Flow [ml/min]"] = (f_ul / 1000.0).round(flow_decimals)
        out[f"Ch{k} Direction"]     = df_int.get(f"ch{k}_direction", "OFF")
        out[f"Ch{k} Tubesize [mm]"] = pd.to_numeric(df_int.get(f"ch{k}_tube_mm"), errors="coerce").round(tube_decimals)

    out["Time(s)"] = pd.to_numeric(df_int.get("duration_s"), errors="coerce").fillna(0.0)
    out["Valve"]   = df_int.get("valve", "")
    out["Color"]   = df_int.get("color", "")
    out["Description"] = df_int.get("description", "")

    return out
