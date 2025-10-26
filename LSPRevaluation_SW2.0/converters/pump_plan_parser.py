# pump_plan_parser.py
# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import re

# ---- 公共：标准列顺序（7 列）----
PUMP_COLS = ["step","duration_s","start_s","end_s","color","valve","description"]

def _clean_cols_and_values(df: pd.DataFrame) -> pd.DataFrame:
    """去掉列名与字符串值中的引号与多余空格"""
    df = df.copy()
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = (
                df[c].astype(str)
                      .str.strip()
                      .str.strip('"')
                      .str.strip("'")
            )
    return df

def _try_read_csv(path: str) -> pd.DataFrame:
    """尝试常见分隔符/编码读取"""
    attempts = [
        dict(sep=";", encoding="utf-8", engine="python"),
        dict(sep=",", encoding="utf-8", engine="python"),
        dict(sep="\t", encoding="utf-8", engine="python"),
        dict(sep=";", encoding="utf-16", engine="python"),
    ]
    errs = []
    for kw in attempts:
        try:
            df = pd.read_csv(path, dtype=str, **kw)
            if df.shape[1] >= 3:
                return _clean_cols_and_values(df)
        except Exception as e:
            errs.append((kw, str(e)))
    raise RuntimeError(f"无法读取 pump plan，错误示例: {errs[:2]}")

def _norm_hex(color: str) -> str:
    """规范为 #RRGGBB（输入可能是 '5adbfF' 或 'rgb(…)' 等，尽量兜底）"""
    s = (color or "").strip()
    if not s:
        return ""
    if s.startswith("#"):
        s = s[1:]
    m = re.fullmatch(r"[0-9A-Fa-f]{6}", s)
    if m:
        return f"#{s.lower()}"
    # 简单兜底：遇到 rgb(...) / 其它文本 → 返回原值（上层可忽略）
    return color

def _to_int_seconds(x: str) -> int:
    """把持续时间转成 int 秒。留白→0；非数字→抛错更早暴露问题。"""
    x = (x or "").strip()
    if not x:
        return 0
    return int(float(x))

def parse_pump_plan_segments(path: str, output_path: str = None) -> pd.DataFrame:
    """
    读取并整理 pump plan → 固定 7 列：
    step, duration_s, start_s, end_s, color, valve, description
    """
    df = _try_read_csv(path)

    # 列名映射（大小写宽松）
    colmap = {}
    for c in df.columns:
        lc = c.lower()
        if lc == "time":            colmap["Time"] = c
        elif lc == "step":          colmap["Step"] = c
        elif lc == "color":         colmap["Color"] = c
        elif lc == "valve":         colmap["Valve"] = c
        elif lc in ("description", "descritption"): colmap["Description"] = c

    for r in ("Step","Time","Color"):
        if r not in colmap:
            raise KeyError(f"缺少必需列: {r}（现有列：{list(df.columns)}）")

    dur_s = df[colmap["Time"]].apply(_to_int_seconds).astype(int).to_numpy()
    start_s = np.concatenate([[0], np.cumsum(dur_s[:-1])])
    end_s   = np.cumsum(dur_s)

    out = pd.DataFrame({
        "step":       df[colmap["Step"]].astype(str).to_numpy(),
        "duration_s": dur_s,
        "start_s":    start_s,
        "end_s":      end_s,
        "color":      df[colmap["Color"]].astype(str).map(_norm_hex).to_numpy(),
    })

    # 可选列
    out["valve"] = df[colmap["Valve"]].astype(str).to_numpy() if "Valve" in colmap else ""
    out["description"] = df[colmap["Description"]].astype(str).to_numpy() if "Description" in colmap else ""

    # 固定列顺序
    for c in PUMP_COLS:
        if c not in out:
            out[c] = ""
    out = out[PUMP_COLS]

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        out.to_csv(output_path, index=False, encoding="utf-8")
        print(f"✅ Pump plan 已保存到 {output_path}")

    return out

def segments_to_indices(segments_df: pd.DataFrame, time_array: np.ndarray) -> pd.DataFrame:
    """把 start/end 秒映射到 time 数组的索引"""
    t = np.asarray(time_array, dtype=float)
    s = segments_df["start_s"].to_numpy(dtype=float)
    e = segments_df["end_s"].to_numpy(dtype=float)
    i0 = np.searchsorted(t, s, side="left")
    i1 = np.searchsorted(t, e, side="left")
    seg_idx = segments_df.copy()
    seg_idx["i0"] = i0
    seg_idx["i1"] = i1
    return seg_idx
