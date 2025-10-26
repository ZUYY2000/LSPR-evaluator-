# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 23:00:14 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
"""
Pump Plan 格式转换工具
可读取 .txt / .csv 格式的 pump plan 文件，自动检测分隔符与编码
输出统一列：
- step（实验步骤序号）
- duration_s（该步骤持续时间，单位秒）
- start_s / end_s（步骤在实验时间线的起止秒数）
- color（颜色标签）
可选保留 valve / description 列
"""

import pandas as pd
import numpy as np
import os

# === 辅助函数 ===
def _clean_cols_and_values(df: pd.DataFrame) -> pd.DataFrame:
    """去掉列名与字符串值中的引号与多余空格"""
    df = df.copy()
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = (
                df[c]
                .astype(str)
                .str.strip()
                .str.strip('"')
                .str.strip("'")
            )
    return df

def _try_read_csv(path: str) -> pd.DataFrame:
    """尝试用常见分隔符/编码读取 pump plan"""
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
            if df.shape[1] >= 3:  # 至少有 Step/Time/Color
                return _clean_cols_and_values(df)
        except Exception as e:
            errs.append((kw, str(e)))
    raise RuntimeError(f"无法读取 pump plan，尝试过的方式错误示例: {errs[:2]}")

# === 主函数 ===
def parse_pump_plan_segments(path: str, output_path: str = None) -> pd.DataFrame:
    """
    读取并整理 pump plan
    返回包含 step, duration_s, start_s, end_s, color
    若 output_path 不为空，则保存为 CSV
    """
    df = _try_read_csv(path)

    # 列名映射
    col_map = {}
    for c in df.columns:
        lc = c.lower()
        if lc == "time":
            col_map["Time"] = c
        elif lc == "step":
            col_map["Step"] = c
        elif lc == "color":
            col_map["Color"] = c
        elif lc in ("description", "descritption"):  # 容错拼写
            col_map["Description"] = c
        elif lc == "valve":
            col_map["Valve"] = c

    required = ["Step", "Time", "Color"]
    for r in required:
        if r not in col_map:
            raise KeyError(f"缺少必需列: {r}（现有列：{list(df.columns)}）")

    # 持续时间转换
    def _to_int_seconds(x: str) -> int:
        x = (x or "").strip()
        if not x:
            return 0
        return int(x)  # 支持前导零

    dur_s = df[col_map["Time"]].apply(_to_int_seconds).astype(int).to_numpy()
    start_s = np.concatenate([[0], np.cumsum(dur_s[:-1])])
    end_s = np.cumsum(dur_s)

    out = pd.DataFrame({
        "step": df[col_map["Step"]].astype(str).to_numpy(),
        "duration_s": dur_s,
        "start_s": start_s,
        "end_s": end_s,
        "color": df[col_map["Color"]].astype(str).to_numpy(),
    })

    if "Valve" in col_map:
        out["valve"] = df[col_map["Valve"]].astype(str).to_numpy()
    if "Description" in col_map:
        out["description"] = df[col_map["Description"]].astype(str).to_numpy()

    # 如果设置了输出路径，保存 CSV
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

# === 调试运行 ===
if __name__ == "__main__":
    pump_plan_path = r"D:\JENA\Thesis\upload\Tomas2024_5(2)_8nm_RIE\02\05_LbL_pumpplan_Ch1_PAH_Ch2_PSS_Ch3,4_buffer_20ulpermin_100s_steps_440s_layer_enlarged2_water.txt"
    output_path = r"D:\JENA\Thesis\upload\Tomas2024_5(2)_8nm_RIE\02\formatted\pump_plan_formatted_lbl.csv"  # 输出路径
    df_segments = parse_pump_plan_segments(pump_plan_path, output_path)
    print(df_segments)
