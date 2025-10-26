# -*- coding: utf-8 -*-
"""
Created on Mon Sep  8 20:44:12 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
"""
Quick ENSLSPR spectrum test (no HDF5)
直接读取：
- Wavelength.csv
- I0.csv
- D.csv
- Intensity.csv   (单条光谱强度)

输出：
- Extinction.csv  (两列：Wavelength, Extinction)
- Extinction.png  (光谱图)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======= 修改这里，换成你的实际路径 =======
WL_CSV       = r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\24.6-3d\0908enslspr\wavelengths.csv"
I0_CSV       = r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\24.6-3d\0908enslspr\light_intensity.csv"
D_CSV        = r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\24.6-3d\0908enslspr\dark_intensity.csv"
INTENSITY_CSV= r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\raw_spectra_extinction.csv"   # 单条光谱强度
OUT_CSV      = r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\24.6-3d\0908enslspr\wl_extinction.csv"
OUT_PNG      = r"D:\JENA\Thesis\upload\01 - As received\2025_3_28_16_20__04_bS\24.6-3d\0908enslspr\wl_ext.png"

# ===== 工具函数 =====
def load_single_column(path: str) -> np.ndarray:
    """读取一列 (跳过表头)，如果是多列只取第一列"""
    df = pd.read_csv(path, sep=None, engine="python", header=0)
    arr = df.iloc[:, 0].to_numpy(dtype=float).ravel()
    return arr

def load_first_row(path: str) -> np.ndarray:
    """读取矩阵的第11行"""
    df = pd.read_csv(path, sep=None, engine="python", header=None)
    arr = df.iloc[10, :].to_numpy(dtype=float).ravel()
    return arr

def calc_extinction(I: np.ndarray, I0: np.ndarray, D: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ext = -np.log10((I - D) / (I0 - D))
        ext[~np.isfinite(ext)] = np.nan
    return ext


# ===== 主流程 =====
def main():
    wl = load_single_column(WL_CSV)
    I0 = load_single_column(I0_CSV)
    D  = load_single_column(D_CSV)
    I  = load_first_row(INTENSITY_CSV)   # 只取第一行

    print(f"[debug] shapes: wl={wl.shape}, I0={I0.shape}, D={D.shape}, I={I.shape}")

    if not (len(wl) == len(I0) == len(D) == len(I)):
        raise ValueError(f"Length mismatch: wl={len(wl)}, I0={len(I0)}, D={len(D)}, I={len(I)}")

    ext = calc_extinction(I, I0, D)

    # 保存 CSV
    out_df = pd.DataFrame({"Wavelength_nm": wl, "Extinction": ext})
    out_df.to_csv(OUT_CSV, index=False, float_format="%.9g")
    print(f"[ok] Extinction saved to {OUT_CSV}")

    # 保存 PNG
    plt.figure(figsize=(7,3.6))
    plt.plot(wl, ext)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Extinction (a.u.)")
    plt.title("ENSLSPR spectrum (from CSV)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=180)
    print(f"[ok] Plot saved to {OUT_PNG}")
    # plt.show()

if __name__ == "__main__":
    main()