# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 18:47:58 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# converters/file_readers.py
from typing import Tuple, Optional
import os
import numpy as np
import pandas as pd
import h5py

def read_csv_head(path: str, n: int = 10) -> str:
    """读取 CSV 前 n 行（带容错编码），返回预览文本。"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = [next(f) for _ in range(n)]
        return "".join(lines)
    except Exception:
        try:
            with open(path, 'r', encoding='latin-1') as f:
                lines = [next(f) for _ in range(n)]
            return "".join(lines)
        except Exception as e:
            return f"(preview failed: {e})"

def parse_raw_light_source(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    解析“分号分隔且每行一列序列”的 raw light source：
    第1行：wavelengths；第2行：I0；第3行：D
    """
    wl, I0, D = None, None, None
    encodings = ['utf-8', 'latin-1']
    last_err = None
    for enc in encodings:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if ";" not in line:
                        continue
                    parts = [p.strip().strip('"').replace(',', '.') for p in line.split(";") if p.strip() != ""]
                    vals = []
                    for p in parts:
                        try:
                            vals.append(float(p))
                        except Exception:
                            pass
                    if not vals:
                        continue
                    if wl is None:
                        wl = vals; continue
                    if I0 is None:
                        I0 = vals; continue
                    if D is None:
                        D = vals; break
            break
        except Exception as e:
            last_err = e
            continue
    if wl is None or I0 is None or D is None:
        raise ValueError(f"Failed to parse raw light CSV: {last_err or 'missing rows (wavelengths/I0/D)'}")
    if not (len(wl) == len(I0) == len(D)):
        raise ValueError(f"Length mismatch: wavelengths({len(wl)}), I0({len(I0)}), D({len(D)}).")
    wl = np.asarray(wl, dtype=float)
    I0 = np.asarray(I0, dtype=float)
    D  = np.asarray(D, dtype=float)
    if not np.all(np.diff(wl) >= -1e-9):
        order = np.argsort(wl)
        wl, I0, D = wl[order], I0[order], D[order]
    return wl, I0, D

def load_time_series(path: str, prepend_zero_if_needed: bool = True) -> np.ndarray:
    """读取 time series（CSV 第一列），必要时在首部补 0，并做非降序修正。"""
    try:
        ts = pd.read_csv(path, usecols=[0], skiprows=1, header=None, encoding='utf-8')
    except Exception:
        ts = pd.read_csv(path, usecols=[0], header=None, encoding='utf-8', engine='python')
    arr = pd.to_numeric(ts.iloc[:, 0].astype(str).str.replace(',', '.'), errors='coerce').to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Time series file has no numeric data.")
    if prepend_zero_if_needed and (arr[0] > 1e-9):
        arr = np.insert(arr, 0, 0.0)
    arr = np.maximum.accumulate(arr)
    return arr

def load_matrix_any(path: str) -> np.ndarray:
    """
    读取 2D 矩阵：.csv/.txt（自动分隔符） | .npz | .h5(第一个2D dataset)
    返回 float32 的 2D 数组，非数置 NaN。
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.csv', '.txt'):
        try:
            df = pd.read_csv(path, header=None, sep=None, engine='python')
        except Exception:
            df = pd.read_csv(path, header=None, sep=';')
        df = df.applymap(lambda x: str(x).strip().replace(',', '.') if pd.notna(x) else x)
        X = pd.DataFrame(df).apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    elif ext == '.npz':
        arrs = np.load(path)
        key = list(arrs.keys())[0]
        A = np.array(arrs[key])
        if A.ndim == 1:
            X = A.reshape(-1, 1)
        elif A.ndim == 2:
            X = A
        else:
            raise ValueError(f"NPZ array ndim={A.ndim} not supported")
        X = X.astype(np.float32)
    elif ext == '.h5':
        with h5py.File(path, 'r') as f:
            def _first_2d(g):
                for k, v in g.items():
                    if isinstance(v, h5py.Dataset) and v.ndim == 2:
                        return v[...]
                    if isinstance(v, h5py.Group):
                        got = _first_2d(v)
                        if got is not None:
                            return got
                return None
            A = _first_2d(f)
            if A is None:
                raise ValueError("No 2D dataset found in h5.")
            X = np.array(A, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported matrix file: {ext}")
    if X.ndim != 2:
        raise ValueError(f"Matrix is not 2D (shape={X.shape}).")
    X = np.where(np.isfinite(X), X, np.nan).astype(np.float32)
    return X
