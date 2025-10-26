# -*- coding: utf-8 -*-
"""
Created on Sun Aug 17 18:22:12 2025

@author: Zu Yangyue
"""

import pandas as pd
import numpy as np

def read_wl_series(csv_path):
    df = pd.read_csv(csv_path, skiprows=1, header=None)
    time = df.iloc[:, 0].to_numpy(dtype=float)
    wl   = df.iloc[:, 1].to_numpy(dtype=float)
    return time, wl

def read_pump_plan(csv_path):
    df = pd.read_csv(csv_path, sep=';', engine='python', dtype=str)
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().str.strip('"').str.strip("'")
    col = {c.lower(): c for c in df.columns}
    duration_s = df[col["time"]].astype(int).to_numpy()
    start_s = np.concatenate([[0], np.cumsum(duration_s[:-1])])
    end_s   = np.cumsum(duration_s)
    out = pd.DataFrame({
        "step": df[col["step"]].to_numpy(str),
        "duration_s": duration_s.astype(int),
        "start_s": start_s.astype(float),
        "end_s": end_s.astype(float),
        "color": df[col["color"]].to_numpy(str),
    })
    if "valve" in col:       out["valve"] = df[col["valve"]].to_numpy(str)
    if "description" in col: out["description"] = df[col["description"]].to_numpy(str)
    return out
