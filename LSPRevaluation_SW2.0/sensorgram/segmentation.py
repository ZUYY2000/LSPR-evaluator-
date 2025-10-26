# -*- coding: utf-8 -*-
"""
Created on Sun Aug 17 18:23:27 2025

@author: Zu Yangyue
"""

import numpy as np
import pandas as pd

def segments_to_indices(segments_df, time_array):
    t = np.asarray(time_array, dtype=float)
    T = len(t)
    s = segments_df["start_s"].to_numpy(dtype=float)
    e = segments_df["end_s"].to_numpy(dtype=float)
    i0 = np.searchsorted(t, s, side="left")
    i1 = np.searchsorted(t, e, side="left")
    i0 = np.clip(i0, 0, T)
    i1 = np.clip(i1, 0, T)
    seg_idx = segments_df.copy()
    seg_idx["i0"] = i0
    seg_idx["i1"] = i1
    valid = (seg_idx["i1"] > seg_idx["i0"])
    return seg_idx.loc[valid].reset_index(drop=True)

def compute_stats_with_gap(y, time, seg_idx_df, gap_sec=30.0):
    t = np.asarray(time, dtype=float)
    T = len(t)
    rows, nseg = [], len(seg_idx_df)
    for k, row in seg_idx_df.reset_index(drop=True).iterrows():
        i0, i1 = int(row["i0"]), int(row["i1"])
        i0 = max(0, min(i0, T)); i1 = max(0, min(i1, T))
        if i1 <= i0:
            rows.append({**row.to_dict(), "mean": np.nan, "std": np.nan, "n": 0})
            continue
        i0_eff, i1_eff = i0, i1
        if 0 < k < nseg - 1 and gap_sec > 0:
            left_cut_time  = t[i0] + gap_sec
            right_cut_time = t[i1-1] - gap_sec
            i0_eff = np.searchsorted(t, left_cut_time,  side="left")
            i1_eff = np.searchsorted(t, right_cut_time, side="right")
            i0_eff = max(i0, min(i0_eff, i1))
            i1_eff = max(i0_eff, min(i1_eff, i1))
        yy = y[i0_eff:i1_eff]
        mean = float(np.nanmean(yy)) if yy.size else np.nan
        std  = float(np.nanstd(yy))  if yy.size else np.nan
        rows.append({**row.to_dict(), "i0_eff": i0_eff, "i1_eff": i1_eff,
                     "mean": mean, "std": std, "n": int(yy.size)})
    return pd.DataFrame(rows)
