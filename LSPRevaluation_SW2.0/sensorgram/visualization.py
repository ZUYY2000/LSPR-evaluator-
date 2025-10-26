# -*- coding: utf-8 -*-
"""
Created on Sun Aug 17 18:24:26 2025

@author: Zu Yangyue
"""

import matplotlib.pyplot as plt

def plot_segments(time, y, seg_stats, gap_sec=30.0, ylabel="λ_max (nm)"):
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(time, y, color='black', lw=1)
    for i, r in seg_stats.reset_index(drop=True).iterrows():
        i0, i1, i0_eff, i1_eff = int(r["i0"]), int(r["i1"]), int(r["i0_eff"]), int(r["i1_eff"])
        c = r["color"] if isinstance(r["color"], str) and len(r["color"])>0 else "#cccccc"
        if i1 > i0:
            ax.axvspan(time[i0], time[i1-1], color=c, alpha=0.2)
            if 0 < i < len(seg_stats)-1 and gap_sec > 0:
                if i0_eff > i0: ax.axvspan(time[i0], time[i0_eff-1], color="#999999", alpha=0.25)
                if i1_eff < i1: ax.axvspan(time[i1_eff], time[i1-1], color="#999999", alpha=0.25)
            if i1_eff > i0_eff:
                ax.hlines(r["mean"], time[i0_eff], time[i1_eff-1], colors=c, lw=2)
    ax.set_title(f"Segments with gap ±{gap_sec:.0f}s")
    ax.set_xlabel("Time (s)"); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    plt.show()
