# -*- coding: utf-8 -*-
"""
Compare Raw, Precut, Smoothed+Corrected Spectrum with Multiple Threshold Cropping
Author: Zu Yangyue
Updated: 2025-05-27
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ==== 1. Load raw spectrum ====
file_path = r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv"
df = pd.read_csv(file_path)
df = df[np.isfinite(df["Extinction"])]

x_raw = df["Wavelength"].values
y_raw = df["Extinction"].values
df = df[df["Wavelength"].between(400, 750)]
# ==== 2. Precut (400–750nm) ====
mask = (x_raw >= 400) & (x_raw <= 750)
x_cut = x_raw[mask]
y_cut = y_raw[mask]

# ==== 3. Smoothing + Baseline Correction ====
def smooth(y, window_length=11, polyorder=3):
    win = min(window_length, len(y) - (len(y) + 1) % 2)
    if win >= polyorder + 2:
        return savgol_filter(y, win, polyorder)
    return y

def linear_endpoint_baseline_correction(y):
    baseline = np.linspace(y[0], y[-1], len(y))
    return y - baseline

y_smooth = smooth(y_cut)
y_corrected = linear_endpoint_baseline_correction(y_smooth)

# ==== 4. Threshold Crop ====
def threshold_crop(x, y, frac):
    peak = np.max(y)
    mask = y >= frac * peak
    return x[mask], y[mask]

# ==== 5. Plot All with Different Threshold Highlight ====
thresholds = [0.3, 0.5, 0.7, 0.9]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # 透明度可以调 alpha

plt.figure(figsize=(12, 7))

# Plot spectra
plt.plot(x_raw, y_raw, label="Raw Spectrum", color="gray", alpha=0.5)
plt.plot(x_cut, y_cut, label="Precut 400–750nm", color="blue", linestyle=':')
plt.plot(x_cut, y_corrected, label="Smoothed + Baseline Corrected", color="green", linewidth=2)

# Highlight threshold regions
for thresh, color in zip(thresholds, colors):
    x_thresh, y_thresh = threshold_crop(x_cut, y_corrected, frac=thresh)
    if len(x_thresh) > 0:
        plt.axvspan(x_thresh[0], x_thresh[-1], color=color, alpha=0.5, label=f'Threshold {int(thresh*100)}%')

plt.title("Spectrum Processing with Different Threshold Cropping")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Extinction")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
