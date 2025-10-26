# -*- coding: utf-8 -*-
"""
Compare Raw, Precut, Smoothed+Corrected Spectrum with FWHM Highlight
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

# ==== 4. FWHM Crop ====
def fwhm_crop(x, y):
    peak_idx = np.argmax(y)
    half_max = y[peak_idx] / 2

    left_idx = peak_idx
    while left_idx > 0 and y[left_idx] >= half_max:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < len(y) - 1 and y[right_idx] >= half_max:
        right_idx += 1

    return x[left_idx:right_idx + 1], y[left_idx:right_idx + 1], x[left_idx], x[right_idx]

x_fwhm, y_fwhm, fwhm_start, fwhm_end = fwhm_crop(x_cut, y_corrected)

# ==== 5. Plot All with FWHM Highlight ====
plt.figure(figsize=(12, 7))

# Plot raw and processed curves
plt.plot(x_raw, y_raw, label="Raw Spectrum", color="gray", alpha=0.5)
plt.plot(x_cut, y_cut, label="Precut 400–750nm", color="blue", linestyle=':')
plt.plot(x_cut, y_corrected, label="Smoothed + Baseline Corrected", color="green", linewidth=2)

# Add FWHM background (light red)
plt.axvspan(fwhm_start, fwhm_end, color="#ffe6e6", alpha=0.5, label="FWHM Cropped Region")

# Plot FWHM curve
plt.plot(x_fwhm, y_fwhm, label="FWHM Cropped", color="red", linewidth=2)

plt.title("Spectrum Processing Overview with FWHM Highlight")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Extinction")
plt.legend(loc="upper right")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
