# -*- coding: utf-8 -*-
"""
Polynomial Fit with Baseline-Corrected FWHM Cropping (Finalized Version)
Author: Zu Yangyue
Updated: 2025-05-27
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.signal import savgol_filter
import warnings

# ==== 1. Load Data ====
file_path = r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv"
df = pd.read_csv(file_path)
df = df[df["Wavelength"].between(400, 750)]
df = df[np.isfinite(df["Extinction"])]

x = df["Wavelength"].values
y = df["Extinction"].values

# ==== 2. Smoothing ====
def smooth(y, window_length=11, polyorder=3):
    win = min(window_length, len(y) - (len(y) + 1) % 2)
    if win >= polyorder + 2:
        return savgol_filter(y, win, polyorder)
    return y

# ==== 3. Linear Endpoint Baseline Correction ====
def linear_endpoint_baseline_correction(y):
    baseline = np.linspace(y[0], y[-1], len(y))
    return y - baseline

# ==== 4. Smart Cropping ====
def fwhm_crop(x, y):
    peak_idx = np.argmax(y)
    half_max = y[peak_idx] / 2

    left_idx = peak_idx
    while left_idx > 0 and y[left_idx] >= half_max:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < len(y) - 1 and y[right_idx] >= half_max:
        right_idx += 1

    return x[left_idx:right_idx + 1], y[left_idx:right_idx + 1]

def threshold_crop(x, y, frac=0.7):
    peak = np.max(y)
    mask = y >= frac * peak
    return x[mask], y[mask]

# ==== 5. Polynomial Fit ====
def find_best_polynomial_fit(x, y, orders=range(2, 10)):
    best_order = None
    best_mse = np.inf
    best_fit = None

    for order in orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.RankWarning)
                coeffs = np.polyfit(x, y, order)
                y_fit = np.polyval(coeffs, x)
                mse = mean_squared_error(y, y_fit)

                if mse < best_mse:
                    best_mse = mse
                    best_order = order
                    best_fit = y_fit
        except:
            continue

    return best_order, best_mse, best_fit

# ==== 6. Plotting ====
methods = {
    "fwhm": fwhm_crop,
    "threshold": lambda x, y: threshold_crop(x, y, frac=0.7)
}

fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharex=True)

# Step 1: Preprocess once
y_smooth = smooth(y)
y_corrected = linear_endpoint_baseline_correction(y_smooth)

# Step 2: Crop and fit for each method
for i, (method, crop_fn) in enumerate(methods.items()):
    x_crop, y_crop = crop_fn(x, y_corrected)
    best_order, best_mse, best_fit = find_best_polynomial_fit(x_crop, y_crop)

    axs[i].plot(x_crop, y_crop, label="Corrected Spectrum", color="black")
    axs[i].plot(x_crop, best_fit, '--', label=f"Poly Fit (order={best_order})", color="tab:blue")
    axs[i].set_title(
        f"{method.upper()} | MSE Optimized\nOrder={best_order}, MSE={best_mse:.4g}"
    )
    axs[i].legend()
    axs[i].grid(True)

axs[0].set_ylabel("Extinction")
for ax in axs:
    ax.set_xlabel("Wavelength (nm)")

plt.tight_layout()
plt.show()
