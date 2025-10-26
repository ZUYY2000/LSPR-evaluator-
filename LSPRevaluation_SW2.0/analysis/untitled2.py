# -*- coding: utf-8 -*-
"""
Multi-metric polynomial fit selector with cropping strategy comparison
Author: Zu Yangyue
Date: 2025-05-20
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import warnings
from numpy.polynomial.polynomial import Polynomial
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression

# ==== 1. pre proscessing ====
file_path = r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv"
df = pd.read_csv(file_path)
df = df[df["Wavelength"] >= 400]
df = df[df["Wavelength"] <= 750]
df = df[np.isfinite(df["Extinction"])]

x = df["Wavelength"].values
y = df["Extinction"].values

# ==== 2. err  ====
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    are = np.mean(np.abs((y_true - y_pred) / y_true))
    re = np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))
    return mse, are, re

def linear_baseline_correction(x, y):
    """Perform simple linear baseline correction: fit line and subtract."""
    x_reshape = x.reshape(-1, 1)
    model = LinearRegression()
    model.fit(x_reshape, y)
    baseline = model.predict(x_reshape)
    corrected = y - baseline
    return corrected

# ==== 3. crop function ====
def smart_crop(x, y, method="fwhm", frac=0.5, use_smoothing=True, window_length=11, polyorder=3):
    mask = x >= 400
    x, y = x[mask], y[mask]
    
    if use_smoothing:
        win = min(window_length, len(y) - (len(y) + 1) % 2)
        if win >= polyorder + 2:
            y = savgol_filter(y, win, polyorder)

    if method == "fwhm":
        peak_idx = np.argmax(y)
        half_max = y[peak_idx] / 2
        left_idx = np.where(y[:peak_idx] < half_max)[0][-1] if np.any(y[:peak_idx] < half_max) else 0
        right_idx = peak_idx + np.where(y[peak_idx:] < half_max)[0][0] if np.any(y[peak_idx:] < half_max) else len(y) - 1
        return x[left_idx:right_idx + 1], y[left_idx:right_idx + 1]


    elif method == "threshold":
        peak = np.max(y)
        mask = y >= frac * peak
        return x[mask], y[mask]

    else:
        return x, y

# ==== 4. find best order ====
def find_best_polynomial_fit(x, y, orders=range(2, 10), criterion="mse"):
    best_order = None
    best_metrics = (np.inf, np.inf, np.inf)
    best_fit = None

    for order in orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.RankWarning)
                coeffs = np.polyfit(x, y, order)
                y_fit = np.polyval(coeffs, x)
                mse, are, re = compute_metrics(y, y_fit)

                if ((criterion == "mse" and mse < best_metrics[0]) or
                    (criterion == "are" and are < best_metrics[1]) or
                    (criterion == "re" and re < best_metrics[2])):
                    best_metrics = (mse, are, re)
                    best_order = order
                    best_fit = y_fit
        except:
            continue

    return best_order, best_metrics, best_fit

# ==== 5. plot ====
crop_methods = ["fwhm", "threshold"]
criteria = ["mse", "are", "re"]
fig, axs = plt.subplots(2, 3, figsize=(15, 12), sharex=True)

for row, method in enumerate(crop_methods):
    x_crop, y_crop = smart_crop(x, y, method=method, frac=0.7, use_smoothing=True)
    y_crop = linear_baseline_correction(x_crop, y_crop)
    
    for col, criterion in enumerate(criteria):
        best_order, (mse, are, re), best_fit = find_best_polynomial_fit(
            x_crop, y_crop, orders=range(2, 10), criterion=criterion
        )

        axs[row, col].plot(x_crop, y_crop, label="Original", color="black")
        axs[row, col].plot(x_crop, best_fit, '--', label=f"Poly Fit (order={best_order})")
        axs[row, col].set_title(
            f"{method.upper()} | {criterion.upper()} Optimized\nOrder={best_order}, MSE={mse:.4g}, ARE={are:.4g}, RE={re:.4g}"
        )
        axs[row, col].legend()
        axs[row, col].grid(True)

for ax in axs[-1]:
    ax.set_xlabel("Wavelength (nm)")

plt.tight_layout()
plt.show()
