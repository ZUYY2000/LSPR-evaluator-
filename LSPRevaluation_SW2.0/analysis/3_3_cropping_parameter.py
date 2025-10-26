# -*- coding: utf-8 -*-
"""
Multi-metric polynomial fit selector with updated FWHM and full preprocessing
Author: Zu Yangyue
Date: 2025-05-27
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import warnings
from scipy.signal import savgol_filter

# ==== 1. 数据读取与预处理 ====
file_path = r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv"
df = pd.read_csv(file_path)
df = df[df["Wavelength"].between(400, 750)]
df = df[np.isfinite(df["Extinction"])]

x = df["Wavelength"].values
y = df["Extinction"].values

# ==== 2. 平滑 + 基线矫正 ====
def smooth(y, window_length=11, polyorder=3):
    win = min(window_length, len(y) - (len(y) + 1) % 2)
    if win >= polyorder + 2:
        return savgol_filter(y, win, polyorder)
    return y

def linear_endpoint_baseline_correction(y):
    baseline = np.linspace(y[0], y[-1], len(y))
    return y - baseline

y_smooth = smooth(y)
y_corrected = linear_endpoint_baseline_correction(y_smooth)

# ==== 2. err  ====
def compute_metrics(y_true, y_pred):
    mask = y_true != 0
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    mse = mean_squared_error(y_true, y_pred)
    are = np.mean(np.abs((y_true - y_pred) / y_true))
    re = np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))
    return mse, are, re

# ==== 4. 裁切函数 ====
def fwhm_crop(x, y):
    """基于 corrected spectrum 的 FWHM 裁剪"""
    peak_idx = np.argmax(y)
    half_max = y[peak_idx] / 2

    left_idx = peak_idx
    while left_idx > 0 and y[left_idx] >= half_max:
        left_idx -= 1

    right_idx = peak_idx
    while right_idx < len(y) - 1 and y[right_idx] >= half_max:
        right_idx += 1

    return x[left_idx:right_idx + 1], y[left_idx:right_idx + 1]

def smart_crop(x, y, method="fwhm", frac=0.7):
    # 不再进行 smoothing 和 baseline，这一步传的是 corrected spectrum
    if method == "gradient":
        grad = np.gradient(y)
        left_idx = np.argmax(grad)
        right_idx = np.argmin(grad)
        if left_idx > right_idx:
            left_idx, right_idx = right_idx, left_idx

        return x[left_idx:right_idx + 1], y[left_idx:right_idx + 1]

    elif method == "fwhm":
        return fwhm_crop(x, y)

    elif method == "threshold":
        peak = np.max(y)
        mask = y >= frac * peak
        return x[mask], y[mask]

    else:
        return x, y

# ==== 5. 最优阶数搜索 ====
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

# ==== 6. 绘图 ====
crop_methods = ["fwhm", "gradient", "threshold"]
criteria = ["mse", "are", "re"]
fig, axs = plt.subplots(3, 3, figsize=(20, 12), sharex=True)

for row, method in enumerate(crop_methods):
    x_crop, y_crop = smart_crop(x, y_corrected, method=method, frac=0.7)

    for col, criterion in enumerate(criteria):
        best_order, (mse, are, re), best_fit = find_best_polynomial_fit(
            x_crop, y_crop, orders=range(2, 10), criterion=criterion
        )

        if best_fit is not None:
            axs[row, col].plot(x_crop, y_crop, label="Corrected Spectrum", color="black")
            axs[row, col].plot(x_crop, best_fit, '--', label=f"Poly Fit (order={best_order})", color="tab:blue")
            axs[row, col].set_title(
                f"{method.upper()} | {criterion.upper()} Optimized\nOrder={best_order}, MSE={mse:.4g}, ARE={are:.4g}, RE={re:.4g}"
            )
            axs[row, col].legend()
            axs[row, col].grid(True)
