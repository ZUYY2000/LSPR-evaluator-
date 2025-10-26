# -*- coding: utf-8 -*-
"""
Created on Tue May 27 13:24:51 2025

@author: Zu Yangyue
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
import warnings

# ==== 1. 数据读取 ====
file_path = r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv"
df = pd.read_csv(file_path)
df = df[df["Wavelength"].between(400, 750)]
df = df[np.isfinite(df["Extinction"])]

x = df["Wavelength"].values
y = df["Extinction"].values

# ==== 2. 平滑函数 ====
def smooth(y, window_length=11, polyorder=3):
    win = min(window_length, len(y) - (len(y) + 1) % 2)
    if win >= polyorder + 2:
        return savgol_filter(y, win, polyorder)
    return y

# ==== 3. 阈值裁切 ====
def threshold_crop(x, y, frac=0.7, use_smoothing=True):
    if use_smoothing:
        y = smooth(y)
    peak = np.max(y)
    mask = y >= frac * peak
    return x[mask], y[mask]

# ==== 4. MSE ====
def compute_mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)

# ==== 5. 多项式拟合 ====
def poly_fit(x, y):
    best_mse = float("inf")
    best_fit = None
    best_order = None
    for order in range(2, 10):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.RankWarning)
                coeffs = np.polyfit(x, y, order)
                y_fit = np.polyval(coeffs, x)
                mse = compute_mse(y, y_fit)
                if mse < best_mse:
                    best_mse = mse
                    best_fit = y_fit
                    best_order = order
        except:
            continue
    return best_fit, best_mse, f"Poly (order={best_order})"

# ==== 6. 高斯拟合 ====
def gaussian(x, a, x0, sigma, baseline):
    return a * np.exp(-(x - x0)**2 / (2 * sigma**2)) + baseline

def gaussian_fit(x, y):
    try:
        p0 = [max(y), x[np.argmax(y)], 10, min(y)]
        popt, _ = curve_fit(gaussian, x, y, p0=p0, maxfev=10000)
        y_fit = gaussian(x, *popt)
        mse = compute_mse(y, y_fit)
        return y_fit, mse, "Gaussian"
    except:
        return np.full_like(y, np.nan), np.nan, "Gaussian (fail)"

# ==== 7. 傅里叶拟合 ====
def fourier_series(x, *a):
    ret = a[0]
    for n in range(1, int(len(a)/2)):
        ret += a[2*n-1] * np.sin(n * x) + a[2*n] * np.cos(n * x)
    return ret

def fourier_fit(x, y):
    try:
        x_norm = 2 * np.pi * (x - x.min()) / (x.max() - x.min())
        p0 = [np.mean(y)] + [0.0] * 6
        popt, _ = curve_fit(fourier_series, x_norm, y, p0=p0, maxfev=10000)
        y_fit = fourier_series(x_norm, *popt)
        mse = compute_mse(y, y_fit)
        return y_fit, mse, "Fourier"
    except:
        return np.full_like(y, np.nan), np.nan, "Fourier (fail)"

# ==== 8. 正弦拟合 ====
def sinusoidal(x, A, B, C, D):
    return A * np.sin(B * x + C) + D

def sinus_fit(x, y):
    try:
        p0 = [np.std(y), 0.01, 0, np.mean(y)]
        popt, _ = curve_fit(sinusoidal, x, y, p0=p0, maxfev=10000)
        y_fit = sinusoidal(x, *popt)
        mse = compute_mse(y, y_fit)
        return y_fit, mse, "Sinusoidal"
    except:
        return np.full_like(y, np.nan), np.nan, "Sinusoidal (fail)"

# ==== 9. 裁切 + 拟合 ====
x_crop, y_crop = threshold_crop(x, y, frac=0.7, use_smoothing=True)

fits = [
    poly_fit(x_crop, y_crop),
    gaussian_fit(x_crop, y_crop),
    fourier_fit(x_crop, y_crop),
    sinus_fit(x_crop, y_crop)
]

# ==== 10. 绘图 ====
fig, axs = plt.subplots(1, 4, figsize=(20, 5), sharex=True)

for ax, (y_fit, mse, label) in zip(axs, fits):
    ax.plot(x_crop, y_crop, label="Original", color="black")
    ax.plot(x_crop, y_fit, linestyle='--', label=f"{label}\nMSE={mse:.4g}")
    ax.set_title(label)
    ax.legend()
    ax.grid(True)

axs[0].set_ylabel("Extinction")
for ax in axs:
    ax.set_xlabel("Wavelength (nm)")

plt.tight_layout()
plt.show()
