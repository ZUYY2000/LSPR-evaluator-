# -*- coding: utf-8 -*-
"""
Spectra Preprocessing Module

Created on Fri Apr 25 12:29:48 2025
@author: Zu Yangyue
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression
from preprocessing.feature_extraction import SpectraFeatureExtractor

class SpectraPreprocessor:
    def __init__(self, wavelength, extinction):
        self.wavelength = np.array(wavelength, dtype=float)
        self.extinction = np.array(extinction, dtype=float)

    def _adjust_window_length(self, window_length):
        """Ensure window_length is odd and smaller than data length."""
        if window_length >= len(self.extinction):
            window_length = len(self.extinction) - 1
        if window_length % 2 == 0:
            window_length -= 1
        return max(window_length, 3)

    def remove_wavelength_range(self, wl_start, wl_end):
        """
        Remove a wavelength region between wl_start and wl_end (inclusive).
        Updates self.wavelength and self.extinction in place.
        """
        mask = (self.wavelength < wl_start) | (self.wavelength > wl_end)
        self.wavelength = self.wavelength[mask]
        self.extinction = self.extinction[mask]

    def smoothing(self, window_length=11, polyorder=3):
        """Apply Savitzky-Golay smoothing."""
        window_length = self._adjust_window_length(window_length)
        smoothed = savgol_filter(self.extinction, window_length=window_length, polyorder=polyorder)
        return smoothed

    def cropping(self, wl_min, wl_max):
        """Crop to a specified wavelength range."""
        mask = (self.wavelength >= wl_min) & (self.wavelength <= wl_max)
        return self.wavelength[mask], self.extinction[mask]

    def baseline_correction(self, method="linear"):
        """Correct baseline by linear or regression method."""
        x = self.wavelength.reshape(-1, 1)
        y = self.extinction

        if method == "linear":
            baseline = np.linspace(y[0], y[-1], len(y))
        elif method == "regression":
            model = LinearRegression()
            model.fit(x, y)
            baseline = model.predict(x)
        else:
            raise ValueError(f"Unsupported baseline method: {method}")

        corrected = y - baseline
        return corrected

    def full_preprocessing(self, wl_min=None, wl_max=None, smooth=True, baseline=True,
                           window_length=11, polyorder=3, baseline_method="linear"):
        """
        Pipeline: cropping + smoothing + baseline correction.
        If wl_min/wl_max is None, skips cropping.
        """
        wl = self.wavelength
        ext = self.extinction

        if wl_min is not None and wl_max is not None:
            wl, ext = self.cropping(wl_min, wl_max)

        if smooth:
            window_length = self._adjust_window_length(window_length)
            ext = savgol_filter(ext, window_length=window_length, polyorder=polyorder)

        if baseline:
            ext = SpectraPreprocessor(wl, ext).baseline_correction(method=baseline_method)

        return wl, ext

    def auto_crop_around_peak(self, frac=0.7, use_smoothing=True, window_length=11, polyorder=3):
        """
        自动裁剪拟合波段范围，基于 extinction 峰值的 threshold 裁切策略。
        仅执行裁剪操作，默认使用 S-G 平滑增强稳定性。

        参数：
        ----------
        frac : float
            阈值比例，保留所有 extinction ≥ frac × 最大值 的波段
            use_smoothing : bool
            是否使用已有的 Savitzky-Golay 平滑
            window_length : int
            平滑窗口大小
            polyorder : int
            平滑多项式阶数
            
            返回：
            ----------
            wl_crop : ndarray
            裁剪后的波长
            ext_crop : ndarray
            裁剪后的 extinction 值
            """
        # Step 1: pre-cut (400,750)
        mask = (self.wavelength >= 400) & (self.wavelength <= 750)
        wl = self.wavelength[mask]
        ext = self.extinction[mask]

        # Step 2: 平滑（调用已有方法）
        if use_smoothing:
            ext = SpectraPreprocessor(wl, ext).smoothing(window_length=window_length, polyorder=polyorder)

        # Step 3: 阈值裁切
        peak_val = np.max(ext)
        threshold = frac * peak_val
        crop_mask = ext >= threshold
        wl_crop = wl[crop_mask]
        ext_crop = ext[crop_mask]

        # Step 4: 去除 NaN / Inf
        valid = np.isfinite(wl_crop) & np.isfinite(ext_crop)
        return wl_crop[valid], ext_crop[valid]

    def auto_crop_around_peak_fwhm(self, use_smoothing=True, window_length=11, polyorder=3):
        """
        自动裁剪拟合波段范围，基于 FWHM（半高宽）策略。
        用于峰值附近区域拟合。默认使用 S-G 平滑提升稳健性。

        返回：
        ----------
        wl_crop : ndarray
            裁剪后的波长（基于 FWHM）
        ext_crop : ndarray
            裁剪后的 extinction 值
        """
        # Step 1: Remove <200 nm region
        mask = self.wavelength >= 200
        wl = self.wavelength[mask]
        ext = self.extinction[mask]

        # Step 2: Smoothing
        if use_smoothing:
            ext = SpectraPreprocessor(wl, ext).smoothing(window_length=window_length, polyorder=polyorder)

        # Find peak and FWHM range
        peak_idx = np.argmax(ext)
        peak_val = ext[peak_idx]
        half_max = peak_val / 2

        # Find left boundary
        left_idx = peak_idx
        while left_idx > 0 and ext[left_idx] >= half_max:
            left_idx -= 1

        # Find right boundary
        right_idx = peak_idx
        while right_idx < len(ext) - 1 and ext[right_idx] >= half_max:
            right_idx += 1

        wl_crop = wl[left_idx:right_idx + 1]
        ext_crop = ext[left_idx:right_idx + 1]

        # Final mask (clean)
        valid = np.isfinite(wl_crop) & np.isfinite(ext_crop)
        return wl_crop[valid], ext_crop[valid]


# === Test Entry ===
if __name__ == "__main__":
    df = pd.read_csv(r"D:\JENA\internship\data\standard format\raw_spectra_light_source_with_extinction_formatted_with_ext.csv")
    wl = df["Wavelength"]
    ext = df["Extinction"]

    pre = SpectraPreprocessor(wl, ext)

    # ✅ 移除 180–200 nm 异常波段
    pre.remove_wavelength_range(180, 200)

    wl_crop, ext_crop = pre.auto_crop_around_peak()

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.plot(wl_crop, ext_crop, label="Auto Cropped Spectrum", color='orange')
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Extinction")
    plt.title("Auto Crop Around λ_max (After 180–200nm Removed)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

# Test FWHM-based cropping
#wl_crop_fwhm, ext_crop_fwhm = pre.auto_crop_around_peak_fwhm()

#plt.figure(figsize=(10, 5))
#plt.plot(wl_crop_fwhm, ext_crop_fwhm, label="FWHM Cropped Spectrum", color='red')
#plt.xlabel("Wavelength (nm)")
#plt.ylabel("Extinction")
#plt.title("Auto Crop Around λ_max by FWHM (After 200nm Removed)")
#plt.legend()
#plt.grid(True, linestyle='--', alpha=0.5)
#plt.show()