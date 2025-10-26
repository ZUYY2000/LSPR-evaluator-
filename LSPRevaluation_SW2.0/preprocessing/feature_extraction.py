# -*- coding: utf-8 -*-
"""
Created on Fri Apr 25 12:01:58 2025

@author: Zu Yangyue
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from scipy.integrate import simps

class SpectraFeatureExtractor:
    def __init__(self, wavelength, extinction):
        self.wavelength = np.array(wavelength)
        self.extinction = np.array(extinction)

        #Simple interpolation for smooth processing
        self._interp_func = interp1d(self.wavelength, self.extinction, kind='cubic')

    def detect_peak(self):
        peak_idx = np.argmax(self.extinction)
        peak_wavelength = self.wavelength[peak_idx]
        peak_value = self.extinction[peak_idx]
        return peak_wavelength, peak_value

    def compute_centroid(self):
        area = simps(self.extinction, self.wavelength)
        weighted_area = simps(self.wavelength * self.extinction, self.wavelength)
        centroid = weighted_area / area
        return centroid

    def compute_fwhm(self):
        peak_val = np.max(self.extinction)
        half_max = peak_val / 2

        # 差值用于更精确找交点 Difference is used to find intersection points more accurately
        fine_wavelength = np.linspace(self.wavelength.min(), self.wavelength.max(), 1000)
        fine_extinction = self._interp_func(fine_wavelength)

        indices = np.where(fine_extinction >= half_max)[0]
        if len(indices) < 2:
            return None  # Fail to calculate FWHM
        fwhm = fine_wavelength[indices[-1]] - fine_wavelength[indices[0]]
        return fwhm

    #def compute_inflection_points(self):
        # 计算二阶导数的符号变化 Calculate the sign change of the second derivative
        #fine_wavelength = np.linspace(self.wavelength.min(), self.wavelength.max(), 1000)
        #fine_extinction = self._interp_func(fine_wavelength)
        #second_derivative = np.gradient(np.gradient(fine_extinction))

        #zero_crossings = np.where(np.diff(np.sign(second_derivative)))[0]
        #if len(zero_crossings) == 0:
         #   return None
        #inflection_wl = fine_wavelength[zero_crossings[0]]
        #return inflection_wl
    
    def compute_inflection_points_after_peak(self, peak_wavelength):
        # Fine interpolation
        fine_wavelength = np.linspace(self.wavelength.min(), self.wavelength.max(), 1000)
        fine_extinction = self._interp_func(fine_wavelength)
        second_derivative = np.gradient(np.gradient(fine_extinction))

        zero_crossings = np.where(np.diff(np.sign(second_derivative)))[0]
        if len(zero_crossings) == 0:
            return None

        inflection_points = fine_wavelength[zero_crossings]

        # Only retain the inflection point after peak_wavelength
        after_peak = inflection_points[inflection_points > peak_wavelength]
        if len(after_peak) == 0:
            return None
        return after_peak[0]  # Take the first turning point
    
    
    def extract_all_features(self):
        peak_wl, peak_val = self.detect_peak()
        centroid = self.compute_centroid()
        fwhm = self.compute_fwhm()
        inflection = self.compute_inflection_points_after_peak(peak_wl)

        return {
            "Peak_Wavelength": round(peak_wl, 2),
            "Peak_Value": round(peak_val, 3),
            "Centroid": round(centroid, 2),
            "FWHM": round(fwhm, 2) if fwhm else "N/A",
            "First_Inflection_After_Peak": round(inflection, 2) if inflection else "N/A"
        }


# == test ===
if __name__ == "__main__":
    import pandas as pd

 
