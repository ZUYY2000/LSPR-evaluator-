# -*- coding: utf-8 -*-
"""
Created on Sun Aug 17 18:23:07 2025

@author: Zu Yangyue
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

def linear_detrend_to_mean_of_ends(y, ratio=0.05):
    n = len(y)
    k = max(1, int(n * ratio))
    head_mean = np.mean(y[:k])
    tail_mean = np.mean(y[-k:])
    baseline = np.linspace(head_mean, tail_mean, n)
    corrected = y - baseline + (head_mean + tail_mean) / 2
    return corrected

def smooth(y, sigma=10):
    return gaussian_filter1d(y, sigma=sigma)
