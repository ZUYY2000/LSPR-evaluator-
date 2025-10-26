# -*- coding: utf-8 -*-
"""
Robust polynomial order selector (MSE + safe fallback)

Author: Zu Yangyue
Updated: 2025-05-07
"""

import numpy as np
from sklearn.metrics import mean_squared_error
from analysis.fitting import perform_polynomial_fitting

def find_best_polynomial_fit(x_data, y_data, orders=None):
    """
    Automatically select best polynomial order using MSE.
    Safely handles fitting failures, NaN, and bad input.

    Parameters:
    ----------
    x_data : array-like
        Wavelengths (1D)
    y_data : array-like
        Extinction values (1D)
    orders : iterable, optional
        Polynomial orders to try (default: 2 to min(8, len(x)-2))

    Returns:
    -------
    dict or None : fitting result with keys:
        - Model, coefficients, Fitted_Curve, FWHM, Area
        - Best_Order, MSE
    """

    # Convert to clean numpy arrays
    x_data = np.array(x_data, dtype=np.float64)
    y_data = np.array(y_data, dtype=np.float64)

    # Step 1: Remove NaNs and infs
    valid = np.isfinite(x_data) & np.isfinite(y_data)
    x_data = x_data[valid]
    y_data = y_data[valid]

    # Step 2: Ensure enough unique points
    if len(np.unique(x_data)) < 5:
        print("[ERROR] Too few unique x values after cleaning.")
        return None

    # Step 3: Auto limit max polynomial order
    max_order = min(8, len(x_data) - 2)
    if max_order < 2:
        print("[ERROR] Not enough data points for fitting.")
        return None
    if orders is None:
        orders = range(2, max_order + 1)

    # Init
    best_result = None
    best_order = None
    best_mse = float("inf")

    # Try each order safely
    for order in orders:
        try:
            result = perform_polynomial_fitting(x_data, y_data, order=order)
            x_fit, y_fit = result["Fitted_Curve"]

            # Interpolate fit to match x_data for MSE calc
            y_interp = np.interp(x_data, x_fit, y_fit)
            mse = mean_squared_error(y_data, y_interp)

            if mse < best_mse:
                best_result = result
                best_order = order
                best_mse = mse

        except Exception as e:
            print(f"[WARNING] Order {order} failed: {e}")
            continue

    # Return best result
    if best_result:
        best_result["Best_Order"] = best_order
        best_result["MSE"] = best_mse
        return best_result
    else:
        print("[ERROR] All polynomial fitting attempts failed.")
        return None
