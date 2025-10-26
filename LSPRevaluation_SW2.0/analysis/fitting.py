import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import simps

# === 1. 拟合模型定义 | Define fitting models ===

def gaussian_model(x, a, x0, sigma):
    """Gaussian function"""
    return a * np.exp(-(x - x0)**2 / (2 * sigma**2))

def lorentzian_model(x, a, x0, gamma):
    """Lorentzian function"""
    return a * (gamma**2 / ((x - x0)**2 + gamma**2))

def polynomial_model(x, *coeffs):
    """Polynomial model (n-th order)"""
    return np.polyval(coeffs, x)

# === 2. Gaussian 拟合 ===

def perform_gaussian_fitting(x_data, y_data):
    a_init = np.max(y_data)
    x0_init = x_data[np.argmax(y_data)]
    sigma_init = (np.max(x_data) - np.min(x_data)) / 6

    popt, _ = curve_fit(gaussian_model, x_data, y_data, p0=[a_init, x0_init, sigma_init])

    FWHM = 2 * np.sqrt(2 * np.log(2)) * abs(popt[2])

    x_fit = np.linspace(min(x_data), max(x_data), 1000)
    y_fit = gaussian_model(x_fit, *popt)
    area = simps(y_fit, x_fit)

    return {
        "Model": "Gaussian",
        "popt": popt,
        "FWHM": FWHM,
        "Area": area,
        "Fitted_Curve": (x_fit, y_fit)
    }

# === 3. Lorentzian 拟合 ===

def perform_lorentzian_fitting(x_data, y_data):
    a_init = np.max(y_data)
    x0_init = x_data[np.argmax(y_data)]
    gamma_init = (np.max(x_data) - np.min(x_data)) / 6

    popt, _ = curve_fit(lorentzian_model, x_data, y_data, p0=[a_init, x0_init, gamma_init])

    FWHM = 2 * abs(popt[2])

    x_fit = np.linspace(min(x_data), max(x_data), 1000)
    y_fit = lorentzian_model(x_fit, *popt)
    area = simps(y_fit, x_fit)

    return {
        "Model": "Lorentzian",
        "popt": popt,
        "FWHM": FWHM,
        "Area": area,
        "Fitted_Curve": (x_fit, y_fit)
    }

# === 4. Polynomial 拟合 ===

def perform_polynomial_fitting(x_data, y_data, order=3):
    """
    多项式拟合（用户可设置阶数）
    Polynomial fitting (user-defined order)
    """
    coeffs = np.polyfit(x_data, y_data, order)
    x_fit = np.linspace(min(x_data), max(x_data), 1000)
    y_fit = np.polyval(coeffs, x_fit)
    area = simps(y_fit, x_fit)

    return {
        "Model": f"Polynomial (order {order})",
        "coefficients": coeffs,
        "FWHM": None,  # 多项式不适用于FWHM
        "Area": area,
        "Fitted_Curve": (x_fit, y_fit)
    }

# === 5. testfile ===

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    x = np.linspace(400, 700, 100)
    y = gaussian_model(x, 1, 550, 20) + 0.05 * np.random.normal(size=len(x))

    # Gaussian fit test
    g_result = perform_gaussian_fitting(x, y)
    print("Gaussian Center:", g_result['popt'][1])

    # Polynomial fit test (order 4)
    p_result = perform_polynomial_fitting(x, y, order=4)
    print("Polynomial Coefficients:", p_result['coefficients'])

    # Plot
    plt.plot(x, y, label='Raw Data', linestyle='dashed')
    plt.plot(*g_result["Fitted_Curve"], label='Gaussian Fit')
    plt.plot(*p_result["Fitted_Curve"], label='Poly Fit (4th)')
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Intensity")
    plt.title("Peak Fitting Test")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
