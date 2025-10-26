# -*- coding: utf-8 -*-
"""
Updated GUI: Real-Time LSPR Processing from Shared Memory
Refactored to match offline processing logic
Author: Zu Yangyue (mod by ChatGPT)
Updated: 2025-07-08
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel,
    QHBoxLayout, QComboBox, QCheckBox, QPushButton
)
from PyQt5.QtCore import QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from multiprocessing import shared_memory

from preprocessing.preprocessing import SpectraPreprocessor
from preprocessing.feature_extraction import SpectraFeatureExtractor
from analysis.find_best_fitting_order import find_best_polynomial_fit


class QuickProcessingGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Quick LSPR Processing (FWHM / Threshold Crop + Poly Fit)")
        self.setGeometry(200, 200, 1000, 700)

        layout = QVBoxLayout()

        # === Control Bar ===
        param_layout = QHBoxLayout()

        self.crop_method_combo = QComboBox()
        self.crop_method_combo.addItems(["FWHM Crop", "Threshold Crop"])
        self.crop_method_combo.currentIndexChanged.connect(self.update_crop_method)

        self.threshold_combo = QComboBox()
        self.threshold_combo.addItems(["0.5", "0.6", "0.7", "0.8"])
        self.threshold_combo.setCurrentText("0.7")
        self.threshold_combo.currentIndexChanged.connect(self.update_threshold)

        self.smooth_box = QCheckBox("Smoothing")
        self.smooth_box.setChecked(True)
        self.baseline_box = QCheckBox("Baseline Correction")
        self.baseline_box.setChecked(True)

        self.pause_button = QPushButton("⏸️ Pause")
        self.pause_button.clicked.connect(self.toggle_pause)

        # === Add widgets ===
        param_layout.addWidget(QLabel("Crop Method:"))
        param_layout.addWidget(self.crop_method_combo)
        param_layout.addWidget(QLabel("Threshold:"))
        param_layout.addWidget(self.threshold_combo)
        param_layout.addWidget(self.smooth_box)
        param_layout.addWidget(self.baseline_box)
        param_layout.addWidget(self.pause_button)
        layout.addLayout(param_layout)

        self.result_label = QLabel("Feature results will appear here.")
        layout.addWidget(self.result_label)

        self.canvas = FigureCanvas(plt.Figure())
        layout.addWidget(self.canvas)
        self.setLayout(layout)

        # === Shared Memory Access ===
        self.shm = shared_memory.SharedMemory(name='shared_spectra')
        self.data_buffer = np.ndarray((2, 1000), dtype=np.float64, buffer=self.shm.buf)

        # === Timer ===
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_from_shared_memory)
        self.timer.start(200)

        # === Parameters ===
        self.crop_method = "FWHM"
        self.threshold = 0.7
        self.is_paused = False

    def update_crop_method(self):
        self.crop_method = "FWHM" if self.crop_method_combo.currentText() == "FWHM Crop" else "Threshold"

    def update_threshold(self):
        self.threshold = float(self.threshold_combo.currentText())

    def update_from_shared_memory(self):
        wl, ext = self.data_buffer[0, :], self.data_buffer[1, :]
        if not np.any(ext):
            return  # Empty buffer
        self.update_data(wl, ext)

    def update_data(self, wl, ext):
        try:
            # Step 1: Crop
            pre = SpectraPreprocessor(wl, ext)
            pre.remove_wavelength_range(0, 500)
            pre.remove_wavelength_range(701, np.max(wl))

            if self.crop_method == "FWHM":
                wl_crop, ext_crop = pre.auto_crop_around_peak_fwhm(
                    use_smoothing=self.smooth_box.isChecked()
                )
            else:
                wl_crop, ext_crop = pre.auto_crop_around_peak(
                    frac=self.threshold,
                    use_smoothing=self.smooth_box.isChecked()
                )

            if self.baseline_box.isChecked():
                ext_crop = SpectraPreprocessor(wl_crop, ext_crop).baseline_correction(method="linear")

            # Step 2: Polynomial Fitting
            fit_result = find_best_polynomial_fit(wl_crop, ext_crop)
            wl_fit, ext_fit = fit_result["Fitted_Curve"]

            # Step 3: Feature Extraction from fitted curve
            extractor = SpectraFeatureExtractor(wl_fit, ext_fit)
            features = extractor.extract_all_features()

        except Exception as e:
            wl_fit, ext_fit = wl_crop, ext_crop
            features = {"Error": str(e)}
            fit_result = None

        # === Plot ===
        self.canvas.figure.clear()
        ax = self.canvas.figure.add_subplot(111)
        ax.plot(wl_crop, ext_crop, label="Processed", color='orange')
        if fit_result:
            ax.plot(wl_fit, ext_fit,
                    label=f"Poly Fit (Order {fit_result['Best_Order']}, MSE={fit_result['MSE']:.3g})",
                    linestyle='--', color='blue')
        ax.legend()
        ax.grid(True)
        self.canvas.draw()

        # === Display Results ===
        text = f"<b>Extracted Features:</b><br>"
        for k, v in features.items():
            text += f"{k}: {v}<br>"
        if fit_result:
            text += f"<br><b>Polynomial Fit:</b><br>Order: {fit_result['Best_Order']}<br>MSE: {fit_result['MSE']:.4g}<br>"
        self.result_label.setText(text)

    def toggle_pause(self):
        if self.is_paused:
            self.timer.start(200)
            self.pause_button.setText("⏸️ Pause")
        else:
            self.timer.stop()
            self.pause_button.setText("▶️ Resume")
        self.is_paused = not self.is_paused

    def closeEvent(self, event):
        self.shm.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = QuickProcessingGUI()
    win.show()
    sys.exit(app.exec_())
