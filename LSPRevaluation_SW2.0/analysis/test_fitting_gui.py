# -*- coding: utf-8 -*-
"""
Created on Fri Apr 25 16:02:51 2025

@author: Zu Yangyue
"""

import sys
import pandas as pd
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog, QComboBox
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
from analysis.fitting import SpectraFitter

class FittingTestApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spectra Fitting Test GUI")
        self.setGeometry(300, 200, 900, 700)

        self.layout = QVBoxLayout()

        self.label = QLabel("Select a CSV file and fitting method", self)
        self.layout.addWidget(self.label)

        self.combo_fit = QComboBox()
        self.combo_fit.addItems(["Gaussian", "Lorentzian"])
        self.layout.addWidget(self.combo_fit)

        self.button_select = QPushButton("📂 Select CSV File", self)
        self.button_select.clicked.connect(self.load_file)
        self.layout.addWidget(self.button_select)

        self.result_label = QLabel("", self)
        self.layout.addWidget(self.result_label)

        self.figure, self.ax = plt.subplots()
        self.canvas = FigureCanvas(self.figure)
        self.layout.addWidget(self.canvas)

        self.setLayout(self.layout)

    def load_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV File", "", "CSV Files (*.csv)")
        if file_path:
            self.label.setText(f"Selected File:\n{file_path}")
            self.analyze_file(file_path)

    def analyze_file(self, file_path):
        try:
            df = pd.read_csv(file_path)
            wavelength = df["Wavelength"]
            extinction = df["Extinction"]

            fitter = SpectraFitter(wavelength, extinction)

            fit_type = self.combo_fit.currentText()
            if fit_type == "Gaussian":
                result = fitter.fit_gaussian()
            else:
                result = fitter.fit_lorentzian()

            # 显示拟合结果
            info = f"Fitting Type: {result['Type']}\nFWHM: {result['FWHM']:.2f}\nArea: {result['Area']:.2f}"
            self.result_label.setText(info)

            # 绘图
            self.plot_fit(wavelength, extinction, result)

        except Exception as e:
            self.result_label.setText(f"Error: {str(e)}")

    def plot_fit(self, wavelength, extinction, result):
        self.ax.clear()
        self.ax.plot(wavelength, extinction, label="Original Spectrum", color='blue')
        self.ax.plot(wavelength, result["Fitted_Curve"], label=f"{result['Type']} Fit", color='red', linestyle='--')

        self.ax.set_title("Spectra Fitting Result")
        self.ax.set_xlabel("Wavelength (nm)")
        self.ax.set_ylabel("Extinction (a.u.)")
        self.ax.legend()
        self.ax.grid(True, linestyle='--', alpha=0.5)

        self.canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FittingTestApp()
    window.show()
    sys.exit(app.exec_())
