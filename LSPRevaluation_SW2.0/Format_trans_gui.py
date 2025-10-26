import os
import numpy as np
import pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QMainWindow, QPushButton,
    QVBoxLayout, QWidget, QLabel, QTextEdit
)

class LSPRSeriesExporter(QMainWindow):
    """
    Load the raw light source CSV (messy format with semicolon-separated values)
    and a time-series CSV (use only the first column),
    then export FOUR standalone CSV files:
      1) wavelengths.csv       (column: wavelength_nm)
      2) light_intensity.csv   (column: I0)
      3) dark_intensity.csv    (column: D)
      4) time_series.csv       (column: time_s)
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSPR Series Exporter (CSV-only)")
        self.setGeometry(100, 100, 800, 600)

        self.text_output = QTextEdit()
        self.text_output.setReadOnly(True)

        self.btn_raw = QPushButton("Select Raw Light Source CSV (messy format)")
        self.btn_time = QPushButton("Select Time Series CSV (first column only)")
        self.btn_outdir = QPushButton("Select Output Folder")
        self.btn_run = QPushButton("Export CSV Files")

        self.btn_raw.clicked.connect(self.select_raw)
        self.btn_time.clicked.connect(self.select_time)
        self.btn_outdir.clicked.connect(self.select_output)
        self.btn_run.clicked.connect(self.export_csvs)

        self.raw_path = ""
        self.time_path = ""
        self.output_dir = ""

        layout = QVBoxLayout()
        layout.addWidget(self.btn_raw)
        layout.addWidget(self.btn_time)
        layout.addWidget(self.btn_outdir)
        layout.addWidget(self.btn_run)
        layout.addWidget(QLabel("Output Log:"))
        layout.addWidget(self.text_output)

        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

    def select_raw(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Raw CSV", "", "CSV Files (*.csv)")
        if file_path:
            self.raw_path = file_path
            self.text_output.append(f"✅ Raw CSV loaded:\n{file_path}")

    def select_time(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Time Series CSV", "", "CSV Files (*.csv)")
        if file_path:
            self.time_path = file_path
            self.text_output.append(f"✅ Time Series CSV loaded:\n{file_path}")

    def select_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_dir = folder
            self.text_output.append(f"📁 Output folder selected:\n{folder}")

    @staticmethod
    def _load_time_series(path: str) -> np.ndarray:
        try:
            ts = pd.read_csv(path, usecols=[0], skiprows=1, header=None).iloc[:, 0].astype(float).to_numpy()
        except Exception:
            ts = pd.read_csv(path, usecols=[0], header=None).iloc[:, 0].astype(float).to_numpy()
        # 在开头加一个 0
        ts = np.insert(ts, 0, 0.0)
        return ts

    @staticmethod
    def _parse_raw_light_source(path: str):
        """
        Parse messy raw CSV where values are semicolon-separated strings.
        Expected structure:
        - One line with Wavelengths (semicolon separated)
        - One line with Light Intensity (I0)
        - One line with Dark Intensity (D)
        """
        wavelengths, I0, D = None, None, None
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if ";" in line:
                    # Remove quotes, split by semicolon
                    values = [float(x.strip().strip('"')) for x in line.split(";") if x.strip() != ""]
                    if wavelengths is None:
                        wavelengths = values
                    elif I0 is None:
                        I0 = values
                    elif D is None:
                        D = values
        if wavelengths is None or I0 is None or D is None:
            raise ValueError("Failed to parse raw CSV: could not find all three value rows (wavelengths, I0, D).")
        if not (len(wavelengths) == len(I0) == len(D)):
            raise ValueError(
                f"Length mismatch: wavelengths({len(wavelengths)}), I0({len(I0)}), D({len(D)})."
            )
        return np.array(wavelengths), np.array(I0), np.array(D)

    def export_csvs(self):
        try:
            if not self.raw_path or not self.time_path or not self.output_dir:
                raise ValueError("Please select the raw CSV, time CSV, and output folder before exporting.")

            # --- Load files ---
            time_series = self._load_time_series(self.time_path)
            wavelengths, I0, D = self._parse_raw_light_source(self.raw_path)

            # --- Build DataFrames ---
            df_time = pd.DataFrame({"time_s": time_series})
            df_wave = pd.DataFrame({"wavelength_nm": wavelengths})
            df_I0   = pd.DataFrame({"I0": I0})
            df_D    = pd.DataFrame({"D": D})

            # --- File paths ---
            ts_path  = os.path.join(self.output_dir, "time_series.csv")
            wl_path  = os.path.join(self.output_dir, "wavelengths.csv")
            i0_path  = os.path.join(self.output_dir, "light_intensity.csv")
            d_path   = os.path.join(self.output_dir, "dark_intensity.csv")

            # --- Save CSVs ---
            df_time.to_csv(ts_path, index=False)
            df_wave.to_csv(wl_path, index=False)
            df_I0.to_csv(i0_path, index=False)
            df_D.to_csv(d_path, index=False)

            self.text_output.append(
                "\n✅ Exported CSV files:"\
                f"\n- {ts_path}"\
                f"\n- {wl_path}"\
                f"\n- {i0_path}"\
                f"\n- {d_path}"
            )
            self.text_output.append(
                f"\n📋 Shapes:\n- time: {df_time.shape}\n- wavelengths: {df_wave.shape}\n- I0: {df_I0.shape}\n- D: {df_D.shape}"
            )

            note_path = os.path.join(self.output_dir, "_export_note.txt")
            with open(note_path, "w", encoding="utf-8") as f:
                f.write(
                    "LSPR Series Exporter (CSV-only)\n"
                    f"Export time: {datetime.now().isoformat()}\n"
                    f"Raw source: {self.raw_path}\n"
                    f"Time source: {self.time_path}\n"
                    "Outputs: time_series.csv, wavelengths.csv, light_intensity.csv, dark_intensity.csv\n"
                )
            self.text_output.append(f"📝 Wrote note: {note_path}")

        except Exception as e:
            self.text_output.append(f"❌ Error: {str(e)}")


if __name__ == '__main__':
    import sys
    app = QApplication(sys.argv)
    win = LSPRSeriesExporter()
    win.show()
    sys.exit(app.exec_())
