# -*- coding: utf-8 -*-
"""
Sensorgram Segmentation + ENSLSPR click-to-spectrum

新增点：
1) Pump plan 的 Description（英文物质名）在主图 x 轴上方自动标注（fontsize=5）；
   - 只在数据点数 <= 5000 时绘制；
   - 文字颜色采用 pump_plan 的 color 列；
   - 标注可交互：双击可编辑文本；右键可 Edit/Delete。
2) “Keep labels” 改为下拉菜单（Labels ▾），可分别勾选：
   - Mean ± Std
   - Substance (EN)

回看光谱优化（不改动 sensorgram 构建/分段核心逻辑）：
- 点击 𝓖 选点：只算一次 extinction（RawPickCache），后续 Spectrum Proc 改变只对已选曲线做现场处理（ProcPickCache），不重跑主流程。
- 底部光谱添加峰位虚线与半透明水平参考线。
"""

import os
import sys
from datetime import datetime
from itertools import cycle
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import h5py
from matplotlib.patches import Rectangle 

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QCheckBox, QDoubleSpinBox,
    QGroupBox, QTextEdit, QMessageBox, QSplitter, QStatusBar,
    QTreeWidget, QTreeWidgetItem, QSizePolicy, QProgressDialog, QFrame,
    QShortcut, QToolButton, QMenu, QAction, QInputDialog, QRadioButton, QActionGroup,
    QButtonGroup, QAbstractItemView, QWidgetAction   # ← 修复：需要这个
)
from PyQt5.QtCore import Qt, QTimer, QSize, QPoint
from PyQt5.QtGui import QFontDatabase, QFont, QKeySequence,QColor

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
from matplotlib.text import Text  # === NEW ===

# ===== 你的工程模块 =====
from sensorgram.preprocessing import smooth, linear_detrend_to_mean_of_ends
from sensorgram.segmentation import segments_to_indices, compute_stats_with_gap

# QuickProcessing 相关
from preprocessing.preprocessing import SpectraPreprocessor
from preprocessing.feature_extraction import SpectraFeatureExtractor
from analysis.find_best_fitting_order import find_best_polynomial_fit

# ---------- Minimal Palette & DnD table (local to this file) ----------
from PyQt5.QtWidgets import QDialog, QGridLayout, QLineEdit, QTableView, QFormLayout
from PyQt5.QtGui import QDrag, QPainter, QPixmap, QStandardItemModel, QStandardItem
from PyQt5.QtCore import QMimeData

# --- use your shared palette widgets; fallback to local mini ones if missing ---
try:
    from GUI.widgets.color_palette import ColorPalette, PALETTE_SPEC, ColorPickerButton
except Exception:
    # 回退：沿用当前文件里的 MiniColorPalette 和本地 PALETTE_SPEC_LOCAL
    ColorPalette = MiniColorPalette
    PALETTE_SPEC = PALETTE_SPEC_LOCAL
    class ColorPickerButton(QToolButton):
        # 极简回退：只显示一个不可拖拽的按钮，点击无效果，避免崩溃
        def __init__(self, initial="#9BC2E6", size=22, parent=None):
            super().__init__(parent)
            self.setEnabled(False)


PALETTE_SPEC_LOCAL = [
    ("#AEAAAA", "CB buffer"),
    ("#9BC2E6", "capture"),
    ("#D0CECE", "5xSSC or other running buffer"),
    ("#FFD966", "MCH"),
    ("#F8CBAD", "Salmon sperm"),
    ("#F09156", "BSA"),
    ("#F5A393", "negativ control"),
    ("#A9D08E", "analyte - proteine"),
    ("#92D050", "analyte - DNA"),
    ("#FFC000", "regeneration / HCl"),
]

def _darken_hex(hexs: str, factor: float = 0.7) -> str:
    """让颜色变深，factor∈(0,1)，越小越深；非法输入返回原色或灰。"""
    try:
        hexs = (hexs or "").strip()
        if not (hexs.startswith("#") and len(hexs) in (7, 9)):
            return "#555555"
        r = int(hexs[1:3], 16); g = int(hexs[3:5], 16); b = int(hexs[5:7], 16)
        r = max(0, min(255, int(r * factor)))
        g = max(0, min(255, int(g * factor)))
        b = max(0, min(255, int(b * factor)))
        return f"#{r:02X}{g:02X}{b:02X}"
    except Exception:
        return "#555555"
def _looks_like_hex_local(s: str) -> bool:
    s = (s or "").strip()
    if len(s) not in (4, 7) or not s.startswith("#"): return False
    try:
        int(s[1:], 16); return True
    except Exception:
        return False

class MiniDraggableSwatch(QLabel):
    def __init__(self, color_hex: str, label: str, size: int=20, parent=None):
        super().__init__(parent)
        self.color = color_hex; self.setToolTip(label or color_hex)
        self.setFixedSize(QSize(size, size))
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(f"background:{color_hex}; border:1px solid rgba(0,0,0,0.25); border-radius:4px;")
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            drag = QDrag(self); mime = QMimeData(); mime.setText(self.color); drag.setMimeData(mime)
            pm = QPixmap(self.size()); pm.fill(Qt.transparent)
            p = QPainter(pm); p.fillRect(0,0,self.width(),self.height(), self.palette().window()); p.end()
            drag.setPixmap(pm); drag.exec_(Qt.CopyAction)

class MiniColorPalette(QWidget):
    def __init__(self, items=None, parent=None):
        super().__init__(parent)
        items = items or PALETTE_SPEC_LOCAL
        grid = QGridLayout(self); grid.setContentsMargins(6,6,6,6); grid.setSpacing(6)
        ncol=5
        for i,(hex_color,label) in enumerate(items):
            r,c = divmod(i,ncol)
            grid.addWidget(MiniDraggableSwatch(hex_color,label, size=20), r,c)
        ttl = QLabel("Palette (drag → color cells)")
        ttl.setStyleSheet("color:#555; font-size:12px;")
        grid.addWidget(ttl, (len(items)+ncol-1)//ncol, 0, 1, ncol)

class MiniDroppableTable(QTableView):
    """Accept drop of '#RRGGBB' into 'color' column; supports multi-selection."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setSelectionBehavior(QTableView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
    def dragEnterEvent(self, e):
        if e.mimeData().hasText() and _looks_like_hex_local(e.mimeData().text()): e.acceptProposedAction()
        else: e.ignore()
    def dragMoveEvent(self, e):
        if e.mimeData().hasText() and _looks_like_hex_local(e.mimeData().text()): e.acceptProposedAction()
        else: e.ignore()
    def dropEvent(self, e):
        txt = e.mimeData().text().strip()
        if not _looks_like_hex_local(txt): e.ignore(); return
        idx = self.indexAt(e.pos())
        model = self.model()
        if not model: e.ignore(); return
        # collect targets
        targets = []
        sel = self.selectionModel()
        if sel and idx.isValid() and idx in sel.selectedIndexes():
            targets = sel.selectedRows()
        elif idx.isValid():
            targets = [idx.sibling(idx.row(), 3)]  # color col index=3
        changed=False
        for r in targets:
            color_index = r.sibling(r.row(), 3)
            changed |= model.setData(color_index, txt, Qt.EditRole)
        if changed: e.acceptProposedAction()
        else: e.ignore()


# -------------------- 小工具 --------------------
def _parse_mpl_color(s, fallback="#cccccc"):
    import matplotlib.colors as mcolors
    if not isinstance(s, str) or not s.strip():
        return fallback
    try:
        mcolors.to_rgba(s.strip())
        return s.strip()
    except Exception:
        return fallback


def _calc_extinction(I0, D, I):
    with np.errstate(divide='ignore', invalid='ignore'):
        ext = -np.log10((I - D) / (I0 - D))
        ext = np.where(np.isfinite(ext), ext, np.nan)
    return ext


# -------------------- 数据类（用于缓存 Key） --------------------
@dataclass(frozen=True)
class SpectrumParams:
    method: str          # "FWHM" or "Threshold"
    threshold: float     # used when method == "Threshold"
    smoothing: bool
    baseline: bool
    wl_min: float
    wl_max: float

    def to_key(self) -> Tuple:
        return (self.method, round(self.threshold, 6), int(self.smoothing),
                int(self.baseline), float(self.wl_min), float(self.wl_max))


# -------------------- HDF5 数据提供者 --------------------
class SpectrumProvider:
    TIME_CANDIDATES = [
        "/data/time_series", "time_series",
        "/data/sensorgram/time_s", "/data/time", "time",
    ]
    WL_CANDIDATES = [
        "/data/wavelengths", "wavelengths",
        "/data/ensLSPR/wavelength", "/data/wavelength", "wavelength",
    ]
    INTENSITY_MATRIX_CANDS = [
        "/data/raw_spectra_extinction", "raw_spectra_extinction",   # 实为 intensity
        "/data/intensity", "intensity",
        "/data/ensLSPR/I", "/data/I", "I",
    ]
    I0_CANDS = [
        "/data/light_intensity", "light_intensity",
        "/data/ensLSPR/I0", "/data/I0", "I0",
    ]
    D_CANDS = [
        "/data/dark_intensity", "dark_intensity",
        "/data/ensLSPR/D", "/data/D", "D",
    ]

    def __init__(self):
        self.h5: Optional[h5py.File] = None
        self.path: str = ""
        self.time = None
        self.wavelength = None
        self.I_ds: Optional[h5py.Dataset] = None
        self.I0 = None
        self.D = None
        self.index_map = None
        self.row_cache: Dict[int, np.ndarray] = {}

    def open(self, path):
        self.close()
        self.h5 = h5py.File(path, "r")
        self.path = path

        self.time = np.asarray(self._read_first_available(self.TIME_CANDIDATES)).squeeze()
        self.wavelength = np.asarray(self._read_first_available(self.WL_CANDIDATES)).squeeze()

        self.I_ds = self._get_dataset(self.INTENSITY_MATRIX_CANDS)
        if self.I_ds is None:
            raise KeyError(f"Missing intensity matrix. Tried: {self.INTENSITY_MATRIX_CANDS}")
        if not isinstance(self.I_ds, h5py.Dataset) or self.I_ds.ndim != 2:
            raise ValueError("Intensity dataset must be a 2D dataset of shape [N_time, N_wl].")

        self.I0 = np.asarray(self._read_first_available(self.I0_CANDS)).squeeze()
        self.D  = np.asarray(self._read_first_available(self.D_CANDS)).squeeze()

        if self.I_ds.shape[1] != self.wavelength.size:
            raise ValueError(f"Wavelength length ({self.wavelength.size}) != intensity width ({self.I_ds.shape[1]}).")
        if self.I0.size != self.wavelength.size or self.D.size != self.wavelength.size:
            raise ValueError("I0/D length must match wavelength length.")

        self.index_map = self._read_optional(["/data/sensorgram/index_map", "index_map"])
        self.row_cache.clear()

    def close(self):
        if self.h5 is not None:
            try:
                self.h5.close()
            except Exception:
                pass
        self.h5 = None
        self.path = ""
        self.time = None
        self.wavelength = None
        self.I_ds = None
        self.I0 = None
        self.D = None
        self.index_map = None
        self.row_cache.clear()

    def _read_optional(self, candidates):
        if self.h5 is None:
            return None
        for p in candidates:
            try:
                if p in self.h5 and isinstance(self.h5[p], h5py.Dataset):
                    return self.h5[p][:]
                if p.startswith("/") and p[1:] in self.h5 and isinstance(self.h5[p[1:]], h5py.Dataset):
                    return self.h5[p[1:]][:]
            except Exception:
                continue
        return None

    def _read_first_available(self, candidates):
        if self.h5 is None:
            raise RuntimeError("HDF5 not opened.")
        for p in candidates:
            if p in self.h5 and isinstance(self.h5[p], h5py.Dataset):
                return self.h5[p][:]
            if p.startswith("/") and p[1:] in self.h5 and isinstance(self.h5[p[1:]], h5py.Dataset):
                return self.h5[p[1:]][:]
        raise KeyError(f"Missing datasets: tried {candidates}")

    def _get_dataset(self, candidates):
        if self.h5 is None:
            return None
        for p in candidates:
            if p in self.h5 and isinstance(self.h5[p], h5py.Dataset):
                return self.h5[p]
            if p.startswith("/") and p[1:] in self.h5 and isinstance(self.h5[p[1:]], h5py.Dataset):
                return self.h5[p[1:]]
        return None

    def get_time_array(self):
        return np.asarray(self.time).squeeze()

    def get_wavelength(self):
        return np.asarray(self.wavelength).squeeze()

    def _row_extinction_from_I(self, irow: int):
        I_row = np.asarray(self.I_ds[irow, :]).squeeze()
        ext = _calc_extinction(self.I0, self.D, I_row)
        return self.wavelength, ext

    def get_spectrum_by_time_x(self, x):
        if self.time is None or self.wavelength is None or self.I_ds is None:
            raise RuntimeError("HDF5 not ready; load an HDF5 first.")
        idx = int(np.clip(np.searchsorted(self.time, float(x)), 0, len(self.time)-1))
        row = int(self.index_map[idx]) if self.index_map is not None else idx
        if row in self.row_cache:
            return idx, self.wavelength, self.row_cache[row]
        wl, ext = self._row_extinction_from_I(row)
        self.row_cache[row] = ext
        return idx, wl, ext

    def get_spectrum_by_index(self, idx: int):
        if self.time is None or self.wavelength is None or self.I_ds is None:
            raise RuntimeError("HDF5 not opened or missing datasets.")
        idx = int(np.clip(idx, 0, len(self.time)-1))
        row = int(self.index_map[idx]) if self.index_map is not None else idx
        if row in self.row_cache:
            return idx, self.wavelength, self.row_cache[row]
        wl, ext = self._row_extinction_from_I(row)
        self.row_cache[row] = ext
        return idx, wl, ext


# -------------------- 底部光谱面板 --------------------
class SpectrumPanel(QWidget):
    """底部光谱画布（特征文本由主窗左下显示）"""
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0,0,0,0); lay.setSpacing(6)
        self.fig = Figure(figsize=(8,3), constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)
        lay.addWidget(self.canvas, 1)

        # 默认参数
        self.crop_method = "FWHM"   # or "Threshold"
        self.threshold = 0.7
        self.use_smoothing = True
        self.use_baseline = True
        self.wl_range = (400, 700)

        self.last_spectrum_data = None  # (wl, ext)

    def set_processing_params(self, method, threshold, smoothing, baseline, wl_min=None, wl_max=None):
        self.crop_method = method
        self.threshold = threshold
        self.use_smoothing = smoothing
        self.use_baseline = baseline
        if wl_min is not None and wl_max is not None and wl_min < wl_max:
            self.wl_range = (wl_min, wl_max)

    def clear_plot(self, title="ENSLSPR Spectrum (Wavelength vs Extinction)"):
        self.fig.clear()
        ax = self.fig.add_subplot(1,1,1)
        ax.set_title(title); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Extinction (a.u.)")
        ax.grid(alpha=0.3)
        self.canvas.draw_idle()
        self.last_spectrum_data = None

    @staticmethod
    def process_spectrum_for_peak(
        wl, ext, *, method="FWHM", threshold=0.7, smoothing=True, baseline=True, wl_range=(400,700)
    ):
        wl = np.asarray(wl).squeeze(); ext = np.asarray(ext).squeeze()
        if wl.ndim != 1 or ext.ndim != 1 or len(wl) != len(ext):
            raise ValueError("Invalid spectrum shape.")

        pre = SpectraPreprocessor(wl, ext)

        # —— 使用布尔掩码精确裁剪到 wl_range —— #
        wl_min, wl_max = wl_range
        mask = np.isfinite(wl) & (wl >= wl_min) & (wl <= wl_max)
        wl_use, ext_use = wl[mask], ext[mask]
        pre = SpectraPreprocessor(wl_use, ext_use)

        # FWHM or Threshold
        if method == "FWHM":
            wl_crop, ext_crop = pre.auto_crop_around_peak_fwhm(use_smoothing=smoothing)
        else:
            wl_crop, ext_crop = pre.auto_crop_around_peak(frac=float(threshold), use_smoothing=smoothing)

        # 基线
        if baseline:
            ext_crop = SpectraPreprocessor(wl_crop, ext_crop).baseline_correction(method="linear")

        # 特征 + 拟合
        features = SpectraFeatureExtractor(wl_crop, ext_crop).extract_all_features()
        fit = None
        try:
            fit = find_best_polynomial_fit(wl_crop, ext_crop)
            wl_fit, ext_fit = fit["Fitted_Curve"]
            features = SpectraFeatureExtractor(wl_fit, ext_fit).extract_all_features()
        except Exception:
            pass

        peak = float(features.get("Peak_Wavelength", np.nan))
        return dict(wl_crop=wl_crop, ext_crop=ext_crop, fit=fit, features=features, peak=peak)

    def _features_html(self, out, label_text=None):
        lines = []
        if label_text:
            lines.append(f"<b>{label_text}</b>")
        lines.append("<b>Extracted Features</b>")
        for k, v in out["features"].items():
            try:
                lines.append(f"{k}: {float(v):.4g}")
            except Exception:
                lines.append(f"{k}: {v}")
        if out["fit"]:
            lines += [
                "<br><b>Polynomial Fitting</b>",
                f"Best Order: {out['fit']['Best_Order']}",
                f"MSE: {out['fit']['MSE']:.4g}",
            ]
        return "<br>".join(lines)

    def show_multiple(self, spectra_list):
        """spectra_list: 每个元素包含 {'idx','time','wl','ext','color'}；按当前参数处理并绘图"""
        self.fig.clear()
        ax = self.fig.add_subplot(1,1,1)

        last_html = "<i>No spectrum</i>"
        last_curve = None

        for item in spectra_list:
            out = SpectrumPanel.process_spectrum_for_peak(
                item['wl'], item['ext'],
                method=self.crop_method, threshold=self.threshold,
                smoothing=self.use_smoothing, baseline=self.use_baseline,
                wl_range=self.wl_range
            )
            label = f"t={item['time']:.2f}s, idx={item['idx']}"
            ax.plot(out["wl_crop"], out["ext_crop"], label=label, color=item['color'])
            # === NEW: 峰位虚线 + 半透明水平参考线 ===
            if np.isfinite(out["peak"]):
                try:
                    y_peak = float(np.interp(out["peak"], out["wl_crop"], out["ext_crop"]))
                    ax.axvline(out["peak"], linestyle="--", lw=1.0, alpha=0.7, color=item['color'])
                    ax.hlines(y_peak, out["wl_crop"].min(), out["wl_crop"].max(), lw=0.8, alpha=0.25, colors=item['color'])
                except Exception:
                    pass

            last_html = self._features_html(out, label)
            last_curve = (out["wl_crop"], out["ext_crop"])

        ax.set_title("ENSLSPR Spectra (multi-selection)", fontsize=8)
        ax.set_xlabel("Wavelength (nm)", fontsize=6)
        ax.set_ylabel("Extinction (a.u.)", fontsize=6)
        ax.tick_params(labelsize=5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=5, loc="best")

        self.fig.subplots_adjust(left=0.10, right=0.98, top=0.85, bottom=0.12)
        self.canvas.draw_idle()

        if last_curve is not None:
            self.last_spectrum_data = last_curve

        return last_html

    def export_csv(self, parent=None):
        if not self.last_spectrum_data:
            QMessageBox.information(parent, "Info", "No spectrum to export yet."); return
        wl, ext = self.last_spectrum_data
        path, _ = QFileDialog.getSaveFileName(parent, "Save Spectrum CSV", "", "CSV Files (*.csv)")
        if not path: return
        try:
            pd.DataFrame({"Wavelength": wl, "Extinction": ext}).to_csv(path, index=False)
            if parent: parent.statusBar().showMessage(f"✅ Spectrum saved to {path}")  # ← 修复：statusBar()
        except Exception as e:
            QMessageBox.critical(parent, "Error", f"Save failed: {e}")
            
    def export_image(self, parent=None):
        if self.fig is None:
            QMessageBox.information(parent, "Info", "Nothing to export."); return
        path, _ = QFileDialog.getSaveFileName(
            parent, "Save Spectrum Figure", "", "PNG Files (*.png);;PDF Files (*.pdf)"
        )
        if not path: return
        try:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            if parent: parent.statusBar().showMessage(f"✅ Spectrum figure saved to {path}", 3000)
        except Exception as e:
            QMessageBox.critical(parent, "Error", f"Save failed: {e}")


# -------------------- 自定义工具条（禁用坐标；无分隔；含 𝓖） --------------------
class MyNavToolbar(NavToolbar):
    def __init__(self, canvas, parent, on_enlspr_toggle):
        try:
            super().__init__(canvas, parent, coordinates=False)
        except TypeError:
            super().__init__(canvas, parent)
            try:
                self.coordinates = False
            except Exception:
                pass

        for attr in ("locLabel", "coordinates_label"):
            if hasattr(self, attr):
                try:
                    getattr(self, attr).setVisible(False)
                except Exception:
                    pass

        try:
            self.mouse_move = lambda event: None
        except Exception:
            pass

        self.enlspr_action = self.addAction("𝓖")
        self.enlspr_action.setToolTip("ENSLSPR pick mode toggle")
        self.enlspr_action.setCheckable(True)
        self.enlspr_action.toggled.connect(on_enlspr_toggle)

        save_act = getattr(self, "_actions", {}).get("save", None)
        if save_act is not None:
            self.removeAction(self.enlspr_action)
            self.insertAction(save_act, self.enlspr_action)

        for act in list(self.actions()):
            if getattr(act, "isSeparator", lambda: False)():
                self.removeAction(act)

        self.setStyleSheet(
            "QToolBar{border:0; spacing:2px;}"
            "QToolBar::separator{width:0px; margin:0; padding:0;}"
            "QToolButton{padding:2px 4px; margin:0px;}"
        )

    def set_enlspr_checked(self, checked: bool):
        self.enlspr_action.setChecked(checked)
        self.enlspr_action.setText("𝓖✓" if checked else "𝓖")


# 需要在文件顶部确保有：
# from PyQt5.QtGui import QColor
# 并确保已能导入 ColorPalette/PALETTE_SPEC/ColorPickerButton：
# from GUI.widgets.color_palette import ColorPalette, PALETTE_SPEC, ColorPickerButton

class SensorgramColorizeDialog(QDialog):
    """只按分段着色，不使用 plan_df['color']；提供标题输入与保存图片。"""
    def __init__(self, time_array: np.ndarray, wl_proc: Optional[np.ndarray], seg_stats: pd.DataFrame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Colorize Sensorgram (by segments)")
        self.resize(980, 640)
        self.time = np.asarray(time_array) if time_array is not None else None
        self.wl_proc = np.asarray(wl_proc) if wl_proc is not None else None
        self.stats = seg_stats.reset_index(drop=True) if seg_stats is not None else None

        # ===== 顶端：标题 =====
        self.ed_title = QLineEdit(self)
        self.ed_title.setPlaceholderText("Figure Title...")

        # ===== 左侧：调色区（固定色卡 + 取色按钮）=====
        self.palette = ColorPalette(parent=self)             # 固定色卡（可拖拽 HEX）
        self.pick_btn = ColorPickerButton(initial="#9BC2E6", # iOS 风格取色器（点击选色 / 按住可拖拽 HEX）
                                          size=22, parent=self)
        self.pick_btn.setToolTip("Pick a color (click) or drag to cells")

        # ===== 右侧：分段颜色表 =====
        self.tbl = MiniDroppableTable(self)
        self.model = QStandardItemModel(self)
        self.model.setHorizontalHeaderLabels(["Seg", "start_s", "end_s", "color"])
        self.tbl.setModel(self.model)
        self.tbl.verticalHeader().setDefaultSectionSize(24)
        self.tbl.setColumnWidth(0, 50)
        self.tbl.setColumnWidth(1, 80)
        self.tbl.setColumnWidth(2, 80)
        self.tbl.setColumnWidth(3, 100)

        # ↓ 先填充行（不连接 dataChanged，避免早期 redraw 触发）
        default_colors = [c for c, _ in PALETTE_SPEC]
        if self.stats is not None and self.time is not None:
            for i, r in self.stats.iterrows():
                i0 = int(r.get("i0", 0)); i1 = int(r.get("i1", 0))
                s = float(self.time[min(max(i0,0), len(self.time)-1)]) if len(self.time) > 0 else np.nan
                e = float(self.time[min(max(i1-1,0), len(self.time)-1)]) if len(self.time) > 0 else np.nan
                row = [
                    QStandardItem(str(i)),
                    QStandardItem(f"{s:.0f}" if np.isfinite(s) else ""),
                    QStandardItem(f"{e:.0f}" if np.isfinite(e) else ""),
                    QStandardItem(default_colors[i % len(default_colors)]),
                ]
                for it in row: it.setEditable(False)
                row[3].setEditable(True)  # 只有颜色列可编辑
                self.model.appendRow(row)

        # ===== 中间：matplotlib 预览（先创建再绑定信号）=====
        self.fig = Figure(figsize=(7,4), constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)

        # 颜色列可视化（先整体刷一遍，不触发 redraw）
        self._refresh_all_color_cells()

        # 再绑定 dataChanged（此时 fig 已存在）
        def _on_model_changed(_tl, _br, _roles=None):
            # 只更新受影响的行（提高效率）
            for r in range(_tl.row(), _br.row() + 1):
                if _tl.column() <= 3 <= _br.column():
                    self._update_color_cell_visual(r)
            self.redraw()

        self.model.dataChanged.connect(_on_model_changed)

        # 选中表格行后在预览里加框
        if self.tbl.selectionModel() is not None:
            self.tbl.selectionModel().selectionChanged.connect(lambda *_: self.redraw())

        # 标题编辑时刷新预览
        self.ed_title.textChanged.connect(self.redraw)

        # ===== 底部按钮 =====
        btn_apply_close = QPushButton("Apply & Close")
        btn_save        = QPushButton("Save Image (PNG/PDF)")
        btn_clear       = QPushButton("Clear All Colors")
        btn_close       = QPushButton("Cancel")

        btn_apply_close.clicked.connect(self.accept)  # 在 accept() 里设置 applied_colors / applied_title
        btn_save.clicked.connect(self.on_save)
        btn_clear.clicked.connect(self.on_clear_colors)
        btn_close.clicked.connect(self.reject)

        # ===== 布局 =====
        # 左列：色块在上，取色按钮在中，表格在下
        left_col = QVBoxLayout()
        left_col.setContentsMargins(0,0,0,0)
        left_col.setSpacing(8)
        left_col.addWidget(self.palette, 0)

        pick_row = QHBoxLayout()
        pick_row.addStretch(1)
        pick_row.addWidget(self.pick_btn, 0)
        left_col.addLayout(pick_row)

        left_col.addWidget(self.tbl, 1)
        leftw = QWidget(); leftw.setLayout(left_col); leftw.setMinimumWidth(340)

        # 右列：图像
        rightw = QWidget()
        right = QVBoxLayout(rightw)
        right.setContentsMargins(0,0,0,0)
        right.setSpacing(0)
        right.addWidget(self.canvas, 1)
        rightw.setMinimumWidth(420)

        # 顶部：标题
        top = QHBoxLayout()
        top.addWidget(QLabel("Title:"))
        top.addWidget(self.ed_title, 1)

        # 中部：左右
        mid = QHBoxLayout()
        mid.setSpacing(10)
        mid.addWidget(leftw, 0)
        mid.addWidget(rightw, 1)

        # 底部：按钮
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(btn_clear)
        bottom.addWidget(btn_save)
        bottom.addWidget(btn_apply_close)
        bottom.addWidget(btn_close)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(mid, 1)
        root.addLayout(bottom)

        self.applied_colors: Optional[List[str]] = None  # 在 accept() 里填充
        self.applied_title:  Optional[str]        = None

        self.redraw()

    def accept(self):
        # 关闭前把当前颜色 & 标题取出给主窗使用
        self.applied_colors = self._colors_from_model()
        ttl = self.ed_title.text().strip()
        self.applied_title = ttl if ttl else None
        super().accept()

    def _colors_from_model(self) -> List[str]:
        out = []
        for r in range(self.model.rowCount()):
            txt = self.model.item(r, 3).text().strip()
            out.append(txt if _looks_like_hex_local(txt) else "#CCCCCC")
        return out

    def _selected_rows_set(self) -> set:
        try:
            sm = self.tbl.selectionModel()
            if sm is None:
                return set()
            return set([idx.row() for idx in sm.selectedRows()])
        except Exception:
            return set()

    def redraw(self):
        # 双保险：若 fig 尚未创建（理论上不会发生）
        if not hasattr(self, "fig") or self.fig is None:
            return

        self.fig.clear()
        ax = self.fig.add_subplot(1,1,1)
        title = self.ed_title.text().strip() or "Sensorgram (segments colored)"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel("processed λ (nm)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

        if self.time is not None and self.wl_proc is not None:
            ax.plot(self.time, self.wl_proc, color="black", lw=1.0)

        if self.stats is not None and self.time is not None:
            colors = self._colors_from_model()
            sel_rows = self._selected_rows_set()

            # 先画分段
            for i, r in self.stats.iterrows():
                i0  = int(r.get("i0",0)); i1 = int(r.get("i1",0))
                if not (0 <= i0 < len(self.time) and 0 < i1 <= len(self.time)): 
                    continue
                if i1 <= i0:
                    continue
                c = colors[i] if i < len(colors) else "#CCCCCC"
                ax.axvspan(self.time[i0], self.time[i1-1], color=c, alpha=0.22, linewidth=0)
                ax.axvline(self.time[i0], color=c, lw=1, alpha=0.7)

            # 右端线
            last_i1 = int(self.stats["i1"].iloc[-1]); last_i1 = min(max(last_i1,1), len(self.time)-1)
            ax.axvline(self.time[last_i1], color="gray", lw=1, alpha=0.6)

            # 选中行：加黑色描边（用四条线画矩形框）
            if len(sel_rows) > 0:
                y0, y1 = ax.get_ylim()
                for i, r in self.stats.iterrows():
                    if i not in sel_rows:
                        continue
                    i0  = int(r.get("i0",0)); i1 = int(r.get("i1",0))
                    if not (0 <= i0 < len(self.time) and 0 < i1 <= len(self.time)):
                        continue
                    if i1 <= i0:
                        continue
                    x0 = float(self.time[i0])
                    x1 = float(self.time[i1-1])
                    # left/right
                    ax.vlines([x0, x1], y0, y1, colors="black", linewidth=1.5, alpha=0.9)
                    # top/bottom
                    ax.hlines([y0, y1], x0, x1, colors="black", linewidth=1.5, alpha=0.9)

        self.canvas.draw_idle()

    def on_clear_colors(self):
        """把表格的 color 列全部清空（预览会恢复为默认灰）"""
        for r in range(self.model.rowCount()):
            self.model.setData(self.model.index(r, 3), "", Qt.EditRole)
        # _on_model_changed 会触发 redraw

    def on_save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Colored Sensorgram", "", "PNG Files (*.png);;PDF Files (*.pdf)"
        )
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            QMessageBox.information(self, "Saved", f"Saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Save failed: {e}")

    def _update_color_cell_visual(self, row: int):
        """根据颜色列文本（#RRGGBB）给该单元格上色，并设置对比文字颜色。"""
        if row < 0 or row >= self.model.rowCount():
            return
        idx = self.model.index(row, 3)  # color 列
        hexs = (self.model.data(idx, Qt.DisplayRole) or "").strip()
        if _looks_like_hex_local(hexs):
            c = QColor(hexs)
            self.model.setData(idx, c, Qt.BackgroundRole)
            # 自动选择黑/白字（简单亮度法）
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            self.model.setData(idx, QColor("black" if lum > 186 else "white"), Qt.ForegroundRole)
            # 居中显示 HEX（可选）
            self.model.setData(idx, Qt.AlignCenter, Qt.TextAlignmentRole)
        else:
            # 无效时恢复默认
            self.model.setData(idx, QColor("#FFFFFF"), Qt.BackgroundRole)
            self.model.setData(idx, QColor("black"), Qt.ForegroundRole)
            self.model.setData(idx, Qt.AlignLeft, Qt.TextAlignmentRole)

    def _refresh_all_color_cells(self):
        for r in range(self.model.rowCount()):
            self._update_color_cell_visual(r)

# -------------------- 主 GUI --------------------
class SensorgramGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sensorgram + ENSLSPR (click-to-spectrum)")
        self.resize(1300, 860)

        # === 状态 ===
        self.h5_path = ""
        self.time = None
        self.wl_raw = None
        self.wl_proc = None
        self.plan_df: Optional[pd.DataFrame] = None
        self.plan_idx = None
        self.seg_stats: Optional[pd.DataFrame] = None
        self.main_title: Optional[str] = None     # 主图可自定义标题
        self.labels_pos_top: bool = False         # False=底部(默认)，True=顶部

        # ENSLSPR
        self.pick_mode = False
        self.spectrum_provider = SpectrumProvider()
        self.selected_points = []
        self._color_cycle = cycle(matplotlib.cm.tab10.colors)

        # 峰值缓存（全局）
        self._peak_cache: Dict[Tuple, np.ndarray] = {}

        # 选点光谱缓存
        self._raw_pick_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._proc_pick_cache: Dict[Tuple, dict] = {}

        # 物质标注
        self.substance_annos: List[dict] = []
        self._anno_overrides: Dict[int, Optional[str]] = {}

        # ===== 左列：HDF5 树 + Features =====
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["HDF5 structure"])
        self.tree.setColumnCount(1)
        self.tree.itemClicked.connect(self.on_tree_item_clicked)
        self.tree.setMinimumWidth(160)
        hdr = self.tree.header()
        hdr.setStretchLastSection(False)
        self.tree.setColumnWidth(0, 160)

        self.left_features = QTextEdit()
        self.left_features.setReadOnly(True)
        self.left_features.setMinimumHeight(120)
        self.left_features.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.left_features.setHtml("<i>ENSLSPR features will appear below the spectrum panel.</i>")

        left_column = QWidget()
        lv = QVBoxLayout(left_column)
        lv.setContentsMargins(0,0,0,0); lv.setSpacing(6)
        btn_h5 = QPushButton("Open HDF5")
        btn_h5.clicked.connect(self.select_h5)
        self.ind_h5 = QLabel(""); self._style_indicator(self.ind_h5, False)
        row_h5 = QHBoxLayout(); row_h5.addWidget(btn_h5); row_h5.addWidget(self.ind_h5); row_h5.addStretch(1)
        lv.addLayout(row_h5)
        lv.addWidget(self.tree, 2)
        lv.addWidget(self.left_features, 1)

        # ===== 右列：图+控件 =====
        self.fig = Figure(figsize=(8,6), constrained_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = MyNavToolbar(self.canvas, self, self._on_toolbar_enlspr_toggled)
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setMovable(False); self.toolbar.setFloatable(False)
        self.toolbar.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        # Preprocess & Gap（右侧放工具栏）
        grp = QGroupBox("Preprocess  /  Gap")
        row = QHBoxLayout(); row.setSpacing(10); row.setContentsMargins(10,6,10,6)
        self.chk_smooth = QCheckBox("Gaussian"); self.chk_smooth.setChecked(True)
        self.spin_sigma = QDoubleSpinBox(); self._setup_spin(self.spin_sigma, 0, 200, 0.5, 10.0, 1)
        self.chk_detrend = QCheckBox("Endpoint baseline"); self.chk_detrend.setChecked(False)
        self.spin_ends = QDoubleSpinBox(); self._setup_spin(self.spin_ends, 0, 0.5, 0.01, 0.05, 3)
        self.spin_gap = QDoubleSpinBox(); self._setup_spin(self.spin_gap, 0, 600, 0.5, 30.0, 1)
        row.addWidget(self.chk_smooth); row.addWidget(QLabel("σ:")); row.addWidget(self.spin_sigma)
        row.addSpacing(12)
        row.addWidget(self.chk_detrend); row.addWidget(QLabel("Ends:")); row.addWidget(self.spin_ends)
        row.addSpacing(12)
        row.addWidget(QLabel("Gap (s):")); row.addWidget(self.spin_gap)
        row.addStretch(1)
        row.addWidget(self.toolbar, alignment=Qt.AlignRight | Qt.AlignVCenter)
        grp.setLayout(row)
        grp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        grp.setFixedHeight(56)

        # 操作按钮行
        btn_run = QPushButton("Run Segmentation"); btn_run.clicked.connect(self.run_pipeline)
        btn_build = QPushButton("Build Sensorgram from HDF5"); btn_build.clicked.connect(self.build_sensorgram_from_hdf5)

        self.btn_export = QPushButton("Export Segment Stats CSV")
        self.btn_export.clicked.connect(self.export_stats); self.btn_export.setEnabled(False)

        # 新增：保存主图按钮（之前缺失导致 NameError）
        self.btn_savefig = QPushButton("Save Figure (PNG/PDF)")
        self.btn_savefig.clicked.connect(self.save_figure)

        # 新增：Colorize 弹窗按钮
        self.btn_colorize = QPushButton("Colorize…")
        self.btn_colorize.setToolTip("Open a popup to colorize by segments (ignores pump-plan color column).")
        self.btn_colorize.clicked.connect(self.open_colorize_dialog)

        # Labels 下拉菜单
        self.btn_labels = QToolButton()
        self.btn_labels.setText("Labels ▾")
        self.btn_labels.setPopupMode(QToolButton.InstantPopup)
        self.menu_labels = QMenu(self)

        self.act_label_mean = QAction("Mean ± Std", self.menu_labels, checkable=True)
        self.act_label_mean.setChecked(True)
        self.act_label_mean.toggled.connect(self.draw_plot)

        self.act_label_subst = QAction("Substance (EN)", self.menu_labels, checkable=True)
        self.act_label_subst.setChecked(True)
        self.act_label_subst.toggled.connect(self.draw_plot)

        # 标签位置（顶部/底部）
        self.menu_labels.addSeparator()
        pos_group = QActionGroup(self.menu_labels)
        pos_group.setExclusive(True)
        self.act_pos_bottom = QAction("Labels bottom", self.menu_labels, checkable=True)
        self.act_pos_top    = QAction("Labels top",    self.menu_labels, checkable=True)
        self.act_pos_bottom.setChecked(True)  # 默认底部
        pos_group.addAction(self.act_pos_bottom)
        pos_group.addAction(self.act_pos_top)
        self.menu_labels.addAction(self.act_pos_bottom)
        self.menu_labels.addAction(self.act_pos_top)
        self.act_pos_bottom.toggled.connect(lambda checked: (setattr(self, "labels_pos_top", not checked), self.draw_plot()))
        self.act_pos_top.toggled.connect(   lambda checked: (setattr(self, "labels_pos_top", checked),       self.draw_plot()))

        self.menu_labels.addSeparator()
        self.menu_labels.addAction(self.act_label_mean)
        self.menu_labels.addAction(self.act_label_subst)
        self.btn_labels.setMenu(self.menu_labels)

        def vline():
            line = QFrame(); line.setFrameShape(QFrame.VLine); line.setFrameShadow(QFrame.Sunken); return line

        ops = QHBoxLayout(); ops.setSpacing(10)
        ops.addWidget(btn_build)
        ops.addWidget(btn_run)
        ops.addWidget(vline())
        ops.addWidget(self.btn_export)
        ops.addStretch(1)
        ops.addWidget(vline())
        ops.addWidget(self.btn_colorize)  # 放在 Labels 前
        ops.addWidget(self.btn_labels)
        ops.addWidget(self.btn_savefig)

        # 底部光谱与 Spectrum Proc
        self.spectrum_panel = SpectrumPanel()

        spec_grp = QGroupBox("Spectrum Proc")
        spec_row = QHBoxLayout()
        spec_row.setSpacing(6)
        spec_row.setContentsMargins(8, 4, 8, 4)

        # 方法：FWHM / Threshold
        self.rb_fwhm = QRadioButton("FWHM")
        self.rb_thresh = QRadioButton("Threshold")
        self.rb_fwhm.setChecked(True)
        self.method_group = QButtonGroup(self)
        self.method_group.setExclusive(True)
        self.method_group.addButton(self.rb_fwhm)
        self.method_group.addButton(self.rb_thresh)

        # 其他参数
        self.combo_smooth = QCheckBox("Smooth");   self.combo_smooth.setChecked(True)
        self.combo_baseline = QCheckBox("Baseline"); self.combo_baseline.setChecked(True)

        self.spin_thresh = QDoubleSpinBox();  self._setup_spin(self.spin_thresh, 0.1, 0.99, 0.05, 0.75, 2)
        self.spin_wl_min = QDoubleSpinBox(); self._setup_spin(self.spin_wl_min, 200, 1000, 1.0, 400.0, 1)
        self.spin_wl_max = QDoubleSpinBox(); self._setup_spin(self.spin_wl_max, 200, 1000, 1.0, 700.0, 1)

        # 阈值只在 Threshold 下可用
        self._update_thresh_enabled = lambda: self.spin_thresh.setEnabled(self.rb_thresh.isChecked())
        self._update_thresh_enabled()

        for sp in (self.spin_thresh, self.spin_wl_min, self.spin_wl_max):
            sp.setMaximumWidth(70)

        # Export 下拉按钮
        self.btn_export_dropdown = QToolButton(self)
        self.btn_export_dropdown.setText("Export ▾")
        self.btn_export_dropdown.setPopupMode(QToolButton.InstantPopup)

        menu_export = QMenu(self.btn_export_dropdown)
        act_exp_csv = QAction("Spectrum (CSV)", menu_export)
        act_exp_fig = QAction("Figure (PNG/PDF)", menu_export)
        menu_export.addAction(act_exp_csv)
        menu_export.addAction(act_exp_fig)
        self.btn_export_dropdown.setMenu(menu_export)

        act_exp_csv.triggered.connect(lambda: self.spectrum_panel.export_csv(self))
        act_exp_fig.triggered.connect(lambda: self.spectrum_panel.export_image(self))

        # Clear 按钮
        btn_clear_sel = QToolButton()
        btn_clear_sel.setToolTip("Clear picks")
        btn_clear_sel.setCursor(Qt.PointingHandCursor)
        btn_clear_sel.setText("Clear")
        btn_clear_sel.setPopupMode(QToolButton.DelayedPopup)
        btn_clear_sel.setAutoRaise(True)
        btn_clear_sel.setIconSize(QSize(14,14))
        btn_clear_sel.setStyleSheet("QToolButton{padding:2px 6px; font-size:11px;}")
        btn_clear_sel.clicked.connect(self.clear_selections)

        # 摆放
        spec_row.addWidget(QLabel("Method:"))
        spec_row.addWidget(self.rb_fwhm)
        spec_row.addWidget(self.rb_thresh)
        spec_row.addSpacing(4)
        spec_row.addWidget(QLabel("Thresh:"))
        spec_row.addWidget(self.spin_thresh)
        spec_row.addSpacing(4)
        spec_row.addWidget(self.combo_smooth)
        spec_row.addWidget(self.combo_baseline)
        spec_row.addSpacing(4)
        spec_row.addWidget(QLabel("WL min:"));  spec_row.addWidget(self.spin_wl_min)
        spec_row.addWidget(QLabel("WL max:"));  spec_row.addWidget(self.spin_wl_max)
        spec_row.addStretch(1)
        spec_row.addWidget(self.btn_export_dropdown)
        spec_row.addWidget(btn_clear_sel)

        spec_grp.setLayout(spec_row)
        spec_grp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        spec_grp.setFixedHeight(56)

        # 日志
        self.text_log = QTextEdit(); self.text_log.setReadOnly(True)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont); mono.setPointSize(mono.pointSize()+1)
        self.text_log.setFont(mono)

        # 顶部容器
        right_top_controls = QWidget()
        l = QVBoxLayout(right_top_controls); l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(grp); l.addLayout(ops)

        # 中部 splitter
        fig_splitter = QSplitter(Qt.Vertical)
        fig_splitter.setChildrenCollapsible(False)
        fig_splitter.setHandleWidth(4)
        fig_splitter.setOpaqueResize(True)
        fig_splitter.addWidget(self.canvas)         # 0
        fig_splitter.addWidget(spec_grp)            # 1
        fig_splitter.addWidget(self.spectrum_panel) # 2
        fig_splitter.addWidget(self.text_log)       # 3
        fig_splitter.setSizes([620, 200, 220, 20])
        fig_splitter.setStretchFactor(0, 6)
        fig_splitter.setStretchFactor(1, 1)
        fig_splitter.setStretchFactor(2, 4)
        fig_splitter.setStretchFactor(3, 1)

        # 右侧整体
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0); right_layout.setSpacing(3)
        right_layout.addWidget(right_top_controls)
        right_layout.addWidget(fig_splitter, 1)

        # 左右分割
        h_splitter = QSplitter(Qt.Horizontal)
        h_splitter.setChildrenCollapsible(False)
        h_splitter.addWidget(left_column); h_splitter.addWidget(right_panel)
        h_splitter.setStretchFactor(0, 0); h_splitter.setStretchFactor(1, 1)
        h_splitter.setSizes([200, 1100])

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(2, 2, 2, 2); root_layout.setSpacing(2)
        root_layout.addWidget(h_splitter)
        self.setCentralWidget(root)

        # 事件
        self.cid_click = self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.cid_pick  = self.canvas.mpl_connect("pick_event", self._on_pick_text)

        # 刷新防抖
        self._refresh_timer = QTimer(self); self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(300); self._refresh_timer.timeout.connect(self.refresh_if_ready)

        # 快捷键（重敲避免不可见字符问题）
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.run_pipeline)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_figure)
        QShortcut(QKeySequence("Ctrl+Shift+E"), self, activated=self.export_all_selected_spectra)
        QShortcut(QKeySequence("Ctrl++"), self, activated=lambda: self._bump_log_font(+1))
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self._bump_log_font(-1))

        # 拖拽（仅 HDF5）
        self.setAcceptDrops(True); self.setFocusPolicy(Qt.StrongFocus)

        # —— 联动 —— #
        self.chk_smooth.toggled.connect(self._on_preprocess_changed)
        self.spin_sigma.valueChanged.connect(self._on_preprocess_changed)
        self.chk_detrend.toggled.connect(self._on_preprocess_changed)
        self.spin_ends.valueChanged.connect(self._on_preprocess_changed)
        self.spin_gap.valueChanged.connect(self._on_preprocess_changed)

        self.rb_fwhm.toggled.connect(lambda _checked: (self._update_thresh_enabled(), self._on_spectrumproc_changed()))
        self.rb_thresh.toggled.connect(lambda _checked: (self._update_thresh_enabled(), self._on_spectrumproc_changed()))

        self.combo_smooth.toggled.connect(self._on_spectrumproc_changed)
        self.combo_baseline.toggled.connect(self._on_spectrumproc_changed)
        self.spin_thresh.valueChanged.connect(self._on_spectrumproc_changed)
        self.spin_wl_min.valueChanged.connect(self._on_spectrumproc_changed)
        self.spin_wl_max.valueChanged.connect(self._on_spectrumproc_changed)


    # -------------------- UI helpers --------------------
    def _setup_spin(self, sp, lo, hi, step, val, decimals):
        sp.setRange(lo, hi); sp.setSingleStep(step); sp.setValue(val); sp.setDecimals(decimals)
        sp.setKeyboardTracking(False)
        sp.lineEdit().returnPressed.connect(self.refresh_if_ready)
        sp.setMaximumWidth(90)

    def _style_indicator(self, label: QLabel, ok: bool):
        if ok:
            label.setText("✔"); label.setStyleSheet("color:#13a10e; font-weight:bold;")
        else:
            label.setText(""); label.setStyleSheet("")

    # -------------------- 参数同步与联动 --------------------
    def _current_spectrum_params(self) -> SpectrumParams:
        method = "FWHM" if self.rb_fwhm.isChecked() else "Threshold"
        wl_min = float(self.spin_wl_min.value())
        wl_max = float(self.spin_wl_max.value())
        if wl_min >= wl_max:
            wl_max = wl_min + 1.0
            self.spin_wl_max.blockSignals(True)
            self.spin_wl_max.setValue(wl_max)
            self.spin_wl_max.blockSignals(False)
        return SpectrumParams(
            method=method,
            threshold=float(self.spin_thresh.value()),
            smoothing=self.combo_smooth.isChecked(),
            baseline=self.combo_baseline.isChecked(),
            wl_min=wl_min, wl_max=wl_max
        )

    def _sync_spec_params(self):
        p = self._current_spectrum_params()
        self.spectrum_panel.set_processing_params(
            method=p.method, threshold=p.threshold,
            smoothing=p.smoothing, baseline=p.baseline,
            wl_min=p.wl_min, wl_max=p.wl_max
        )

    def _on_preprocess_changed(self):
        """只影响 wl_proc 与分段（不用重算逐帧峰值 wl_raw）。"""
        if self.time is None or self.wl_raw is None:
            return
        y = self.wl_raw.copy()
        if self.chk_smooth.isChecked():
            y = smooth(y, sigma=float(self.spin_sigma.value()))
        if self.chk_detrend.isChecked():
            y = linear_detrend_to_mean_of_ends(y, ratio=float(self.spin_ends.value()))
        self.wl_proc = y
        if self.plan_df is not None and self.time is not None:
            self.plan_idx = segments_to_indices(self.plan_df, self.time)
            self.seg_stats = compute_stats_with_gap(
                self.wl_proc, self.time, self.plan_idx, gap_sec=float(self.spin_gap.value())
            )
        self.draw_plot()
        self.btn_export.setEnabled(self.seg_stats is not None and len(self.seg_stats) > 0)

    def _on_spectrumproc_changed(self):
        """=== UPDATED === 只对底部“已选曲线”重处理，不触发 run_pipeline / 不改 wl_raw。"""
        self._sync_spec_params()
        self._reprocess_selected_and_draw()

    # -------------------- Pick Mode --------------------
    def set_pick_mode(self, checked: bool):
        self.pick_mode = bool(checked)
        self.toolbar.set_enlspr_checked(self.pick_mode)
        self.log("ENSLSPR pick mode ON" if self.pick_mode else "ENSLSPR pick mode OFF", with_ts=True)

    def _on_toolbar_enlspr_toggled(self, checked: bool):
        self.set_pick_mode(bool(checked))

    # -------------------- 光谱选择/导出 --------------------
    def clear_selections(self):
        self.selected_points.clear()
        self._color_cycle = cycle(matplotlib.cm.tab10.colors)
        self._raw_pick_cache.clear()
        self._proc_pick_cache.clear()
        self.spectrum_panel.clear_plot()
        self.left_features.clear()
        self.draw_plot()
        self.log("🧹 Cleared all selected spectra.")

    def _interp_to_grid(self, wl, y, grid):
        wl = np.asarray(wl, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        out = np.full_like(grid, np.nan, dtype=float)
        m = np.isfinite(wl) & np.isfinite(y)
        if m.sum() >= 2:
            wl2 = wl[m]; y2 = y[m]
            order = np.argsort(wl2)
            wl2 = wl2[order]; y2 = y2[order]
            inside = (grid >= wl2[0]) & (grid <= wl2[-1])
            out[inside] = np.interp(grid[inside], wl2, y2)
        return out

    def export_all_selected_spectra(self):
        if not self.selected_points:
            QMessageBox.information(self, "Info", "No selected spectra to export."); return
        wl_min, wl_max = self.spectrum_panel.wl_range
        grid = np.arange(float(wl_min), float(wl_max) + 1.0, 1.0, dtype=float)
        cols = {}
        for item in self.selected_points:
            out = SpectrumPanel.process_spectrum_for_peak(
                item['wl'], item['ext'],
                method=self.spectrum_panel.crop_method,
                threshold=self.spectrum_panel.threshold,
                smoothing=self.spectrum_panel.use_smoothing,
                baseline=self.spectrum_panel.use_baseline,
                wl_range=self.spectrum_panel.wl_range
            )
            y_on_grid = self._interp_to_grid(out["wl_crop"], out["ext_crop"], grid)
            name = f"Spec_t{item['time']:.2f}_i{item['idx']}"
            cols[name] = y_on_grid
        df = pd.DataFrame({"Wavelength": grid, **cols})
        path, _ = QFileDialog.getSaveFileName(self, "Save All Spectra CSV", "", "CSV Files (*.csv)")
        if not path: return
        try:
            df.to_csv(path, index=False)
            self.log(f"✅ Exported {len(self.selected_points)} spectra to {path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")
            
    def open_colorize_dialog(self):
        if self.time is None or self.seg_stats is None or len(self.seg_stats) == 0:
            QMessageBox.information(self, "Info", "Please build & run segmentation first.")
            return
    
        dlg = SensorgramColorizeDialog(self.time, self.wl_proc, self.seg_stats, self)
        result = dlg.exec_()
    
        if result != QDialog.Accepted:
            return
    
        # ===== 1) 颜色应用到 seg_stats（必要时补足/截断） =====
        colors = getattr(dlg, "applied_colors", None)
        if colors is not None:
            n_seg = len(self.seg_stats)
            if len(colors) < n_seg:
                colors = colors + ["#CCCCCC"] * (n_seg - len(colors))
            else:
                colors = colors[:n_seg]
    
            try:
                self.seg_stats = self.seg_stats.copy()
                self.seg_stats["color"] = pd.Series(colors).values
            except Exception:
                # 保险起见逐个赋值
                for i in range(n_seg):
                    self.seg_stats.at[self.seg_stats.index[i], "color"] = colors[i]
    
            # 尝试同步到 plan_df（长度一致时）
            try:
                if self.plan_df is not None and len(self.plan_df) == n_seg:
                    self.plan_df = self.plan_df.copy()
                    self.plan_df["color"] = pd.Series(colors).values
            except Exception:
                pass
    
        # ===== 2) 标题应用到主图 =====
        applied_title = getattr(dlg, "applied_title", None)
        if isinstance(applied_title, str):
            t = applied_title.strip()
            # 允许空串：清空自定义标题，回退到默认
            self.main_title = t if t else None
    
        # ===== 3) 重绘 + 日志 =====
        self.draw_plot()
        self.log("🎨 Applied colors and title from Colorize dialog to main figure.")




    # -------------------- HDF5 选择/树 --------------------
    def select_h5(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open HDF5", "", "HDF5 Files (*.h5 *.hdf5);;All Files (*)")
        if path:
            self.h5_path = path
            self._peak_cache = {}
            self.populate_h5_tree(path)
            self.ind_h5.setToolTip(path); self._style_indicator(self.ind_h5, True)
            self.log("✅ HDF5 selected")

    def populate_h5_tree(self, h5_path: str):
        self.tree.clear()
        if not h5_path or not os.path.exists(h5_path): return
        try:
            self.spectrum_provider.open(h5_path)
            with h5py.File(h5_path, "r") as f:
                root_item = QTreeWidgetItem([os.path.basename(h5_path)])
                root_item.setData(0, Qt.UserRole, "/"); self.tree.addTopLevelItem(root_item)
                self._add_h5_children(f, "/", root_item)
                self.tree.expandToDepth(1)
        except Exception as e:
            QMessageBox.critical(self, "HDF5 Error", str(e)); self.log(f"❌ HDF5 load error: {e}")

    def _add_h5_children(self, h5file: h5py.File, path: str, parent_item: QTreeWidgetItem):
        obj = h5file[path]
        if isinstance(obj, (h5py.Group, h5py.File)):
            for key in sorted(obj.keys()):
                child_path = path.rstrip("/") + "/" + key
                child = h5file[child_path]
                label = f"{key}/" if isinstance(child, h5py.Group) else key
                item = QTreeWidgetItem([label]); item.setData(0, Qt.UserRole, child_path)
                if isinstance(child, h5py.Dataset):
                    try: item.setToolTip(0, f"{child_path} shape={child.shape} dtype={child.dtype}")
                    except Exception: pass
                parent_item.addChild(item)
                if isinstance(child, h5py.Group):
                    self._add_h5_children(h5file, child_path, item)

    def on_tree_item_clicked(self, item: QTreeWidgetItem, col: int):
        p = item.data(0, Qt.UserRole)
        self.log(f"HDF5 clicked: {p}")

    # -------------------- 读取 Pump Plan（含 Description 支持） --------------------
    def _read_pump_plan_df_from_hdf5(self) -> pd.DataFrame:
        if self.spectrum_provider.h5 is None:
            raise RuntimeError("HDF5 not loaded.")
        f = self.spectrum_provider.h5

        META_CANDS = [
            "/metadata/pump_plan", "/metadata/plan",
            "metadata/pump_plan", "metadata/plan",
        ]
        DATA_CANDS = [
            "/data/pump_plan", "pump_plan", "/pump_plan",
            "/data/plan", "plan",
            "/data/pump/plan", "pump/plan"
        ]

        def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
            # 允许可选 description 列
            need = {"step","duration_s","start_s","end_s","color"}
            cmap = {}
            for c in df.columns:
                key = c.strip().lower().replace(" ", "_")
                cmap[key] = c
            alias = {
                "duration":"duration_s","duration_sec":"duration_s",
                "start":"start_s","end":"end_s","colour":"color",
                "description_en":"description","desc_en":"description","substance":"description","label":"description",
                "descritption":"description","descr":"description"
            }
            for a,b in alias.items():
                if b not in cmap and a in cmap:
                    cmap[b] = cmap[a]
            miss = [k for k in need if k not in cmap]
            if miss:
                raise ValueError(f"Pump plan missing columns in HDF5: {miss}")
            out = pd.DataFrame({
                "step":       df[cmap["step"]].astype(str),
                "duration_s": pd.to_numeric(df[cmap["duration_s"]], errors="coerce").round().astype("Int64"),
                "start_s":    pd.to_numeric(df[cmap["start_s"]], errors="coerce"),
                "end_s":      pd.to_numeric(df[cmap["end_s"]], errors="coerce"),
                "color":      df[cmap["color"]].astype(str),
            })
            out["duration_s"] = out["duration_s"].astype(int)
            # 可选描述
            desc = ""
            if "description" in cmap:
                desc = df[cmap["description"]].astype(str).fillna("")
            elif "desc" in cmap:
                desc = df[cmap["desc"]].astype(str).fillna("")
            out["description"] = (desc if isinstance(desc, pd.Series) else pd.Series([""]*len(out)))
            return out

        def _df_from_dataset(ds: h5py.Dataset) -> pd.DataFrame:
            arr = ds[...]
            if arr.dtype.fields:
                df = pd.DataFrame({k: arr[k] for k in arr.dtype.fields.keys()})
                return _norm_cols(df)
            if arr.ndim == 2:
                cols = None
                for attr in ("columns", "colnames", "header"):
                    if attr in ds.attrs:
                        val = ds.attrs[attr]
                        try:
                            cols = [s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in val]
                        except Exception:
                            cols = [str(s) for s in val]
                        break
                if cols is None:
                    raise ValueError("2D pump_plan dataset lacks column names in attributes.")
                df = pd.DataFrame(arr, columns=cols)
                return _norm_cols(df)
            raise ValueError("Unsupported pump_plan dataset format.")

        def _df_from_group(g: h5py.Group) -> pd.DataFrame:
            keys = {k.lower(): k for k in g.keys()}
            if all(k in keys for k in ["step","duration_s","start_s","end_s","color"]):
                tmp = {"description": ""}
                if "description" in keys: tmp["description"] = g[keys["description"]][...].astype(str)
                return pd.DataFrame({
                    "step":       (g[keys["step"]][...].astype(str)),
                    "duration_s": pd.to_numeric(g[keys["duration_s"]][...], errors="coerce").round().astype(int),
                    "start_s":    pd.to_numeric(g[keys["start_s"]][...], errors="coerce"),
                    "end_s":      pd.to_numeric(g[keys["end_s"]][...], errors="coerce"),
                    "color":      (g[keys["color"]][...].astype(str)),
                    "description": tmp["description"] if isinstance(tmp["description"], np.ndarray) else "",
                })
            for k in g.keys():
                obj = g[k]
                if isinstance(obj, h5py.Dataset):
                    try:
                        return _df_from_dataset(obj)
                    except Exception:
                        continue
            raise ValueError("Pump plan group found, but no compatible datasets inside.")

        for p in META_CANDS:
            if p in f:
                obj = f[p]
                try:
                    if isinstance(obj, h5py.Dataset): return _df_from_dataset(obj)
                    elif isinstance(obj, h5py.Group): return _df_from_group(obj)
                except Exception:
                    pass

        for meta_name in ("/metadata", "metadata"):
            if meta_name in f and isinstance(f[meta_name], h5py.Group):
                g = f[meta_name]
                for attr_name in ("pump_plan", "plan"):
                    if attr_name in g.attrs:
                        raw = g.attrs[attr_name]
                        try:
                            import json
                            s = raw.decode() if isinstance(raw, (bytes, bytearray)) else (raw if isinstance(raw, str) else None)
                            if s is None: continue
                            data = json.loads(s)
                            if isinstance(data, dict) and "rows" in data:
                                data = data["rows"]
                            df = pd.DataFrame(data)
                            return _norm_cols(df)
                        except Exception:
                            continue

        for p in DATA_CANDS:
            if p in f:
                obj = f[p]
                try:
                    if isinstance(obj, h5py.Dataset): return _df_from_dataset(obj)
                    elif isinstance(obj, h5py.Group): return _df_from_group(obj)
                except Exception:
                    pass

        raise FileNotFoundError("Cannot find pump plan in HDF5 metadata.")

    # -------------------- 峰值计算（带缓存 + 进度条） --------------------
    def _compute_peaks_from_hdf5(self, params: SpectrumParams) -> Optional[np.ndarray]:
        if self.spectrum_provider.h5 is None:
            raise RuntimeError("Please load an HDF5 file first.")
        time = np.asarray(self.spectrum_provider.get_time_array(), dtype=float)
        n = len(time)
        if n == 0:
            raise ValueError("Empty time array in HDF5.")
        key = (self.h5_path, params.to_key(), n)
        if key in self._peak_cache:
            self.log("⚡ Using cached peaks.")
            return self._peak_cache[key].copy()

        dlg = QProgressDialog("Building sensorgram (peak extraction)...", "Cancel", 0, n, self)
        dlg.setWindowModality(Qt.WindowModal); dlg.setAutoClose(True); dlg.setAutoReset(True)
        dlg.setMinimumDuration(200); dlg.show()

        peaks = np.empty(n, dtype=float); peaks[:] = np.nan
        try:
            for i in range(n):
                if dlg.wasCanceled():
                    self.log("⏹ Operation cancelled by user."); return None
                _, wl_row, ext_row = self.spectrum_provider.get_spectrum_by_index(i)
                out = SpectrumPanel.process_spectrum_for_peak(
                    wl_row, ext_row,
                    method=params.method, threshold=params.threshold,
                    smoothing=params.smoothing, baseline=params.baseline,
                    wl_range=(params.wl_min, params.wl_max)
                )
                peaks[i] = out["peak"]
                if (i % 10) == 0 or i == n-1:
                    dlg.setValue(i+1); dlg.setLabelText(f"Building sensorgram... {i+1}/{n}")
                    QApplication.processEvents()
        finally:
            dlg.close()

        self._peak_cache[key] = peaks.copy()
        self.log(f"🧠 Cached peaks with key={key}")
        return peaks

    # -------------------- 主入口：从 HDF5 构建 --------------------
    def build_sensorgram_from_hdf5(self):
        if self.spectrum_provider.h5 is None:
            QMessageBox.warning(self, "No HDF5", "Please load an HDF5 file first (Open HDF5).")
            return
        try:
            time = np.asarray(self.spectrum_provider.get_time_array(), dtype=float)
            if time.size == 0:
                raise ValueError("Empty time array in HDF5.")
            params = self._current_spectrum_params()
            self.log(f"ℹ️ Extinction source: computed from (light, dark, intensity)")
            self.log(f"ℹ️ Proc params: {params}")
            peaks = self._compute_peaks_from_hdf5(params)
            if peaks is None: return

            self.time = time; self.wl_raw = peaks

            y = self.wl_raw.copy()
            if self.chk_smooth.isChecked():
                y = smooth(y, sigma=float(self.spin_sigma.value()))
            if self.chk_detrend.isChecked():
                y = linear_detrend_to_mean_of_ends(y, ratio=float(self.spin_ends.value()))
            self.wl_proc = y

            try:
                self.plan_df = self._read_pump_plan_df_from_hdf5()
                self.plan_idx = segments_to_indices(self.plan_df, self.time)
                self.seg_stats = compute_stats_with_gap(self.wl_proc, self.time, self.plan_idx, gap_sec=float(self.spin_gap.value()))
            except Exception as e:
                self.plan_df = None; self.plan_idx = None; self.seg_stats = None
                self.log(f"⚠ Pump plan not applied ({e}).")

            self.draw_plot()
            self.btn_export.setEnabled(self.seg_stats is not None and len(self.seg_stats) > 0)
            self.log(f"✅ Built sensorgram from HDF5: {np.count_nonzero(np.isfinite(peaks))}/{len(peaks)} peaks.")

            path, _ = QFileDialog.getSaveFileName(self, "Save wl_max CSV", "", "CSV Files (*.csv)")
            if path:
                pd.DataFrame({"Time": self.time, "wl_max": self.wl_raw}).to_csv(path, index=False)
                self.log(f"✅ wl_max saved to: {path}")

        except Exception as e:
            QMessageBox.critical(self, "Build from HDF5 error", str(e))
            self.log(f"❌ Build from HDF5 failed: {e}")

    # -------------------- Run Pipeline --------------------
    def run_pipeline(self):
        try:
            if self.spectrum_provider.h5 is None:
                QMessageBox.warning(self, "No HDF5", "Please load an HDF5 file first (Open HDF5).")
                return

            time = np.asarray(self.spectrum_provider.get_time_array(), dtype=float)
            if time.ndim != 1 or time.size == 0:
                raise ValueError("Invalid or empty time array in HDF5.")
            self.time = time

            if self.wl_raw is None or len(self.wl_raw) != len(self.time):
                params = self._current_spectrum_params()
                peaks = self._compute_peaks_from_hdf5(params)
                if peaks is None: return
                self.wl_raw = peaks

            y = self.wl_raw.copy()
            if self.chk_smooth.isChecked():
                y = smooth(y, sigma=float(self.spin_sigma.value()))
            if self.chk_detrend.isChecked():
                y = linear_detrend_to_mean_of_ends(y, ratio=float(self.spin_ends.value()))
            self.wl_proc = y

            self.plan_df = self._read_pump_plan_df_from_hdf5()
            self.plan_idx = segments_to_indices(self.plan_df, self.time)
            self.seg_stats = compute_stats_with_gap(self.wl_proc, self.time, self.plan_idx, gap_sec=float(self.spin_gap.value()))

            self.draw_plot()
            ok = self.seg_stats is not None and len(self.seg_stats) > 0
            self.btn_export.setEnabled(ok)
            self.log(f"✅ Done. Segments: {len(self.seg_stats) if ok else 0}")
            self.log_segments(self.seg_stats)

        except Exception as e:
            self.log(f"❌ Error: {e}")
            QMessageBox.critical(self, "Error", str(e))

    # -------------------- 导出 / 保存图 --------------------
    def export_stats(self):
        if self.seg_stats is None or len(self.seg_stats) == 0:
            QMessageBox.information(self, "Info", "No segment stats to export."); return
        path, _ = QFileDialog.getSaveFileName(self, "Save Segment Stats", "", "CSV Files (*.csv)")
        if not path: return
        try:
            out_dir = os.path.dirname(path)
            if out_dir and not os.path.exists(out_dir): os.makedirs(out_dir, exist_ok=True)
            self.seg_stats.to_csv(path, index=False, encoding="utf-8")
            self.log(f"✅ Segment stats saved.")
        except Exception as e:
            self.log(f"❌ Save failed: {e}")
            QMessageBox.critical(self, "Error", str(e))

    def save_figure(self):
        if self.time is None:
            QMessageBox.information(self, "Info", "No figure to save yet."); return
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "", "PNG Files (*.png);;PDF Files (*.pdf)")
        if not path: return
        try:
            self.fig.savefig(path, dpi=200, bbox_inches="tight"); self.log("🖼 Figure saved.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    # -------------------- 画布交互：选择谱 或 编辑/删除物质标注 --------------------
    def _on_canvas_click(self, event):
        if event.inaxes is None:
            return

        # 若是 Pick Mode：点击在主图上叠加选点 -> 显示底部谱
        if self.pick_mode:
            if self.time is None or self.spectrum_provider.h5 is None or event.xdata is None:
                return
            try:
                idx, wl, ext = self.spectrum_provider.get_spectrum_by_time_x(event.xdata)
                # 选点光谱缓存（只算一次 extinction）
                self._raw_pick_cache[idx] = (wl.copy(), ext.copy())

                xval = float(self.time[int(np.clip(idx,0,len(self.time)-1))])
                color = next(self._color_cycle)
                self.selected_points.append({'idx': idx, 'time': xval, 'wl': wl, 'ext': ext, 'color': color})

                # 立即按当前参数处理并显示（不触发 run_pipeline）
                self._reprocess_selected_and_draw()

                # 主图画线
                ax = event.inaxes
                ax.axvline(xval, color=color, linestyle="--", lw=1.2, alpha=0.8)
                self.canvas.draw_idle()

                self.log(f"ENSLSPR selected @ idx {idx}, t={xval:.2f}s")
            except Exception as e:
                QMessageBox.critical(self, "Spectrum error", str(e))
                self.log(f"❌ Spectrum error: {e}")
            return

        # 非 Pick Mode：用于编辑/删除“物质”标注
        hit = self._find_near_substance_label(event)
        if hit is None:
            return
        seg_index = hit["seg_index"]

        # 右键 -> 弹菜单（Edit / Delete）
        if event.button == 3:
            menu = QMenu(self)
            act_edit = menu.addAction("Edit…")
            act_del = menu.addAction("Delete")
            chosen = menu.exec_(self.mapToGlobal(self.canvas.mapFromParent(event.guiEvent.pos())))
            if chosen == act_edit:
                self._edit_substance_label(seg_index, initial=hit["text"])
            elif chosen == act_del:
                self._anno_overrides[seg_index] = ""   # 置空表示隐藏
                self.draw_plot()
            return

        # 双击左键 -> 编辑
        if event.button == 1 and event.dblclick:
            self._edit_substance_label(seg_index, initial=hit["text"])

    # === 已选曲线重处理并绘制 ===
    def _reprocess_selected_and_draw(self):
        if not self.selected_points:
            self.spectrum_panel.clear_plot()
            self.left_features.clear()
            return
        self._sync_spec_params()
        items = []
        last_html = None
        pkey = self._current_spectrum_params().to_key()
        for it in self.selected_points:
            idx = it['idx']
            key = (idx, pkey)
            if key in self._proc_pick_cache:
                out = self._proc_pick_cache[key]
            else:
                wl, ext = self._raw_pick_cache.get(idx, (it['wl'], it['ext']))
                out = SpectrumPanel.process_spectrum_for_peak(
                    wl, ext,
                    method=self.spectrum_panel.crop_method,
                    threshold=self.spectrum_panel.threshold,
                    smoothing=self.spectrum_panel.use_smoothing,
                    baseline=self.spectrum_panel.use_baseline,
                    wl_range=self.spectrum_panel.wl_range
                )
                self._proc_pick_cache[key] = out
            items.append({'idx': it['idx'], 'time': it['time'], 'wl': it['wl'], 'ext': it['ext'], 'color': it['color']})
            last_html = self.spectrum_panel._features_html(out, f"t={it['time']:.2f}s, idx={it['idx']}")
        html = self.spectrum_panel.show_multiple(items)
        if last_html: self.left_features.setHtml(last_html)

    # === 文本双击编辑（用 matplotlib pick_event） ===
    def _on_pick_text(self, event):
        artist = event.artist
        if not isinstance(artist, Text): return
        mouse_event = event.mouseevent
        if not getattr(mouse_event, "dblclick", False): return
        cur = artist.get_text()
        new_txt, ok = QInputDialog.getText(self, "Edit label", "Label text (leave empty to delete):", text=cur)
        if ok:
            if str(new_txt).strip() == "":
                artist.remove()
            else:
                artist.set_text(str(new_txt))
            self.canvas.draw_idle()

    def _find_near_substance_label(self, event, px_thresh=10):
        if not self.substance_annos:
            return None
        ex, ey = event.x, event.y
        best = None; best_d = 1e9
        ax = event.inaxes
        for rec in self.substance_annos:
            x, y = rec["x"], rec["y"]
            sx, sy = ax.transData.transform((x, y))
            d = np.hypot(sx - ex, sy - ey)
            if d < best_d:
                best_d = d; best = rec
        if best is not None and best_d <= px_thresh:
            return best
        return None

    def _edit_substance_label(self, seg_index: int, initial: str = ""):
        text, ok = QInputDialog.getText(self, "Edit Substance Label", "Label text:", text=initial)
        if not ok:
            return
        self._anno_overrides[seg_index] = str(text).strip()
        self.draw_plot()

    # -------------------- 刷新/快捷键 --------------------
    def request_refresh(self): self._refresh_timer.start()
    def refresh_if_ready(self):
        if self.spectrum_provider.h5 is not None and self.time is not None:
            self.draw_plot()

    # -------------------- 绘图（主图） --------------------
    def draw_plot(self):
        self.fig.clear()
        ax = self.fig.add_subplot(1,1,1)

        n_points = len(self.time) if self.time is not None else 0
        can_annotate = (n_points <= 5000)
        want_mean = self.act_label_mean.isChecked() and can_annotate
        want_subst = self.act_label_subst.isChecked() and can_annotate

        if self.time is not None and self.wl_proc is not None:
            ax.plot(self.time, self.wl_proc, color="black", lw=1)

        self.substance_annos = []  # 每次重建
        if self.seg_stats is not None and len(self.seg_stats)>0 and self.time is not None:
            stats = self.seg_stats.reset_index(drop=True)
            n = len(stats)
            for i, r in stats.iterrows():
                i0  = int(r.get("i0",0)); i1 = int(r.get("i1",0))
                i0e = int(r.get("i0_eff", i0)); i1e = int(r.get("i1_eff", i1))
                if not (0 <= i0 < len(self.time)): continue
                if not (0 < i1 <= len(self.time)): continue
                if i1 <= i0: continue

                color = _parse_mpl_color(r.get("color",""), "#cccccc")
                ax.axvspan(self.time[i0], self.time[i1-1], color=color, alpha=0.20, linewidth=0)

                if 0 < i < n-1:
                    if i0e > i0 and i0e-1 < len(self.time):
                        ax.axvspan(self.time[i0], self.time[i0e-1], color="#999999", alpha=0.25, linewidth=0)
                    if i1 > i1e and i1-1 < len(self.time) and i1e < len(self.time):
                        ax.axvspan(self.time[i1e], self.time[i1-1], color="#999999", alpha=0.25, linewidth=0)

                mean = r.get("mean", np.nan); std = r.get("std", np.nan)
                if want_mean and np.isfinite(mean) and i1e > i0e and i1e-1 < len(self.time):
                    ax.hlines(mean, self.time[i0e], self.time[i1e-1], colors=color, lw=2, alpha=0.9)
                    t = ax.text(self.time[i0e], mean + 0.05, f"{mean:.2f}±{std:.2f}", fontsize=5, color='black', picker=True)
                    t.set_picker(True)

                # 物质（英文）标注：在 segment 有效区的中点，靠近底部
                # 物质（英文）标注：在 segment 有效区的中点，顶部或底部（可选）
                if want_subst:
                    desc_src = ""
                    if self.plan_df is not None and "description" in self.plan_df.columns and i < len(self.plan_df):
                        try:
                            desc_src = str(self.plan_df.loc[i, "description"])
                        except Exception:
                            desc_src = ""
                    text_override = self._anno_overrides.get(i, None)
                    if text_override is not None:
                        desc_src = text_override  # "" 则隐藏
                    if desc_src:
                        ymin, ymax = ax.get_ylim()
                        # 顶/底 位置选择
                        if self.labels_pos_top:
                            y_pos = ymax - (ymax - ymin) * 0.05
                            va = 'top'
                        else:
                            y_pos = ymin + (ymax - ymin) * 0.03
                            va = 'bottom'
                        x_mid = self.time[(i0e + max(i0e+1, i1e-1)) // 2] if i1e > i0e else self.time[(i0 + i1 - 1)//2]
                        # 深一点的文本样式 + 略深底色
                        artist = ax.text(
                            x_mid, y_pos, desc_src,
                            fontsize=6, color='black', fontweight='bold',
                            ha='center', va=va, picker=True
                        )
                        artist.set_bbox(dict(facecolor=color, alpha=0.25, edgecolor='none', pad=1.8))
                        self.substance_annos.append({
                            "seg_index": i, "x": x_mid, "y": y_pos,
                            "text": desc_src, "color": color, "artist": artist
                        })


                ax.axvline(self.time[i0], color=color, linestyle='-', alpha=0.6, lw=1)

            last_i1 = int(stats["i1"].iloc[-1]); last_i1 = min(max(last_i1, 1), len(self.time)-1)
            ax.axvline(self.time[last_i1], color='gray', linestyle='-', alpha=0.6, lw=1)

        for item in self.selected_points:
            ax.axvline(item['time'], color=item['color'], linestyle="--", lw=1.2, alpha=0.8)

        #title_txt = (self.main_title or "Segments by Pump Plan (gap on inner segments)")
        ax.set_title(self.main_title or "Segments by Pump Plan (gap on inner segments)", fontsize=8)

        #ax.set_title(title_txt, fontsize=9)

        ax.set_xlabel("Time (s)", fontsize=6)
        ax.set_ylabel("processed λ (nm)", fontsize=6)
        ax.tick_params(labelsize=6)
        self.fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.12)
        self.canvas.drawIdle = self.canvas.draw_idle  # 兼容性，防误调
        self.canvas.draw_idle()

        if self.time is not None and len(self.time) > 5000 and (self.act_label_mean.isChecked() or self.act_label_subst.isChecked()):
            self.log("ℹ️ Labels suppressed (data points > 5000).", with_ts=False)

    # -------------------- 状态/日志 --------------------
    def log(self, msg: str, with_ts=True):
        if with_ts:
            ts = datetime.now().strftime("%H:%M:%S")
            self.text_log.append(f"[{ts}] {msg}")
        else:
            self.text_log.append(msg)

    def _bump_log_font(self, delta: int):
        f = self.text_log.font()
        size = f.pointSize() if f.pointSize() > 0 else 8
        f.setPointSize(max(6, min(28, size + delta)))
        self.text_log.setFont(f)

    def log_segments(self, seg_stats: pd.DataFrame):
        if seg_stats is None or len(seg_stats) == 0:
            return
        cols = {c.lower(): c for c in seg_stats.columns}
        def get_col(name, default=np.nan):
            if name in cols:
                return seg_stats[cols[name]].to_numpy()
            return np.full((len(seg_stats),), default, dtype=float)
        starts = get_col("start_s"); ends = get_col("end_s")
        means  = get_col("mean");    stds = get_col("std")
        header = f"{'Segment':<8} {'Start':<8} {'End':<8} {'Mean':<12} {'Std':<12} {'Δλ (to next)':<14}"
        self.text_log.append(header); self.text_log.append("-" * len(header))
        for i in range(len(seg_stats)):
            start_i = starts[i] if np.isfinite(starts[i]) else np.nan
            end_i   = ends[i]   if np.isfinite(ends[i])   else np.nan
            mean_i  = means[i]  if np.isfinite(means[i])  else np.nan
            std_i   = stds[i]   if np.isfinite(stds[i])   else np.nan
            delta   = np.nan
            if i+1 < len(seg_stats) and np.isfinite(means[i]) and np.isfinite(means[i+1]):
                delta = means[i+1] - means[i]
            line = f"{i:<8d} {start_i:<8.0f} {end_i:<8.0f} {mean_i:<12.3f} {std_i:<12.3f} {delta:<14.3f}"
            self.text_log.append(line)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = SensorgramGUI()
    w.show()
    sys.exit(app.exec_())
