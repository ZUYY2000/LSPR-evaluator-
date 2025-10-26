# -*- coding: utf-8 -*-


"""
GUI/data_hdf5_gui.py — LSPR HDF5 Builder (with Import & Build wizard + Color Palette DnD)

改动概览（仅本文件，其他文件未改）：
- 取消 Channel Plan 页，统一在 “Pump Plan” 完成编辑与导入/导出（默认 6 通道）；
- 支持从“标准格式 CSV”（Step | Ch1..Ch6×(Flow[ml/min],Direction,Tubesize[mm]) | Time(s) | Valve | Color | Description）
  导入为内部格式（统一单位：µL/min、mm；方向：CW/CCW/OFF；Time(s)→duration_s）；
- 导出两种模式：A 内部格式；B 标准格式（回写给目标软件，Flow 以 ml/min，Time(s)=duration_s）；
- 以 duration 为主：自动补全 start/end，链式更新时间轴；支持时间单位切换（s/min/h，内部存 s）；
- 循环工具：指定行区间+次数，可预览/应用；提供“仅导出时展开”选项（默认开启）；
- 视图增强：新增“行把手插入/删除”与“隐藏段起点三角标记”，点击行/列把手可选整行/整列；
- 左侧添加仅在 Pump Plan 页显示的工具条：Hide / Show All；
- HDF5 /metadata/pump_plan 写入完整内部列集（含 ch1..ch6 flow/dir/tube），attrs["columns"] 同步。
"""
from __future__ import annotations

import os
import posixpath as pp
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import h5py

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QLabel,
    QFileDialog, QHBoxLayout, QVBoxLayout, QTabWidget, QTableView,
    QMenu, QInputDialog, QMessageBox, QShortcut, QAbstractItemView,
    QProgressDialog, QDialog, QFormLayout, QLineEdit, QTextEdit, QCheckBox,
    QGridLayout, QGroupBox, QTabBar, QFrame, QToolButton, QSpinBox, QComboBox,
    QHeaderView, QLayout
)
from PyQt5.QtGui import QPixmap, QKeySequence, QDrag, QPainter, QFont, QFontMetrics, QPen
from PyQt5.QtCore import (
    Qt, QAbstractTableModel, pyqtSignal, QObject, QThread, QPoint,
    QMimeData, QSize, QRect
)

# ---- 你工程内模块（保持不改）----
from converters.pump_plan_parser import parse_pump_plan_segments, PUMP_COLS as PUMP_COLS_SPEC  # noqa: F401
from models.hdf5_model import HDF5Model
from GUI.widgets.file_tree import HDF5Tree
from GUI.widgets.metadata_form import MetadataForm
from GUI.widgets.pump_plan_table import PumpPlanTableModel
from GUI.widgets.row_op_header import OpRowHeader
from GUI.widgets.col_select_header import ColSelectHeader
from GUI.widgets.color_palette import ColorPalette, PALETTE_SPEC, ColorPickerButton





# =========================
# 常量：6 通道 & 内部列定义
# =========================
CHANNEL_COUNT = 6
COMMON_COLS = ["step", "duration_s", "start_s", "end_s", "color", "valve", "description"]
CH_COLS = sum([[f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"] for i in range(1, CHANNEL_COUNT+1)], [])
INTERNAL_COLS = COMMON_COLS + CH_COLS   # DataFrame 列顺序

# =========================
# 小工具：CSV/NPZ/H5 加载与清洗（保留）
# =========================
def _read_csv_head(path: str, n=10) -> str:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = [next(f) for _ in range(n)]
        return "".join(lines)
    except Exception:
        try:
            with open(path, 'r', encoding='latin-1') as f:
                lines = [next(f) for _ in range(n)]
            return "".join(lines)
        except Exception as e:
            return f"(preview failed: {e})"

def _parse_raw_light_source(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    wl, I0, D = None, None, None
    encodings = ['utf-8', 'latin-1']
    last_err = None
    for enc in encodings:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if ";" not in line:
                        continue
                    parts = [p.strip().strip('"').replace(',', '.') for p in line.split(";") if p.strip() != ""]
                    vals = []
                    for p in parts:
                        try:
                            vals.append(float(p))
                        except Exception:
                            pass
                    if not vals:
                        continue
                    if wl is None:
                        wl = vals; continue
                    if I0 is None:
                        I0 = vals; continue
                    if D is None:
                        D = vals; break
            break
        except Exception as e:
            last_err = e
            continue
    if wl is None or I0 is None or D is None:
        raise ValueError(f"Failed to parse raw light CSV: {last_err or 'missing rows (wavelengths/I0/D)'}")
    if not (len(wl) == len(I0) == len(D)):
        raise ValueError(f"Length mismatch: wavelengths({len(wl)}), I0({len(I0)}), D({len(D)}).")
    wl = np.asarray(wl, dtype=float)
    I0 = np.asarray(I0, dtype=float)
    D  = np.asarray(D, dtype=float)
    if not np.all(np.diff(wl) >= -1e-9):
        order = np.argsort(wl)
        wl, I0, D = wl[order], I0[order], D[order]
    return wl, I0, D

def _load_time_series(path: str, prepend_zero_if_needed: bool = True) -> np.ndarray:
    try:
        ts = pd.read_csv(path, usecols=[0], skiprows=1, header=None, encoding='utf-8')
    except Exception:
        ts = pd.read_csv(path, usecols=[0], header=None, encoding='utf-8', engine='python')
    arr = pd.to_numeric(ts.iloc[:, 0].astype(str).str.replace(',', '.'), errors='coerce').to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Time series file has no numeric data.")
    if prepend_zero_if_needed and (arr[0] > 1e-9):
        arr = np.insert(arr, 0, 0.0)
    arr = np.maximum.accumulate(arr)
    return arr

def _load_matrix_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.csv', '.txt'):
        try:
            df = pd.read_csv(path, header=None, sep=None, engine='python')
        except Exception:
            df = pd.read_csv(path, header=None, sep=';')
        df = df.applymap(lambda x: str(x).strip().replace(',', '.') if pd.notna(x) else x)
        X = pd.DataFrame(df).apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    elif ext == '.npz':
        arrs = np.load(path)
        key = list(arrs.keys())[0]
        A = np.array(arrs[key])
        if A.ndim == 1:
            X = A.reshape(-1, 1)
        elif A.ndim == 2:
            X = A
        else:
            raise ValueError(f"NPZ array ndim={A.ndim} not supported")
        X = X.astype(np.float32)
    elif ext == '.h5':
        with h5py.File(path, 'r') as f:
            def _first_2d(g):
                for k, v in g.items():
                    if isinstance(v, h5py.Dataset) and v.ndim == 2:
                        return v[...]
                    if isinstance(v, h5py.Group):
                        got = _first_2d(v)
                        if got is not None:
                            return got
                return None
            A = _first_2d(f)
            if A is None:
                raise ValueError("No 2D dataset found in h5.")
            X = np.array(A, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported matrix file: {ext}")
    if X.ndim != 2:
        raise ValueError(f"Matrix is not 2D (shape={X.shape}).")
    X = np.where(np.isfinite(X), X, np.nan).astype(np.float32)
    return X

# =========================
# RowOpHeader 图标“摘除”（保留拖动）
# =========================
def _strip_rowop_icons(header: OpRowHeader):
    for attr in ("iconAdd", "iconDel", "pixAdd", "pixDel", "ICON_ADD", "ICON_DEL"):
        if hasattr(header, attr):
            try: setattr(header, attr, None)
            except Exception: pass
    for meth in ("_paintButtons", "_drawButtons", "_drawButtonIcons", "_updateButtonRects"):
        if hasattr(header, meth):
            try: setattr(header, meth, (lambda *a, **k: None))
            except Exception: pass
    if hasattr(header, "_buttonRects"):
        try: setattr(header, "_buttonRects", lambda *a, **k: {})
        except Exception: pass
    for meth in ("_hitAdd", "_hitDel", "_isOverAdd", "_isOverDel"):
        if hasattr(header, meth):
            try: setattr(header, meth, (lambda *a, **k: False))
            except Exception: pass
    try:
        header.paintSection = lambda painter, rect, logicalIndex: QHeaderView.paintSection(header, painter, rect, logicalIndex)
    except Exception:
        pass
    try:
        header.setStyleSheet("""
        QHeaderView::section QToolButton, QHeaderView::section QPushButton { width:0; height:0; margin:0; padding:0; border:none; }
        """)
    except Exception:
        pass
    try:
        header.viewport().update(); header.update()
    except Exception:
        pass
# ======================================
# 导入/导出：标准格式 ↔ 内部格式
# ======================================
def _std_to_internal(df_std: pd.DataFrame, channel_count: int = CHANNEL_COUNT) -> pd.DataFrame:
    """
    标准CSV -> 内部 DataFrame(INTERNAL_COLS)
    兼容：
      - 'Ch-1' / 'Ch1'
      - 'Time' / 'Time(s)'
      - 'Description' / 'Descritption'（对方CSV常见拼写）
    """
    df_src = df_std.copy()

    # --- 列名规范化（做一个映射，容错空格/中划线/下划线/[]/斜杠/大小写）---
    def _norm(s: str) -> str:
        return (str(s).strip().lower()
                .replace(" ", "").replace("-", "").replace("_", "")
                .replace("[", "").replace("]", "").replace("/", ""))

    colmap = {_norm(c): str(c) for c in df_src.columns}

    def _get_series(keys, default=None):
        """按多个候选key查列（已规范化），找不到则返回与 df_src.index 对齐的默认Series。"""
        for k in keys:
            k2 = _norm(k)
            if k2 in colmap:
                return df_src[colmap[k2]]
        if default is None:
            default = ""
        # 返回和原表等长的Series，避免标量触发 .fillna 错误
        return pd.Series([default] * len(df_src), index=df_src.index)

    # --- 输出骨架 ---
    out = pd.DataFrame(columns=INTERNAL_COLS)
    n = len(df_src)

    # Step
    step = pd.to_numeric(_get_series(["Step"]), errors="coerce")
    if step.isna().all():
        step = pd.Series(np.arange(1, n + 1, dtype=int), index=df_src.index)
    else:
        step = step.fillna(method="ffill").fillna(0).astype(int)
    out["step"] = step

    # Time -> duration_s
    dur = pd.to_numeric(_get_series(["Time", "Time(s)"]), errors="coerce").fillna(0.0).astype(float)
    out["duration_s"] = dur

    # 链式 start/end
    start = [0.0]
    for i in range(1, n):
        start.append(float(start[i - 1]) + float(dur.iloc[i - 1]))
    out["start_s"] = start
    out["end_s"] = out["start_s"] + out["duration_s"]

    # Valve/Color/Description
    out["valve"] = _get_series(["Valve"]).astype(str)
    out["color"] = _get_series(["Color"]).astype(str)
    out["description"] = _get_series(["Description", "Descritption"]).astype(str)

    # 通道列
    def _norm_dir(v: Any) -> str:
        s = str(v).strip().upper()
        if s in ("CW", "CLOCKWISE", "C"): return "CW"
        if s in ("CCW", "COUNTERCLOCKWISE", "CC"): return "CCW"
        if s in ("OFF", "", "0", "NONE"): return "OFF"
        return "OFF"

    for k in range(1, channel_count + 1):
        # 允许 Ch-1 / Ch1 两种
        flow_ser = pd.to_numeric(
            _get_series([f"Ch-{k} Flow [ml/min]", f"Ch{k} Flow [ml/min]"]),
            errors="coerce"
        ).fillna(0.0)
        out[f"ch{k}_flow_ul_min"] = (flow_ser * 1000.0).astype(float)

        dir_ser = _get_series([f"Ch-{k} Direction", f"Ch{k} Direction"]).map(_norm_dir)
        out[f"ch{k}_direction"] = dir_ser

        tube_ser = pd.to_numeric(
            _get_series([f"Ch-{k} Tubesize [mm]", f"Ch{k} Tubesize [mm]"]),
            errors="coerce"
        )
        out[f"ch{k}_tube_mm"] = tube_ser

    # 颜色兜底（可选）
    try:
        import matplotlib.colors as mcolors
        def ok_hex(s):
            try:
                mcolors.to_rgba(s)
                return True
            except Exception:
                return False
        out["color"] = out["color"].apply(lambda s: s if ok_hex(s) else "#CCCCCC")
    except Exception:
        pass

    return out[INTERNAL_COLS].astype(object)


def _internal_to_std(df_int: pd.DataFrame, channel_count: int = CHANNEL_COUNT) -> pd.DataFrame:
    """
    内部 DataFrame -> 标准CSV（分号分隔；列名/格式严格对齐“标准”）
    - Flow: µL/min → ml/min，保留两位小数（字符串格式）
    - Tubesize: 两位小数（字符串格式）
    - Time: 取 duration_s，整数（字符串格式，无小数点）
    - 列名：Ch-1/2/..，Time，Descritption（与对方软件保持一致）
    """
    df = df_int.copy()

    # === 构造标准列名 ===
    out_cols = ["Step"]
    for k in range(1, channel_count + 1):
        out_cols += [
            f"Ch-{k} Flow [ml/min]",
            f"Ch-{k} Direction",
            f"Ch-{k} Tubesize [mm]",
        ]
    out_cols += ["Time", "Valve", "Color", "Descritption"]  # 注意拼写

    out = pd.DataFrame(columns=out_cols)

    # Step：整数 → 字符串
    step = pd.to_numeric(df.get("step"), errors="coerce").fillna(0).astype(int)
    out["Step"] = step.astype(str)

    # 通道：格式化为字符串
    for k in range(1, channel_count + 1):
        f_ul = pd.to_numeric(df.get(f"ch{k}_flow_ul_min"), errors="coerce").fillna(0.0)
        f_ml = f_ul / 1000.0
        out[f"Ch-{k} Flow [ml/min]"] = f_ml.map(lambda x: f"{x:.2f}")  # 两位小数

        dir_series = df.get(f"ch{k}_direction", "OFF").astype(str).str.upper()
        # 简单规范化（可选）
        dir_series = dir_series.where(dir_series.isin(["CW", "CCW", "OFF"]), "OFF")
        out[f"Ch-{k} Direction"] = dir_series

        tube = pd.to_numeric(df.get(f"ch{k}_tube_mm"), errors="coerce")
        out[f"Ch-{k} Tubesize [mm]"] = tube.map(lambda x: f"{x:.2f}" if pd.notna(x) else "")

    # Time：duration_s → 整数字符串
    dur = pd.to_numeric(df.get("duration_s"), errors="coerce").fillna(0.0)
    out["Time"] = dur.map(lambda x: f"{int(round(x))}")

    # 其它
    out["Valve"] = df.get("valve", "").astype(str)
    out["Color"] = df.get("color", "").astype(str)
    out["Descritption"] = df.get("description", "").astype(str)

    return out

# ======================================
# —— 调色盘（可拖拽） & 可接收拖拽的表 ——（保留）
# ======================================


class DroppableTableView(QTableView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)
        self.setDefaultDropAction(Qt.CopyAction)
    def dragEnterEvent(self, e):
        if e.mimeData().hasText() and self._looks_like_hex(e.mimeData().text()): e.acceptProposedAction()
        else: e.ignore()
    def dragMoveEvent(self, e):
        if e.mimeData().hasText() and self._looks_like_hex(e.mimeData().text()): e.acceptProposedAction()
        else: e.ignore()
    def dropEvent(self, e):
        txt = e.mimeData().text().strip()
        if not self._looks_like_hex(txt): e.ignore(); return
        idx = self.indexAt(e.pos()); model = self.model()
        if not model: e.ignore(); return
        targets = []
        sel = self.selectionModel()
        if sel and idx.isValid() and idx in sel.selectedIndexes(): targets = sel.selectedIndexes()
        elif idx.isValid(): targets = [idx]
        changed_any = False
        for i in targets:
            changed_any |= bool(model.setData(i, txt, Qt.EditRole))
        if changed_any: e.acceptProposedAction()
        else:
            model.dataChanged.emit(idx, idx, [Qt.DisplayRole, Qt.EditRole]); e.acceptProposedAction()
    @staticmethod
    def _looks_like_hex(s: str) -> bool:
        s = s.strip()
        if len(s) not in (4,7) or not s.startswith("#"): return False
        try: int(s[1:], 16); return True
        except Exception: return False

# ======================================
# ===== 新：隐藏标记 & 行/列头部（行支持 +/🗑 悬停/点击） =====
# ======================================
class _HideMarkers:
    """共享的隐藏区间记录：rows/cols 都是 {start: end}（闭区间）"""
    def __init__(self):
        self.row_ranges: Dict[int, int] = {}
        self.col_ranges: Dict[int, int] = {}

HIDE_MARKERS = _HideMarkers()



# ======================================
# 导入向导（保留，但 Pump CSV 使用标准解析）
# ======================================
class ImportBuildDialog(QDialog):
    def __init__(self, parent: 'MainWin'):
        super().__init__(parent)
        self.setWindowTitle("Import & Build")
        self.setModal(True)
        self.resize(780, 540)
        self.parent_win = parent

        self.ctx: Dict[str, Any] = {
            "h5_path": parent.current_h5_path or "",
            "raw_light_csv": "",
            "time_csv": "",
            "ext_path": "",
            "pump_csv": "",
            "fix": {"prepend_zero": True, "align_strategy": "trim", "coerce_colors": True},
        }

        # Page 1: HDF5
        self.ed_h5 = QLineEdit(self.ctx["h5_path"]); self.ed_h5.setReadOnly(True)
        self.btn_h5_open = QPushButton("Open…")
        self.btn_h5_new  = QPushButton("Create…")
        self.chk_use_current = QCheckBox("Use current opened HDF5")
        self.chk_use_current.setChecked(bool(parent.current_h5_path))
        h5_form = QFormLayout()
        h5_form.addRow("Target HDF5:", self.ed_h5)
        row_h5_btn = QHBoxLayout()
        row_h5_btn.addWidget(self.btn_h5_open); row_h5_btn.addWidget(self.btn_h5_new); row_h5_btn.addStretch(1)
        h5_form.addRow(row_h5_btn); h5_form.addRow(self.chk_use_current)
        self.page1 = QWidget(); self.page1.setLayout(h5_form)

        # Page 2: Inputs
        self.ed_raw = QLineEdit(); self.ed_time = QLineEdit(); self.ed_ext = QLineEdit(); self.ed_pump = QLineEdit()
        for ed in (self.ed_raw, self.ed_time, self.ed_ext, self.ed_pump): ed.setReadOnly(True)
        self.btn_raw  = QPushButton("Select…"); self.btn_time = QPushButton("Select…")
        self.btn_ext  = QPushButton("Select…"); self.btn_pump = QPushButton("Select…")
        self.btn_prev_raw  = QPushButton("Preview"); self.btn_prev_time = QPushButton("Preview")
        self.btn_prev_ext  = QPushButton("Preview"); self.btn_prev_pump = QPushButton("Preview")
        self.chk_prepend0 = QCheckBox("Prepend 0 s if first time > 0"); self.chk_prepend0.setChecked(True)

        grid2 = QGridLayout()
        grid2.addWidget(QLabel("Raw Light Source (csv; semicolon rows)"), 0,0)
        grid2.addWidget(self.ed_raw, 0,1); grid2.addWidget(self.btn_raw, 0,2); grid2.addWidget(self.btn_prev_raw, 0,3)
        grid2.addWidget(QLabel("Time Series (csv; first column only)"), 1,0)
        grid2.addWidget(self.ed_time, 1,1); grid2.addWidget(self.btn_time, 1,2); grid2.addWidget(self.btn_prev_time, 1,3)
        grid2.addWidget(QLabel("Raw Spectra Extinction / Intensity (csv/npz/h5, optional)"), 2,0)
        grid2.addWidget(self.ed_ext, 2,1); grid2.addWidget(self.btn_ext, 2,2); grid2.addWidget(self.btn_prev_ext, 2,3)
        grid2.addWidget(QLabel("Pump Plan (standard CSV)"), 3,0)
        grid2.addWidget(self.ed_pump, 3,1); grid2.addWidget(self.btn_pump, 3,2); grid2.addWidget(self.btn_prev_pump, 3,3)
        grid2.addWidget(self.chk_prepend0, 4,0,1,4)
        self.page2 = QWidget(); self.page2.setLayout(grid2)

        # Page 3: Validate
        self.txt_val = QTextEdit(); self.txt_val.setReadOnly(True)
        self.chk_fix_colors = QCheckBox("Replace invalid colors with default (#cccccc)"); self.chk_fix_colors.setChecked(True)
        self.align_edit = QLineEdit("trim")
        self.chk_prepend0_mirror = QCheckBox("Prepend 0 s if first time > 0")
        self.chk_prepend0_mirror.setChecked(self.chk_prepend0.isChecked())
        self.chk_prepend0.toggled.connect(self.chk_prepend0_mirror.setChecked)
        self.chk_prepend0_mirror.toggled.connect(self.chk_prepend0.setChecked)

        self.page3 = QWidget()
        lay3 = QVBoxLayout(self.page3)
        lay3.addWidget(QLabel("Validation Summary:")); lay3.addWidget(self.txt_val, 1)
        gfix = QGroupBox("Fix Options"); ffix = QFormLayout(gfix)
        ffix.addRow("Time prepend 0s:", self.chk_prepend0_mirror)
        ffix.addRow("Align spectra-time (trim/pad/none):", self.align_edit)
        ffix.addRow(self.chk_fix_colors)
        lay3.addWidget(gfix)

        # Page 4: Import
        self.txt_runlog = QTextEdit(); self.txt_runlog.setReadOnly(True)
        self.page4 = QWidget(); lay4 = QVBoxLayout(self.page4)
        lay4.addWidget(QLabel("Run Log:")); lay4.addWidget(self.txt_runlog, 1)

        # Tabs + buttons
        self.tabs = QTabWidget()
        self.tabs.addTab(self.page1, "1) HDF5")
        self.tabs.addTab(self.page2, "2) Inputs")
        self.tabs.addTab(self.page3, "3) Validate")
        self.tabs.addTab(self.page4, "4) Import")

        self.btn_prev = QPushButton("◀ Back"); self.btn_next = QPushButton("Next ▶")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_start = QPushButton("Start Import"); self.btn_start.setEnabled(False)

        row_btn = QHBoxLayout()
        row_btn.addWidget(self.btn_prev); row_btn.addWidget(self.btn_next); row_btn.addStretch(1)
        row_btn.addWidget(self.btn_start); row_btn.addWidget(self.btn_cancel)

        root = QVBoxLayout(self); root.addWidget(self.tabs, 1); root.addLayout(row_btn)

        # 连接
        self.btn_h5_open.clicked.connect(self._pick_h5_open)
        self.btn_h5_new.clicked.connect(self._pick_h5_new)
        self.chk_use_current.toggled.connect(self._use_current_h5)

        self.btn_raw.clicked.connect(lambda: self._pick_file(self.ed_raw,  "CSV Files (*.csv);;All Files (*)"))
        self.btn_time.clicked.connect(lambda: self._pick_file(self.ed_time, "CSV Files (*.csv);;All Files (*)"))
        self.btn_ext.clicked.connect(lambda: self._pick_file(self.ed_ext,  "Data Files (*.csv *.npz *.h5);;All Files (*)"))
        self.btn_pump.clicked.connect(lambda: self._pick_file(self.ed_pump, "CSV Files (*.csv);;All Files (*)"))

        self.btn_prev_raw.clicked.connect(lambda: self._preview(self.ed_raw.text()))
        self.btn_prev_time.clicked.connect(lambda: self._preview(self.ed_time.text()))
        self.btn_prev_ext.clicked.connect(lambda: self._preview(self.ed_ext.text()))
        self.btn_prev_pump.clicked.connect(lambda: self._preview(self.ed_pump.text()))

        self.btn_prev.clicked.connect(self._go_prev)
        self.btn_next.clicked.connect(self._go_next)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_start.clicked.connect(self._start_import)

        self._update_nav()

    def _use_current_h5(self, checked: bool):
        if checked and self.parent_win.current_h5_path:
            self.ctx["h5_path"] = self.parent_win.current_h5_path
            self.ed_h5.setText(self.ctx["h5_path"])

    def _pick_h5_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open HDF5", "", "HDF5 (*.h5)")
        if path:
            self.ctx["h5_path"] = path
            self.ed_h5.setText(path)

    def _pick_h5_new(self):
        path, _ = QFileDialog.getSaveFileName(self, "Create HDF5", "", "HDF5 (*.h5)")
        if not path:
            return
        self.parent_win.model.create_empty(path, pump_cols=INTERNAL_COLS, channel_cols=None)
        self.ctx["h5_path"] = path
        self.ed_h5.setText(path)
        self.parent_win.current_h5_path = path
        self.parent_win.tree.load_h5(path)

    def _pick_file(self, target_edit: QLineEdit, filter_str: str):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", filter_str)
        if not path: return
        dlg = QProgressDialog("Reading file…", None, 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal); dlg.setMinimumDuration(150); dlg.show()
        QApplication.processEvents()
        target_edit.setText(path)
        try: _ = os.path.getsize(path)
        except Exception: pass
        dlg.close()

    def _preview(self, path: str):
        if not path:
            QMessageBox.information(self, "Preview", "No file selected."); return
        if os.path.splitext(path)[1].lower() in ('.csv', '.txt'):
            txt = _read_csv_head(path, n=12)
            QMessageBox.information(self, "Preview (CSV head)", txt)
        else:
            try:
                sz = os.path.getsize(path)
                QMessageBox.information(self, "Preview", f"{path}\nsize={sz} bytes")
            except Exception as e:
                QMessageBox.information(self, "Preview", f"{path}\n({e})")

    def _go_prev(self):
        i = self.tabs.currentIndex()
        if i > 0: self.tabs.setCurrentIndex(i-1)
        self._update_nav()

    def _go_next(self):
        i = self.tabs.currentIndex()
        if i == 0:
            if not self.ed_h5.text().strip():
                QMessageBox.warning(self, "HDF5", "Please choose or create a target HDF5 file.")
                return
        elif i == 1:
            self.ctx["raw_light_csv"] = self.ed_raw.text().strip()
            self.ctx["time_csv"] = self.ed_time.text().strip()
            self.ctx["ext_path"] = self.ed_ext.text().strip()
            self.ctx["pump_csv"] = self.ed_pump.text().strip()
            self.ctx["fix"]["prepend_zero"] = bool(self.chk_prepend0.isChecked())
            miss = [k for k, v in {
                "Raw Light Source": self.ctx["raw_light_csv"],
                "Time Series": self.ctx["time_csv"],
                "Pump Plan": self.ctx["pump_csv"],
            }.items() if not v]
            if miss:
                QMessageBox.warning(self, "Inputs", "Missing: " + ", ".join(miss))
                return
            self._quick_validate()
        elif i == 2:
            self.ctx["fix"]["prepend_zero"] = bool(self.chk_prepend0.isChecked())
            self.ctx["fix"]["align_strategy"] = (self.align_edit.text().strip().lower() or "trim")
            self.ctx["fix"]["coerce_colors"] = bool(self.chk_fix_colors.isChecked())
            self.btn_start.setEnabled(True)
        if i < self.tabs.count() - 1:
            self.tabs.setCurrentIndex(i+1)
        self._update_nav()

    def _update_nav(self):
        i = self.tabs.currentIndex()
        self.btn_prev.setEnabled(i > 0)
        self.btn_next.setEnabled(i < self.tabs.count()-1 and i != 3)
        self.btn_start.setEnabled(i == 3 and bool(self.ctx.get("h5_path")))

    def _quick_validate(self):
        msgs = []
        try:
            wl, I0, D = _parse_raw_light_source(self.ed_raw.text().strip())
            msgs.append(f"✅ Raw Light: wl/I0/D length={len(wl)} (monotonic: {'yes' if np.all(np.diff(wl)>=-1e-9) else 'no'})")
        except Exception as e:
            msgs.append(f"❌ Raw Light: {e}")

        try:
            ts = _load_time_series(self.ed_time.text().strip(), prepend_zero_if_needed=self.chk_prepend0.isChecked())
            msgs.append(f"✅ Time: length={len(ts)}, first={ts[0]:.4g}, last={ts[-1]:.4g}")
        except Exception as e:
            msgs.append(f"❌ Time: {e}")

        ext_p = self.ed_ext.text().strip()
        if ext_p:
            try:
                X = _load_matrix_any(ext_p); msgs.append(f"✅ Spectra matrix: shape={X.shape}")
            except Exception as e:
                msgs.append(f"⚠ Spectra matrix: {e}")
        else:
            msgs.append("ℹ Spectra matrix: (not provided)")

        try:
            df_pp_std = pd.read_csv(self.ed_pump.text().strip(), sep=";", engine="python")
            _ = _std_to_internal(df_pp_std)  # 只试转换
            msgs.append(f"✅ Pump Plan (standard): rows={len(df_pp_std)}")
        except Exception as e:
            msgs.append(f"❌ Pump Plan: {e}")

        self.txt_val.setPlainText("\n".join(msgs))

    def _start_import(self):
        self.ctx["h5_path"] = self.ed_h5.text().strip()
        self.ctx["raw_light_csv"] = self.ed_raw.text().strip()
        self.ctx["time_csv"] = self.ed_time.text().strip()
        self.ctx["ext_path"] = self.ed_ext.text().strip()
        self.ctx["pump_csv"] = self.ed_pump.text().strip()
        self.ctx["fix"]["prepend_zero"] = bool(self.chk_prepend0.isChecked())
        self.ctx["fix"]["align_strategy"] = (self.align_edit.text().strip().lower() or "trim")
        self.ctx["fix"]["coerce_colors"] = bool(self.chk_fix_colors.isChecked())

        dlg = QProgressDialog("Importing…", "Cancel", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal); dlg.setMinimumDuration(200); dlg.setAutoClose(False); dlg.show()

        self.thread = QThread(self)
        self.worker = ImportTask(self.ctx)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(lambda p, s: (dlg.setValue(p), dlg.setLabelText(s), self.txt_runlog.append(f"{p}% {s}")))
        self.worker.error.connect(lambda e: (dlg.cancel(), QMessageBox.critical(self, "Import Error", e), self.txt_runlog.append(f"ERROR: {e}"), self.thread.quit()))
        self.worker.cancelled.connect(lambda: (self.txt_runlog.append("Cancelled."), self.thread.quit()))
        self.worker.finished.connect(lambda info: self._on_done(info, dlg))
        dlg.canceled.connect(self.worker.cancel)
        self.thread.start()

    def _on_done(self, info: dict, dlg: QProgressDialog):
        dlg.setValue(100); dlg.close()
        self.txt_runlog.append("✅ Done."); h5p = info.get("h5")
        try:
            self.parent_win.current_h5_path = h5p
            self.parent_win.tree.load_h5(h5p)
            try: self.parent_win.tree.expandToDepth(2)
            except Exception: pass
            self.parent_win.tree.select_path("/metadata/pump_plan")
        except Exception:
            pass
        try: self.parent_win.tabs.setCurrentWidget(self.parent_win._pump_tab_widget)
        except Exception: pass
        self.thread.quit()
        summary = (
            f"HDF5: {h5p}\n"
            f"time={info.get('n_time')} | wl={info.get('n_wl')}\n"
            f"computed_intensity={info.get('computed_intensity')} | "
            f"align={info.get('align_strategy')} | prepend0={info.get('prepend_zero')}\n"
            f"pump rows={info.get('pump_rows')}"
        )
        QMessageBox.information(self, "Import Finished", summary)

# ======================================
# 后台任务（写 HDF5）：把标准CSV先转内部格式再写入
# ======================================
class ImportTask(QObject):
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    finished = pyqtSignal(dict)
    cancelled = pyqtSignal()

    def __init__(self, ctx: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._cancel = False
    def cancel(self): self._cancel = True

    def _write_1d(self, f: h5py.File, path: str, data: np.ndarray, dtype, attrs: Dict[str, Any]):
        tmp = path + "_tmp"
        if tmp in f: del f[tmp]
        dset = f.create_dataset(tmp, data=data.astype(dtype), compression="gzip")
        for k, v in attrs.items():
            try:
                if isinstance(v, (list, tuple)):
                    v = np.array([str(x) for x in v], dtype=h5py.string_dtype('utf-8'))
                elif isinstance(v, str):
                    v = np.string_(v)
                dset.attrs[k] = v
            except Exception:
                pass
        if path in f: del f[path]
        f.move(tmp, path)

    def _write_2d(self, f: h5py.File, path: str, data: np.ndarray, dtype, attrs: Dict[str, Any]):
        tmp = path + "_tmp"
        if tmp in f: del f[tmp]
        dset = f.create_dataset(tmp, data=data.astype(dtype), compression="gzip")
        for k, v in attrs.items():
            try:
                if isinstance(v, (list, tuple)):
                    v = np.array([str(x) for x in v], dtype=h5py.string_dtype('utf-8'))
                elif isinstance(v, str):
                    v = np.string_(v)
                dset.attrs[k] = v
            except Exception:
                pass
        if path in f: del f[path]
        f.move(tmp, path)

    def _write_pump_plan(self, f: h5py.File, df_pp: pd.DataFrame, imported_from: str, coerce_colors: bool):
        g_meta = f.require_group("/metadata")
        path = "/metadata/pump_plan"; tmp = path + "_tmp"
        if tmp in f: del f[tmp]
        df = df_pp.copy()
        for c in INTERNAL_COLS:
            if c not in df.columns: df[c] = ""
        df = df[INTERNAL_COLS]
        arr = df.astype(str).to_numpy()
        dt = h5py.string_dtype('utf-8', None)
        dset = f.create_dataset(tmp, data=arr.astype(dt), compression="gzip")
        dset.attrs["columns"] = np.array(INTERNAL_COLS, dtype=h5py.string_dtype('utf-8'))
        dset.attrs["cleaned_by"] = np.string_("std_to_internal")
        dset.attrs["imported_from"] = np.string_(imported_from or "")
        dset.attrs["coerce_colors"] = bool(coerce_colors)
        try:
            import json
            payload = {"rows": df.to_dict(orient="records")}
            g_meta.attrs["pump_plan"] = json.dumps(payload, ensure_ascii=False)
        except Exception:
            pass
        if path in f: del f[path]
        f.move(tmp, path)

    def run(self):
        try:
            h5_path: str = self.ctx["h5_path"]
            raw_light_csv: str = self.ctx["raw_light_csv"]
            time_csv: str = self.ctx["time_csv"]
            pump_csv: str = self.ctx["pump_csv"]
            ext_path: Optional[str] = self.ctx.get("ext_path", None)
            fix = self.ctx.get("fix", {})
            prepend_zero = bool(fix.get("prepend_zero", True))
            align_strategy = fix.get("align_strategy", "trim")
            coerce_colors = bool(fix.get("coerce_colors", True))

            if self._cancel: self.cancelled.emit(); return

            self.progress.emit(2, "Parsing Raw Light Source…")
            wl, I0, D = _parse_raw_light_source(raw_light_csv)
            if self._cancel: self.cancelled.emit(); return

            self.progress.emit(6, "Parsing Time Series…")
            time_arr = _load_time_series(time_csv, prepend_zero_if_needed=prepend_zero)
            if self._cancel: self.cancelled.emit(); return

            X_mat = None; used_ext = False
            if ext_path:
                self.progress.emit(9, "Loading spectra matrix…")
                X_mat = _load_matrix_any(ext_path)
                if X_mat.shape[1] != wl.size:
                    nmin = min(X_mat.shape[1], wl.size)
                    X_mat = X_mat[:, :nmin]; wl = wl[:nmin]; I0 = I0[:nmin]; D = D[:nmin]
                dt = X_mat.shape[0] - time_arr.size
                if dt == 1 and align_strategy == "trim":
                    X_mat = X_mat[:time_arr.size, :]
                elif dt == -1 and align_strategy == "pad":
                    pad = np.full((1, X_mat.shape[1]), np.nan, dtype=np.float32)
                    X_mat = np.vstack([X_mat, pad])
                used_ext = True

            self.progress.emit(12, "Parsing Pump Plan (standard)…")
            df_std = pd.read_csv(pump_csv, sep=";", engine="python")
            df_pp = _std_to_internal(df_std)
            if coerce_colors and "color" in df_pp.columns:
                try:
                    import matplotlib.colors as mcolors
                    def ok_hex(s):
                        try: mcolors.to_rgba(s); return True
                        except Exception: return False
                    df_pp["color"] = df_pp["color"].apply(lambda s: s if ok_hex(str(s)) else "#cccccc")
                except Exception:
                    pass

            if self._cancel: self.cancelled.emit(); return

            self.progress.emit(20, "Opening HDF5…")
            with h5py.File(h5_path, "a") as f:
                self.progress.emit(28, "Writing /data/wavelengths …")
                self._write_1d(f, "/data/wavelengths", wl, np.float64, {
                    "columns": ["wavelength_nm"], "units": "nm", "source_path": raw_light_csv
                })
                if self._cancel: self.cancelled.emit(); return

                self.progress.emit(34, "Writing /data/light_intensity (I0)…")
                self._write_1d(f, "/data/light_intensity", I0, np.float32, {
                    "columns": ["I0"], "units": "a.u.", "source_path": raw_light_csv
                })
                if self._cancel: self.cancelled.emit(); return

                self.progress.emit(40, "Writing /data/dark_intensity (D)…")
                self._write_1d(f, "/data/dark_intensity", D, np.float32, {
                    "columns": ["D"], "units": "a.u.", "source_path": raw_light_csv
                })
                if self._cancel: self.cancelled.emit(); return

                self.progress.emit(46, "Writing /data/time_series …")
                self._write_1d(f, "/data/time_series", time_arr, np.float64, {
                    "columns": ["time_s"], "units": "s", "source_path": time_csv, "prepend_zero": bool(prepend_zero)
                })
                if self._cancel: self.cancelled.emit(); return

                if X_mat is not None:
                    self.progress.emit(58, "Processing spectra matrix…")
                    if used_ext:
                        self.progress.emit(66, "Computing intensity from extinction + I0/D …")
                        with np.errstate(over='ignore', invalid='ignore'):
                            ten_pow = np.power(10.0, -X_mat.astype(np.float64))
                            base = (I0 - D).astype(np.float64)[None, :]
                            I = D.astype(np.float64)[None, :] + base * ten_pow
                            I = np.where(np.isfinite(I), I, np.nan).astype(np.float32)
                        self._write_2d(f, "/data/intensity", I, np.float32, {
                            "units": "a.u.", "source": "computed(ext+I0+D)", "align_strategy": str(align_strategy)
                        })
                        self.progress.emit(72, "Writing /data/raw_spectra_extinction …")
                        self._write_2d(f, "/data/raw_spectra_extinction", X_mat, np.float32, {"units": "a.u.", "note": "as provided"})
                    else:
                        self.progress.emit(66, "Writing /data/intensity …")
                        self._write_2d(f, "/data/intensity", X_mat, np.float32, {
                            "units": "a.u.", "source": "device", "align_strategy": str(align_strategy)
                        })
                if self._cancel: self.cancelled.emit(); return

                self.progress.emit(82, "Writing /metadata/pump_plan …")
                self._write_pump_plan(f, df_pp, pump_csv, coerce_colors)

            if self._cancel: self.cancelled.emit(); return

            summary = {
                "n_time": int(time_arr.size),
                "n_wl": int(wl.size),
                "used_ext": bool(X_mat is not None and used_ext),
                "computed_intensity": bool(X_mat is not None and used_ext),
                "align_strategy": str(align_strategy),
                "prepend_zero": bool(prepend_zero),
                "pump_rows": int(len(df_pp)),
                "h5": h5_path,
            }
            self.progress.emit(100, "Done."); self.finished.emit(summary)
        except Exception as e:
            self.error.emit(str(e))

# =========================
# 主窗口
# =========================
class MainWin(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSPR HDF5 Builder")
        self.model = HDF5Model()
        self.current_h5_path = None

        # ===== 左侧：五个主按钮 =====
        btn_import_build = QPushButton("Build New HDF5")
        btn_open_h5      = QPushButton("Open HDF5")
        btn_save_h5      = QPushButton("Save as HDF5")
        btn_load_raw     = QPushButton("Load RAW")
        btn_save_refresh = QPushButton("Save / Refresh")

        left = QVBoxLayout()
        left.setContentsMargins(8, 8, 0, 8)   # 右边距=0，让左栏更贴近中间Tabs
        left.addWidget(btn_import_build)
        left.addWidget(btn_open_h5)
        left.addWidget(btn_save_h5)
        left.addWidget(btn_load_raw)
        left.addWidget(btn_save_refresh)

        # ===== 左侧底部：Hide/Show + 调色盘（紧挨在一起）=====
        # 小框：仅 Pump Plan 显示（半包围，无右边框）
        self.pp_tooldock = QFrame()
        self.pp_tooldock.setFrameShape(QFrame.StyledPanel)
        self.pp_tooldock.setObjectName("ppToolDock")
        self.pp_tooldock.setMaximumWidth(180)  # 90 太窄，180更合适
        self.pp_tooldock.setStyleSheet("""
        #ppToolDock {
            background:#fafafa;
            border-top:    1px solid rgba(0,0,0,0.15);
            border-left:   1px solid rgba(0,0,0,0.15);
            border-bottom: 1px solid rgba(0,0,0,0.15);
            border-right:  0;
            border-top-left-radius: 8px;
            border-bottom-left-radius: 8px;
            border-top-right-radius: 0;
            border-bottom-right-radius: 0;
        }
        #ppToolDock QPushButton {
            padding: 6px 8px;
            border: 1px solid rgba(0,0,0,0.12);
            border-radius: 6px;
        }
        #ppToolDock QPushButton:hover { background:#ffffff; }
        """)
        self.pp_tooldock_layout = QVBoxLayout(self.pp_tooldock)
        self.pp_tooldock_layout.setContentsMargins(8, 8, 8, 8)
        self.pp_tooldock_layout.setSpacing(8)

        btn_hide = QPushButton("Hide")
        btn_show = QPushButton("Show All")
        self.pp_tooldock_layout.addWidget(btn_hide, 0, Qt.AlignTop)
        self.pp_tooldock_layout.addWidget(btn_show, 0, Qt.AlignTop)
        self.pp_tooldock_layout.addStretch(1)
        btn_hide.clicked.connect(self._pp_hide_selection)
        btn_show.clicked.connect(self._pp_show_all)
        self.pp_tooldock.hide()  # 仅 Pump Plan 时显示

        # 调色盘
        self.palette_widget = ColorPalette(items=PALETTE_SPEC)

        # 打包：小框在上、调色盘在下，并贴在左栏底部【靠右】
        bottom_stack = QWidget()
        bs = QVBoxLayout(bottom_stack)
        bs.setContentsMargins(0, 12, 0, 0)
        bs.setSpacing(8)
        bs.setAlignment(Qt.AlignRight | Qt.AlignBottom)
        bs.addWidget(self.pp_tooldock, 0, Qt.AlignRight)
        #bs.addWidget(self.palette_widget, 0, Qt.AlignRight)
        # NEW: iOS 风格取色按钮（点击弹窗，拖拽输出 HEX）
        #self.color_pick_btn = ColorPickerButton(initial="#9BC2E6", parent=bottom_stack)
        #bs.addWidget(self.color_pick_btn, 0, Qt.AlignRight)


        left.addStretch(1)  # 顶起上方5个按钮
        left.addWidget(bottom_stack, 0, Qt.AlignRight | Qt.AlignBottom)

        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setMinimumWidth(200)

        # ===== 中间 Tabs =====
        self.tabs = QTabWidget()

        # ===== Pump Plan tab（内部统一列）=====
        self.pp2_model = PumpPlanTableModel(pd.DataFrame(columns=INTERNAL_COLS))
        if self.pp2_model.df.empty:
            self.pp2_model.add_row()
        self._renumber_steps()

        tv_pp = DroppableTableView()
        # 在创建 tv_pp 之后、设置 header 之前，加上这句
        tv_pp.setModel(self.pp2_model)

        self._pp_table = tv_pp
        
        # 行头：仍然用你的 OpRowHeader（支持行折叠 + 行插/删）
        vh_pp = OpRowHeader(tv_pp)
        tv_pp.setVerticalHeader(vh_pp)
        vh_pp.setSectionResizeMode(QHeaderView.Fixed)
        vh_pp.setDefaultSectionSize(34)
        vh_pp.setFixedWidth(40)
        vh_pp.set_row_hide_checker(lambda i: i in HIDE_MARKERS.row_ranges)
        
        vh_pp.sig_insert_above.connect(lambda r: self._pp_insert_row(r))
        vh_pp.sig_insert_below.connect(lambda r: self._pp_insert_row(r+1))
        vh_pp.sig_delete_rows.connect(self._pp_delete_rows)
        vh_pp.sig_toggle_range.connect(self._pp_expand_hidden_rows)
        
        # 列头：只做“拖拽整列选择”，不再做列折叠
        hh_pp = ColSelectHeader(tv_pp)
        tv_pp.setHorizontalHeader(hh_pp)
        hh_pp.setSectionResizeMode(QHeaderView.Interactive)  # 想固定可改成 Fixed



        # ===== 数据相关按钮（仍放底栏左侧）=====
        btn_pp_add  = QPushButton("+ Row")
        btn_pp_del  = QPushButton("− Row(s)")
        btn_pp_load = QPushButton("Load CSV (standard)")
        btn_pp_save = QPushButton("Export…")

        # ===== 这些控件将被移到左侧小框 =====
        self.cmb_time_unit = QComboBox(); self.cmb_time_unit.addItems(["s","min","h"])
        self.cmb_time_unit.setToolTip("Editing unit for duration/start/end (internal unit is seconds)")
        self.sp_from = QSpinBox(); self.sp_from.setPrefix("From "); self.sp_from.setMinimum(1); self.sp_from.setValue(1)
        self.sp_to   = QSpinBox(); self.sp_to.setPrefix(" To "); self.sp_to.setMinimum(1); self.sp_to.setValue(1)
        self.sp_rep  = QSpinBox(); self.sp_rep.setPrefix(" × "); self.sp_rep.setMinimum(1); self.sp_rep.setMaximum(99999); self.sp_rep.setValue(1)
        #self.chk_expand_on_export = QCheckBox("Expand on export only"); self.chk_expand_on_export.setChecked(True)
        btn_loop_apply = QPushButton("Apply Loop")

        self.fold_menu_btn = QToolButton(); self.fold_menu_btn.setText("View ▾"); self.fold_menu_btn.setPopupMode(QToolButton.InstantPopup)
        view_menu = QMenu(self.fold_menu_btn)
        self.act_key_only = view_menu.addAction("Show key columns only"); self.act_key_only.setCheckable(True)
        self.act_hide_zero = view_menu.addAction("Hide zero+OFF channels"); self.act_hide_zero.setCheckable(True)
        view_menu.addSeparator()
        self.channel_actions = []
        for i in range(1, CHANNEL_COUNT+1):
            act = view_menu.addAction(f"Toggle Ch{i} group"); act.setCheckable(True); act.setChecked(True)
            self.channel_actions.append((i, act))
        self.fold_menu_btn.setMenu(view_menu)

        # 连接
        btn_pp_add.clicked.connect(self._pp_add_row_tail)
        btn_pp_del.clicked.connect(lambda: self._del_rows(tv_pp))
        btn_pp_load.clicked.connect(self.on_pump_load_csv_standard)
        btn_pp_save.clicked.connect(self.on_pump_export)
        self.cmb_time_unit.currentTextChanged.connect(self._on_unit_change)
        btn_loop_apply.clicked.connect(self._apply_loop)
        self.act_key_only.toggled.connect(lambda _: self._apply_view_folding(tv_pp))
        self.act_hide_zero.toggled.connect(lambda _: self._apply_view_folding(tv_pp))
        for i, act in self.channel_actions:
            act.toggled.connect(lambda _=None, tv=tv_pp: self._apply_view_folding(tv))

        # 自动时间链
        self.pp2_model.dataChanged.connect(self._on_pp_data_changed)

        # ——— 内容区（只放表格）———
        wrap_w = QWidget()
        page_wrap = QHBoxLayout(wrap_w)
        page_wrap.setContentsMargins(0, 0, 0, 0)
        page_wrap.addWidget(tv_pp, 1)

        # —— 底栏：仅保留数据相关按钮 —— 
        row_pp2 = QHBoxLayout()
        row_pp2.addWidget(btn_pp_add)
        row_pp2.addWidget(btn_pp_del)
        row_pp2.addSpacing(10)
        row_pp2.addWidget(btn_pp_load)
        row_pp2.addWidget(btn_pp_save)
        row_pp2.addStretch(1)
        row_pp2.setSizeConstraint(QLayout.SetMinimumSize)
        row_pp2.setSpacing(8)

        lay_pp2 = QVBoxLayout()
        lay_pp2.addWidget(wrap_w, 1)
        lay_pp2.addLayout(row_pp2)
        w_pp2 = QWidget(); w_pp2.setLayout(lay_pp2)
        self._pump_tab_widget = w_pp2

        # ===== 其它标签页 =====
        self.meta_form = MetadataForm()
        self.data_table = QTableView(); self.data_table.setAlternatingRowColors(True)
        self.tabs.addTab(self.data_table, "Data")
        self._data_tab_widget = self.data_table
        self.tabs.addTab(w_pp2, "Pump Plan")
        self.tabs.addTab(self.meta_form, "Notes")
        self.tabs.setCurrentWidget(self.meta_form)

        # —— 仅在 Pump Plan 时显示左侧小框 —— 
        self.tabs.currentChanged.connect(
            lambda i: self.pp_tooldock.setVisible(self.tabs.widget(i) is self._pump_tab_widget)
        )
        self.pp_tooldock.setVisible(self.tabs.currentWidget() is self._pump_tab_widget)

        # Chrome 风格快捷键
        self.tabs.setMovable(True)
        tb = self.tabs.tabBar()
        try:
            tb.setUsesScrollButtons(True)
        except Exception:
            pass
        tb.installEventFilter(self)
        QShortcut(QKeySequence("Ctrl+Tab"), self, activated=lambda: self._cycle_tab(+1))
        QShortcut(QKeySequence("Ctrl+Shift+Tab"), self, activated=lambda: self._cycle_tab(-1))
        QShortcut(QKeySequence("Ctrl+PageDown"), self, activated=lambda: self._cycle_tab(+1))
        QShortcut(QKeySequence("Ctrl+PageUp"), self, activated=lambda: self._cycle_tab(-1))

        # 右侧 HDF5 树
        self.tree = HDF5Tree()
        self.tree.itemClicked.connect(self.on_tree_item_clicked)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_tree_ctx_menu)
        self.tree.itemDoubleClicked.connect(self._on_tree_rename_doubleclick)
        #QShortcut(QKeySequence(Delete), self, activated=lambda: self._delete_h5_node(self._get_selected_h5_path()))
        # ✅ 推荐
        QShortcut(QKeySequence(Qt.Key_Delete), self,
                  activated=lambda: self._delete_h5_node(self._get_selected_h5_path()))

        # 总布局
        c = QWidget(); lay = QHBoxLayout(c)
        lay.setContentsMargins(6, 0, 6, 0)   # 轻微收边
        lay.setSpacing(4)                    # 左栏与中间 Tabs 的间距更小→更贴
        lay.addWidget(left_w, 0); lay.addWidget(self.tabs, 3); lay.addWidget(self.tree, 2)
        self.setCentralWidget(c)

        # 顶部按钮信号
        btn_import_build.clicked.connect(self._open_import_build)
        btn_open_h5.clicked.connect(self.open_h5)
        btn_save_h5.clicked.connect(self.save_h5)
        btn_load_raw.clicked.connect(self.load_raw)
        btn_save_refresh.clicked.connect(self.save_and_refresh)

        # 初始视图
        self._apply_view_folding(tv_pp, init=True)

        # —— 把“时间/循环/视图”这组塞到左侧小框（Show All 下方）——
        side_grp = QFrame(self.pp_tooldock)
        side_grp.setObjectName("ppSideTools")
        side_grp.setStyleSheet("#ppSideTools { border-top: 1px solid rgba(0,0,0,0.08); margin-top:4px; }")
        v = QVBoxLayout(side_grp); v.setContentsMargins(0, 8, 0, 0); v.setSpacing(6)

        row_time = QHBoxLayout(); row_time.setSpacing(6); row_time.setContentsMargins(0, 0, 0, 0)
        row_time.addWidget(QLabel('Time unit:'))
        row_time.addWidget(self.cmb_time_unit, 1)
        v.addLayout(row_time)

        row_range = QHBoxLayout(); row_range.setSpacing(6); row_range.setContentsMargins(0, 0, 0, 0)
        row_range.addWidget(self.sp_from, 1)
        row_range.addWidget(self.sp_to, 1)
        v.addLayout(row_range)

        row_rep = QHBoxLayout(); row_rep.setSpacing(6); row_rep.setContentsMargins(0, 0, 0, 0)
        row_rep.addWidget(self.sp_rep, 1)
        v.addLayout(row_rep)

        v.addWidget(btn_loop_apply)
        #v.addWidget(self.chk_expand_on_export)
        v.addWidget(self.fold_menu_btn)

        # 插入到小框（就在 Show All 的下方）
        # 由于前面 dock layout 末尾有 stretch(1)，先移除再添加能保证位置正确
        self.pp_tooldock_layout.insertWidget(self.pp_tooldock_layout.count() - 1, side_grp, 0)
        # 在创建完 self.pp_tooldock_layout 之后：
        self.palette_widget = ColorPalette(items=PALETTE_SPEC)
        self.color_pick_btn = ColorPickerButton(initial="#9BC2E6", parent=self.pp_tooldock)
        
        self.pp_tooldock_layout.addWidget(self.palette_widget, 0, Qt.AlignRight)
        self.pp_tooldock_layout.addWidget(self.color_pick_btn, 0, Qt.AlignRight)
        # 这样就跟着 pp_tooldock 一起显示/隐藏了



    # ========= 标签切换快捷键处理 =========
    def eventFilter(self, obj, ev):
        return super().eventFilter(obj, ev)

    def _cycle_tab(self, step: int):
        n = self.tabs.count()
        i = (self.tabs.currentIndex() + step) % n
        self.tabs.setCurrentIndex(i)

    # ========= 辅助：时间单位显示切换 =========
    def _on_unit_change(self, unit: str):
        self._recompute_time_chain()

    # ========= 自动时间链（duration 驱动） =========
    def _renumber_steps(self):
        """把 step 重排为 1..N，整数且不可编辑（如需：可在模型里设置不可编辑）。"""
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        if df is None or df.empty:
            return
        df = df.copy()
        df["step"] = np.arange(1, len(df) + 1, dtype=int)
        self.pp2_model.beginResetModel()
        self.pp2_model.df = df.astype(object)
        self.pp2_model.endResetModel()
    
    def _recompute_time_chain(self, start_row: int = 0):
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        if df is None or df.empty: return
    
        # 取 duration 序列（保持 None/空串 为 NaN）
        dur = pd.to_numeric(df.get("duration_s", 0.0), errors="coerce")
        # 找到最后一个非空位置
        valid_idx = np.where(~dur.isna())[0]
        last = int(valid_idx.max()) if valid_idx.size else -1
    
        start = np.full(len(df), np.nan, dtype=float)
        end   = np.full(len(df), np.nan, dtype=float)
    
        if last >= 0:
            # step1 的 start=0，从 0 到 last 链式
            start[0] = 0.0
            for i in range(1, last+1):
                prev_dur = float(dur.iloc[i-1]) if pd.notna(dur.iloc[i-1]) else 0.0
                prev_start = 0.0 if i-1 < 0 else (0.0 if np.isnan(start[i-1]) else start[i-1])
                start[i] = prev_start + prev_dur
            # end = start + duration（仅对非空行）
            for i in range(0, last+1):
                if pd.notna(dur.iloc[i]) and not np.isnan(start[i]):
                    end[i] = start[i] + float(dur.iloc[i])
    
        # 写回：对空行用 ""，其余写具体数值
        df = df.copy()
        df.loc[:, "start_s"] = [("" if np.isnan(v) else v) for v in start]
        df.loc[:, "end_s"]   = [("" if np.isnan(v) else v) for v in end]
        self.pp2_model.beginResetModel(); self.pp2_model.df = df.astype(object); self.pp2_model.endResetModel()





    def _on_pp_data_changed(self, topLeft, bottomRight, roles=None):
        # 从首个变动行开始重算（若无效则从 0 开始）
        start_row = min(topLeft.row(), bottomRight.row()) if topLeft.isValid() else 0
        self._recompute_time_chain(start_row)
        
    def _pp_add_row_tail(self):
        self.pp2_model.add_row()          # 在尾部加一行
        self._renumber_steps()            # 立刻把 step 变成 1..N
        self._recompute_time_chain(0)     # 重新补 start/end（只到最后一个非空 duration）
        self._pp_table.verticalHeader().viewport().update()

    

    # ========= 循环 =========
    def _apply_loop(self):
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        if df is None or df.empty: return
        frm = max(1, int(self.sp_from.value())) - 1
        to  = max(1, int(self.sp_to.value())) - 1
        rep = max(1, int(self.sp_rep.value()))
        if to < frm or frm >= len(df):
            QMessageBox.warning(self, "Loop", "Invalid range."); return
        to = min(to, len(df)-1)
    
        block = df.iloc[frm:to+1].copy()
        pieces = [df.iloc[:to+1]]
        for _ in range(rep-1):
            pieces.append(block.copy())
        pieces.append(df.iloc[to+1:])
        new_df = pd.concat(pieces, ignore_index=True)
    
        self.pp2_model.beginResetModel()
        self.pp2_model.df = new_df.astype(object)
        self.pp2_model.endResetModel()
    
        self._renumber_steps()
        self._recompute_time_chain(start_row=0)




    # ========= 视图折叠（菜单驱动的列显隐） =========
    def _apply_view_folding(self, tv: QTableView, init: bool=False):
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        if df is None: return
        key_only = self.act_key_only.isChecked()
        hide_zero = self.act_hide_zero.isChecked()
        ch_visible = {i: act.isChecked() for i, act in self.channel_actions}

        for c, name in enumerate(INTERNAL_COLS):
            tv.setColumnHidden(c, False)

        if key_only:
            for c, name in enumerate(INTERNAL_COLS):
                if name not in ("step","duration_s","color","description","valve"):
                    tv.setColumnHidden(c, True)

        for i in range(1, CHANNEL_COUNT+1):
            if not ch_visible[i]:
                for name in (f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"):
                    c = INTERNAL_COLS.index(name)
                    tv.setColumnHidden(c, True)

        if hide_zero:
            for i in range(1, CHANNEL_COUNT+1):
                fcol = f"ch{i}_flow_ul_min"; dcol = f"ch{i}_direction"
                try:
                    is_zero = pd.to_numeric(df[fcol], errors="coerce").fillna(0.0).eq(0.0)
                    is_off  = df[dcol].astype(str).str.upper().eq("OFF")
                    if (is_zero & is_off).all():
                        for name in (f"ch{i}_flow_ul_min", f"ch{i}_direction", f"ch{i}_tube_mm"):
                            c = INTERNAL_COLS.index(name)
                            tv.setColumnHidden(c, True)
                except Exception:
                    pass

    # ========= 行插入/删除（行头触发） =========
    def _pp_insert_row(self, pos: int):
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        pos = max(0, min(pos, len(df)))
        empty = pd.DataFrame([{c: "" for c in df.columns}])
        new_df = pd.concat([df.iloc[:pos], empty, df.iloc[pos:]], ignore_index=True)
    
        self.pp2_model.beginResetModel()
        self.pp2_model.df = new_df.astype(object)
        self.pp2_model.endResetModel()
    
        # 统一收尾
        self._renumber_steps()
        self._recompute_time_chain(start_row=0)
        self._pp_table.verticalHeader().viewport().update()



    def _pp_delete_rows(self, rows: List[int]):
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df
        keep = [i for i in range(len(df)) if i not in set(rows)]
        new_df = df.iloc[keep].reset_index(drop=True)
    
        self.pp2_model.beginResetModel()
        self.pp2_model.df = new_df.astype(object)
        self.pp2_model.endResetModel()
    
        # 统一收尾（不要额外再手动 new_df["step"]=...）
        self._renumber_steps()
        self._recompute_time_chain(start_row=0)
        self._pp_table.verticalHeader().viewport().update()




    # ========= Hide / ShowAll / 展开隐藏段 =========
    def _pp_hide_selection(self):
        tv = self._pp_table
        sel = tv.selectionModel()
        if not sel: return
        rows = sorted({ix.row() for ix in sel.selectedIndexes()})
        if not rows:  # 如果只选了列，这里就不做任何事
            return
    
        def _compress(seq):
            if not seq: return []
            seq = sorted(seq)
            out = []; s = e = seq[0]
            for v in seq[1:]:
                if v == e + 1: e = v
                else: out.append((s, e)); s = e = v
            out.append((s, e)); return out
    
        for s, e in _compress(rows):
            for r in range(s + 1, e + 1):
                tv.setRowHidden(r, True)
            HIDE_MARKERS.row_ranges[s] = e
    
        tv.verticalHeader().viewport().update()

    
    def _pp_show_all(self):
        tv = self._pp_table
        for r in range(self.pp2_model.rowCount()):
            tv.setRowHidden(r, False)
        HIDE_MARKERS.row_ranges.clear()
        tv.verticalHeader().viewport().update()

    def _pp_expand_hidden_rows(self, start: int):
        tv = self._pp_table
        end = HIDE_MARKERS.row_ranges.get(start)
        if end is None: return
        for r in range(start+1, end+1): tv.setRowHidden(r, False)
        del HIDE_MARKERS.row_ranges[start]
        tv.verticalHeader().viewport().update()

    def _pp_expand_hidden_cols(self, start: int):
        tv = self._pp_table
        end = HIDE_MARKERS.col_ranges.get(start)
        if end is None: return
        for c in range(start+1, end+1): tv.setColumnHidden(c, False)
        del HIDE_MARKERS.col_ranges[start]
        tv.horizontalHeader().viewport().update()

    # ========= 旧的多选删除按钮 =========
    def _del_rows(self, tv: QTableView):
        sel = tv.selectionModel()
        if sel is None: return
        rows = sorted({idx.row() for idx in sel.selectedRows()}, reverse=True)
        if rows:
            self.pp2_model.remove_rows(rows)
            self._recompute_time_chain()

    # ========= Import & Build =========
    def _open_import_build(self):
        dlg = ImportBuildDialog(self); dlg.exec_()

    # ========= Load RAW（保留） =========
    def load_raw(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load RAW", "", "Data (*.csv *.txt *.npz *.h5);;All Files (*)")
        if not path: return

        if not self.current_h5_path:
            save_to, _ = QFileDialog.getSaveFileName(self, "Create / Choose HDF5 to store data", "", "HDF5 (*.h5)")
            if not save_to: return
            self.model.create_empty(save_to, pump_cols=INTERNAL_COLS, channel_cols=None)
            self.current_h5_path = save_to
            self.tree.load_h5(self.current_h5_path)

        ext = os.path.splitext(path)[1].lower()
        df = None

        if ext in [".csv", ".txt"]:
            try:
                df = pd.read_csv(path, sep=None, header=None, engine="python", dtype=str)
            except Exception:
                df = pd.read_csv(path, sep=";", header=None, engine="python", dtype=str)
            df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
            df.replace({"": None}, inplace=True)
            df.dropna(axis=1, how="all", inplace=True)
            df.dropna(axis=0, how="all", inplace=True)
        elif ext == ".npz":
            arrs = np.load(path); key = list(arrs.keys())[0]
            A = np.array(arrs[key])
            if A.ndim == 1:
                df = pd.DataFrame({"value": A})
            elif A.ndim == 2:
                df = pd.DataFrame(A)
            else:
                raise ValueError(f"NPZ array ndim={A.ndim} not supported")
        elif ext == ".h5":
            with h5py.File(path, "r") as src:
                def _first_dataset(g):
                    for k, v in g.items():
                        if isinstance(v, h5py.Dataset): return v[...], k
                        if isinstance(v, h5py.Group):
                            got = _first_dataset(v)
                            if got: return got
                    return None
                got = _first_dataset(src)
                if not got: raise ValueError("No dataset found in h5")
                A, name = got
                if A.ndim == 1:
                    df = pd.DataFrame({"value": A})
                elif A.ndim == 2:
                    df = pd.DataFrame(A)
                else:
                    raise ValueError(f"H5 dataset ndim={A.ndim} not supported")
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        df_num = df.apply(pd.to_numeric, errors="coerce")
        if df_num.isna().all(axis=None):
            raise ValueError("No numeric data detected; please provide numeric CSV.")
        A = df_num.to_numpy(dtype=np.float32)

        safe = os.path.splitext(os.path.basename(path))[0]
        with h5py.File(self.current_h5_path, "a") as f:
            g_data = f.require_group("data")
            name = safe; i = 1
            while name in g_data:
                i += 1; name = f"{safe}_{i}"
            dset = g_data.create_dataset(name, data=A, compression="gzip")
            cols = [str(c) for c in df.columns]
            dset.attrs["columns"] = np.array(cols, dtype=h5py.string_dtype("utf-8"))
            dset.attrs["source_path"] = path
            dset.attrs["imported_at"] = pd.Timestamp.now().isoformat()

        h5_new_path = f"/data/{name}"
        self.tree.load_h5(self.current_h5_path)
        self.tree.select_path(h5_new_path)

    # ========= 保存/打开 HDF5（保持原有流程，但只用 Pump Plan） =========
    def save_h5(self):
        pp_df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df.copy()
        self.model.metadata  = self.meta_form.get_dict()
        self.model.channel_plan = None
        self.model.pump_plan = pp_df

        src = self.current_h5_path
        if src: self.model.fill_data_from_file_if_missing(src)
        path, _ = QFileDialog.getSaveFileName(self, "Save HDF5 As", "", "HDF5 (*.h5)")
        if not path: return
        self.model.save(path, preserve_from=src)
        self.current_h5_path = path
        self.tree.load_h5(path)

    def open_h5(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open HDF5", "", "HDF5 (*.h5)")
        if not path: return

        loaded_ok = False; err_msg = None
        try:
            self.model.load(path); loaded_ok = True
        except Exception as e:
            err_msg = str(e)

        self.current_h5_path = path
        try:
            self.tree.load_h5(path)
            try: self.tree.expandToDepth(2)
            except Exception: pass
        except Exception as e:
            QMessageBox.critical(self, "Open HDF5", f"Failed to render file tree:\n{e}")
            return

        if loaded_ok:
            try: self.meta_form.set_dict(self.model.metadata or {})
            except Exception: self.meta_form.set_dict({})

            try:
                if isinstance(self.model.pump_plan, pd.DataFrame) and not self.model.pump_plan.empty:
                    self.pp2_model.beginResetModel()
                    self.pp2_model.df = self.model.pump_plan.astype(object).copy()
                    self.pp2_model.endResetModel()
                else:
                    self.pp2_model.beginResetModel()
                    self.pp2_model.df = pd.DataFrame(columns=list(self.pp2_model.df.columns)).astype(object)
                    self.pp2_model.endResetModel()
            except Exception:
                pass
        else:
            QMessageBox.warning(self, "Open HDF5 (raw mode)",
                "This HDF5 doesn't fully match the old metadata schema.\n"
                "Opened in raw mode so you can browse via the file tree.\n\n"
                f"Loader said:\n{err_msg}"
            )
            self.meta_form.set_dict({})
            self.pp2_model.beginResetModel()
            self.pp2_model.df = pd.DataFrame(columns=list(self.pp2_model.df.columns)).astype(object)
            self.pp2_model.endResetModel()

    def save_and_refresh(self):
        pp_df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df.copy()
        self.model.metadata  = self.meta_form.get_dict()
        self.model.channel_plan = None
        self.model.pump_plan = pp_df

        if self.current_h5_path:
            self.model.fill_data_from_file_if_missing(self.current_h5_path)
            self.model.save(self.current_h5_path)
            self.tree.load_h5(self.current_h5_path)
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save HDF5", "", "HDF5 (*.h5)")
        if not path: return
        self.current_h5_path = path
        self.model.save(self.current_h5_path)
        self.tree.load_h5(self.current_h5_path)

    # ========= Pump Plan：导入标准CSV & 导出两模式 =========
    def on_pump_load_csv_standard(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Pump Plan (standard CSV)", "", "CSV Files (*.csv);;All Files (*)")
        if not path: return
        try:
            df_std = pd.read_csv(path, sep=";", engine="python")
            df = _std_to_internal(df_std)
            self.pp2_model.beginResetModel(); self.pp2_model.df = df.astype(object); self.pp2_model.endResetModel()
            self.model.pump_plan = df.copy()
            if self.current_h5_path:
                self.model.fill_data_from_file_if_missing(self.current_h5_path)
                self.model.save(self.current_h5_path)
                self.tree.load_h5(self.current_h5_path)
        except Exception as e:
            QMessageBox.critical(self, "Load Pump Plan Failed", str(e))

    def on_pump_export(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("Export Pump Plan")
        msg.setText("Choose an export format:")
        b_int = msg.addButton("Internal", QMessageBox.AcceptRole)
        b_std = msg.addButton("Standard", QMessageBox.AcceptRole)
        msg.addButton("Cancel", QMessageBox.RejectRole)
        msg.exec_()
        clicked = msg.clickedButton()
        if clicked is None: return
        df = self.pp2_model.as_dataframe() if hasattr(self.pp2_model, "as_dataframe") else self.pp2_model.df.copy()
        loop_info = getattr(self, "_export_loop_info", None)
        if loop_info and clicked is b_std:
            frm, to, rep = loop_info
            block = df.iloc[frm:to+1].copy()
            pieces = [df.iloc[:to+1]]
            for _ in range(rep-1): pieces.append(block.copy())
            pieces.append(df.iloc[to+1:])
            df = pd.concat(pieces, ignore_index=True)
            df["step"] = np.arange(1, len(df)+1)
            start = [0.0]
            for i in range(1, len(df)):
                start.append(float(start[i-1]) + float(df.loc[i-1, "duration_s"]))
            df["start_s"] = start; df["end_s"] = df["start_s"] + df["duration_s"]

        if clicked is b_int:
            path, _ = QFileDialog.getSaveFileName(self, "Save Pump Plan (internal)", "", "CSV Files (*.csv)")
            if not path: return
            try: df.to_csv(path, index=False, encoding="utf-8")
            except Exception as e: QMessageBox.critical(self, "Export failed", str(e))
            return
        if clicked is b_std:
            path, _ = QFileDialog.getSaveFileName(self, "Save Pump Plan (standard)", "", "CSV Files (*.csv)")
            if not path: return
            try:
                df_std = _internal_to_std(df)
                df_std.to_csv(path, index=False, encoding="utf-8", sep=";")
            except Exception as e:
                QMessageBox.critical(self, "Export failed", str(e))
            return

    # ========= File tree 预览（/metadata/pump_plan 回填到内部列） =========
    def on_tree_item_clicked(self, item, col):
        if not self.current_h5_path: return
        h5_path = item.data(0, Qt.UserRole)
        if not h5_path:
            parts = []; it = item
            while it:
                t = (it.text(0) or "").strip("/")
                if t: parts.append(t)
                it = it.parent()
            parts.reverse()
            if parts and parts[0] not in ("data","metadata","Notes","notes","DATA","METADATA"):
                parts = parts[1:]
            h5_path = "/" + "/".join(parts) if parts else None
        if not h5_path: return

        try:
            with h5py.File(self.current_h5_path, "r") as f:
                obj = f.get(h5_path, None)
                if obj is None: return

                if h5_path.startswith("/metadata/pump_plan"):
                    if isinstance(obj, h5py.Group):
                        ds = None
                        for k, v in obj.items():
                            if isinstance(v, h5py.Dataset) and v.ndim == 2:
                                ds = v; break
                        if ds is None:
                            QMessageBox.information(self, "Pump Plan", f"No 2D dataset found under {h5_path}")
                            self.tabs.setCurrentWidget(self._pump_tab_widget); return
                        obj = ds
                    if isinstance(obj, h5py.Dataset):
                        try:
                            df_pp = self._read_pump_plan_df_from_h5obj(obj)
                            cols_order = [c for c in INTERNAL_COLS if c in df_pp.columns]
                            if cols_order:
                                df_pp = df_pp[cols_order]
                            self.pp2_model.beginResetModel()
                            self.pp2_model.df = df_pp.astype(object)
                            self.pp2_model.endResetModel()
                            self.tabs.setCurrentWidget(self._pump_tab_widget)
                        except Exception as e:
                            QMessageBox.warning(self, "Pump Plan preview failed", str(e))
                    else:
                        self.tabs.setCurrentWidget(self._pump_tab_widget)
                    return

                if h5_path.startswith("/data"):
                    if isinstance(obj, h5py.Dataset):
                        arr = obj[...]
                        colnames = None
                        if "columns" in obj.attrs:
                            raw = obj.attrs["columns"]
                            colnames = [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in raw]
                        if arr.ndim == 1:
                            if colnames and len(colnames) == 1:
                                df = pd.DataFrame({colnames[0]: arr})
                            else:
                                df = pd.DataFrame({"value": arr})
                        elif arr.ndim == 2:
                            use_cols = colnames if (colnames and len(colnames) == arr.shape[1]) else None
                            df = pd.DataFrame(arr, columns=use_cols)
                        else:
                            df = pd.DataFrame({"info":[f"Preview not supported for ndim={arr.ndim}, shape={arr.shape}"]})

                        class _DFModel(QAbstractTableModel):
                            def __init__(self, df): super().__init__(); self.df=df
                            def rowCount(self, parent=None): return len(self.df)
                            def columnCount(self, parent=None): return len(self.df.columns)
                            def data(self, index, role):
                                if not index.isValid(): return None
                                if role == Qt.DisplayRole:
                                    val = self.df.iat[index.row(), index.column()]
                                    return "" if pd.isna(val) else str(val)
                                return None
                            def headerData(self, s, ori, role):
                                if role==Qt.DisplayRole and ori==Qt.Horizontal: return str(self.df.columns[s])
                                if role==Qt.DisplayRole and ori==Qt.Vertical:   return str(self.df.index[s])
                                return None
                        self.data_table.setModel(_DFModel(df))
                        self.tabs.setCurrentWidget(self._data_tab_widget)
                    else:
                        class _Empty(QAbstractTableModel):
                            def rowCount(self, parent=None): return 0
                            def columnCount(self, parent=None): return 0
                        self.data_table.setModel(_Empty())
                        self.tabs.setCurrentWidget(self._data_tab_widget)
                    return
        except Exception as e:
            QMessageBox.warning(self, "Preview error", str(e))

    def _read_pump_plan_df_from_h5obj(self, obj) -> pd.DataFrame:
        if obj is None: raise ValueError("pump_plan object not found")
        if isinstance(obj, h5py.Dataset) and obj.dtype.fields:
            cols = list(obj.dtype.fields.keys())
            df = pd.DataFrame({k: obj[k][...] for k in cols})
            return df.astype(str)
        if isinstance(obj, h5py.Dataset):
            arr = obj[...]
            if arr.dtype.kind in ("S", "O", "U"):
                arr = np.array(arr, dtype=str)
            else:
                arr = arr.astype(str)
            cols = None
            if "columns" in obj.attrs:
                raw = obj.attrs["columns"]
                cols = [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in raw]
            if arr.ndim != 2:
                arr = arr.reshape(-1, 1)
            if cols is not None and len(cols) == arr.shape[1]:
                df = pd.DataFrame(arr, columns=cols)
            else:
                df = pd.DataFrame(arr)
            return df.astype(str)
        if isinstance(obj, h5py.Group): return pd.DataFrame()
        raise ValueError("Unsupported pump_plan object type")    
        
        
        
        

    # ---- HDF5 树操作（保留）----
    def _get_selected_h5_path(self):
        item = self.tree.currentItem()
        if not item: return None
        return item.data(0, Qt.UserRole)

    def _is_protected_path(self, path: str) -> bool:
        return path in ("/", "data", "/data", "metadata", "/metadata", "Notes", "/Notes")

    def _on_tree_rename_doubleclick(self, item, col):
        path = item.data(0, Qt.UserRole)
        self._rename_h5_node(path)

    def _new_group_h5(self, base_path: str):
        if not self.current_h5_path: return
        parent = "/data"
        with h5py.File(self.current_h5_path, "r") as f:
            obj = f.get(base_path, None)
            if obj is not None:
                parent = base_path if isinstance(obj, h5py.Group) else pp.dirname(base_path)
        with h5py.File(self.current_h5_path, "a") as f:
            base = "group"; name = base; i = 1
            while name in f[parent]:
                i += 1; name = f"{base}_{i}"
            new_path = pp.join(parent, name); f.require_group(new_path)
        self.tree.load_h5(self.current_h5_path)
        self.tree.select_path(new_path)

    def _rename_h5_node(self, path: Optional[str]):
        if not self.current_h5_path: return
        if not path and self.tree.currentItem():
            path = self.tree.currentItem().data(0, Qt.UserRole)
        if not path or not path.startswith("/data/") or path in ("/", "/data"):
            QMessageBox.information(self, "Protected", "Only items under /data can be renamed.")
            return
        with h5py.File(self.current_h5_path, "r") as f_chk:
            if path not in f_chk:
                self.tree.load_h5(self.current_h5_path)
                if self.tree.currentItem():
                    path2 = self.tree.currentItem().data(0, Qt.UserRole)
                    if path2 and path2.startswith("/data/"):
                        path = path2
                    else:
                        QMessageBox.warning(self, "Rename", "Path not found after refresh."); return
                else:
                    QMessageBox.warning(self, "Rename", "Path not found after refresh."); return
        old_name = pp.basename(path); parent = pp.dirname(path) or "/"
        new_name, ok = QInputDialog.getText(self, "Rename", "New name:", text=old_name)
        if not ok: return
        new_name = (new_name or "").strip().replace("\\", "/")
        if not new_name or "/" in new_name or new_name == old_name: return
        base = new_name; cand = pp.join(parent, new_name)
        try:
            with h5py.File(self.current_h5_path, "a") as f:
                if parent not in f or path not in f:
                    self.tree.load_h5(self.current_h5_path)
                    QMessageBox.warning(self, "Rename", "Source path changed. Please retry."); return
                i = 1
                while pp.basename(cand) in f[parent]:
                    i += 1; cand = pp.join(parent, f"{base}_{i}")
                f.move(path, cand)
        except Exception as e:
            QMessageBox.warning(self, "Rename failed", str(e)); return
        self.tree.load_h5(self.current_h5_path)
        self.tree.select_path(cand)

    def _on_tree_ctx_menu(self, pos: QPoint):
        menu = QMenu(self.tree)
        act_new = menu.addAction("New Group")
        cur = self._get_selected_h5_path()
        act_ren = act_del = None
        if cur and str(cur).startswith("/data"):
            act_ren = menu.addAction("Rename")
            act_del = menu.addAction("Delete")
        act = menu.exec_(self.tree.mapToGlobal(pos))
        if not act: return
        if act == act_new: self._new_group_h5(self._get_selected_h5_path())
        elif act_ren and act == act_ren: self._rename_h5_node(None)
        elif act_del and act == act_del: self._delete_h5_node(None)

    def _delete_h5_node(self, path: Optional[str]):
        if not self.current_h5_path:
            return
        if not path and self.tree.currentItem():
            path = self.tree.currentItem().data(0, Qt.UserRole)
        if not path or not path.startswith("/data/") or path in ("/", "/data"):
            QMessageBox.information(self, "Protected", "Only sub-branches under /data can be deleted.")
            return
        reply = QMessageBox.question(
            self, "Confirm delete",
            f"Delete '{path}' ?\nThis will remove the dataset/group under /data.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return
        with h5py.File(self.current_h5_path, "a") as f:
            try:
                if path in f:
                    del f[path]
            except Exception as e:
                QMessageBox.warning(self, "Delete failed", str(e))
                return
        self.tree.load_h5(self.current_h5_path)
        self.tree.select_path("/data")


        



if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    w = MainWin(); w.resize(1280, 760); w.show()
    sys.exit(app.exec_())
