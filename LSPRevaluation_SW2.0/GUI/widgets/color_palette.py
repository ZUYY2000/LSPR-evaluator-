# -*- coding: utf-8 -*-
# GUI/widgets/color_palette.py — 固定调色盘 + iOS 风格颜色选择器按钮（可拖拽 HEX）

from typing import List, Tuple, Optional
from PyQt5.QtCore import Qt, QSize, QPoint, QMimeData
from PyQt5.QtGui import QDrag, QPixmap, QPainter, QColor, QIcon,QKeySequence
from PyQt5.QtWidgets import (
    QWidget, QLabel, QGridLayout, QFrame, QToolButton, QDialog, QTabWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QColorDialog, QSlider, QLineEdit,
    QButtonGroup, QShortcut, QMenu
)

# -------- 固定调色盘（保持原样，可随时扩展）--------
PALETTE_SPEC: List[Tuple[str, str]] = [
    ("#AEAAAA", "CB buffer"),
    ("#9BC2E6", "capture"),
    ("#D0CECE", "5xSSC or other running buffer"),
    ("#FFD966", "MCH"),
    ("#F8CBAD", "Salmon sperm"),
    ("#F09156", "BSA"),
    ("#F5A393", "negative control"),
    ("#A9D08E", "analyte - protein"),
    ("#92D050", "analyte - DNA"),
    ("#FFC000", "regeneration / HCl"),
]


# ====== 小色块（可被拖拽）======
class DraggableSwatch(QLabel):
    def __init__(self, color_hex: str, label: str, size: int = 22, parent=None):
        super().__init__(parent)
        self.color = color_hex
        self.label_text = label or color_hex
        self.setToolTip(self.label_text)
        self.setFixedSize(QSize(size, size))
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(f"background:{color_hex}; border:1px solid rgba(0,0,0,0.25); border-radius:4px;")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            drag = QDrag(self)
            mime = QMimeData()
            mime.setText(self.color)
            drag.setMimeData(mime)
            pm = QPixmap(self.size())
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.fillRect(0, 0, self.width(), self.height(), self.palette().window())
            p.end()
            drag.setPixmap(pm)
            drag.exec_(Qt.CopyAction)


class ColorPalette(QWidget):
    """固定色卡网格（可拖拽到表格单元格）"""
    def __init__(self, parent=None, items: List[Tuple[str, str]] = None, ncol: int = 5):
        super().__init__(parent)
        items = items or PALETTE_SPEC
        grid = QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(6)
        for i, (hex_color, label) in enumerate(items):
            r, c = divmod(i, ncol)
            grid.addWidget(DraggableSwatch(hex_color, label, size=22), r, c)
        title = QLabel("Palette (drag → cell)")
        title.setStyleSheet("color:#555; font-size:12px;")
        grid.addWidget(title, (len(items) + ncol - 1) // ncol, 0, 1, ncol)


# ================== 新增：iOS 备忘录风格颜色选择器 ==================

def _qcolor_to_hex(c: QColor, with_alpha: bool = False) -> str:
    if not c.isValid():
        return "#000000"
    if with_alpha:
        return "#{:02X}{:02X}{:02X}{:02X}".format(c.red(), c.green(), c.blue(), c.alpha())
    return "#{:02X}{:02X}{:02X}".format(c.red(), c.green(), c.blue())


class ColorChooserDialog(QDialog):
    """一个轻量的三页签取色器：网格 / 光谱 / 滑块"""
    def __init__(self, initial: str = "#9BC2E6", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose Color")
        self.setModal(True)
        self.resize(380, 360)

        self._current = QColor(initial) if initial else QColor("#9BC2E6")

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        # --- 预览 + OK/Cancel ---
        bottom = QHBoxLayout()
        self.preview = QLabel()
        self.preview.setFixedSize(44, 28)
        self.preview.setFrameShape(QFrame.StyledPanel)
        self.preview.setStyleSheet(f"background:{initial}; border:1px solid rgba(0,0,0,0.25); border-radius:6px;")
        self.hex_edit = QLineEdit(_qcolor_to_hex(self._current))
        self.hex_edit.setMaxLength(9)
        self.hex_edit.setPlaceholderText("#RRGGBB or #RRGGBBAA")
        btn_ok = QPushButton("OK")
        btn_cancel = QPushButton("Cancel")
        bottom.addWidget(self.preview)
        bottom.addWidget(self.hex_edit, 1)
        bottom.addStretch(1)
        bottom.addWidget(btn_ok)
        bottom.addWidget(btn_cancel)
        root.addLayout(bottom)

        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        self.hex_edit.editingFinished.connect(self._on_hex_input)

        # --- Tab 1: 网格（Material-ish） ---
        grid_tab = QWidget()
        g = QGridLayout(grid_tab)
        g.setContentsMargins(10, 10, 10, 10)
        g.setSpacing(8)

        grid_colors = [
            "#000000", "#333333", "#666666", "#999999", "#CCCCCC", "#FFFFFF",
            "#1976D2", "#42A5F5", "#90CAF9", "#E3F2FD",
            "#388E3C", "#66BB6A", "#A5D6A7", "#E8F5E9",
            "#E53935", "#EF5350", "#FFCDD2", "#FFEBEE",
            "#F9A825", "#FFCA28", "#FFE082", "#FFF8E1",
            "#6D4C41", "#A1887F", "#D7CCC8", "#EFEBE9",
            "#9C27B0", "#BA68C8", "#E1BEE7", "#F3E5F5",
        ]
        ncol = 8
        for i, hexc in enumerate(grid_colors):
            r, c = divmod(i, ncol)
            btn = QToolButton()
            btn.setFixedSize(26, 26)
            btn.setAutoRaise(True)
            btn.setStyleSheet(f"QToolButton{{background:{hexc}; border:1px solid rgba(0,0,0,.25); border-radius:6px;}}"
                              f"QToolButton:hover{{border:2px solid #0078D4;}}")
            btn.clicked.connect(lambda _=False, h=hexc: self._set_current_hex(h))
            g.addWidget(btn, r, c)
        #self.tabs.addTab(grid_tab, "网格")

        # --- Tab 2: 光谱（嵌入 QColorDialog 非原生版本） ---
        spec_tab = QWidget()
        sv = QVBoxLayout(spec_tab)
        sv.setContentsMargins(6, 6, 6, 6)
        self.qcd = QColorDialog(self._current, self)
        self.qcd.setOption(QColorDialog.DontUseNativeDialog, True)
        self.qcd.setOption(QColorDialog.ShowAlphaChannel, True)
        self.qcd.setOption(QColorDialog.NoButtons, True)
        self.qcd.currentColorChanged.connect(lambda c: self._set_current_qcolor(c, update_editor=True))
        sv.addWidget(self.qcd)
        self.tabs.addTab(spec_tab, "spectrum")

        # --- Tab 3: 滑块（RGB + Alpha） ---
        slider_tab = QWidget()
        lv = QVBoxLayout(slider_tab)
        lv.setContentsMargins(10, 10, 10, 10)
        self.sl_r = self._mk_slider("R", self._current.red(), lv)
        self.sl_g = self._mk_slider("G", self._current.green(), lv)
        self.sl_b = self._mk_slider("B", self._current.blue(), lv)
        self.sl_a = self._mk_slider("A", self._current.alpha(), lv)
        for s in (self.sl_r, self.sl_g, self.sl_b, self.sl_a):
            s.valueChanged.connect(self._on_slider)
        #self.tabs.addTab(slider_tab, "滑块")

    # --- helpers ---
    def _mk_slider(self, label: str, val: int, parent_layout: QVBoxLayout) -> QSlider:
        row = QHBoxLayout()
        lab = QLabel(label); lab.setFixedWidth(18)
        sl = QSlider(Qt.Horizontal); sl.setRange(0, 255); sl.setValue(val)
        ed = QLineEdit(str(val)); ed.setFixedWidth(44)
        ed.setAlignment(Qt.AlignRight)
        def sync(v=None, s=sl, e=ed):
            if v is None:
                v = int(e.text() or "0")
                v = max(0, min(255, v))
                s.setValue(v)
            else:
                e.setText(str(int(v)))
        sl.valueChanged.connect(sync)
        ed.editingFinished.connect(lambda s=sl, e=ed: sync(None, s, e))
        row.addWidget(lab); row.addWidget(sl, 1); row.addWidget(ed)
        parent_layout.addLayout(row)
        return sl

    def _set_current_hex(self, hexs: str):
        c = QColor(hexs)
        if c.isValid():
            self._set_current_qcolor(c, update_editor=True)

    def _set_current_qcolor(self, c: QColor, update_editor: bool = False):
        self._current = c
        hexs = _qcolor_to_hex(c)
        self.preview.setStyleSheet(f"background:{hexs}; border:1px solid rgba(0,0,0,0.25); border-radius:6px;")
        if update_editor:
            self.hex_edit.setText(_qcolor_to_hex(c, with_alpha=False))
        # 同步滑块
        self.sl_r.setValue(c.red())
        self.sl_g.setValue(c.green())
        self.sl_b.setValue(c.blue())
        self.sl_a.setValue(c.alpha())

    def _on_slider(self, _v: int):
        c = QColor(self.sl_r.value(), self.sl_g.value(), self.sl_b.value(), self.sl_a.value())
        self._set_current_qcolor(c, update_editor=True)

    def _on_hex_input(self):
        t = self.hex_edit.text().strip()
        if t.startswith("#") and (len(t) in (7, 9)):
            c = QColor(t)
            if c.isValid():
                self._set_current_qcolor(c, update_editor=False)

    def selected_hex(self) -> str:
        return _qcolor_to_hex(self._current, with_alpha=False)


class ColorPickerButton(QToolButton):
    """iOS 备忘录风格：点击弹出自定义取色器；按住拖动则拖出 HEX 到表格。"""
    def __init__(self, initial="#9BC2E6", size=22, parent=None):
        super().__init__(parent)
        self._hex  = str(initial or "#9BC2E6")
        self._size = int(size)

        # 状态
        self._press_pos: Optional[QPoint] = None
        self._dragging: bool = False

        # 外观 & 行为
        self.setCursor(Qt.PointingHandCursor)
        self.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.setFixedSize(QSize(self._size + 8, self._size + 8))
        self.setToolTip("Pick a color, or drag to cells")
        self._update_style()

    # --- 对外 API ---
    def color_hex(self) -> str:
        return self._hex

    def set_color_hex(self, hex_str: str):
        self._hex = str(hex_str or "#9BC2E6")
        self._update_style()

    # --- 交互：点击/拖拽判定 ---
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press_pos = e.pos()
            self._dragging = False
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if (e.buttons() & Qt.LeftButton) and self._press_pos is not None:
            # 超过系统阈值 => 认定为拖拽
            from PyQt5.QtWidgets import QApplication
            if (e.pos() - self._press_pos).manhattanLength() >= QApplication.startDragDistance():
                self._dragging = True
                drag = QDrag(self)
                mime = QMimeData()
                mime.setText(self._hex)
                drag.setMimeData(mime)

                pm = QPixmap(self._size, self._size)
                pm.fill(Qt.transparent)
                p = QPainter(pm)
                p.fillRect(0, 0, self._size, self._size, QColor(self._hex))
                p.end()
                drag.setPixmap(pm)
                drag.exec_(Qt.CopyAction)
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        try:
            is_click = (e.button() == Qt.LeftButton) and (self._press_pos is not None) and (not self._dragging)
        finally:
            # 无论如何都重置
            self._press_pos = None
            self._dragging = False

        if is_click:
            # 点击 => 弹出自定义取色器
            dlg = ColorChooserDialog(initial=self.color_hex(), parent=self)
            if dlg.exec_() == QDialog.Accepted:
                self.set_color_hex(dlg.selected_hex())

        super().mouseReleaseEvent(e)

    # --- 绘制小彩色方块图标 ---
    def _update_style(self):
        self.setStyleSheet(
            "QToolButton{border:1px solid rgba(0,0,0,.25); border-radius:6px;}"
            "QToolButton:hover{border:2px solid #0078D4;}"
        )
        pm = QPixmap(self._size, self._size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.fillRect(3, 3, self._size-6, self._size-6, QColor(self._hex))
        p.end()
        self.setIcon(QIcon(pm))
        self.setIconSize(QSize(self._size, self._size))
