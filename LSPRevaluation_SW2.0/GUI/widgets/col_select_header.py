# GUI/widgets/col_select_header.py
from PyQt5.QtCore import Qt, QRect
from PyQt5.QtWidgets import QHeaderView, QTableView, QApplication

class ColSelectHeader(QHeaderView):
    """
    仅负责：在列头按住左键拖动 => 选中多个整列。
    不做任何隐藏/三角标记逻辑。
    """
    
    def __init__(self, parent_view: QTableView):
        super().__init__(Qt.Horizontal, parent_view)
        self.view = parent_view
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setMouseTracking(True)
        self._dragging = False
        self._anchor_col = -1

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            col = self.logicalIndexAt(e.pos())
            if col >= 0:
                self._dragging = True
                self._anchor_col = col
                mods = QApplication.keyboardModifiers()
                # 按住 Ctrl/Shift 保持系统习惯；否则先清空再以该列为锚点选中
                if not (mods & (Qt.ControlModifier | Qt.ShiftModifier)):
                    self.view.clearSelection()
                self._select_range(self._anchor_col, col, clear=False)
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._dragging:
            col = self.logicalIndexAt(e.pos())
            if col >= 0 and self._anchor_col >= 0:
                self.view.clearSelection()
                self._select_range(self._anchor_col, col, clear=False)
                return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._dragging and e.button() == Qt.LeftButton:
            self._dragging = False
            self._anchor_col = -1
        super().mouseReleaseEvent(e)

    # 选中 [a, b] 之间的所有整列
    def _select_range(self, a: int, b: int, clear: bool):
        if clear:
            self.view.clearSelection()
        if a > b:
            a, b = b, a
        for c in range(a, b + 1):
            self.view.selectColumn(c)
