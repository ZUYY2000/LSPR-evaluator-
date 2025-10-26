# -*- coding: utf-8 -*-
# GUI/widgets/droppable_table.py — 只接收 HEX 拖拽到“color”列的 QTableView

from __future__ import annotations

from typing import List, Optional

from PyQt5.QtCore import Qt, QModelIndex, QPoint
from PyQt5.QtWidgets import QAbstractItemView, QTableView


# ---- helpers ---------------------------------------------------------------

def _looks_like_hex(s: str) -> bool:
    """
    Accept #RGB, #RRGGBB or #RRGGBBAA.
    """
    s = (s or "").strip()
    if not (s.startswith("#") and len(s) in (4, 7, 9)):
        return False
    try:
        int(s[1:], 16)
        return True
    except Exception:
        return False


def _normalize_hex(s: str) -> str:
    """
    Convert #RGB -> #RRGGBB; keep #RRGGBB / #RRGGBBAA as-is. Uppercase.
    """
    s = (s or "").strip()
    if len(s) == 4 and s.startswith("#"):  # #RGB
        r, g, b = s[1], s[2], s[3]
        return f"#{r}{r}{g}{g}{b}{b}".upper()
    return s.upper()


def _column_name(model, col: int) -> Optional[str]:
    """
    Best-effort column name getter:
    1) model.df.columns (DataFrame-like models)
    2) model.headerData on Horizontal, DisplayRole
    """
    try:
        df = getattr(model, "df", None)
        if df is not None and 0 <= col < len(df.columns):
            return str(df.columns[col])
    except Exception:
        pass

    try:
        name = model.headerData(col, Qt.Horizontal, Qt.DisplayRole)
        return str(name) if name is not None else None
    except Exception:
        return None


def _find_color_column(model) -> Optional[int]:
    """
    Return the index of the 'color' column (case-insensitive), or None.
    """
    try:
        ncol = model.columnCount()
        for c in range(ncol):
            if (_column_name(model, c) or "").strip().lower() == "color":
                return c
    except Exception:
        pass
    return None


def _selection_has_color(sel, color_col: Optional[int]) -> bool:
    if not sel or color_col is None:
        return False
    try:
        for i in sel.selectedIndexes():
            if i.column() == color_col:
                return True
    except Exception:
        pass
    return False


# ---- view ------------------------------------------------------------------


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