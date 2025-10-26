# widgets/pump_plan_table.py
# -*- coding: utf-8 -*-
from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex
from PyQt5.QtGui import QColor
import pandas as pd
import numpy as np

class PumpPlanTableModel(QAbstractTableModel):
    """
    轻量 DataFrame 模型（dtype=object，混合类型）
    - 显示：数字用紧凑格式（:g），None/NaN 显示为空串
    - 编辑：优先转 float，失败按原样字符串；支持颜色列背景
    - 行操作：add_row / insert_row_at / remove_rows
    - 工具：as_dataframe()
    """
    def __init__(self, df: pd.DataFrame = None, parent=None):
        super().__init__(parent)
        if df is None:
            # 默认给一个空 DataFrame（外部会设置实际列）
            df = pd.DataFrame()
        self.df = df.astype(object)

    # ---------- 基本三件套 ----------
    def rowCount(self, parent=None):
        return 0 if self.df is None else len(self.df)

    def columnCount(self, parent=None):
        return 0 if self.df is None else len(self.df.columns)

    def headerData(self, section, orientation, role):
        if role != Qt.DisplayRole or self.df is None:
            return None
        if orientation == Qt.Horizontal:
            try:
                return str(self.df.columns[section])
            except Exception:
                return None
        else:
            # 垂直表头显示 1..N（更直观）
            return str(section + 1)

    # ---------- 可编辑 ----------
    def flags(self, index):
        base = Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsEditable
        if not index.isValid():
            return Qt.ItemIsEnabled
        # 让 'step' 列只读
        col_name = str(self.df.columns[index.column()])
        if col_name == "step":
            return Qt.ItemIsSelectable | Qt.ItemIsEnabled
        return base


    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or self.df is None:
            return None

        val = self.df.iat[index.row(), index.column()]
        col_name = str(self.df.columns[index.column()])

        # 背景颜色：专为 'color' 列
        if role == Qt.BackgroundRole and col_name.lower() == "color":
            if isinstance(val, str) and val.startswith("#") and len(val) in (7, 9):
                try:
                    return QColor(val)
                except Exception:
                    return None

        # 文本显示（DisplayRole & EditRole 都给同样的文本）
        if role in (Qt.DisplayRole, Qt.EditRole):
            if val is None:
                return ""
            if isinstance(val, float) and pd.isna(val):
                return ""
            if isinstance(val, (int, float)) and pd.notna(val):
                return f"{val:g}"
            return str(val)

        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or self.df is None:
            return False

        col_name = str(self.df.columns[index.column()])
        text = "" if value is None else str(value).strip()

        # 空串 -> 置空
        if text == "":
            self.df.iat[index.row(), index.column()] = None
            self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
            return True

        # 颜色列：原样写入（由上层保证是 #RRGGBB）
        if col_name.lower() == "color":
            self.df.iat[index.row(), index.column()] = text
            self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
            return True

        # Waste open（如存在）：宽松 L/R
        if col_name.lower() in ("waste open", "waste_open", "waste"):
            up = text.upper()
            if up in ("L", "LEFT"):
                self.df.iat[index.row(), index.column()] = "L"
            elif up in ("R", "RIGHT"):
                self.df.iat[index.row(), index.column()] = "R"
            else:
                self.df.iat[index.row(), index.column()] = text
            self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
            return True

        # 其它列：尽量转 float，失败则当字符串
        try:
            num = float(text)
            self.df.iat[index.row(), index.column()] = num
        except Exception:
            self.df.iat[index.row(), index.column()] = text

        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
        return True

    # ---------- 行操作 ----------
    def add_row(self):
        """在尾部追加一行空行。"""
        cols = list(self.df.columns)
        r0 = len(self.df)
        self.beginInsertRows(QModelIndex(), r0, r0)
        self.df.loc[r0] = ["" for _ in cols]
        self.endInsertRows()

    def insert_row_at(self, row_idx: int):
        """在 row_idx 后插入一行空行（row_idx 可为 -1 表示最前）。"""
        cols = list(self.df.columns)
        row_idx = int(row_idx)
        row_idx = max(-1, min(row_idx, len(self.df)-1))
        self.beginInsertRows(QModelIndex(), row_idx+1, row_idx+1)
        top = self.df.iloc[:row_idx+1]
        bot = self.df.iloc[row_idx+1:]
        new = pd.DataFrame([[ "" for _ in cols ]], columns=cols, dtype=object)
        self.df = pd.concat([top, new, bot], ignore_index=True).astype(object)
        self.endInsertRows()

    def remove_rows(self, rows):
        """删除多行（自动去重排序）。"""
        if not rows:
            return
        rows = sorted(set(int(r) for r in rows))
        # 逐行 beginRemoveRows，避免 reset 影响编辑体验
        for r in reversed(rows):
            if 0 <= r < len(self.df):
                self.beginRemoveRows(QModelIndex(), r, r)
                self.df = self.df.drop(self.df.index[r]).reset_index(drop=True).astype(object)
                self.endRemoveRows()

    # ---------- 工具 ----------
    def as_dataframe(self) -> pd.DataFrame:
        return self.df.copy()
