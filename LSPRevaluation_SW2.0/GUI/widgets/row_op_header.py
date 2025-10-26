# GUI/widgets/row_op_header.py
from PyQt5.QtCore import Qt, QRect, pyqtSignal
from PyQt5.QtWidgets import QHeaderView, QTableView, QApplication
from PyQt5.QtGui import QPainter, QPen, QCursor, QFont, QFontMetrics,QColor

class OpRowHeader(QHeaderView):
    """
    行把手（独立组件）：
    - 悬停上/下半出现 ➕；点击空白切换删除模式显示 🗑️
    - 支持点击选择整行（Ctrl/Shift 多选）
    - 可选：显示 ▶ 起点三角（通过 set_row_hide_checker 提供回调）
    - 不绑定你的全局 HIDE_MARKERS；只发信号，由外部处理
    """
    TRI_W, TRI_H, PAD = 10, 8, 6
    LEFT_GAP = 2          # 新增：离最左边预留 2px（避免被裁剪/贴边难看）
    ICON_LEFT_INSET = 16  # 新增：图标区域整体往右让出给三角形

    sig_insert_above = pyqtSignal(int)   # row
    sig_insert_below = pyqtSignal(int)
    sig_delete_rows  = pyqtSignal(list)  # rows to delete
    sig_toggle_range = pyqtSignal(int)   # 点击 ▶，请求外部“恢复从该起点开始的隐藏段”

    def __init__(self, parent_view: QTableView):
        super().__init__(Qt.Vertical, parent_view)
        self.view = parent_view
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setMouseTracking(True)
        self._hover_sec = -1
        self._hover_pos = None
        self._delete_mode = False  # 点击把手空白处切换删除模式

        # —— 可选外部回调：检查某一行是否是“隐藏段起点”
        self._row_hide_checker = None  # callable: int -> bool

    # ===== 对外接口 =====
    def set_row_hide_checker(self, fn_or_none):
        """传入一个函数：fn(row:int)->bool，返回该行是否是隐藏段起点。传 None 则不绘制三角。"""
        self._row_hide_checker = fn_or_none
        self.viewport().update()

    # ===== 交互 =====
    def mouseMoveEvent(self, e):
        self._hover_pos = e.pos()
        self._hover_sec = self.logicalIndexAt(e.pos())
        self.viewport().update()
        super().mouseMoveEvent(e)

    def leaveEvent(self, e):
        self._hover_pos = None
        self._hover_sec = -1
        self.viewport().update()
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return super().mousePressEvent(e)

        sec = self.logicalIndexAt(e.pos())
        if sec < 0:
            return super().mousePressEvent(e)

        rect = self._sec_rect(sec)

        # ▶ 三角命中：通知外部“恢复该起点段”
        if self._row_hide_checker and self._row_hide_checker(sec):
            tri = self._triangle_rect(rect)
            if tri.contains(e.pos()):
                self.sig_toggle_range.emit(sec)
                return

        # 命中区域
        plus_top_rect = self._icon_rect(rect, top=True)
        plus_bot_rect = self._icon_rect(rect, top=False)
        trash_rect    = self._trash_rect(rect)

        if self._delete_mode:
            if trash_rect.contains(e.pos()):
                sel = self.view.selectionModel()
                rows = sorted({i.row() for i in sel.selectedRows()}) if sel else [sec]
                if not rows: rows = [sec]
                self.sig_delete_rows.emit(rows)
                return
        else:
            if plus_top_rect.contains(e.pos()):
                self.sig_insert_above.emit(sec); return
            if plus_bot_rect.contains(e.pos()):
                self.sig_insert_below.emit(sec); return

        # 点击把手空白：切换🗑模式，并处理选择
        mods = QApplication.keyboardModifiers()
        sm = self.view.selectionModel()
        if sm:
            if mods & Qt.ControlModifier:
                self.view.selectRow(sec)
            elif mods & Qt.ShiftModifier:
                cur = self.view.currentIndex().row() if self.view.currentIndex().isValid() else sec
                a, b = sorted([cur, sec])
                self.view.clearSelection()
                for r in range(a, b+1):
                    self.view.selectRow(r)
            else:
                self.view.clearSelection()
                self.view.selectRow(sec)
        self._delete_mode = not self._delete_mode
        self.viewport().update()

    # ===== 绘制 =====
    def paintSection(self, p: QPainter, rect, logicalIndex: int):
        p.save()
    
        # --- 基础底色：浅灰 ---
        base = Qt.white
        # 常态浅灰
        base = QColor(245, 245, 245)
    
        # 悬停微高亮
        if logicalIndex == self._hover_sec and not self._delete_mode:
            base = QColor(238, 243, 252)  # very light blue hint
    
        # 删除模式给个很浅的红色提示
        if self._delete_mode and logicalIndex == self._hover_sec:
            base = QColor(255, 240, 240)
    
        p.fillRect(rect, base)
    
        # 右侧分割线（让把手与表格区分开）
        p.setPen(QPen(QColor(210, 210, 210)))
        p.drawLine(rect.topRight(), rect.bottomRight())
    
        p.restore()
    
        # ▶ 起点三角（有传 checker 才画）
        if self._row_hide_checker and self._row_hide_checker(logicalIndex):
            tri = self._triangle_rect(rect)
            self._draw_triangle(p, tri, right_point=True)
    
        # 悬停显示 ➕ 或 🗑️
        if logicalIndex == self._hover_sec:
            if self._delete_mode:
                r = self._trash_rect(rect)
                self._draw_trash(p, r)
            else:
                rt = self._icon_rect(rect, top=True)
                rb = self._icon_rect(rect, top=False)
                self._draw_plus(p, rt)
                self._draw_plus(p, rb)


    # ===== 区域计算 =====
    def _sec_rect(self, sec: int) -> QRect:
        top = self.sectionViewportPosition(sec)
        h   = self.sectionSize(sec)
        return QRect(0, top, self.width(), h)

    def _triangle_rect(self, rect: QRect) -> QRect:
        # ✅ 三角形贴左
        x = rect.left() + self.LEFT_GAP
        y = rect.center().y() - self.TRI_H // 2
        return QRect(int(x), int(y), self.TRI_W, self.TRI_H)


    def _icon_rect(self, rect: QRect, top=True) -> QRect:
        # 让图标在“让出三角形宽度后的区域”内居中
        s = max(14, min(int(rect.height() * 0.8), 20))  # 小一点更清爽
        left = rect.left() + self.TRI_W + self.LEFT_GAP + self.ICON_LEFT_INSET
        right = rect.right()
        cx = (left + right) // 2
        x = int(cx - s / 2)
        y = rect.top() + 2 if top else rect.bottom() - s - 2
        return QRect(x, y, s, s)
    
    def _trash_rect(self, rect: QRect) -> QRect:
        # 同样右移，和 _icon_rect 对齐
        s = max(14, min(int(rect.height() * 0.8), 20))
        left = rect.left() + self.TRI_W + self.LEFT_GAP + self.ICON_LEFT_INSET
        right = rect.right()
        cx = (left + right) // 2
        x = int(cx - s / 2)
        y = rect.top() + 2
        return QRect(x, y, s, s)


    # ===== 形状/emoji 绘制 =====
    def _draw_triangle(self, p: QPainter, r: QRect, right_point=True):
        from PyQt5.QtGui import QPainterPath, QBrush
        from PyQt5.QtCore import QPointF
        path = QPainterPath()
        if right_point:
            p1 = QPointF(r.left(), r.top()); p2 = QPointF(r.left(), r.bottom()); p3 = QPointF(r.right(), r.center().y())
        else:
            p1 = QPointF(r.left(), r.top()); p2 = QPointF(r.right(), r.top()); p3 = QPointF(r.center().x(), r.bottom())
        p.save(); p.setRenderHint(QPainter.Antialiasing, True)
        p.setBrush(QBrush(Qt.black)); p.setPen(QPen(Qt.black))
        path.moveTo(p1); path.lineTo(p2); path.lineTo(p3); path.closeSubpath()
        p.drawPath(path); p.restore()

    def _draw_emoji(self, p: QPainter, r: QRect, text: str):
        p.save()
        # Qt 会自动 fallback，显式给一个常见字体即可
        f = QFont("Segoe UI Emoji")
        f.setPointSize(max(12, int(r.height() * 0.60)))
        p.setFont(f)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(self.palette().buttonText().color()))

        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(text)
        th = fm.ascent()
        x = r.center().x() - tw // 2
        y = r.center().y() + th // 2 - 1
        p.drawText(x, y, text)
        p.restore()

    def _draw_plus(self, p: QPainter, r: QRect):
        try:
            self._draw_emoji(p, r, "﹢")
        except Exception:
            # 兜底：简单十字
            p.save()
            p.setPen(Qt.black)
            cx, cy = r.center().x(), r.center().y()
            p.drawLine(cx - 6, cy, cx + 6, cy)
            p.drawLine(cx, cy - 6, cx, cy + 6)
            p.restore()

    def _draw_trash(self, p: QPainter, r: QRect):
        try:
            self._draw_emoji(p, r, "🗑")
        except Exception:
            try:
                self._draw_emoji(p, r, "🗑")
            except Exception:
                p.save()
                p.setPen(Qt.black)
                p.drawRect(r.adjusted(3, 5, -3, -3))
                p.drawLine(r.left()+3, r.top()+6, r.right()-3, r.top()+6)
                p.drawLine(r.center().x()-6, r.top()+2, r.center().x()+6, r.top()+2)
                p.restore()
