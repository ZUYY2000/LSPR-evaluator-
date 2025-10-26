# -*- coding: utf-8 -*-
"""
Main GUI with two tabs:
1) HDF5 Builder (from GUI/data_hdf5_gui.py)
2) Sensorgram (from GUI/sensorgram_gui.py)

- PyQt-Fluent-Widgets 接入（Theme.LIGHT + 海洋主色 #4682B4）
- 全局&弹窗图标使用本地 logo_ori.png
- Delayed imports (safe QMessageBox usage)
- Light/Dark themes + Matplotlib palette
- High-DPI scaling & unified fonts
- Persist last selected tab & window geometry (QSettings)
"""

import sys
import os
import importlib

from PyQt5.QtCore import Qt, QSettings, QByteArray
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QMessageBox, QAction, QStyleFactory,
    QWidget, QVBoxLayout, QLabel, QStatusBar
)
from PyQt5.QtGui import QPalette, QColor, QFont, QIcon, QPixmap

# —— Fluent 主题（新增） ——
from qfluentwidgets import setTheme, Theme, setThemeColor


# -------- Theme Manager (light/dark + matplotlib) --------
class ThemeManager:
    # 用更贴近海洋风的序列（供 Matplotlib）
    COLORS = [
        "#4682B4", "#87CEEB", "#B0E0E6", "#E0FFFF",  # sea palette
        "#445566", "#99A3AD"
    ]
    ACCENT = "#4682B4"  # 海洋主色（钢蓝）

    @staticmethod
    def apply_light(app: QApplication):
        """以 Fluent 的 Theme.LIGHT 为基底，叠加少量 Widgets QSS 细节。"""
        # Fluent 负责 palette/圆角/留白；Fusion 可有可无，这里保留以兼容老平台
        app.setStyle(QStyleFactory.create("Fusion"))

        pal = QPalette()
        pal.setColor(QPalette.Window, QColor("#FFFFFF"))
        pal.setColor(QPalette.Base, QColor("#FFFFFF"))
        pal.setColor(QPalette.AlternateBase, QColor("#FAFDFF"))
        pal.setColor(QPalette.Text, QColor("#1F2430"))
        pal.setColor(QPalette.Button, QColor("#FFFFFF"))
        pal.setColor(QPalette.ButtonText, QColor("#1F2430"))
        pal.setColor(QPalette.WindowText, QColor("#1F2430"))
        pal.setColor(QPalette.Highlight, QColor(ThemeManager.ACCENT))
        pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
        app.setPalette(pal)

        # 细节样式：Tabs/Buttons/StatusBar（保持你原有的极简形态）
        app.setStyleSheet(f"""
            QWidget {{ font-family: 'Segoe UI','Noto Sans'; }}
            QTabWidget::pane {{
                border: 1px solid rgba(0,0,0,0.08); border-radius: 8px;
            }}
            QTabBar::tab {{
                padding: 8px 14px;
                border: 1px solid rgba(0,0,0,0.10);
                border-bottom: none;
                border-top-left-radius:6px; border-top-right-radius:6px;
                background:#FFFFFF; margin-right:4px;
            }}
            QTabBar::tab:selected {{ border-color: {ThemeManager.ACCENT}; }}

            QPushButton {{
                background:#FFFFFF; border:1px solid rgba(0,0,0,0.12);
                border-radius:6px;
                padding:6px 10px;
                min-height:15px;            /* 适配 Fluent 的触控目标 */
                min-width:75px;
                qproperty-iconSize: 18px 18px;
            }}
            QPushButton:hover  {{ border-color: {ThemeManager.ACCENT}; }}
            QPushButton:pressed{{ background: #E0FFFF; }}
            QPushButton:disabled {{ color: rgba(0,0,0,0.35); border-color: rgba(0,0,0,0.10); }}

            QStatusBar {{ background:#FFFFFF; }}
        """)

    @staticmethod
    def apply_dark(app: QApplication):
        """深色主题同理：以 Fluent DARK 为基底，叠加少量 QSS。"""
        app.setStyle(QStyleFactory.create("Fusion"))

        pal = QPalette()
        pal.setColor(QPalette.Window, QColor("#1C1F26"))
        pal.setColor(QPalette.Base, QColor("#151821"))
        pal.setColor(QPalette.AlternateBase, QColor("#1E2230"))
        pal.setColor(QPalette.Text, QColor("#EAECEF"))
        pal.setColor(QPalette.Button, QColor("#232838"))
        pal.setColor(QPalette.ButtonText, QColor("#EAECEF"))
        pal.setColor(QPalette.WindowText, QColor("#EAECEF"))
        pal.setColor(QPalette.Highlight, QColor(ThemeManager.ACCENT))
        pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
        app.setPalette(pal)

        app.setStyleSheet(f"""
            QWidget {{ font-family: 'Segoe UI','Noto Sans'; color:#EAECEF; }}
            QTabWidget::pane {{ border: 1px solid rgba(255,255,255,0.10); border-radius: 8px; }}
            QTabBar::tab {{
                padding: 8px 14px;
                border: 1px solid rgba(255,255,255,0.15);
                border-bottom: none;
                border-top-left-radius:6px; border-top-right-radius:6px;
                background:#232838; margin-right:4px;
            }}
            QTabBar::tab:selected {{ border-color: {ThemeManager.ACCENT}; }}
            QPushButton {{
                background:#232838; border:1px solid rgba(255,255,255,0.18);
                border-radius:8px; padding:8px 12px;
            }}
            QPushButton:hover {{ border-color: {ThemeManager.ACCENT}; }}
            QStatusBar {{ background:#1C1F26; color:#EAECEF; }}
        """)

    @staticmethod
    def mpl_apply_light(matplotlib):
        import matplotlib as mpl
        mpl.rcParams.update({
            "figure.dpi": 120, "savefig.dpi": 200,
            "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
            "axes.grid": True, "grid.color": "#000000", "grid.alpha": 0.12,
            "grid.linestyle": "-", "grid.linewidth": 0.7,
            "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 11,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6,
            "legend.frameon": False, "lines.linewidth": 1.0,
            "axes.prop_cycle": mpl.cycler(color=ThemeManager.COLORS),
            "figure.autolayout": False,
        })

    @staticmethod
    def mpl_apply_dark(matplotlib):
        import matplotlib as mpl
        mpl.rcParams.update({
            "figure.dpi": 120, "savefig.dpi": 200,
            "figure.facecolor": "#151821", "axes.facecolor": "#151821",
            "axes.edgecolor": "#C9D1D9", "axes.labelcolor": "#EAECEF",
            "axes.grid": True, "grid.color": "#FFFFFF", "grid.alpha": 0.18,
            "grid.linestyle": "-", "grid.linewidth": 0.7,
            "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 11,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6,
            "legend.frameon": False, "lines.linewidth": 1.0,
            "axes.prop_cycle": mpl.cycler(color=ThemeManager.COLORS),
            "figure.autolayout": False,
        })


# -------- App logo helpers --------
def _find_logo_path() -> str:
    """Try find logo_ori.png in a few common places."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "logo_ori.png"),
        os.path.join(here, "assets", "logo_ori.png"),
        os.path.join(here, "resources", "logo_ori.png"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""  # not found

def _app_icon() -> QIcon:
    p = _find_logo_path()
    return QIcon(p) if p else QIcon()

def _logo_pixmap(size: int = 72) -> QPixmap:
    p = _find_logo_path()
    if not p:
        return QPixmap()
    return QPixmap(p).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _instantiate_gui(module, candidate_class_names, tab_title_hint, parent=None):
    """
    Find and instantiate a QWidget/QMainWindow subclass by trying candidate class names.
    """
    last_err = None
    for name in candidate_class_names:
        if hasattr(module, name):
            cls = getattr(module, name)
            try:
                w = cls() if parent is None else cls(parent)
                return w
            except Exception as e:
                last_err = e
                continue
    names = ", ".join(candidate_class_names)
    raise RuntimeError(
        f"[{tab_title_hint}] No suitable class found in module '{module.__name__}'. "
        f"Tried: {names}\nLast error: {last_err}"
    )


class MainGUI(QMainWindow):
    ORG = "YourOrg"
    APP = "LSPR Suite"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSPR Suite")
        self.resize(1200, 720)

        # 主窗口图标
        ico = _app_icon()
        if not ico.isNull():
            self.setWindowIcon(ico)

        self.settings = QSettings(self.ORG, self.APP)

        # Central tabs
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)
        self.tabs.setDocumentMode(True)
        self.tabs.setMovable(True)
        self.setCentralWidget(self.tabs)

        # Status bar
        self.status = QStatusBar(self)
        self.setStatusBar(self.status)

        # Menus: View -> Theme
        self._build_menus()

        # Load tabs with delayed imports
        self._load_tabs()

        # Restore UI state
        self._restore_state()

    def _build_menus(self):
        menubar = self.menuBar()
        view_menu = menubar.addMenu("View")

        self.act_light = QAction("Light theme", self, checkable=True)
        self.act_dark = QAction("Dark theme", self, checkable=True)
        self.act_light.setChecked(True if self.settings.value("theme", "light") == "light" else False)
        self.act_dark.setChecked(not self.act_light.isChecked())

        self.act_light.triggered.connect(lambda: self._apply_theme("light"))
        self.act_dark.triggered.connect(lambda: self._apply_theme("dark"))

        view_menu.addAction(self.act_light)
        view_menu.addAction(self.act_dark)

        # Action: reload tabs (for dev convenience)
        act_reload = QAction("Reload tabs", self)
        act_reload.setShortcut("Ctrl+R")
        act_reload.triggered.connect(self._reload_tabs)
        view_menu.addSeparator()
        view_menu.addAction(act_reload)

        # Help
        help_menu = menubar.addMenu("Help")
        about_act = QAction("About", self)
        about_act.triggered.connect(self._about)
        help_menu.addAction(about_act)

        # Apply theme now (also sets matplotlib palette)
        theme = self.settings.value("theme", "light")
        self._apply_theme(theme, save=False)

    def _about(self):
        self._msg(
            "info",
            "About",
            "LSPR Suite\n\nTwo modules:\n- HDF5 Builder\n- Sensorgram\n\nWith light/dark themes and persistent settings."
        )

    def _apply_theme(self, which: str, save=True):
        """统一通过 QFluentWidgets 设置主题 + 我们的细节 QSS。"""
        import matplotlib

        # —— 先让 Fluent 接管主题（白/黑 + 强调色） ——
        if which == "dark":
            setTheme(Theme.DARK)
        else:
            setTheme(Theme.LIGHT)
        setThemeColor(QColor(ThemeManager.ACCENT))

        # —— 再叠加我们的小样式（Tabs/Buttons 等） ——
        if which == "dark":
            ThemeManager.apply_dark(QApplication.instance())
            # ThemeManager.mpl_apply_dark(matplotlib)
            self.act_dark.setChecked(True); self.act_light.setChecked(False)
        else:
            ThemeManager.apply_light(QApplication.instance())
            # ThemeManager.mpl_apply_light(matplotlib)
            self.act_light.setChecked(True); self.act_dark.setChecked(False)

        if save:
            self.settings.setValue("theme", which)
        self.status.showMessage(f"Theme: {which}", 2000)

    def _load_tabs(self):
        self.tabs.clear()
        # ---- Tab 1: HDF5 Builder ----
        try:
            mod1 = importlib.import_module("GUI.data_hdf5_gui")
            w1 = _instantiate_gui(
                mod1,
                candidate_class_names=["MainWin", "DataHDF5Win", "DataHDF5Widget", "DataWidget", "MainWidget"],
                tab_title_hint="HDF5 Builder",
                parent=None
            )
            self.tabs.addTab(w1, "HDF5 Builder")
        except Exception as e:
            self._add_error_tab("HDF5 Builder", str(e))

        # ---- Tab 2: Sensorgram ----
        try:
            mod2 = importlib.import_module("GUI.sensorgram_gui")
            w2 = _instantiate_gui(
                mod2,
                candidate_class_names=["SensorgramWin", "SensorgramWidget", "MainWin", "SensorgramGUI"],
                tab_title_hint="Sensorgram",
                parent=None
            )
            self.tabs.addTab(w2, "Sensorgram")
        except Exception as e:
            self._add_error_tab("Sensorgram", str(e))

        self.status.showMessage("Modules loaded.", 2000)

    def _reload_tabs(self):
        # For development: reload python modules and rebuild tabs
        try:
            importlib.invalidate_caches()
            for name in ["GUI.data_hdf5_gui", "GUI.sensorgram_gui"]:
                if name in sys.modules:
                    importlib.reload(sys.modules[name])
        except Exception:
            pass
        self._load_tabs()

    def _add_error_tab(self, title: str, error_text: str):
        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(24, 24, 24, 24)
        lab = QLabel(f"<b>Failed to load '{title}'</b><br><br><pre>{error_text}</pre>")
        lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(lab)
        self.tabs.addTab(holder, f"{title} (error)")
        self.status.showMessage(f"Error loading {title}.", 4000)
        self._msg("error", f"{title} import error", error_text)

    # ---- Persist UI state ----
    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)

    def _restore_state(self):
        geo = self.settings.value("win/geometry")
        if isinstance(geo, QByteArray):
            self.restoreGeometry(geo)
        last_tab = int(self.settings.value("win/last_tab", 0))
        self.tabs.setCurrentIndex(last_tab)

    def _save_state(self):
        self.settings.setValue("win/geometry", self.saveGeometry())
        self.settings.setValue("win/last_tab", self.tabs.currentIndex())

    # ---- Unified message boxes with custom logo ----
    def _msg(self, kind: str, title: str, text: str, detailed: str = ""):
        """
        kind: 'info' | 'warning' | 'error' | 'question'
        """
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        if detailed:
            box.setDetailedText(detailed)

        # 窗口图标 & 内容图标
        icon = _app_icon()
        if not icon.isNull():
            box.setWindowIcon(icon)
            pm = _logo_pixmap(72)
            if not pm.isNull():
                box.setIconPixmap(pm)

        # 同时设置标准 icon（与主题风格一致）
        if kind == "info":
            box.setIcon(QMessageBox.Information)
            box.setStandardButtons(QMessageBox.Ok)
        elif kind == "warning":
            box.setIcon(QMessageBox.Warning)
            box.setStandardButtons(QMessageBox.Ok)
        elif kind == "error":
            box.setIcon(QMessageBox.Critical)
            box.setStandardButtons(QMessageBox.Ok)
        elif kind == "question":
            box.setIcon(QMessageBox.Question)
            box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        else:
            box.setIcon(QMessageBox.NoIcon)
            box.setStandardButtons(QMessageBox.Ok)

        return box.exec_()


if __name__ == "__main__":
    # 高 DPI：在 QApplication 之前开启
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)

    # 应用级图标（任务栏/对话框继承）
    ico = _app_icon()
    if not ico.isNull():
        app.setWindowIcon(ico)

    # 全局字体（按你之前的习惯）
    app.setFont(QFont("Segoe UI", 9))

    # 读取上次主题设置并应用（默认 light）
    theme = QSettings(MainGUI.ORG, MainGUI.APP).value("theme", "light")

    # 先让 Fluent 设定白/黑 + 强调色
    if theme == "dark":
        setTheme(Theme.DARK)
    else:
        setTheme(Theme.LIGHT)
    setThemeColor(QColor(ThemeManager.ACCENT))

    # 再叠加我们的细节样式（与 Fluent 并存）
    if theme == "dark":
        ThemeManager.apply_dark(app)
    else:
        ThemeManager.apply_light(app)

    win = MainGUI()
    win.show()
    sys.exit(app.exec_())
