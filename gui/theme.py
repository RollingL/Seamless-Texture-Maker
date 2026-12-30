"""界面外观：中性深灰（不影响看颜色），一种强调色。"""
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette

ACCENT = "#2fa9c2"

STYLE = """
* { font-size: 13px; }
QMainWindow, QDialog, QMessageBox { background: #2d2d2d; }
QWidget#panel, QWidget#page, QWidget#foot { background: #333333; }
QToolBar { background: #2d2d2d; border: 0; padding: 6px 8px; spacing: 6px; }
QToolBar::separator { background: #4a4a4a; width: 1px; margin: 5px 6px; }
QToolButton, QPushButton { background: #454545; color: #f0f0f0; border: 1px solid #565656; border-radius: 4px; padding: 6px 12px; min-height: 18px; }
QToolButton:hover, QPushButton:hover { background: #525252; }
QToolButton:pressed, QPushButton:pressed { background: #3b3b3b; }
QToolButton:checked, QPushButton:checked { background: #1f7f94; border-color: #2fa9c2; color: white; }
QToolButton:disabled, QPushButton:disabled { color: #858585; background: #3a3a3a; border-color: #444444; }
QToolButton:focus, QPushButton:focus { border-color: #2fa9c2; }
QPushButton#go { background: #1f8ba3; border-color: #2fa9c2; font-size: 15px; font-weight: 600; min-height: 26px; }
QPushButton#go:hover { background: #2799b3; }
QPushButton#go:disabled { background: #3a3a3a; border-color: #444444; }
QPushButton#stop { background: #7a3a33; border-color: #a34d43; font-size: 15px; min-height: 26px; }
QFrame#bar { background: #333333; }
QFrame#bar QToolButton { padding: 4px 9px; }
QLabel { color: #e6e6e6; }
QLabel#title { font-size: 15px; font-weight: 600; color: #ffffff; }
QLabel#dim { color: #b4b4b4; font-size: 12px; }
QLabel#big { font-size: 20px; font-weight: 600; color: #ffffff; }
QLabel#warn { background: #4a3f2a; color: #ffe2ac; border-radius: 4px; padding: 7px 9px; font-size: 12px; }
QLabel#stale { background: #24474f; color: #d5f4fb; border-radius: 4px; padding: 7px 9px; font-size: 12px; }
QFrame#rule { background: #474747; max-height: 1px; min-height: 1px; }
QComboBox, QDoubleSpinBox, QLineEdit { background: #272727; color: #f0f0f0; border: 1px solid #565656; border-radius: 4px; padding: 4px 8px; min-height: 20px; }
QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: #2fa9c2; }
QComboBox::drop-down { border: 0; width: 26px; }
QComboBox::down-arrow { image: url(HERE/arrow.png); width: 12px; height: 12px; }
QComboBox:disabled, QDoubleSpinBox:disabled { color: #858585; }
QComboBox QAbstractItemView { background: #272727; color: #f0f0f0; selection-background-color: #1f7f94; }
QRadioButton, QCheckBox { color: #e6e6e6; spacing: 7px; }
QCheckBox::indicator, QRadioButton::indicator { width: 14px; height: 14px; background: #272727; border: 1px solid #8c8c8c; }
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:checked { background: #1f8ba3; border-color: #2fa9c2; image: url(HERE/check.png); }
QRadioButton::indicator:checked { border-color: #2fa9c2; background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 #4cc6df, stop:0.5 #4cc6df, stop:0.62 #272727, stop:1 #272727); }
QCheckBox:focus, QRadioButton:focus { color: #7fdcf0; }
QSlider::groove:horizontal { height: 4px; background: #555555; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #2fa9c2; border-radius: 2px; }
QSlider::handle:horizontal { background: #f0f0f0; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::sub-page:horizontal:disabled { background: #555555; }
QSlider::handle:horizontal:disabled { background: #858585; }
QProgressBar { background: #272727; border: 1px solid #565656; border-radius: 4px; color: #f0f0f0; text-align: center; min-height: 18px; }
QProgressBar::chunk { background: #1f7f94; border-radius: 3px; }
QScrollArea { border: 0; background: #333333; }
QScrollBar:vertical { background: #333333; width: 11px; }
QScrollBar::handle:vertical { background: #5a5a5a; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; height: 0; }
QStatusBar { background: #2d2d2d; color: #c4c4c4; }
QStatusBar::item { border: 0; }
QSplitter::handle { background: #222222; width: 4px; }
QMenuBar { background: #2d2d2d; color: #e6e6e6; }
QMenuBar::item:selected, QMenu::item:selected { background: #1f7f94; }
QMenu { background: #333333; color: #e6e6e6; border: 1px solid #565656; }
QMenu::item { padding: 6px 26px 6px 18px; }
QMenu::item:disabled { color: #858585; }
QToolTip { background: #202020; color: #f0f0f0; border: 1px solid #565656; padding: 5px; }
"""


def apply(app):
    app.setStyle("Fusion")
    p = QPalette()
    for role, c in ((QPalette.ColorRole.Window, "#2d2d2d"), (QPalette.ColorRole.Base, "#272727"),
                    (QPalette.ColorRole.AlternateBase, "#333333"), (QPalette.ColorRole.Button, "#454545"),
                    (QPalette.ColorRole.Text, "#f0f0f0"), (QPalette.ColorRole.WindowText, "#e6e6e6"),
                    (QPalette.ColorRole.ButtonText, "#f0f0f0"), (QPalette.ColorRole.Highlight, ACCENT),
                    (QPalette.ColorRole.HighlightedText, "#ffffff"), (QPalette.ColorRole.PlaceholderText, "#9a9a9a")):
        p.setColor(role, QColor(c))
    app.setPalette(p)
    font = QFont()
    font.setFamilies(["Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei"])
    app.setFont(font)
    app.setStyleSheet(STYLE.replace("HERE", Path(__file__).resolve().parent.as_posix()))
