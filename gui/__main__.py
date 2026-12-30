"""启动界面：python -m gui [照片或工程]"""
import sys
import traceback
from pathlib import Path


def _on_crash(app_folder):
    """界面里没料到的错误：写进日志，并告诉使用者，不让窗口无声无息地消失。"""
    def hook(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        log = app_folder / "出错记录.txt"
        try:
            app_folder.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance():
            b = QMessageBox(QMessageBox.Icon.Critical, "程序出错了", f"可以继续用。如果反复出现，请把这个文件发给开发者：\n{log}",
                            QMessageBox.StandardButton.NoButton)
            b.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
            b.setDetailedText(text)
            b.exec()
    return hook


def main(argv=None):
    from PySide6.QtCore import QLibraryInfo, QStandardPaths, QTranslator
    from PySide6.QtWidgets import QApplication
    from . import theme
    from .window import Window
    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("无缝贴图工具")
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericConfigLocation)) / "SeamlessTexture"
    sys.excepthook = _on_crash(folder)
    words = QTranslator(app)                                 # 打开、保存对话框里的英文换成中文
    if words.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(words)
    theme.apply(app)
    w = Window()
    room = app.primaryScreen().availableGeometry()
    w.resize(min(1600, room.width() - 60), min(1000, room.height() - 80))
    w.move(room.center() - w.rect().center())
    w.show()
    if len(argv) > 1:
        w.open(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
