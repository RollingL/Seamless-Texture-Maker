"""启动界面：python -m gui [照片或工程]"""
import sys
import traceback


def _on_crash(kind, value, tb):
    """界面里没料到的错误：写进日志，并告诉使用者，不让窗口无声无息地消失。同时只弹一个，免得反复出错时关不完。"""
    from PySide6.QtWidgets import QApplication, QMessageBox
    from .tasks import log_file, note_error
    text = "".join(traceback.format_exception(kind, value, tb))
    note_error(text)
    if QApplication.instance() and not _on_crash.showing:
        _on_crash.showing = True
        b = QMessageBox(QMessageBox.Icon.Critical, "程序出错了", f"可以继续用。如果反复出现，请把这个文件发给开发者：\n{log_file()}",
                        QMessageBox.StandardButton.NoButton)
        b.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
        b.setDetailedText(text)
        b.exec()
        _on_crash.showing = False


_on_crash.showing = False


def main(argv=None):
    from PySide6.QtCore import QLibraryInfo, QTranslator
    from PySide6.QtWidgets import QApplication
    from . import theme
    from .window import Window
    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("无缝贴图工具")
    sys.excepthook = _on_crash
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
