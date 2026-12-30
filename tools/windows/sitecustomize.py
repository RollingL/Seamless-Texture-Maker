"""双击“无缝贴图工具.exe”后运行的几行。

那个 exe 是官方 pythonw.exe 原样改名（数字签名还在）。它读旁边的 python313._pth，
找到这个文件；这里只做一件事：启动 程序\\pythonw.exe 程序\\start.pyw，然后退出。
拖到图标上的照片会作为参数一起交给 start.pyw。
"""
import os
import sys


def message(text):
    sys.path.append(app)                    # _ctypes.pyd 在“程序”文件夹里
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, "无缝贴图工具", 0x10)


top = os.path.dirname(os.path.abspath(sys.executable))
app = os.path.join(top, "程序")
code = 0
try:
    import subprocess
    exe, script = os.path.join(app, "pythonw.exe"), os.path.join(app, "start.pyw")
    if not (os.path.isfile(exe) and os.path.isfile(script)):
        raise FileNotFoundError("“程序”文件夹不完整。请把压缩包整个解压出来，再双击一次。")
    subprocess.Popen([exe, "-X", "utf8", "-B", script, *sys.orig_argv[1:]], cwd=top, close_fds=True)
except Exception as e:
    code = 1
    try:
        message(f"打不开无缝贴图工具。\n\n{e}")
    except Exception:
        code = 2
os._exit(code)                              # 不再往下走，免得把拖进来的照片当成脚本
