"""打包 Windows 免安装版：解压就能用，运行时不联网。

用法：python tools/build_windows.py 下载目录 输出目录
下载目录里要有 python-3.13.x-embed-amd64.zip，以及 wheels 子文件夹里的各个 win_amd64 whl（见 README）。
"""
import compileall
import shutil
import sys
import zipfile
from pathlib import Path
from py_compile import PycInvalidationMode

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "tools" / "windows"
NAME = "无缝贴图工具"
SKIP = ("/tests/", "/test/", "/_pyinstaller/", "/__pyinstaller/", "/typings/", "/include/",
        "opencv_videoio_ffmpeg")          # 视频功能用不到
SKIP_SUFFIX = (".pyi", ".lib")

# Qt 只写“留什么”：升级后多出来的文件不会悄悄混进包里。里面没有 Qt 的联网模块。适用 PySide6 6.12.1
QT_KEEP = {f"PySide6/{n}" for n in (
    "__init__.py", "_config.py", "_git_pyside_version.py", "support/__init__.py", "support/deprecated.py",
    "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd", "pyside6.abi3.dll", "Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll",
    "plugins/platforms/qwindows.dll", "plugins/platforms/qoffscreen.dll", "plugins/styles/qmodernwindowsstyle.dll",
    "translations/qtbase_zh_CN.qm")} | {f"shiboken6/{n}" for n in (
        "__init__.py", "_config.py", "_git_shiboken_module_version.py", "Shiboken.pyd", "shiboken6.abi3.dll")}
# 微软运行库：Qt 和 imagecodecs 都要用，放在 python.exe 旁边，没装过 VC++ 运行库的电脑也能打开
RUNTIME = {f"PySide6/{n}": n for n in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll")}

# 批处理只用英文字符：中文路径写在批处理里，有些 Windows 会按错误的编码去读
BAT = """@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
for /d %%d in (*) do if exist "%%d\\batch.py" "%%d\\python.exe" "%%d\\batch.py"
echo.
pause
"""

BATCH = '''"""批量处理.bat 调用的入口：处理“照片放这里”，做完打开报告。"""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    from seamless.__main__ import main
    Path("照片放这里").mkdir(exist_ok=True)
    code = main(["照片放这里", "-o", "结果"])
    report = Path("结果") / "报告.html"
    if not code and report.exists():
        try:
            os.startfile(report.resolve())
        except OSError:
            print("请手动打开：", report.resolve())
    sys.exit(code)
'''

START = '''"""无缝贴图工具.exe 启动的界面入口。"""
import sys

if __name__ == "__main__":
    try:
        from gui.__main__ import main
        code = main()
    except Exception as e:                    # 没有控制台，不弹窗的话什么都看不到
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "软件打不开，多半是有文件没解压完，或者被杀毒软件隔离了。"
                                         "请把压缩包重新整个解压一次再试。\\n\\n细节：" + f"{type(e).__name__}: {e}",
                                         "无缝贴图工具", 0x10)
        code = 1
    sys.exit(code)
'''


def place(name, app, site):
    """whl 里的文件放到哪里；None 表示不要。"""
    if name in RUNTIME:
        return app / RUNTIME[name]
    if name.lower().startswith(("pyside6", "shiboken6")) and name not in QT_KEEP:
        return None
    if any(s in "/" + name for s in SKIP) or name.endswith(SKIP_SUFFIX + ("/",)):
        return None
    return site / name


def launcher(out, app):
    """双击用的 exe：官方 pythonw.exe 原样改名，数字签名仍然有效。它旁边的 _pth 告诉它去运行 sitecustomize.py。"""
    dll = next(p for p in app.glob("python3*.dll") if p.stem != "python3")
    shutil.copy2(app / "pythonw.exe", out / f"{NAME}.exe")
    for f in (dll, app / "vcruntime140.dll"):
        shutil.copy2(f, out / f.name)
    (app / "启动器").mkdir()
    shutil.copy2(FILES / "sitecustomize.py", app / "启动器")
    (out / f"{dll.stem}._pth").write_text(f"程序\\{dll.stem}.zip\n程序\\启动器\nimport site\n", encoding="utf-8", newline="\r\n")


def compile_all(app):
    """预先编译好，打开和每次处理都能快几秒。运行时不写文件，所以要在这里做；自己的代码改了会自动重新编译。"""
    if f"python{sys.version_info[0]}{sys.version_info[1]}.dll" not in {p.name for p in app.iterdir()}:
        sys.exit("请用和便携包相同版本的 Python 来打包，否则预编译的文件用不上")
    for folder, check in ((app / "Lib", "UNCHECKED_HASH"), (app / "seamless", "CHECKED_HASH"), (app / "gui", "CHECKED_HASH")):
        compileall.compile_dir(folder, quiet=2, stripdir=str(app.parent), invalidation_mode=PycInvalidationMode[check])


def main(src, out):
    src, out = Path(src), Path(out) / NAME
    if out.exists():
        shutil.rmtree(out)
    app = out / "程序"
    site = app / "Lib" / "site-packages"
    site.mkdir(parents=True)
    with zipfile.ZipFile(next(src.glob("python-3*-embed-amd64.zip"))) as z:
        z.extractall(app)
    seen = set()
    for whl in sorted((src / "wheels").glob("*.whl")):
        with zipfile.ZipFile(whl) as z:
            for n in z.namelist():
                to = place(n, app, site)
                if to:
                    seen.add(n)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    to.write_bytes(z.read(n))
    if lost := (QT_KEEP | set(RUNTIME)) - seen:
        sys.exit("PySide6 安装包里少了这些文件，可能换了版本：" + "、".join(sorted(lost)))
    for name in ("seamless", "gui"):
        shutil.copytree(ROOT / name, app / name, ignore=shutil.ignore_patterns("__pycache__"))
    pth = next(app.glob("python3*._pth"))
    pth.write_text(f"{pth.stem}.zip\n.\nLib\\site-packages\n", encoding="utf-8")
    (app / "start.pyw").write_text(START, encoding="utf-8")
    (app / "batch.py").write_text(BATCH, encoding="utf-8")
    shutil.copytree(FILES / "许可", app / "许可")
    launcher(out, app)
    compile_all(app)
    (out / "照片放这里").mkdir()
    (out / "批量处理.bat").write_bytes(BAT.replace("\n", "\r\n").encode("ascii"))
    for name in ("使用说明.txt", "照片放这里/样张清单.csv"):
        text = (FILES / Path(name).name).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\n", "\r\n")
        (out / name).write_bytes(text.encode("utf-8-sig"))
    print(out, round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2 ** 20), "MiB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
