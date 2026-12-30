"""打包 Windows 免安装版：解压就能用，运行时不联网。

用法：python tools/build_windows.py 下载目录 输出目录
下载目录里要有 python-3.13.x-embed-amd64.zip 和各个 win_amd64 的 whl（见 README）。
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = ("/tests/", "/test/", "/_pyinstaller/", "/__pyinstaller/", "/typings/", "/include/",
        "opencv_videoio_ffmpeg")          # 视频功能用不到
SKIP_SUFFIX = (".pyi", ".lib")

# 批处理只用英文字符：中文路径写在批处理里，有些 Windows 会按错误的编码去读
BAT = """@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
for /d %%d in (*) do if exist "%%d\\start.py" "%%d\\python.exe" "%%d\\start.py"
echo.
pause
"""

START = '''"""双击开始.bat 调用的入口：处理“照片放这里”，做完打开报告。"""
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


def main(src, out):
    src, out = Path(src), Path(out) / "无缝贴图工具_第0步试用版"
    if out.exists():
        shutil.rmtree(out)
    app = out / "程序"
    site = app / "Lib" / "site-packages"
    site.mkdir(parents=True)
    with zipfile.ZipFile(next(src.glob("python-3*-embed-amd64.zip"))) as z:
        z.extractall(app)
    for whl in sorted((src / "wheels").glob("*.whl")):
        with zipfile.ZipFile(whl) as z:
            for n in z.namelist():
                if not any(s in "/" + n for s in SKIP) and not n.endswith(SKIP_SUFFIX):
                    z.extract(n, site)
    shutil.copytree(ROOT / "seamless", app / "seamless", ignore=shutil.ignore_patterns("__pycache__"))
    pth = next(app.glob("python3*._pth"))
    pth.write_text(f"{pth.stem}.zip\n.\nLib\\site-packages\n", encoding="utf-8")
    (out / "照片放这里").mkdir()
    (app / "start.py").write_text(START, encoding="utf-8")
    (out / "双击开始.bat").write_bytes(BAT.replace("\n", "\r\n").encode("ascii"))
    for name in ("使用说明.txt", "照片放这里/样张清单.csv"):
        f = ROOT / "tools" / "windows" / Path(name).name
        if f.exists():
            text = f.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
            (out / name).write_bytes(text.encode("utf-8-sig"))
    print(out, round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2 ** 20), "MiB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
