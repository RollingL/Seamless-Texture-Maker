"""后台任务：读照片、整理显示用的图、导出放在线程里；真正的处理放在单独的进程里，可以随时取消。"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QRunnable, QThreadPool, Signal, Slot

from seamless import imageio, preview, region
from seamless.__main__ import explain

from .views import Pyramid, seam_layers

ROOT = Path(__file__).resolve().parents[1]
TEMP = "seamless-tmp-"


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """在线程池里跑一个函数，结果用信号送回界面线程。"""

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args, self.signals = fn, args, _Signals()
        self.setAutoDelete(False)

    @Slot()
    def run(self):
        try:
            out = self.fn(*self.args)
        except Exception as e:
            self.signals.failed.emit(explain(e))
        else:
            self.signals.done.emit(out)


class Pool:
    """记住正在跑的任务，免得还没跑完就被回收。同名的旧任务完成后不再理会。"""

    def __init__(self):
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(2)
        self.now = {}

    def start(self, name, fn, args, done, failed):
        t = Task(fn, *args)
        self.now[name] = t

        def ours(then):
            def call(x):
                if self.now.get(name) is t:
                    del self.now[name]
                    then(x)
            return call
        t.signals.done.connect(ours(done))
        t.signals.failed.connect(ours(failed))
        self.pool.start(t)

    def busy(self, name):
        return name in self.now

    def drop(self, name):
        self.now.pop(name, None)


def open_photo(path):
    """读照片，做好显示用的缩小图，顺便推荐区域。"""
    photo = imageio.load(path)
    area, spread = region.recommend(photo.rgb)
    shown = np.empty(photo.rgb.shape, np.uint8)
    for y in range(0, shown.shape[0], 512):                      # 分块换算，省内存
        shown[y:y + 512] = np.round(preview.display(photo.rgb[y:y + 512]) * 255)
    return {"路径": Path(path), "图": Pyramid(shown), "大小": photo.size, "位深": photo.bits, "配置": photo.color.get("名称", ""),
            "说明": photo.notes, "SHA256": photo.sha256, "推荐": area, "起伏分": spread, "dpi": imageio.read_dpi(path)}


def open_result(folder):
    """读后台进程写好的结果，准备好显示用的图。"""
    folder = Path(folder)
    r = json.loads((folder / "结果.json").read_text(encoding="utf-8"))
    tile = np.load(folder / "贴图.npy", mmap_mode="r")
    h, w = tile.shape[:2]
    seam = np.unpackbits(np.load(folder / "接缝.npy"), axis=1)[:, :w] > 0
    heat = cv2.imdecode(np.fromfile(folder / "明暗.png", np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    r |= {"文件夹": folder, "图": Pyramid((tile >> 8).astype(np.uint8)),
          "原样": Pyramid(np.load(folder / "处理前.npy")), "接缝": seam_layers(seam), "热力": Pyramid(heat).levels[0]}
    return r


def export(folder, path, bits):
    """把贴图写成 PNG 或 TIFF，旁边放同名 JSON。先写临时文件，成功后再换上去。"""
    folder, path = Path(folder), Path(path)
    r = json.loads((folder / "结果.json").read_text(encoding="utf-8"))
    tile = np.load(folder / "贴图.npy")
    if bits == 8:
        tile = np.round(tile / 257).astype(np.uint8)
    record = r["记录"]
    record["贴图"] = path.name
    record["颜色"]["位深"] = bits
    part = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        imageio.write(part, tile)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    path.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def new_folder():
    return Path(tempfile.mkdtemp(prefix=TEMP))


def sweep():
    """清掉上次没来得及删的临时文件夹（例如断电）。只动一天以前、自己建的。"""
    for p in Path(tempfile.gettempdir()).glob(TEMP + "*"):
        try:
            if p.is_dir() and time.time() - p.stat().st_mtime > 86400:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


class Job(QObject):
    """一次处理。计算在单独的进程里，取消就是结束那个进程，然后删掉它的临时文件夹。"""

    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, photo, settings, parent=None):
        super().__init__(parent)
        self.folder = new_folder()
        self.buffer, self.error, self.stopping, self.over = b"", None, False, False
        job = self.folder / "任务.json"
        job.write_text(json.dumps({"照片": str(photo), "设置": settings, "结果文件夹": str(self.folder)}, ensure_ascii=False),
                       encoding="utf-8")
        self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONPATH", str(ROOT))
        env.insert("PYTHONDONTWRITEBYTECODE", "1")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._broken)
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":                 # 便携包里界面用 pythonw 启动，它没有标准输出
            exe = exe.with_name("python.exe")
        self.process.start(str(exe), ["-m", "seamless.worker", str(job)])

    def _read(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        *lines, self.buffer = self.buffer.split(b"\n")
        for line in lines:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "出错" in m:
                self.error = m["出错"], m.get("细节", "")
            elif "进度" in m:
                self.progress.emit(m["进度"], m.get("步骤", ""))

    def cancel(self):
        if not self.over:
            self.stopping = True
            self.process.kill()

    def _broken(self, e):
        if e == QProcess.ProcessError.FailedToStart:
            self.error = "后台计算程序启动不了，请重新解压整个工具再试", self.process.errorString()
            self._finished(1, None)

    def _finished(self, code, _status):
        if self.over:
            return
        self.over = True
        self._read()
        if not self.stopping and code == 0 and (self.folder / "结果.json").exists():
            self.done.emit(self.folder)
            return
        shutil.rmtree(self.folder, ignore_errors=True)
        if self.stopping:
            self.cancelled.emit()
        else:
            said, more = self.error or ("后台计算被系统关掉了，多半是内存不够。请关掉别的软件，或把区域画小一些再试",
                                        bytes(self.process.readAllStandardError()).decode("utf-8", "replace"))
            self.failed.emit(said, more)
