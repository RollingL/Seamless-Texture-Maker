"""后台任务：读照片、整理显示用的图、导出放在线程里；真正的处理放在单独的进程里，可以随时取消。"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (QLockFile, QObject, QProcess, QProcessEnvironment, QRunnable, QStandardPaths, Qt, QThreadPool,
                            Signal, Slot)

from seamless import imageio, preview, region
from seamless.__main__ import explain

from .views import Pyramid, seam_layers

ROOT = Path(__file__).resolve().parents[1]
TEMP = "seamless-tmp-"
LOCK = "正在使用.lock"


def log_file():
    where = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericConfigLocation)
    return Path(where) / "SeamlessTexture" / "出错记录.txt"


def note_error(text):
    """把出错的细节记进“出错记录.txt”，方便查原因。写不进去就算了。"""
    try:
        log_file().parent.mkdir(parents=True, exist_ok=True)
        with open(log_file(), "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n{text}\n\n")
    except OSError:
        pass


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
            note_error(traceback.format_exc())
            self.signals.failed.emit(explain(e, True))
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

    def finish(self, forget=False):
        """等线程都跑完。forget：窗口要关了，还没送到的消息一概不理。"""
        if forget:
            self.now.clear()
        self.pool.waitForDone()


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
    """把贴图写成 PNG 或 TIFF，旁边放同名 JSON。两个都先写成临时文件，都成功了再换上去。"""
    folder, path = Path(folder), Path(path)
    r = json.loads((folder / "结果.json").read_text(encoding="utf-8"))
    tile = np.load(folder / "贴图.npy")
    if bits == 8:
        tile = np.round(tile / 257).astype(np.uint8)
    record = r["记录"]
    record["贴图"] = path.name
    record["颜色"]["位深"] = bits
    side = path.with_suffix(".json")
    parts = path.with_name(path.stem + ".tmp" + path.suffix), side.with_name(side.name + ".tmp")
    try:
        imageio.write(parts[0], tile)
        parts[1].write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        old = side.read_bytes() if side.exists() else None
        parts[1].replace(side)
        try:
            parts[0].replace(path)
        except OSError:                                          # 贴图正被别的软件打开：JSON 也退回原样，两个文件始终配套
            side.unlink() if old is None else side.write_bytes(old)
            raise
    finally:
        for p in parts:
            p.unlink(missing_ok=True)
    return path


def foreign_record(path):
    """path 旁边已经有同名 JSON，而且不是这张贴图的记录，返回它；否则返回 None。"""
    side = Path(path).with_suffix(".json")
    if not side.exists():
        return None
    try:
        mine = json.loads(side.read_text(encoding="utf-8"))["贴图"] == Path(path).name
    except (OSError, ValueError, KeyError, TypeError):
        mine = False
    return None if mine else side


class Room:
    """这个窗口自己的临时文件夹。用一个锁文件表示“正在使用”，别的窗口就不会来清理。"""

    def __init__(self):
        self.path = Path(tempfile.mkdtemp(prefix=TEMP))
        self.lock = QLockFile(str(self.path / LOCK))
        self.lock.setStaleLockTime(0)
        self.lock.tryLock(0)

    def folder(self):
        return Path(tempfile.mkdtemp(dir=self.path))

    def close(self):
        self.lock.unlock()
        shutil.rmtree(self.path, ignore_errors=True)


def sweep():
    """清掉上次没来得及删的临时文件夹（例如断电、被强行关掉）。锁还占着的是别的窗口在用，不动。"""
    for p in Path(tempfile.gettempdir()).glob(TEMP + "*"):
        try:
            if not p.is_dir() or not ((p / LOCK).exists() or time.time() - p.stat().st_mtime > 60):
                continue                                     # 刚建好还没来得及上锁的也不动
            lock = QLockFile(str(p / LOCK))
            lock.setStaleLockTime(0)
            if lock.tryLock(0):
                lock.unlock()
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


class Job(QObject):
    """一次处理。计算在单独的进程里，取消就是结束那个进程，然后删掉它的临时文件夹。"""

    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, photo, sha, settings, folder, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.buffer, self.error, self.stopping, self.over = b"", None, False, False
        job = self.folder / "任务.json"
        job.write_text(json.dumps({"照片": str(photo), "照片校验值": sha, "设置": settings, "结果文件夹": str(self.folder)}, ensure_ascii=False),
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
        # 启动失败的信号在 start() 里面就发出来了，那时窗口还没接上，所以晚一步再送
        self.process.errorOccurred.connect(self._broken, Qt.ConnectionType.QueuedConnection)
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
        self.stopping = True
        if not self.over:                                        # 已经算完、正在读结果时，读完再丢掉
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
            note_error(f"{said}\n{more}")
            self.failed.emit(said, more)
