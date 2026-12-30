"""界面测试：在看不见的屏幕上真实地点按钮、拖鼠标，走完整个流程。没装 PySide6 时跳过。"""
import hashlib
import json
import os
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, QTimer                # noqa: E402
from PySide6.QtTest import QTest                                       # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox   # noqa: E402

from gui import tasks, theme                                           # noqa: E402
from gui.panel import Panel                                            # noqa: E402
from gui.window import Window                                          # noqa: E402
from seamless import job                                               # noqa: E402

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


@pytest.fixture
def temp(tmp_path, monkeypatch):
    """临时文件夹和记忆的设置都放进测试目录，方便检查有没有清理干净。"""
    d = tmp_path / "tmp"
    d.mkdir()
    monkeypatch.setattr(tasks.tempfile, "tempdir", str(d))
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "cfg"))
    return d


@pytest.fixture
def said(monkeypatch):
    """弹窗不真的弹出来，记下文字；要点哪个按钮由测试指定。"""
    box = type("Box", (), {"text": [], "press": None})()

    def exec_(b):
        box.text.append(b.text())
        b.pressed_ = next((x for x in b.buttons() if x.text() == box.press), b.buttons()[0])
    monkeypatch.setattr(QMessageBox, "exec", exec_)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda b: b.pressed_)
    return box


@pytest.fixture
def win(app, temp, said):
    w = Window()
    w.resize(1400, 860)
    w.show()
    yield w
    w.dirty = False
    w.close()
    w.deleteLater()


def wait(f, seconds=60):
    end = time.time() + seconds
    while not f():
        assert time.time() < end, "等太久了"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


def photo(folder, w=900, h=700, name="皮 革.png"):
    a = cv2.GaussianBlur(np.random.default_rng(1).standard_normal((h, w)).astype(np.float32), (0, 0), 3)
    v = 0.5 + 0.1 * a / a.std()
    f = folder / name
    cv2.imencode(".png", np.round(v[..., None] * (150, 200, 255)).clip(0, 255).astype(np.uint8))[1].tofile(f)
    return f


def opened(w, f):
    w.open(str(f))
    wait(lambda: w.photo is not None)


def processed(w):
    QTest.mouseClick(w.panel.go, LEFT)
    wait(lambda: w.job is None)
    assert w.result


def drag(view, a, b):
    """在图上从 a 拖到 b（原图像素坐标）。"""
    p, q = view.to_screen(QPointF(*a)).toPoint(), view.to_screen(QPointF(*b)).toPoint()
    QTest.mousePress(view, LEFT, pos=p)
    for t in (0.3, 0.7, 1.0):
        QTest.mouseMove(view, QPoint(round(p.x() + (q.x() - p.x()) * t), round(p.y() + (q.y() - p.y()) * t)))
    QTest.mouseRelease(view, LEFT, pos=q)
    QApplication.processEvents()


def test_open_process_export(win, tmp_path, monkeypatch, said):
    f = photo(tmp_path)
    before = hashlib.sha256(f.read_bytes()).hexdigest()
    assert not win.panel.go.isEnabled() and not win.a_export.isEnabled()
    opened(win, f)
    processed(win)
    for name, kind, bits in (("大.png", "PNG，16 位（推荐） (*.png)", np.uint16), ("小.png", "PNG，8 位，文件小 (*.png)", np.uint8),
                             ("t.tif", "TIFF，16 位 (*.tif)", np.uint16)):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, k=kind, n=name: (str(tmp_path / n), k))
        win.export()
        wait(lambda: (tmp_path / name).with_suffix(".json").exists() and "已导出" in win.say.text())
        out = cv2.imdecode(np.fromfile(tmp_path / name, np.uint8), -1)
        record = json.loads((tmp_path / name).with_suffix(".json").read_text("utf-8"))
        assert out.dtype == bits and out.shape[:2] == (record["像素"]["高"], record["像素"]["宽"]) and record["贴图"] == name
        (tmp_path / name).with_suffix(".json").unlink()
        win.tell("")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(f), ""))
    win.export()                                                      # 不许盖掉原图
    assert "原来的照片" in said.text[-1] and hashlib.sha256(f.read_bytes()).hexdigest() == before


def test_cancel_keeps_photo_and_last_result(win, tmp_path, temp):
    f = photo(tmp_path)
    before = f.read_bytes()
    opened(win, f)
    processed(win)
    first = win.result
    win.start()
    wait(lambda: win.panel.bar.value() > 5)
    QTest.mouseClick(win.panel.stop, LEFT)
    wait(lambda: win.job is None, 5)
    assert "已取消" in win.say.text() and win.result is first and f.read_bytes() == before
    assert list(temp.iterdir()) == [first["文件夹"]] and (first["文件夹"] / "贴图.npy").exists()
    assert win.panel.go.isEnabled() and win.panel.go.isVisible()


def test_window_stays_responsive_while_computing(win, tmp_path):
    opened(win, photo(tmp_path, 2400, 1800))
    gaps, last = [], [time.perf_counter()]

    def tick():
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now
    t = QTimer()
    t.timeout.connect(tick)
    t.start(10)
    win.start()
    wait(lambda: not win.job)
    t.stop()
    assert len(gaps) > 50 and max(gaps) < 0.6 and np.percentile(gaps, 98) < 0.1


def test_drawing_a_region_uses_exactly_that_region(win, tmp_path):
    opened(win, photo(tmp_path))
    buttons = {b.property("tool"): b for b in win.tools.buttons()}
    QTest.mouseClick(buttons["区域"], LEFT)
    drag(win.photo_view, (150, 120), (750, 560))
    s = win.panel.settings()
    got = [float(v) for v in s["可用区域"].split(",")]
    assert np.abs(np.array(got) - (150, 120, 750, 560)).max() < 4
    drag(win.photo_view, (400, 300), (420, 320))                      # 在自己画的框里拖：整个框一起移动
    moved = [float(v) for v in win.panel.settings()["可用区域"].split(",")]
    assert np.abs(np.subtract(moved, got) - 20).max() < 4
    got = moved
    processed(win)
    xy = np.array(win.result["选区轮廓"])
    assert xy[:, 0].min() >= got[0] - 1 and xy[:, 0].max() <= got[2] + 1 and xy[:, 1].max() <= got[3] + 1
    assert win.panel.stale.isHidden()
    win.panel.route.setCurrentIndex(3)
    assert not win.panel.stale.isHidden() and win.dirty


def test_ruler_and_corners_reach_the_settings(win, tmp_path, said):
    opened(win, photo(tmp_path))
    buttons = {b.property("tool"): b for b in win.tools.buttons()}
    QTest.mouseClick(buttons["量长度"], LEFT)
    win.start()                                                       # 没画线、没填长度：不能糊里糊涂地开始
    assert not win.job and "拖一条线" in said.text[-1]
    drag(win.photo_view, (100, 100), (600, 100))
    win.start()
    assert not win.job and "真实长度" in said.text[-1]
    win.panel.length.setValue(50)
    s = win.panel.settings()
    assert s["量长度毫米"] == "50" and abs(np.subtract(*[float(v) for v in s["量长度"].split(",")][2::-2]) - 500) < 5
    processed(win)
    assert "×" in win.panel.mm.text() and abs(win.result["记录"]["每毫米像素"]["横向"] - 10) < 0.1
    QTest.mouseClick(buttons["四角"], LEFT)
    win.start()
    assert not win.job and "四个点" in said.text[-1]
    for (u, v), q in zip(((.15, .15), (.85, .15), (.85, .85), (.15, .85)), ((100, 80), (800, 90), (790, 600), (110, 610))):
        drag(win.photo_view, (900 * u, 700 * v), q)
    win.panel.cw.setValue(70)
    win.panel.ch.setValue(52)
    s = win.panel.settings()
    assert np.abs(np.subtract([float(v) for v in s["四角"].split(",")], (100, 80, 800, 90, 790, 600, 110, 610))).max() < 4 and s["四角宽高毫米"] == "70,52" and "量长度" not in s
    processed(win)


def test_project_round_trip(win, tmp_path, monkeypatch, said):
    f = photo(tmp_path)
    opened(win, f)
    win.panel.tint.set(0.5)
    win.panel.route.setCurrentIndex(3)
    processed(win)
    save = tmp_path / "工程 一"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(save), ""))
    assert win.save() and win.path == save.with_name("工程 一.seamless") and not win.dirty
    want, s = win.result["贴图校验值"], win.panel.settings()
    opened_before = win.result
    win.open(str(win.path))
    wait(lambda: win.result is not opened_before and win.result and not win.job)
    assert win.result["贴图校验值"] == want and win.panel.settings() == s
    assert "完全一致" in win.say.text() and not win.dirty and not said.text
    f.unlink()                                                       # 照片不见了：问一句，点“算了”就不动
    said.press = "算了"
    win.open(str(win.path))
    assert "不在原来的位置" in said.text[-1] and win.result


def test_unsaved_work_is_asked_about(win, tmp_path, said):
    opened(win, photo(tmp_path))
    win.panel.light.set(0.4)
    said.press = "取消"
    assert not win.close() and win.isVisible() and "没有保存" in said.text[-1]
    said.press = "不保存"
    assert win.close()


def test_closing_while_computing_cleans_up(app, temp, tmp_path, said):
    w = Window()
    w.show()
    opened(w, photo(tmp_path, 1800, 1400))
    w.start()
    wait(lambda: w.panel.bar.value() > 2)
    process = w.job.process
    said.press = "不保存"
    assert w.close()
    assert process.state() == process.ProcessState.NotRunning and not list(temp.iterdir())


def test_bad_photo_and_failed_job_are_explained(win, tmp_path, said):
    (tmp_path / "坏.png").write_bytes(b"no")
    win.open(str(tmp_path / "坏.png"))
    wait(lambda: said.text)
    assert win.photo is None
    f = photo(tmp_path)
    opened(win, f)
    f.unlink()                                                       # 打开以后被删掉
    win.start()
    wait(lambda: win.job is None)
    assert len(said.text) == 2 and win.panel.go.isEnabled()


def test_every_setting_survives_save_and_is_understood(app, tmp_path):
    f = photo(tmp_path)
    a, b = Panel(), Panel()
    full = [{"采集方式": "照片", "路线": "自动"},
            {"采集方式": "扫描", "路线": "随机", "每毫米像素": f"{1200 / 25.4:.6g}", "标定来源": "扫描分辨率 1200 dpi", "可用区域": "整张"},
            {"采集方式": "照片", "路线": "混合", "可用区域": "10,20,300,400", "最短孔距毫米": "4.3", "光照强度": "0.55", "偏色校正": "0"},
            {"采集方式": "照片", "路线": "规则", "量长度": "1,2,300,4.5", "量长度毫米": "50", "光照范围": "0.4", "灰卡照片": str(f)},
            {"采集方式": "照片", "路线": "自动", "四角": "1,2,300,4,290,310,5,305", "四角宽高毫米": "70,52.5"},
            {"采集方式": "照片", "路线": "自动", "四角": "1,2,300,4,290,310,5,305", "四角宽高比": "4,3", "最短孔距毫米": "2"}]
    for s in full:
        a.restore(s)
        assert a.settings() == s
        b.restore(a.settings())
        assert b.settings() == s
        job.options_from_row(s, tmp_path)


def test_compare_and_overlays_draw(win, tmp_path):
    opened(win, photo(tmp_path))
    processed(win)
    v = win.tile_view
    v.corner()
    plain = v.grab().toImage()
    for b in win.toggles:
        QTest.mouseClick(b, LEFT)
        assert v.grab().toImage() != plain
        QTest.mouseClick(b, LEFT)
    assert v.grab().toImage() == plain and v.k() == pytest.approx(1.0)
    win._spot()
    v.repeat(5)
    assert v.k() < 1
