"""界面测试：在看不见的屏幕上真实地点按钮、拖鼠标，走完整个流程。没装 PySide6 时跳过。"""
import hashlib
import json
import os
import shutil
import time

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, QSettings, QSysInfo, Qt, QTimer             # noqa: E402
from PySide6.QtGui import QInputMethodEvent, QMouseEvent               # noqa: E402
from PySide6.QtTest import QTest                                       # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox   # noqa: E402

from gui import tasks, theme                                           # noqa: E402
from gui.panel import Panel                                            # noqa: E402
from gui.window import Window                                          # noqa: E402
from seamless import job, project                                      # noqa: E402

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


def names(monkeypatch, *files):
    """保存窗口依次返回这些文件名，用完以后当作点了取消。"""
    left = list(files)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(left.pop(0)) if left else "", ""))


def click(w, x, y):
    """从窗口系统那一层点一下，和真的鼠标走同一条路。"""
    at = w.mapTo(w.window(), QPoint(x, y))
    QTest.mouseClick(w.window().windowHandle(), LEFT, pos=at)
    QTest.qWait(20)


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
    names(monkeypatch, f)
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
    assert [p for p in win.room.path.iterdir() if p.is_dir()] == [first["文件夹"]] and (first["文件夹"] / "贴图.npy").exists()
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
    assert "照片不在了" in said.text[-1] and win.result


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


def test_typing_numbers_like_a_person_does(win, tmp_path, app):
    """点进框里直接打字；没按回车就按 F5，也要用新数字。"""
    opened(win, photo(tmp_path))
    win.panel.scale.setCurrentIndex(1)
    box = win.panel.dpi
    app.setActiveWindow(win)
    for at, keys, want in ((10, "1200", 1200), (120, "600", 600)):
        QTest.mouseClick(box.lineEdit(), LEFT, pos=QPoint(at, 10))
        QTest.qWait(20)
        QTest.keyClicks(box, keys)
        win.start()
        assert float(win.sending["每毫米像素"]) == pytest.approx(want / 25.4, rel=1e-4)
        win.stop()
        wait(lambda: win.job is None)
        win.panel.length.setFocus()
        box.clearFocus()


def test_result_of_one_photo_never_lands_on_another(win, tmp_path):
    a, b = photo(tmp_path, 900, 700, "a.png"), photo(tmp_path, 1000, 800, "b.png")
    opened(win, a)
    win.open(str(b))
    assert win.opening and not win.panel.go.isEnabled()
    win.start()                                                      # b 还没显示出来：这时不能拿 a 去算
    assert not win.job
    wait(lambda: not win.opening)
    assert win.photo["路径"] == b
    processed(win)
    assert win.result["记录"]["原图"]["文件"] == "b.png"


def test_photo_changed_after_opening_is_refused(win, tmp_path, said):
    f = photo(tmp_path)
    opened(win, f)
    photo(tmp_path, 1000, 800)
    win.start()
    wait(lambda: not win.job)
    assert win.result is None and "又被改过" in said.text[-1]


def test_reopened_project_keeps_its_result_until_recomputed(win, tmp_path):
    f = photo(tmp_path)
    opened(win, f)
    processed(win)
    win._write(tmp_path / "a.seamless")
    head, files = project.load(tmp_path / "a.seamless")
    old = win.result
    win.open(str(tmp_path / "a.seamless"))
    wait(lambda: win.job)
    assert win.save()                                                # 还没重新算完就按保存
    win.stop()
    wait(lambda: not win.job)
    assert win.result is not old and win.save()
    again, same = project.load(tmp_path / "a.seamless")
    assert same == files and again["贴图校验值"] == head["贴图校验值"] and again["结果"] == head["结果"]


def test_half_filled_settings_survive_the_project(win, tmp_path):
    opened(win, photo(tmp_path))
    buttons = {b.property("tool"): b for b in win.tools.buttons()}
    QTest.mouseClick(buttons["四角"], LEFT)
    drag(win.photo_view, (135, 105), (60, 50))
    want = win.panel.draft()
    assert want["四个角"] and "四角" not in win.panel.settings()
    win._write(tmp_path / "a.seamless")
    win.panel.reset()
    win.open(str(tmp_path / "a.seamless"))
    wait(lambda: not win.opening)
    assert win.panel.draft() == want and win.photo_view.corners == want["四个角"]


def test_second_window_leaves_the_first_alone(win, tmp_path, temp):
    opened(win, photo(tmp_path))
    processed(win)
    os.utime(win.room.path, (1, 1))                                  # 装作已经开了很久
    dead = temp / "seamless-tmp-dead"                                # 上次崩溃留下的：没有进程占着锁
    dead.mkdir()
    (dead / tasks.LOCK).write_text("99999999\nx\n" + QSysInfo.machineHostName() + "\n")
    other = Window()
    assert (win.result["文件夹"] / "贴图.npy").exists() and not dead.exists()
    other.close()
    assert win._bundle()


def test_saving_still_works_when_temp_files_vanish(win, tmp_path):
    opened(win, photo(tmp_path))
    processed(win)
    shutil.rmtree(win.result["文件夹"])
    assert win._write(tmp_path / "a.seamless") and "只存了设置" in win.say.text()
    assert project.load(tmp_path / "a.seamless")[0]["设置"] == win.panel.settings()


def test_export_asks_before_covering_a_strange_json(win, tmp_path, said, monkeypatch):
    opened(win, photo(tmp_path))
    processed(win)
    (tmp_path / "门.json").write_text('{"别的软件": 1}', encoding="utf-8")
    names(monkeypatch, tmp_path / "门.png", tmp_path / "窗.png")
    said.press = "不盖，换个名字"
    win.export()                                                     # 会再问一次文件名
    wait(lambda: not win.pool.busy("导出"))
    assert "别的软件" in (tmp_path / "门.json").read_text("utf-8") and not (tmp_path / "门.png").exists()
    assert (tmp_path / "窗.png").exists() and json.loads((tmp_path / "窗.json").read_text("utf-8"))["贴图"] == "窗.png"
    win.panel.route.setCurrentIndex(3)                               # 设置改过没重算：也要先问
    said.press = "取消"
    win.export()
    assert "上一次的结果" in said.text[-1] and not (tmp_path / "门.png").exists()


def test_small_boxes_and_mid_drag_changes(win, tmp_path):
    opened(win, photo(tmp_path))
    v = win.photo_view
    win._pick_tool("区域")
    before = v.region
    drag(v, (300, 300), (420, 420))
    assert "框太小了" in win.say.text() and v.region == before and "可用区域" not in win.panel.settings()
    QTest.mousePress(v, LEFT, pos=v.to_screen(QPointF(100, 100)).toPoint())
    QTest.mouseMove(v, v.to_screen(QPointF(500, 500)).toPoint())
    win._pick_tool("量长度")                                          # 拖到一半换工具：当作没拖过
    QTest.mouseRelease(v, LEFT, pos=v.to_screen(QPointF(500, 500)).toPoint())
    assert v.region == before and v.ruler is None and v._grab is None


def test_dpi_from_the_file_is_only_used_for_scans(win, tmp_path):
    f = photo(tmp_path)
    Image.open(f).save(tmp_path / "s.tif", dpi=(600, 600))
    opened(win, tmp_path / "s.tif")
    win.panel.scan.button(1).setChecked(True)
    assert float(win.panel.settings()["每毫米像素"]) == pytest.approx(600 / 25.4, rel=1e-4)
    win.panel.scan.button(0).setChecked(True)
    assert "每毫米像素" not in win.panel.settings()


def test_window_fits_small_screens(win, tmp_path):
    opened(win, photo(tmp_path))
    processed(win)
    win.panel.corner_on.setChecked(True)
    QApplication.processEvents()
    assert win.minimumSizeHint().width() <= 960
    page = win.panel.scroll.widget()
    assert page.minimumSizeHint().width() <= win.panel.scroll.viewport().width()


def test_dropping_odd_things_is_explained(win, tmp_path, said):
    win.open(str(tmp_path))
    win.open(str(tmp_path / "IMG_1.HEIC"))
    assert "文件夹" in said.text[0] and "JPEG" in said.text[1] and not win.opening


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
    corner = next(b for b in win.tile_tools if b.text() == "四角交汇")
    QTest.mouseClick(corner, LEFT)
    plain = v.grab().toImage()
    for b in win.toggles:
        QTest.mouseClick(b, LEFT)
        assert v.grab().toImage() != plain
        QTest.mouseClick(b, LEFT)
    assert v.grab().toImage() == plain and v.k() == pytest.approx(1.0)
    win._spot("最可疑位置")
    v.repeat(5)
    assert v.k() < 1
    QTest.mouseClick(corner, LEFT)                                   # 画面正中要真的有接缝，而且横竖两条都经过
    folder, (w, h) = win.result["文件夹"], (v.tile.w, v.tile.h)
    line = np.unpackbits(np.load(folder / "接缝.npy"), axis=1)[:, :w] > 0
    x, y = round(v.centre.x()) % w, round(v.centre.y()) % h
    near = np.roll(line, (30 - y, 30 - x), (0, 1))[:60, :60]
    assert near[28:33, 28:33].any() and all(near[s].any() for s in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]))


def test_scrolling_the_panel_never_changes_a_setting(win, tmp_path):
    """滚轮从窗口系统那一层送进去：面板滚动时鼠标会碰到下拉框、滑块和数字框。"""
    win.resize(1200, 640)
    opened(win, photo(tmp_path))
    QApplication.processEvents()
    before, bar = win.panel.settings(), win.panel.scroll.verticalScrollBar()
    seen = set()
    for y in range(40, 520, 30):
        bar.setValue(0)
        at = win.panel.mapTo(win, QPoint(160, y))
        for _ in range(7):
            QTest.wheelEvent(win.windowHandle(), QPointF(at), QPoint(0, -120))
            QApplication.processEvents()
        seen.add(bar.value())
        assert win.panel.settings() == before and win.panel.area.currentIndex() == 0 and win.panel.scale.currentIndex() == 0
    assert bar.maximum() > 0 and bar.maximum() in seen


def test_clicking_the_same_box_again_and_typing_replaces_it(win, tmp_path, app):
    opened(win, photo(tmp_path))
    app.setActiveWindow(win)
    win.panel.scale.setCurrentIndex(3)
    box = win.panel.pitch
    QApplication.processEvents()
    for x, keys, want in ((10, "80", 80), (15, "100", 100), (150, "7.5", 7.5), (box.width() - 40, "12.25", 12.25)):
        click(box.lineEdit(), min(x, box.lineEdit().width() - 5), 10)
        QTest.keyClicks(box, keys)
        win.panel.commit()                                           # 光标还留在框里
        QTest.qWait(450)                                             # 隔开一点，免得算成双击
        assert box.value() == pytest.approx(want), (x, keys)
    box.lineEdit().setCursorPosition(len(box.text()))                # 用键盘把光标移到单位后面再打字
    QTest.keyClicks(box, "31")
    win.panel.commit()
    assert box.value() == 31


def test_chinese_input_method_numbers(app):
    p = Panel()
    for typed, want in (("12。5", 12.5), ("１２．５", 12.5), ("12,5", 12.5), ("1,200", 1200), ("８０", 80)):
        p.length.setValue(0)
        p.length.selectAll()
        for c in typed:
            e = QInputMethodEvent()
            e.setCommitString(c)
            QApplication.sendEvent(p.length.lineEdit(), e)
        p.commit()
        assert p.length.value() == pytest.approx(want), typed


def test_number_keys_after_starting_go_to_the_picture(win, tmp_path, app):
    """填完数字按 F5，算完按 1 是想看原始大小，不能打进数字框。"""
    opened(win, photo(tmp_path))
    app.setActiveWindow(win)
    win._pick_tool("量长度", True)
    drag(win.photo_view, (100, 100), (700, 100))
    click(win.panel.length.lineEdit(), 20, 10)
    QTest.keyClicks(win.panel.length, "80")
    win.start()
    wait(lambda: win.job is None)
    QTest.keyClick(app.focusWidget(), Qt.Key.Key_1)
    win.panel.commit()
    assert win.panel.length.value() == 80 and win.tile_view.scale == pytest.approx(1) and win.used == win.panel.settings()


def test_reopening_the_current_project_saves_first(win, tmp_path, said):
    opened(win, photo(tmp_path))
    processed(win)
    win._write(tmp_path / "a.seamless")
    win.panel.route.setCurrentIndex(3)
    said.press = "保存"
    win.open(str(tmp_path / "a.seamless"))
    wait(lambda: not win.opening and not win.job)
    assert len(said.text) == 1 and win.panel.settings()["路线"] == "随机" == project.load(tmp_path / "a.seamless")[0]["设置"]["路线"]


def test_closing_while_a_project_opens_is_quiet(app, temp, tmp_path, said, win):
    opened(win, photo(tmp_path, 1800, 1400))
    processed(win)
    win._write(tmp_path / "a.seamless")
    w = Window()
    w.show()
    w.open(str(tmp_path / "a.seamless"))
    assert w.opening and w.close()
    QTest.qWait(300)
    assert not w.job and not said.text and not w.room.path.exists()


def test_box_being_drawn_survives_the_result(win, tmp_path):
    opened(win, photo(tmp_path))
    v = win.photo_view
    win.start()
    win._pick_tool("区域")
    at = lambda x, y: v.to_screen(QPointF(x, y)).toPoint()
    QTest.mousePress(v, LEFT, pos=at(150, 120))
    QTest.mouseMove(v, at(750, 560))
    wait(lambda: win.job is None)                                    # 停住不动，这时算完了
    QTest.mouseRelease(v, LEFT, pos=at(750, 560))
    assert np.abs(np.subtract(win.panel.region, (150, 120, 750, 560))).max() < 4 and "可用区域" in win.panel.settings()


def test_settings_wait_until_the_photo_is_open(win, tmp_path):
    assert not win.panel.route.isEnabled()
    f = photo(tmp_path)
    win.open(str(f))
    assert not win.panel.route.isEnabled()
    wait(lambda: win.photo)
    assert win.panel.route.isEnabled()


def test_worker_that_cannot_start_is_explained(win, tmp_path, said, monkeypatch):
    opened(win, photo(tmp_path))
    monkeypatch.setattr(tasks.sys, "executable", str(tmp_path / "没有这个程序"))
    win.start()
    wait(lambda: win.job is None, 5)
    assert "启动不了" in said.text[-1] and win.panel.go.isEnabled()


def test_cancel_while_the_result_is_being_read(win, tmp_path, monkeypatch):
    opened(win, photo(tmp_path))
    processed(win)
    first, read = win.result, tasks.open_result
    monkeypatch.setattr(tasks, "open_result", lambda d: (time.sleep(0.3), read(d))[1])
    win.start()
    wait(lambda: win.pool.busy("结果"))
    win.stop()
    wait(lambda: win.job is None)
    assert win.result is first and "已取消" in win.say.text() and len([p for p in win.room.path.iterdir() if p.is_dir()]) == 1


def test_switched_off_marks_are_not_drawn(win, tmp_path):
    opened(win, photo(tmp_path))
    v, p = win.photo_view, win.panel
    plain = v.grab().toImage()
    win._pick_tool("四角", True)
    p.unit.setCurrentIndex(1)                                        # 四角填毫米时，量的长度用不上
    win._pick_tool("量长度", True)
    drag(v, (100, 300), (700, 300))
    win._pick_tool("看图")
    assert v.use_corners and v.use_ruler and v.grab().toImage() != plain
    p.corner_on.setChecked(False)
    p.scale.setCurrentIndex(0)
    assert v.grab().toImage() == plain


def test_drag_ends_even_when_the_release_got_lost(win, tmp_path):
    """拖动时弹出提示窗，松手的消息会被它挡掉。"""
    opened(win, photo(tmp_path))
    v = win.photo_view
    win._pick_tool("区域")
    before = v.region
    QTest.mousePress(v, LEFT, pos=v.to_screen(QPointF(100, 100)).toPoint())
    QTest.mouseMove(v, v.to_screen(QPointF(500, 500)).toPoint())
    where = QPointF(30, 30)
    v.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, where, where, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert v._grab is None and v.region == before
    QTest.mouseRelease(v, LEFT)


def test_new_photo_resets_the_corner_unit(win, tmp_path):
    a, b = photo(tmp_path, name="a.png"), photo(tmp_path, name="b.png")
    opened(win, a)
    win.panel.corner_on.setChecked(True)
    win.panel.unit.setCurrentIndex(1)
    win.dirty = False
    win.open(str(b))
    wait(lambda: win.photo["路径"] == b)
    assert win.panel.unit.currentIndex() == 0


def test_long_names_do_not_widen_the_panel(win, tmp_path):
    opened(win, photo(tmp_path, name="leather_nappa_brown_seat_back_v03_20261230_scan1200dpi_checked.png"))
    win.panel.more.setChecked(True)
    win.panel._set_flat("D:/x/IMG_20261230_103355_very_long_name_灰卡_第二张.jpg")
    QApplication.processEvents()
    page = win.panel.scroll.widget()
    assert page.minimumSizeHint().width() <= win.panel.scroll.viewport().width()


def test_canvas_is_not_cut_on_a_200_percent_screen(win, tmp_path):
    opened(win, photo(tmp_path))
    win.resize(908, 412)
    QApplication.processEvents()
    for v in (win.photo_view, win.tile_view):
        assert v.mapTo(win, QPoint(0, v.height())).y() <= win.statusBar().y() + 1


def test_gray_card_on_the_network_is_asked_about(win, tmp_path, said):
    opened(win, photo(tmp_path))
    processed(win)
    done = win._bundle()
    s = win.panel.settings() | {"灰卡照片": "\\\\10.0.0.9\\share\\gray.png"}
    project.save(tmp_path / "n.seamless", win.photo["路径"], s, win.photo["SHA256"], done)
    win.dirty = False
    said.press = "不读取"
    win.open(str(tmp_path / "n.seamless"))
    wait(lambda: not win.opening)
    assert "网络位置" in said.text[-1] and not win.job and win.panel.settings() == s


def test_tiny_photo_is_refused_when_opened(win, tmp_path, said):
    for w, h in ((150, 150), (900, 180), (40, 8)):
        said.text.clear()
        win.open(str(photo(tmp_path, w, h, f"{w}.png")))
        wait(lambda: said.text)
        assert "照片太小" in said.text[0] and win.photo is None


def test_export_is_all_or_nothing(win, tmp_path, monkeypatch, said):
    """贴图换不上去（正被别的软件打开）时，旁边的 JSON 也要保持原样；文件夹写不了时说的是文件夹。"""
    opened(win, photo(tmp_path))
    processed(win)
    out = tmp_path / "门.png"
    names(monkeypatch, out, out, tmp_path / "没有" / "门.png")
    win.export()
    wait(lambda: not win.pool.busy("导出"))
    side, picture = out.with_suffix(".json").read_bytes(), out.read_bytes()
    move = type(out).replace

    def locked(self, to):
        if str(to) == str(out):
            raise PermissionError(13, "in use", str(self), None, str(to))
        return move(self, to)
    monkeypatch.setattr(type(out), "replace", locked)
    win.export()
    wait(lambda: not win.pool.busy("导出"))
    assert "门.png" in said.text[-1] and ".tmp" not in said.text[-1]
    assert out.with_suffix(".json").read_bytes() == side and out.read_bytes() == picture and not list(tmp_path.glob("*.tmp*"))
    win.export()
    wait(lambda: not win.pool.busy("导出"))
    assert "找不到这个文件夹" in said.text[-1] and "tmp.png" not in said.text[-1]
