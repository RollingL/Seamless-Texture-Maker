"""主窗口：左边照片，中间贴图，右边设置。"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QSplitter,
                               QToolButton, QVBoxLayout, QWidget)

from seamless import __version__, imageio, project

from . import tasks
from .flow import Flow
from .panel import Panel
from .views import PhotoView, TileView

PHOTOS = "照片 (*.png *.tif *.tiff *.jpg *.jpeg)"
PROJECTS = f"工程 (*{project.EXT})"
KINDS = {"PNG，16 位（推荐） (*.png)": (".png", 16), "TIFF，16 位 (*.tif)": (".tif", 16), "PNG，8 位，文件小 (*.png)": (".png", 8)}


def tool(text, tip, check=False, call=None):
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(check)
    if call:
        (b.toggled if check else b.clicked).connect(call)
    return b


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("无缝贴图工具")
        self.setAcceptDrops(True)
        tasks.sweep()
        self.room = tasks.Room()
        self.pool, self.job = tasks.Pool(), None
        self.opening = False                   # 正在读照片，还没显示出来
        self.kept = None                       # 工程文件里原来存着的结果：(设置, project.bundle 的内容)
        self.photo = None                      # tasks.open_photo 的结果
        self.result = None                     # tasks.open_result 的结果
        self.used = None                       # 当前结果是用哪些设置做出来的
        self.sending = None                    # 正在处理的设置
        self.check = None                      # 打开工程后，要和保存时核对的 (JSON, 文件内容)
        self.path = None                       # 工程文件
        self.dirty = False
        self.memory = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "SeamlessTexture", "app")
        self._build()
        self._menus()
        self._enable()

    # 搭界面
    def _build(self):
        self.photo_view, self.tile_view, self.panel = PhotoView(), TileView(), Panel()
        self.tools = QButtonGroup(self)
        left = []
        for name, text, tip in (("看图", "看图", "拖动照片，滚轮缩放"), ("区域", "画框", "拖出要用的区域"),
                                ("四角", "四角摆正", "照片拍歪了：把四个点拖到一个长方形的四个角上"), ("量长度", "量长度", "量一段已知长度，算出真实尺寸")):
            b = tool(text, tip, True)
            b.setProperty("tool", name)
            self.tools.addButton(b)
            left.append(b)
        left[0].setChecked(True)
        self.tools.buttonClicked.connect(lambda b: self._pick_tool(b.property("tool"), True))
        t = self.tile_view
        right = [tool("5×5", "平铺 5×5，看整体", call=lambda: t.repeat(5)), tool("10×10", "平铺 10×10，看远处有没有格子", call=lambda: t.repeat(10)),
                 tool("四角交汇", "四块贴图相接、两条接缝交叉的地方，原始大小", call=lambda: self._spot("接缝交叉位置")),
                 tool("接缝最可疑处", "程序认为接缝最可能露馅的地方，原始大小", call=lambda: self._spot("最可疑位置"))]
        self.toggles = [tool("接缝线", "用红线标出接缝走在哪里", True, lambda on: self._show("show_seam", on)),
                        tool("贴图边界", "标出每张贴图的边", True, lambda on: self._show("show_border", on)),
                        tool("处理前后", "左边处理前，右边处理后，中间的线可以拖", True, lambda on: self._show("compare", on)),
                        tool("明暗检查", "红色偏亮，蓝色偏暗。颜色越深，平铺后越容易看出格子", True, lambda on: self._show("show_heat", on))]
        self.tile_tools = right + self.toggles
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._pane("照片", self.photo_view, left))
        split.addWidget(self._pane("平铺预览", self.tile_view, right + self.toggles))
        split.setChildrenCollapsible(False)
        split.setSizes([460, 560])
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(split, 1)
        row.addWidget(self.panel)
        self.setCentralWidget(body)
        self.say = QLabel("")
        self.statusBar().addWidget(self.say, 1)
        self.where = QLabel("")
        self.statusBar().addPermanentWidget(self.where)
        p, v = self.panel, self.photo_view
        p.changed.connect(self._changed)
        p.toolWanted.connect(self._pick_tool)
        p.goClicked.connect(self.start)
        p.stopClicked.connect(self.stop)
        p.exportClicked.connect(self.export)
        p.copyClicked.connect(self._copy)
        v.regionEdited.connect(self._region_drawn)
        v.cornersEdited.connect(self._corners_moved)
        v.rulerEdited.connect(self._ruler_moved)
        v.refused.connect(self.tell)
        v.hovered.connect(lambda q: self.where.setText(f"照片坐标 {q.x():.0f}, {q.y():.0f}"))

    def _pane(self, title, view, buttons):
        w = QWidget()
        w.setObjectName("page")
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("bar")
        row = Flow(bar)
        row.setContentsMargins(10, 7, 10, 7)
        name = QLabel(title)
        name.setObjectName("title")
        zoom = QLabel("")
        zoom.setObjectName("dim")
        zoom.setFixedWidth(42)
        view.zoomed.connect(lambda k: zoom.setText(f"{k:.0%}"))
        for b in (name, *buttons, tool("适合窗口", "快捷键 0，或双击", call=view.fit),
                  tool("1:1", "原始大小，快捷键 1", call=lambda: view.look(1.0)), zoom):
            row.addWidget(b)
        v.addWidget(bar)
        v.addWidget(view, 1)
        return w

    def _menus(self):
        def act(menu, text, call, key=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda: call())
            menu.addAction(a)
            return a
        m = self.menuBar().addMenu("文件")
        self.a_open = act(m, "打开照片…", self.choose_photo, "Ctrl+O")
        self.a_project = act(m, "打开工程…", self.choose_project, "Ctrl+Shift+O")
        m.addSeparator()
        self.a_save = act(m, "保存工程", self.save, "Ctrl+S")
        self.a_save_as = act(m, "工程另存为…", self.save_as, "Ctrl+Shift+S")
        self.a_export = act(m, "导出贴图…", self.export, "Ctrl+E")
        m.addSeparator()
        act(m, "退出", self.close, "Ctrl+Q")
        m = self.menuBar().addMenu("处理")
        self.a_go = act(m, "开始处理", self.start, "F5")
        self.a_stop = act(m, "取消", self.stop, "Esc")
        m = self.menuBar().addMenu("帮助")
        act(m, "使用说明", self.help, "F1")
        act(m, "关于", self.about)
        bar = self.addToolBar("常用")
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        for a in (self.a_open, self.a_project):
            bar.addAction(a)
        bar.addSeparator()
        for a in (self.a_save, self.a_export):
            bar.addAction(a)

    def busy(self):
        """正在打开、处理或导出：这时换照片或再开始一次，会把几张照片的东西弄混。"""
        return bool(self.job or self.opening or self.pool.busy("导出"))

    def _enable(self):
        has, done, busy = self.photo is not None, self.result is not None, self.busy()
        for b in self.tools.buttons():
            b.setEnabled(has)
        for b in self.tile_tools:
            b.setEnabled(done)
        self.panel.scroll.setEnabled(has and not self.opening)    # 照片打开后设置会回到默认，这之前改了也白改
        self.panel.go.setEnabled(has and not busy)
        self.panel.go.setText("重新处理" if done else "开始处理")
        self.panel.export.setEnabled(done and not busy)
        for a, on in ((self.a_save, has and not self.opening), (self.a_save_as, has and not self.opening), (self.a_export, done and not busy), (self.a_go, has and not busy),
                      (self.a_stop, self.job), (self.a_open, not busy), (self.a_project, not busy)):
            a.setEnabled(bool(on))
        old = done and self.used != self.panel.settings()
        self.panel.stale.setVisible(bool(old))
        name = self.path.name if self.path else self.photo["路径"].name if has else ""
        self.setWindowTitle(f"{'*' if self.dirty else ''}{name} - 无缝贴图工具" if name else "无缝贴图工具")

    def tell(self, text):
        self.say.setText(text)

    def alarm(self, title, text, more=""):
        b = QMessageBox(QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.NoButton, self)
        b.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
        if more:
            b.setDetailedText(more)
        b.exec()

    def ask(self, title, text, yes, no):
        """问一句，返回是不是点了 yes。"""
        b = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.NoButton, self)
        go = b.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        b.addButton(no, QMessageBox.ButtonRole.RejectRole)
        b.exec()
        return b.clickedButton() is go

    def folder(self, key):
        return self.memory.value(key, str(Path.home()))

    # 打开
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.busy():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        good = [f for f in files if f.lower().endswith((*imageio.READABLE, project.EXT))]
        if files:
            e.acceptProposedAction()
            self.open((good or files)[0])
        if len(files) > 1 and self.opening:
            self.tell(f"一次只能打开一张，正在打开 {Path((good or files)[0]).name} …")

    def open(self, f):
        if Path(f).is_dir():
            self.alarm("请拖照片", "这是一个文件夹。请把里面的照片拖进来，一次一张。\n\n"
                       "想一次处理很多张，把照片放进软件文件夹的“照片放这里”，再双击“批量处理.bat”。")
        elif f.lower().endswith((".heic", ".heif")):
            self.alarm("打不开这种照片", "这是 iPhone 的 HEIC 照片。请先在 Windows“照片”里另存为 JPEG，再打开。\n\n"
                       "也可以在 iPhone 的 设置 → 相机 → 格式 里选“兼容性最佳”，以后拍的就是 JPEG。")
        elif f.lower().endswith(project.EXT):
            self.open_project(f)
        else:
            self.open_photo(f)

    def choose_photo(self):
        f, _ = QFileDialog.getOpenFileName(self, "打开照片", self.folder("photo"), PHOTOS)
        if f:
            self.open_photo(f)

    def choose_project(self):
        f, _ = QFileDialog.getOpenFileName(self, "打开工程", self.folder("project"), PROJECTS)
        if f:
            self.open_project(f)

    def open_photo(self, f, then=None):
        """读照片。then 是读完以后接着做的事，只有打开工程时用，那时已经问过要不要保存。"""
        if self.busy() or not (then or self._may_leave()):
            return
        self.opening = True
        self._enable()
        self.tell(f"正在打开 {Path(f).name} …")
        self.setCursor(Qt.CursorShape.BusyCursor)
        self.pool.start("照片", tasks.open_photo, (f,), lambda d: self._photo_ready(d, then), self._photo_failed)

    def _photo_failed(self, said):
        self.opening = False
        self._enable()
        self.unsetCursor()
        self.tell("")
        self.alarm("打不开这张照片", said)

    def _photo_ready(self, d, then=None):
        self.opening = False
        self.unsetCursor()
        self._drop_result()
        self.photo, self.path, self.check, self.kept, self.dirty = d, None, None, None, False
        self.memory.setValue("photo", str(d["路径"].parent))
        self.photo_view.set_image(d["图"])
        self.panel.source, self.panel.file_dpi = str(d["路径"].parent), d["dpi"]
        self.panel.reset()
        w, h = d["大小"]
        self._pick_tool("看图")
        self._show_area()
        notes = [n for n in d["说明"] if "没有颜色配置" not in n and "JPEG" not in n]
        x0, y0, x1, y1 = d["推荐"]
        share = (x1 - x0) * (y1 - y0) / (w * h)
        if d["起伏分"] > 1.0:
            notes.append("这张照片各处的清晰度、反光或纹理差别较大，已经挑了最合适的一块，仍可能看得出接缝。看得出的话，"
                         "点“画框”换一处平整清楚的地方，或者重拍：正对着拍，光线均匀，对焦清楚")
        elif share < 0.25:
            notes.append(f"只推荐了照片的约 {max(1, round(share * 100))}%，这样接缝不显眼，但平铺后重复得密一些。"
                         "孔、织纹这类规则花纹不用管，处理时会重新取够大的一块；皮革、石材想要更大的一块，请重拍：正对着拍，光线均匀，对焦清楚")
        self.panel.tell_photo(f"{d['路径'].name}\n{w} × {h} 像素，{d['位深']} 位" + (f"，{d['配置']}" if d["配置"] else ""), notes)
        self.tell("照片已打开。虚线框是推荐的区域，直接点“开始处理”就行")
        self._enable()
        if then:
            then()

    def open_project(self, f):
        if self.busy() or not self._may_leave():          # 先问要不要保存再读：要打开的可能就是现在这个工程
            return
        try:
            head, files = project.load(f)
        except (ValueError, OSError) as e:
            return self.alarm("打不开这个工程", tasks.explain(e, True))
        photo, where, moved = project.find_photo(f, head), head["照片"]["位置"], False
        if photo is None and project.is_network(where) and self.ask("照片在网络位置", f"照片记在网络位置：\n{where}\n\n要去读取吗？", "读取", "不读取"):
            photo = project.find_photo(f, head, network=True)
        if photo is None:
            if not self.ask("找不到原来的照片", f"原来的照片不在了：\n{where}", "我来找", "算了"):
                return
            photo, _ = QFileDialog.getOpenFileName(self, "找到原来的照片", self.folder("photo"), PHOTOS)
            if not photo:
                return
            moved = True
        self.open_photo(str(photo), lambda: self._project_ready(Path(f), head, files, moved))

    def _project_ready(self, path, head, files, moved=False):
        """moved：照片是使用者重新找到的，要提醒保存，下次才不用再找。"""
        self.panel.restore(head["设置"], head.get("界面"))
        same = head["照片"].get("SHA256") == self.photo["SHA256"]
        self.path, self.dirty = path, moved
        self.kept = None
        if head.get("贴图校验值"):
            self.kept = (self.panel.settings(), (head["结果"], head["贴图校验值"], files)) if same else (None, None)
        self.memory.setValue("project", str(path.parent))
        v, p = self.photo_view, self.panel
        v.corners, v.ruler = p.corners and [list(c) for c in p.corners], p.ruler
        self._show_area()
        self._enable()
        flat = head["设置"].get("灰卡照片", "")
        if not same:
            self.tell("工程已打开，但照片和保存时不一样，请先核对")
            self.alarm("照片和保存时不一样", f"现在用的是这张：\n{self.photo['路径']}\n\n它的内容和保存工程时不同，可能被修改过，或者是同名的另一张。"
                       "设置已经载入，请核对后再点“开始处理”。")
        elif head.get("贴图校验值"):
            if project.is_network(flat) and not self.ask("灰卡照片在网络位置", f"这个工程用到的灰卡照片记在网络位置：\n{flat}\n\n要去读取吗？", "读取", "不读取"):
                return self.tell("工程已打开，还没有重新计算。可以在“更多设置”里换一张灰卡照片，再点“开始处理”")
            self.check = head, files
            self.start(ask=False)
            self.tell("工程已打开，正在按保存的设置重新计算")
        else:
            self.tell("工程已打开。保存时还没有处理结果，点“开始处理”继续")

    # 区域、四角、长度
    def _pick_tool(self, name, by_hand=False):
        """by_hand：在照片上方点的工具按钮，右侧设置跟着变。"""
        p = self.panel
        if by_hand and name == "四角":
            p.corner_on.setChecked(True)
        elif by_hand and name == "量长度":
            p.scale.setCurrentIndex(2)
        for b in self.tools.buttons():
            b.setChecked(b.property("tool") == name)
        self.photo_view.set_tool(name)

    def _show_area(self):
        """照片上的框跟着右侧“取哪一块”走。"""
        if not self.photo:
            return
        v, p = self.photo_view, self.panel
        i = p.area.currentIndex()
        w, h = self.photo["大小"]
        found = (self.result or {}).get("推荐区域") if self.result and self.used == p.settings() else None
        if not (v._grab and v.tool == "区域"):                            # 正拖着框时不能换掉它
            v.region = tuple(p.region) if i == 1 and p.region else (0, 0, w, h) if i == 2 else tuple(found or self.photo["推荐"])
            v.suggested = i == 0 or (i == 1 and not p.region)             # 还没画之前，先显示推荐的
            if p.corner_on.isChecked() and i != 1:
                v.region = None
        v.use_corners, v.use_ruler = p.corner_on.isChecked(), p.scale.isEnabled() and p.scale.currentIndex() == 2
        v.polygon = self.result["选区轮廓"] if found or (self.result and self.used == p.settings()) else None
        v.update()

    def _region_drawn(self, r):
        self.panel.region = r
        self.panel.area.setCurrentIndex(1)
        self._changed()

    def _corners_moved(self, c):
        self.panel.corners = [list(p) for p in c]
        self._changed()

    def _ruler_moved(self, r):
        self.panel.ruler = r
        self._changed()

    def _changed(self):
        if not self.photo:
            return
        self.dirty = True
        if not self.panel.corner_on.isChecked() and self.photo_view.tool == "四角":
            self._pick_tool("看图")
        self._show_area()
        self._enable()

    # 处理
    def start(self, ask=True):
        if not self.photo or self.busy():
            return
        self.panel.commit()
        lacking = self.panel.missing() if ask else None
        if lacking:
            return self.alarm("还差一步", lacking)
        self._pick_tool("看图")                                     # 处理完多半要拖着看图；处理途中又选了别的工具就随使用者
        self.sending = self.panel.settings()
        try:
            self.job = tasks.Job(self.photo["路径"], self.photo["SHA256"], self.sending, self.room.folder(), self)
        except OSError as e:
            return self.alarm("开始不了", tasks.explain(e, True))
        self.job.progress.connect(self._progress)
        self.job.done.connect(self._computed)
        self.job.failed.connect(self._broken)
        self.job.cancelled.connect(self._stopped)
        self.panel.set_running(True)
        self.tell("正在处理。界面可以照常使用，随时可以取消")
        self._enable()
        self.tile_view.setFocus()                                   # 焦点留在数字框里的话，接着按 1 看原始大小会改掉尺寸

    def stop(self):
        if self.job:
            self.job.cancel()

    def _progress(self, k, step):
        self.panel.bar.setValue(round(k * 100))
        self.panel.bar.setFormat(f"{step}  %p%" if step else "%p%")

    def _over(self):
        self.job.deleteLater()
        self.job = None
        self.panel.set_running(False)
        self._enable()

    def _stopped(self):
        self.check = None
        self._over()
        self.tell("已取消" + ("，上一次的结果还在" if self.result else ""))

    def _broken(self, said, more):
        self.check = None
        self._over()
        self.tell("没有做成")
        self.alarm("没有做成", said.replace("可用区域", "你画的框") if self.sending.get("可用区域") else said, more)

    def _computed(self, folder):
        def failed(said):
            shutil.rmtree(folder, ignore_errors=True)
            self._broken(said, "")
        self.pool.start("结果", tasks.open_result, (folder,), self._result_ready, failed)

    def _result_ready(self, r):
        if self.job.stopping:
            shutil.rmtree(r["文件夹"], ignore_errors=True)
            return self._stopped()
        self._drop_result(keep_view=True)
        self.result, self.used = r, self.sending
        mm = r["记录"]["毫米"]
        self.tile_view.set_result(r["图"], r["原样"], r["接缝"], r["热力"], (mm["宽"], mm["高"]) if mm["宽"] else None)
        self.panel.show_result(r["记录"])
        fresh, said = True, "处理完成。黄框是实际用到的范围。先看“四角交汇”，再看 5×5 有没有格子"
        if self.check:
            head, files = self.check
            fresh, said = project.same_result(head, project.picture(files), np.load(r["文件夹"] / "贴图.npy"))
            self.check = None
        else:
            self.dirty = True
        self._over()
        self._show_area()
        self.tell(said)
        if not fresh:
            self.alarm("结果有变化", said)

    def _drop_result(self, keep_view=False):
        if self.result:
            shutil.rmtree(self.result["文件夹"], ignore_errors=True)
        self.result = self.used = None
        if not keep_view:
            self.tile_view.clear()
            self.panel.hide_result()

    # 看结果
    def _spot(self, which):
        if self.result:
            self.tile_view.spot(self.result["记录"]["测量结果"][which])

    def _show(self, what, on):
        setattr(self.tile_view, what, on)
        self.tile_view.update()

    def _copy(self, text):
        QGuiApplication.clipboard().setText(text)
        self.tell(f"已复制：{text}")

    # 保存和导出
    def save(self):
        if self.path:
            return self._write(self.path)
        return self.save_as()

    def save_as(self):
        if not self.photo or self.opening:
            return False
        start = self.path or Path(self.folder("project" if self.memory.value("project") else "photo")) / (self.photo["路径"].stem + project.EXT)
        f, _ = QFileDialog.getSaveFileName(self, "保存工程", str(start), PROJECTS)
        if not f:
            return False
        return self._write(Path(f if f.lower().endswith(project.EXT) else f + project.EXT))

    def _write(self, path):
        self.panel.commit()
        s, done, more = self.panel.settings(), None, ""
        if self.result and self.used == s:                        # 结果和当前设置对得上才一起存
            try:
                done = self._bundle()
            except (OSError, ValueError, KeyError):
                more = "（临时文件被清理掉了，只存了设置。重新处理一次再保存，就会带上结果）"
        elif self.kept and self.kept[0] == s:                     # 打开工程后还没重新算完：原来存着的结果照旧留着
            done = self.kept[1]
        elif self.result or self.kept:
            more = "（设置改过还没重新处理，只存了设置）"
        try:
            project.save(path, self.photo["路径"], s, self.photo["SHA256"], done, self.panel.draft())
        except OSError as e:
            self.alarm("保存不了", tasks.explain(e, True))
            return False
        self.path, self.dirty = path, False
        self.kept = (s, done) if done else self.kept and (None, None)
        self.memory.setValue("project", str(path.parent))
        self.tell(f"工程已保存：{path}{more}")
        self._enable()
        return True

    def _bundle(self):
        folder = self.result["文件夹"]
        with np.load(folder / "数据.npz") as d:
            arrays = {k: d[k] for k in d.files}
        small = project.thumb(np.load(folder / "贴图.npy", mmap_mode="r"))
        return project.bundle(self.result["记录"], arrays, self.result["贴图校验值"], small)

    def export(self):
        if not self.result or self.busy():
            return
        self.panel.commit()
        if self.used != self.panel.settings():
            b = QMessageBox(QMessageBox.Icon.Question, "设置改过了", "设置改过以后还没有重新处理，现在导出的是上一次的结果。",
                            QMessageBox.StandardButton.NoButton, self)
            again = b.addButton("重新处理", QMessageBox.ButtonRole.AcceptRole)
            old = b.addButton("仍然导出旧的", QMessageBox.ButtonRole.DestructiveRole)
            b.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            b.exec()
            if b.clickedButton() is again:
                return self.start()
            if b.clickedButton() is not old:
                return
        path = Path(self.folder("export")) / f"{self.photo['路径'].stem}_无缝.png"
        while True:
            f, kind = QFileDialog.getSaveFileName(self, "导出贴图", str(path), ";;".join(KINDS))
            if not f:
                return
            ext, bits = KINDS.get(kind, (".png", 16))
            path = Path(f)
            if path.suffix.lower() not in (".png", ".tif", ".tiff"):
                path = path.with_name(path.name + ext)
            if path.resolve() == self.photo["路径"].resolve():
                self.alarm("换个名字", "这是原来的照片，不能盖掉。请换个文件名。")
                continue
            side = tasks.foreign_record(path)
            if not side or self.ask("已经有同名的 JSON", f"贴图旁边要放一个记录尺寸的“{side.name}”，但那里已经有一个，不是这张贴图的记录。\n\n"
                                    "要盖掉它吗？", "盖掉", "不盖，换个名字"):
                break
        self.memory.setValue("export", str(path.parent))
        self.pool.start("导出", tasks.export, (self.result["文件夹"], path, bits), self._exported, self._export_failed)
        self.tell("正在导出 …")
        self._enable()

    def _exported(self, path):
        self._enable()
        self.tell(f"已导出：{path}，旁边的 {path.with_suffix('.json').name} 记着尺寸和参数")

    def _export_failed(self, said):
        self._enable()
        self.tell("没有导出")
        self.alarm("导出不了", said)

    # 其他
    def help(self):
        here = Path(__file__).resolve()
        f = next((p for p in (here.parents[2] / "使用说明.txt", here.parents[1] / "tools" / "windows" / "使用说明.txt") if p.exists()), None)
        if f is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(f))):
            self.alarm("使用说明", "没有找到“使用说明.txt”，它应该在软件文件夹里。")

    def about(self):
        b = QMessageBox(QMessageBox.Icon.NoIcon, "关于", f"无缝贴图工具 {__version__}\n\n"
                        "全部在这台电脑上计算：不联网，不上传，没有使用统计。\n\n"
                        "用到的开源组件：Python、Qt / PySide6（LGPL v3）、OpenCV、NumPy、SciPy、tifffile、Pillow、imagecodecs、Little CMS。\n\n"
                        "Qt 的授权文件在“程序\\许可”，Python 的是“程序\\LICENSE.txt”，其他组件的在“程序\\Lib\\site-packages”里各自的文件夹。", QMessageBox.StandardButton.NoButton, self)
        b.addButton("好", QMessageBox.ButtonRole.AcceptRole)
        b.exec()

    def _may_leave(self):
        """有没保存的改动时先问一句。返回可不可以继续。"""
        self.panel.commit()
        if not self.dirty or not self.photo:
            return True
        b = QMessageBox(QMessageBox.Icon.Question, "要保存工程吗", "设置或结果还没有保存。", QMessageBox.StandardButton.NoButton, self)
        yes = b.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        no = b.addButton("不保存", QMessageBox.ButtonRole.DestructiveRole)
        b.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        b.setDefaultButton(yes)
        b.exec()
        return bool(self.save()) if b.clickedButton() is yes else b.clickedButton() is no

    def closeEvent(self, e):
        e.ignore()                                                # 保存出错时窗口要留着，等确定能关了再答应
        if not self._may_leave():
            return
        self.hide()
        if self.pool.busy("导出"):                                # 等导出的文件写完；没写成也要说一声
            self.pool.finish()
            QGuiApplication.processEvents()
        if self.job:
            self.job.blockSignals(True)
            self.job.cancel()
            self.job.process.waitForFinished(3000)
        self.pool.finish(forget=True)
        self.room.close()
        e.accept()
