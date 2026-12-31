"""右侧的设置面板。所有设置都换成和“样张清单.csv”同名的一组文字，命令行和界面走同一套检查。"""
from __future__ import annotations

import math
import re
import unicodedata

from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

AREAS = ("自动推荐", "自己画框", "整张照片")
SCALES = ("不标定", "扫描分辨率", "量一段长度", "最近的孔距")
ROUTES = (("自动判断", "自动"), ("规则：织物、碳纤维、冲孔板", "规则"), ("混合：打孔皮革、砖墙", "混合"), ("随机：皮革、麂皮、石材、木纹", "随机"))

FLAT_TIP = "同样的灯光、机位和曝光下，拍一张铺满画面的灰卡或白纸，用它校正光线最准"


def _numbers(values):
    return ",".join(f"{v:g}" if abs(v) < 1e5 else str(round(v)) for v in (round(float(v), 1) for v in values))


def breakable(name):
    """文件名里没有空格时不会换行，会把面板撑宽。在 _ 和 . 后面放看不见的换行点。"""
    return re.sub(r"([_.])", "\\1\u200b", name)


def label(text, name=None, wrap=True):
    w = QLabel(text)
    w.setWordWrap(wrap)
    w.setMinimumWidth(1)
    if name:
        w.setObjectName(name)
    return w


class Number(QDoubleSpinBox):
    """数字框。提示文字和单位也占着框里的位置，所以点一下先全选，直接打字就会换成新数字。"""

    def __init__(self):
        super().__init__()
        plain = QLocale.c()                             # 小数点固定是“.”，不认千位分隔符
        plain.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator | QLocale.NumberOption.RejectGroupSeparator)
        self.setLocale(plain)
        self._selected = False
        self.lineEdit().installEventFilter(self)

    def _settled(self):
        """框里是已经算数的数字或提示文字，不是正输入到一半。"""
        return self.text() in (self.specialValueText(), self.textFromValue(self.value()) + self.suffix())

    def _plain(self, text):
        """中文输入法打出的全角数字和句号，换成普通数字和小数点。逗号后面正好三位的是千位分隔，否则也当小数点。"""
        if text == self.specialValueText():
            return text
        text = unicodedata.normalize("NFKC", text).replace("。", ".")
        return re.sub(r",(?=\d{3}(?!\d))", "", text).replace(",", ".")

    def validate(self, text, pos):
        return super().validate(self._plain(text), pos)[0], text, pos

    def valueFromText(self, text):
        return super().valueFromText(self._plain(text))

    def eventFilter(self, o, e):
        if e.type() == QEvent.Type.MouseButtonPress:
            self._selected = self.lineEdit().hasSelectedText()
        elif e.type() == QEvent.Type.MouseButtonRelease and not self._selected and self._settled() and not self.lineEdit().hasSelectedText():
            QTimer.singleShot(0, self.selectAll)        # 已经全选时再点一下，是想把光标放进去改其中一位
        return super().eventFilter(o, e)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        QTimer.singleShot(0, self.selectAll)

    def keyPressEvent(self, e):
        digit = self._plain(e.text()) in tuple("0123456789.")
        if digit and self.text() == self.specialValueText():
            self.selectAll()
        before, whole = self.text(), self._settled() and not self.lineEdit().hasSelectedText()
        super().keyPressEvent(e)
        if digit and whole and self.text() == before:   # 光标停在单位后面之类的地方，字打不进去：当作要换一个数字
            self.selectAll()
            super().keyPressEvent(e)

    def wheelEvent(self, e):                           # 滚动面板时不误改数字
        e.ignore()


def spin(high, unit, hint, decimals=2):
    """数字框。开始时是空的，显示 hint：尺寸填错比没填更糟，所以不给默认值。"""
    w = Number()
    w.setRange(0, high)
    w.setDecimals(decimals)
    w.setSpecialValueText(hint)
    w.setSuffix(f" {unit}" if unit else "")
    w.setKeyboardTracking(False)
    w.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    return w


class AutoSlider(QWidget):
    """带“自动”勾选的滑块。勾着自动时返回 None。"""

    changed = Signal()

    def __init__(self, name, low, high, start, tip):
        super().__init__()
        self.setToolTip(tip)
        self.auto = QCheckBox("自动")
        self.auto.setChecked(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setValue(start)
        self.slider.setEnabled(False)
        self.slider.setAccessibleName(name)
        self.slider.wheelEvent = lambda e: e.ignore()
        self.value = QLabel("")
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight)
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(4)
        g.addWidget(QLabel(name), 0, 0)
        g.addWidget(self.value, 0, 1)
        g.addWidget(self.slider, 1, 0)
        g.addWidget(self.auto, 1, 1)
        g.setColumnStretch(0, 1)
        self.auto.toggled.connect(self._show)
        self.slider.valueChanged.connect(self._show)

    def _show(self, *_):
        self.slider.setEnabled(not self.auto.isChecked())
        self.value.setText("" if self.auto.isChecked() else f"{self.slider.value()}%")
        self.changed.emit()

    def get(self):
        return None if self.auto.isChecked() else self.slider.value() / 100

    def set(self, v):
        self.auto.setChecked(v is None)
        if v is not None:
            self.slider.setValue(round(float(v) * 100))


class Panel(QWidget):
    changed = Signal()
    toolWanted = Signal(str)
    goClicked = Signal()
    stopClicked = Signal()
    exportClicked = Signal()
    copyClicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setFixedWidth(348)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.scroll, 1)
        page = QWidget()
        page.setObjectName("panel")
        self.box = QVBoxLayout(page)
        self.box.setContentsMargins(18, 14, 18, 18)
        self.box.setSpacing(9)
        self.scroll.setWidget(page)
        self.region = self.corners = self.ruler = None
        self.source = ""
        self._quiet = False
        self._photo()
        self._area()
        self._scale()
        self._method()
        self._result()
        self.box.addStretch(1)
        outer.addWidget(self._run())
        for w in self.findChildren(QComboBox):          # 滚动面板时，鼠标碰到下拉框不能改掉选项
            w.wheelEvent = lambda e: e.ignore()
        self._sync()

    # 各段控件
    def _section(self, title):
        if self.box.count():
            line = QFrame()
            line.setObjectName("rule")
            self.box.addSpacing(5)
            self.box.addWidget(line)
            self.box.addSpacing(3)
        self.box.addWidget(label(title, "title"))

    def _photo(self):
        self._section("照片")
        self.about = label("还没有打开照片", "dim")
        self.box.addWidget(self.about)
        self.notes = label("", "warn")
        self.notes.hide()
        self.box.addWidget(self.notes)
        self.scan = QButtonGroup(self)
        row = QHBoxLayout()
        for i, (t, tip) in enumerate((("相机、手机拍的", "默认调匀光线、校正偏色"), ("平板扫描的", "光线本来就均匀，天然的深浅尽量原样保留"))):
            b = QRadioButton(t)
            b.setToolTip(tip)
            self.scan.addButton(b, i)
            row.addWidget(b)
        self.scan.button(0).setChecked(True)
        self.file_dpi = None                             # 文件里写的分辨率，选“平板扫描的”时直接用上
        self.scan.idToggled.connect(self._scan_changed)
        self.box.addLayout(row)

    def _area(self):
        self._section("取哪一块")
        self.area = QComboBox()
        self.area.addItems(AREAS)
        self.area.setAccessibleName("取哪一块")
        self.area.currentIndexChanged.connect(self._area_changed)
        self.box.addWidget(self.area)
        self.area_say = label("", "dim")
        self.box.addWidget(self.area_say)
        self.corner_on = QCheckBox("照片拍歪了，用四个角摆正")
        self.corner_on.setToolTip("在照片上把四个点拖到一个长方形的四个角上，再填它的宽和高")
        self.corner_on.toggled.connect(self._corner_changed)
        self.box.addWidget(self.corner_on)
        self.corner_box = QWidget()
        g = QGridLayout(self.corner_box)
        g.setContentsMargins(22, 0, 0, 0)
        self.cw, self.ch = spin(100000, "", "填宽"), spin(100000, "", "填高")
        self.unit = QComboBox()
        self.unit.addItems(["毫米", "只知道比例"])
        for i, (t, w) in enumerate((("宽", self.cw), ("高", self.ch), ("单位", self.unit))):
            g.addWidget(QLabel(t), 0, i)
            g.addWidget(w, 1, i)
            g.setColumnStretch(i, 1)
        for w in (self.cw, self.ch):
            w.setMinimumWidth(70)
            w.valueChanged.connect(self._touch)
        self.unit.currentIndexChanged.connect(self._touch)
        self.box.addWidget(self.corner_box)

    def _scale(self):
        self._section("真实尺寸")
        self.scale = QComboBox()
        self.scale.addItems(SCALES)
        self.scale.setAccessibleName("尺寸怎么来")
        self.scale.currentIndexChanged.connect(self._scale_changed)
        self.box.addWidget(self.scale)
        self.dpi = spin(12800, "dpi", "填扫描时选的分辨率，例如 1200", 0)
        self.length = spin(100000, "mm", "填这段的真实长度（毫米）")
        self.pitch = spin(10000, "mm", "填孔中心的距离（毫米）", 3)
        for w in (self.dpi, self.length, self.pitch):
            w.valueChanged.connect(self._touch)
            self.box.addWidget(w)
        self.scale_say = label("", "dim")
        self.box.addWidget(self.scale_say)

    def _method(self):
        self._section("怎么处理")
        self.route = QComboBox()
        for text, key in ROUTES:
            self.route.addItem(text, key)
        self.route.setAccessibleName("处理路线")
        self.route.currentIndexChanged.connect(self._touch)
        self.box.addWidget(self.route)
        self.light = AutoSlider("匀光强度", 0, 150, 100, "把照片里一边亮一边暗的光线调匀。0 是不调，100% 是全部调匀")
        self.tint = AutoSlider("偏色校正", 0, 100, 100, "去掉一块偏黄、一块偏灰。会同时压平材质天然的大块色差，想保留就调低")
        for w in (self.light, self.tint):
            w.changed.connect(self._touch)
            self.box.addWidget(w)
        self.more = QCheckBox("更多设置")
        self.box.addWidget(self.more)
        self.more_box = QWidget()
        v = QVBoxLayout(self.more_box)
        v.setContentsMargins(0, 0, 0, 0)
        self.reach = AutoSlider("匀光范围", 5, 60, 25, "多大范围的明暗算作光线不匀。越小调得越细，太小会把材质本身的深浅也抹平")
        self.reach.changed.connect(self._touch)
        v.addWidget(self.reach)
        row = QHBoxLayout()
        self.flat = ""
        self.flat_pick = QPushButton("选灰卡照片…")
        self.flat_clear = QPushButton("不用")
        self.flat_pick.clicked.connect(self._pick_flat)
        self.flat_clear.clicked.connect(lambda: self._set_flat(""))
        row.addWidget(self.flat_pick, 1)
        row.addWidget(self.flat_clear)
        v.addLayout(row)
        self.more_box.hide()
        self.more.toggled.connect(self.more_box.setVisible)
        self.box.addWidget(self.more_box)

    def _run(self):
        """开始、进度、取消：固定在最下面，不跟着滚动。"""
        foot = QWidget()
        foot.setObjectName("foot")
        v = QVBoxLayout(foot)
        v.setContentsMargins(18, 10, 18, 14)
        v.setSpacing(8)
        self.go = QPushButton("开始处理")
        self.go.setObjectName("go")
        self.go.setToolTip("快捷键 F5")
        self.go.setEnabled(False)
        self.go.clicked.connect(self.goClicked)
        self.stop = QPushButton("取消")
        self.stop.setObjectName("stop")
        self.stop.clicked.connect(self.stopClicked)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        for w in (self.go, self.bar, self.stop):
            v.addWidget(w)
        self.stop.hide()
        self.bar.hide()
        return foot

    def _result(self):
        self.out = QWidget()
        v = QVBoxLayout(self.out)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(9)
        line = QFrame()
        line.setObjectName("rule")
        v.addWidget(line)
        v.addWidget(label("结果", "title"))
        self.stale = label("设置改过了，下面还是上一次的结果。点“重新处理”更新。", "stale")
        v.addWidget(self.stale)
        self.size_say = label("", "dim")
        v.addWidget(self.size_say)
        self.mm = label("", "big")
        self.mm.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.mm)
        self.mm_say = label("", "dim")
        v.addWidget(self.mm_say)
        self.copy = QPushButton("复制尺寸")
        self.copy.clicked.connect(lambda: self.copyClicked.emit(self.mm.text()))
        v.addWidget(self.copy)
        self.warns = QVBoxLayout()
        self.warns.setSpacing(7)
        v.addLayout(self.warns)
        self.export = QPushButton("导出贴图…")
        self.export.setToolTip("快捷键 Ctrl+E")
        self.export.clicked.connect(self.exportClicked)
        v.addWidget(self.export)
        self.box.addWidget(self.out)
        self.out.hide()

    # 联动
    def _touch(self, *_):
        if not self._quiet:
            self._sync()
            self.changed.emit()

    def _scan_changed(self, i, on):
        if not on or self._quiet:
            return
        by_dpi, self._quiet = SCALES.index("扫描分辨率"), True
        if i == 1 and self.scale.currentIndex() == 0 and (self.file_dpi or 0) >= 150:
            self.dpi.setValue(self.file_dpi)
            self.scale.setCurrentIndex(by_dpi)
        elif i == 0 and self.scale.currentIndex() == by_dpi:   # 相机照片里写的 dpi 没有意义，留着会算出假的毫米数
            self.dpi.setValue(0)
            self.scale.setCurrentIndex(0)
        self._quiet = False
        self._touch()

    def _area_changed(self, i):
        if not self._quiet and AREAS[i] == "自己画框":
            self.toolWanted.emit("区域")
        self._touch()

    def _corner_changed(self, on):
        if not self._quiet:
            self.toolWanted.emit("四角" if on else "看图")
        self._touch()

    def _scale_changed(self, i):
        if not self._quiet:
            self.toolWanted.emit("量长度" if SCALES[i] == "量一段长度" else "看图")
        self._touch()

    def _pick_flat(self):
        f, _ = QFileDialog.getOpenFileName(self, "选灰卡照片", self.source, "图片 (*.png *.tif *.tiff *.jpg *.jpeg)")
        if f:
            self._set_flat(f)

    def _set_flat(self, f):
        self.flat = f
        self._touch()

    def _sync(self):
        """显示和隐藏跟当前选择有关的控件，写上说明。"""
        by_corner = self.corner_on.isChecked() and self.unit.currentIndex() == 0
        self.corner_box.setVisible(self.corner_on.isChecked())
        self.scale.setEnabled(not by_corner)
        kind = SCALES[self.scale.currentIndex()]
        self.dpi.setVisible(not by_corner and kind == "扫描分辨率")
        self.length.setVisible(not by_corner and kind == "量一段长度")
        self.pitch.setVisible(not by_corner and kind == "最近的孔距")
        self.scale_say.setText("按上面四个角的宽和高计算" if by_corner else {
            "不标定": "不知道尺寸也能做，只是在 VRED 里要自己试大小",
            "扫描分辨率": "扫描时选的分辨率。只适合平板扫描仪",
            "量一段长度": "在照片上沿着尺子或已知的边拖一条线，再填真实长度。两端可以再细调",
            "最近的孔距": "量离得最近的两个孔的中心距离。错行排列时，最近的常常是斜着的两个。大小孔交替的，量到下一个一样大的孔"}[kind])
        area = AREAS[self.area.currentIndex()]
        self.area_say.setText("取四个角围成的范围" if self.corner_on.isChecked() and area != "自己画框" else {
            "自动推荐": "程序挑了一块接起来最不显眼的，照片上的虚线框就是。规则花纹会再放大到够重复",
            "自己画框": "只取你画的框和四个角重叠的部分。想用四个角围成的整块，请改成“自动推荐”" if self.corner_on.isChecked()
            else "在照片上拖出一个框，拖边和角可以调整。避开反光、阴影和虚焦的地方",
            "整张照片": "在整张照片里取尽量大的一块。只适合从头到尾都均匀的照片"}[area])
        name = self.flat.replace("\\", "/").rsplit("/", 1)[-1]
        self.flat_pick.setText(self.flat_pick.fontMetrics().elidedText(f"灰卡：{name}", Qt.TextElideMode.ElideMiddle, 200) if name else "选灰卡照片…")
        self.flat_pick.setToolTip(f"{self.flat}\n\n{FLAT_TIP}" if name else FLAT_TIP)
        self.flat_clear.setVisible(bool(name))

    # 设置的存取
    def commit(self):
        """把还在输入、没按回车的数字也算进来。开始处理、保存、导出之前都要先调用。"""
        for w in (self.cw, self.ch, self.dpi, self.length, self.pitch):
            w.interpretText()

    def draft(self):
        """界面上填了一半的内容（例如四个角摆好了但没填宽高）。只用来在重开工程时放回去，不参与计算。"""
        return {"取哪一块": self.area.currentIndex(), "画的框": self.region and list(self.region), "四角摆正": self.corner_on.isChecked(),
                "四个角": self.corners, "宽": self.cw.value(), "高": self.ch.value(), "单位": self.unit.currentIndex(),
                "尺寸怎么来": self.scale.currentIndex(), "量的线": self.ruler and list(self.ruler), "dpi": self.dpi.value(),
                "长度": self.length.value(), "孔距": self.pitch.value()}

    def _restore_draft(self, d):
        points = lambda v, n: v is None or len(v) == n and all(math.isfinite(float(x)) for x in v)
        try:
            corners = d["四个角"]
            if not (points(d["画的框"], 4) and points(d["量的线"], 4) and points(corners and sum(corners, []), 8)):
                return
            numbers = [float(d[k]) for k in ("宽", "高", "dpi", "长度", "孔距")]
            if not all(map(math.isfinite, numbers)):
                return
            choices = [int(d[k]) for k in ("取哪一块", "单位", "尺寸怎么来")]
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        self.region = d["画的框"] and tuple(d["画的框"])
        self.corners, self.ruler = corners, d["量的线"] and tuple(d["量的线"])
        self.corner_on.setChecked(bool(d["四角摆正"]))
        for w, v in zip((self.cw, self.ch, self.dpi, self.length, self.pitch), numbers):
            w.setValue(v)
        for w, v in zip((self.area, self.unit, self.scale), choices):
            if 0 <= v < w.count():
                w.setCurrentIndex(v)

    def settings(self):
        s = {"采集方式": "扫描" if self.scan.checkedId() else "照片", "路线": self.route.currentData()}
        area = AREAS[self.area.currentIndex()]
        if area == "自己画框" and self.region:
            s["可用区域"] = _numbers(self.region)
        elif area == "整张照片":
            s["可用区域"] = "整张"
        by_corner = False
        if self.corner_on.isChecked() and self.corners and self.cw.value() and self.ch.value():
            s["四角"] = _numbers(v for p in self.corners for v in p)
            by_corner = self.unit.currentIndex() == 0
            s["四角宽高毫米" if by_corner else "四角宽高比"] = f"{self.cw.value():g},{self.ch.value():g}"
        kind = SCALES[self.scale.currentIndex()]
        if not by_corner:
            if kind == "扫描分辨率" and self.dpi.value():
                s["每毫米像素"] = f"{self.dpi.value() / 25.4:.6g}"
                s["标定来源"] = f"扫描分辨率 {self.dpi.value():g} dpi"
            elif kind == "量一段长度" and self.ruler and self.length.value():
                s["量长度"], s["量长度毫米"] = _numbers(self.ruler), f"{self.length.value():g}"
            elif kind == "最近的孔距" and self.pitch.value():
                s["最短孔距毫米"] = f"{self.pitch.value():g}"
        for key, w in (("光照强度", self.light), ("偏色校正", self.tint), ("光照范围", self.reach)):
            if w.get() is not None:
                s[key] = f"{w.get():g}"
        if self.flat:
            s["灰卡照片"] = self.flat
        return s

    def missing(self):
        """还差什么没填。尺寸没填好就开始，会得到错的毫米数，所以要先拦住。"""
        by_corner = self.corner_on.isChecked() and self.unit.currentIndex() == 0
        kind = SCALES[self.scale.currentIndex()]
        checks = [(self.corner_on.isChecked() and not self.corners, "已经勾选“用四个角摆正”，但四个点还没有动过。请把它们拖到长方形的四个角上，或者取消勾选。"),
                  (self.corner_on.isChecked() and not (self.cw.value() and self.ch.value()), "请填写四个角围成的长方形的宽和高。")]
        if not by_corner:
            checks += [(kind == "扫描分辨率" and not self.dpi.value(), "请填写扫描时选的分辨率（dpi），或者改成“不标定”。"),
                       (kind == "量一段长度" and not self.ruler, "请先在照片上沿着已知长度拖一条线，或者改成“不标定”。"),
                       (kind == "量一段长度" and not self.length.value(), "请填写照片上那条线的真实长度，或者改成“不标定”。"),
                       (kind == "最近的孔距" and not self.pitch.value(), "请填写最近两个孔的中心距离，或者改成“不标定”。")]
        return next((say for bad, say in checks if bad), None)

    def restore(self, s, draft=None):
        """把工程里的设置放回各个控件。draft 是填了一半的内容。"""
        self._quiet = True
        try:
            nums = lambda k: [float(v) for v in s[k].split(",")] if s.get(k) else None
            self.scan.button(1 if "扫描" in s.get("采集方式", "") else 0).setChecked(True)
            self.route.setCurrentIndex(max(0, self.route.findData(s.get("路线", "自动"))))
            area = s.get("可用区域", "")
            self.region = tuple(nums("可用区域")) if area and area != "整张" else None
            self.area.setCurrentIndex(2 if area == "整张" else 1 if area else 0)
            v = nums("四角")
            self.corners = [v[i:i + 2] for i in range(0, 8, 2)] if v else None
            self.corner_on.setChecked(bool(v))
            size = nums("四角宽高毫米") or nums("四角宽高比")
            self.cw.setValue(size[0] if size else 0)
            self.ch.setValue(size[1] if size else 0)
            self.unit.setCurrentIndex(1 if s.get("四角宽高比") else 0)
            self.ruler = tuple(nums("量长度")) if s.get("量长度") else None
            kind = "扫描分辨率" if s.get("每毫米像素") else "量一段长度" if self.ruler else "最近的孔距" if s.get("最短孔距毫米") else "不标定"
            self.scale.setCurrentIndex(SCALES.index(kind))
            for key, w, k in (("每毫米像素", self.dpi, 25.4), ("量长度毫米", self.length, 1), ("最短孔距毫米", self.pitch, 1)):
                w.setValue(float(s.get(key) or 0) * k)
            for key, w in (("光照强度", self.light), ("偏色校正", self.tint), ("光照范围", self.reach)):
                w.set(float(s[key]) if s.get(key) else None)
            self.flat = s.get("灰卡照片", "")
            self.more.setChecked(bool(s.get("光照范围") or self.flat))
            if draft:
                self._restore_draft(draft)
        finally:
            self._quiet = False
        self._sync()

    def reset(self):
        """新照片：回到默认设置。"""
        self.restore({})

    def tell_photo(self, about, notes):
        """照片的基本情况，和需要注意的地方。"""
        self.about.setText(breakable(about))
        self.about.setToolTip(about)
        self.notes.setText("\n".join(notes))
        self.notes.setVisible(bool(notes))

    # 结果
    def show_result(self, record):
        px, mm = record["像素"], record["毫米"]
        self.size_say.setText(f"{record['路线']}路线，{px['宽']} × {px['高']} 像素，"
                              f"用时 {record.get('性能', {}).get('自动处理总耗时秒', 0):.0f} 秒")
        known = mm["宽"] is not None
        self.mm.setText(f"{mm['宽']:.2f} × {mm['高']:.2f} mm" if known else "没有标定")
        self.mm_say.setText("在 VRED 的“纹理大小”里填这两个数" if known else "在“真实尺寸”里选一种办法，就能算出毫米数")
        self.copy.setVisible(known)
        while self.warns.count():
            self.warns.takeAt(0).widget().deleteLater()
        for w in record["提醒"]:
            if "JPEG" not in w and "没有颜色配置" not in w:
                self.warns.addWidget(label(w.replace("填的可用区域", "画的框"), "warn"))
        self.out.show()
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(self.out.y() - 6))

    def hide_result(self):
        self.out.hide()

    def set_running(self, on):
        self.go.setVisible(not on)
        self.bar.setVisible(on)
        self.stop.setVisible(on)
        self.bar.setValue(0)
        self.bar.setFormat("准备中")
