"""两个画布：左边看原图、画区域、点四角、量长度；右边看贴图无限平铺。

两边都只画窗口里看得见的部分：图片存成几级缩小图，缩得越小用越小的一级，不拼大图。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform)
from PySide6.QtWidgets import QSizePolicy, QWidget

BACK = QColor(58, 58, 58)              # 中性灰底，免得影响看颜色
MARK = QColor(64, 200, 224)
WARN = QColor(255, 96, 80)
GRAB = 9                               # 控制点的抓取半径（屏幕像素）
LEAST = 200                            # 区域最小边长（照片像素）


class Pyramid:
    """一张图和它的各级缩小图。a 是 H×W×3 的 8 位 RGB。"""

    def __init__(self, a, least=48):
        self.h, self.w = a.shape[:2]
        self.levels = [self._image(a)]
        while max(a.shape[:2]) > 2 * least and min(a.shape[:2]) > 8:
            a = cv2.resize(a, (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2)), interpolation=cv2.INTER_AREA)
            self.levels.append(self._image(a))

    @staticmethod
    def _image(a):
        a = np.ascontiguousarray(a)
        # 转成 32 位：Qt 画 32 位图最快；copy 之后不再依赖 numpy 的内存
        return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_RGB888) \
            .convertToFormat(QImage.Format.Format_RGB32)

    def pick(self, scale):
        """scale 是每个原始像素占几个屏幕像素。选刚好不小于屏幕大小的那一级。"""
        n = 0
        while n + 1 < len(self.levels) and scale * 2 ** (n + 1) <= 1.0:
            n += 1
        return self.levels[n]


class Canvas(QWidget):
    """能缩放和拖动的画布。scale 是每个图片像素占几个屏幕物理像素，1 就是原始大小。"""

    zoomed = Signal(float)
    hovered = Signal(object)

    def __init__(self, hint, parent=None):
        super().__init__(parent)
        self.hint = hint
        self.scale, self.centre = 1.0, QPointF(0, 0)        # centre：画布中心对着图片的哪个位置
        self.fitting = True                                 # 窗口大小变化时跟着缩放
        self._pan = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)      # 滚轮放大以后，马上就能按 0 和 1
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(280, 120)

    def sizeHint(self):
        return QSize(720, 640)

    # 坐标换算：画布用逻辑像素，图片用原始像素
    def k(self):
        return self.scale / self.devicePixelRatioF()

    def to_image(self, p):
        k = self.k()
        return QPointF(self.centre.x() + (p.x() - self.width() / 2) / k, self.centre.y() + (p.y() - self.height() / 2) / k)

    def to_screen(self, p):
        k = self.k()
        return QPointF((p.x() - self.centre.x()) * k + self.width() / 2, (p.y() - self.centre.y()) * k + self.height() / 2)

    def extent(self):
        """“适合窗口”时要看全的范围（图片像素），没有图片时返回 None。"""
        return None

    def fit(self):
        r = self.extent()
        if r is None:
            return
        self.fitting = True
        m = 20
        d = self.devicePixelRatioF()
        self.scale = max(1e-3, min((self.width() - m) / r.width(), (self.height() - m) / r.height()) * d)
        self.centre = r.center()
        self._changed()

    def look(self, scale, centre=None):
        self.fitting = False
        self.scale = float(np.clip(scale, 0.005, 32))
        if centre is not None:
            self.centre = QPointF(centre)
        self._changed()

    def _changed(self):
        self.zoomed.emit(self.scale)
        self.update()

    def zoom_at(self, factor, pos):
        before = self.to_image(pos)
        self.fitting = False
        self.scale = float(np.clip(self.scale * factor, 0.005, 32))
        now = self.to_image(pos)
        self.centre += before - now
        self._changed()

    def resizeEvent(self, e):
        if self.fitting:
            self.fit()

    def event(self, e):
        if e.type() == QEvent.Type.DevicePixelRatioChange and self.fitting:         # 拖到缩放比例不同的另一台显示器
            self.fit()
        return super().event(e)

    def wheelEvent(self, e):
        if self.extent() is not None:
            self.zoom_at(1.2 ** (e.angleDelta().y() / 120), e.position())

    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton) and self.extent() is not None:
            self._pan = e.position(), QPointF(self.centre)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._pan and not e.buttons():                   # 拖动时弹出了提示窗，松手没收到
            self._pan = None
            self.unsetCursor()
        if self._pan:
            start, centre = self._pan
            self.centre = centre - (e.position() - start) / self.k()
            self.fitting = False
            self.update()
        elif self.extent() is not None:
            self.hovered.emit(self.to_image(e.position()))

    def mouseReleaseEvent(self, e):
        self._pan = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def keyPressEvent(self, e):
        mid = QPointF(self.width() / 2, self.height() / 2)
        if e.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_at(1.25, mid)
        elif e.key() == Qt.Key.Key_Minus:
            self.zoom_at(0.8, mid)
        elif e.key() == Qt.Key.Key_0:
            self.fit()
        elif e.key() == Qt.Key.Key_1:
            self.look(1.0)
        else:
            super().keyPressEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), BACK)
        if self.extent() is None:
            p.setPen(QColor(190, 190, 190))
            p.drawText(self.rect().adjusted(24, 24, -24, -24), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.hint)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 3)
        self.draw(p)

    def draw(self, p):
        raise NotImplementedError


def _dot(p, c, hot=False):
    p.setPen(QPen(QColor(0, 0, 0, 200), 3))
    p.setBrush(QColor(255, 255, 255) if hot else MARK)
    p.drawEllipse(c, 5.5, 5.5)
    p.setPen(QPen(QColor(255, 255, 255), 1.2))
    p.drawEllipse(c, 5.5, 5.5)


def _stroke(p, path, colour=MARK, width=1.8, style=Qt.PenStyle.SolidLine):
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 170), width + 2.2))
    p.drawPath(path)
    p.setPen(QPen(colour, width, style))
    p.drawPath(path)


class PhotoView(Canvas):
    """原图。tool 决定鼠标在做什么：看图、画区域、点四角、量长度。"""

    regionEdited = Signal(tuple)
    cornersEdited = Signal(list)
    rulerEdited = Signal(tuple)
    refused = Signal(str)

    def __init__(self, parent=None):
        super().__init__("把材质照片拖到这里，或点左上角“打开照片”\n\n支持 PNG、TIFF、JPEG", parent)
        self.image = None
        self.tool = "看图"
        self.region = None                 # (x0, y0, x1, y1)
        self.suggested = False             # 区域是程序推荐的，还是自己画的
        self.corners = None                # 四个 [x, y]
        self.ruler = None                  # (x0, y0, x1, y1)
        self.polygon = None                # 贴图实际取自哪里
        self.use_corners = self.use_ruler = False           # 右侧还开着这两项吗；关掉了就不在照片上画
        self._grab = None
        self._mouse = None

    def set_image(self, pyramid):
        self.image, self.region, self.corners, self.ruler, self.polygon = pyramid, None, None, None, None
        self.fit()

    def extent(self):
        return QRectF(0, 0, self.image.w, self.image.h) if self.image else None

    def set_tool(self, tool):
        if self._grab and tool != self.tool:                  # 拖到一半换了工具：当作没拖过
            self._undo()
        self.tool = tool
        w, h = (self.image.w, self.image.h) if self.image else (0, 0)
        if w and tool == "四角" and not self.corners:
            self.corners = [[w * a, h * b] for a, b in ((.15, .15), (.85, .15), (.85, .85), (.15, .85))]
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _undo(self):
        """放弃正在进行的拖动，恢复原样。"""
        old, self._grab = self._grab[2], None
        if self.tool == "四角":
            self.corners = old
        elif self.tool == "量长度":
            self.ruler = old
        else:
            self.region, self.suggested = old

    # 控制点
    def _handles(self):
        if self.tool == "区域" and self.region:
            x0, y0, x1, y1 = self.region
            xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
            return {"lt": (x0, y0), "t": (xm, y0), "rt": (x1, y0), "r": (x1, ym), "rb": (x1, y1), "b": (xm, y1),
                    "lb": (x0, y1), "l": (x0, ym)}
        if self.tool == "四角" and self.corners:
            return dict(enumerate(map(tuple, self.corners)))
        if self.tool == "量长度" and self.ruler:
            return {0: self.ruler[:2], 1: self.ruler[2:]}
        return {}

    def _hit(self, pos):
        best = None
        for k, (x, y) in self._handles().items():
            d = self.to_screen(QPointF(x, y)) - pos
            r = math.hypot(d.x(), d.y())
            if r < GRAB + 3 and (best is None or r < best[0]):
                best = r, k
        if best:
            return best[1]
        if self.tool == "区域" and self.region and not self.suggested:
            q, (x0, y0, x1, y1) = self.to_image(pos), self.region
            room = max(1 - (x1 - x0) / self.image.w, 1 - (y1 - y0) / self.image.h) > 0.05        # 占满照片的框没法移动
            if room and x0 < q.x() < x1 and y0 < q.y() < y1:
                return "move"
        return None

    def _small(self):
        return bool(self._grab and self.region) and (self.region[2] - self.region[0] < LEAST or self.region[3] - self.region[1] < LEAST)

    def _clip(self, q):
        return float(np.clip(q.x(), 0, self.image.w)), float(np.clip(q.y(), 0, self.image.h))

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton or not self.image or self.tool == "看图":
            return super().mousePressEvent(e)
        self.setFocus()
        k = self._hit(e.position())
        x, y = self._clip(self.to_image(e.position()))
        if k is None and self.tool == "区域":
            k = "new"
        old = {"量长度": self.ruler, "四角": self.corners and [list(c) for c in self.corners]}.get(self.tool, (self.region, self.suggested))
        if k is None and self.tool == "量长度":              # 没点在两端上：从这里重新拉一条
            k, self.ruler = 1, (x, y, x, y)
        if k is None:
            return super().mousePressEvent(e)
        self._grab = k, (x, y), old
        self._mouse = e.position()
        self.update()

    def mouseMoveEvent(self, e):
        self._mouse = e.position()
        if self._grab and not e.buttons() & Qt.MouseButton.LeftButton:      # 拖动时弹出了提示窗，松手没收到
            self._undo()
            self.update()
        if not self._grab:
            if self.image and self.tool != "看图" and not self._pan:
                k = self._hit(e.position())
                self.setCursor({None: Qt.CursorShape.CrossCursor if self.tool != "四角" else Qt.CursorShape.ArrowCursor,
                                "move": Qt.CursorShape.SizeAllCursor}.get(k, Qt.CursorShape.PointingHandCursor))
            return super().mouseMoveEvent(e)
        k, (sx, sy), old = self._grab
        x, y = self._clip(self.to_image(e.position()))
        if self.tool == "四角":
            self.corners[k] = [x, y]
        elif self.tool == "量长度":
            r = list(self.ruler)
            r[2 * k:2 * k + 2] = x, y
            self.ruler = tuple(r)
        else:
            self.region = self._drag_region(k, (sx, sy), (x, y), old[0])
            self.suggested = False
        self.update()

    def _drag_region(self, k, start, now, old):
        W, H = self.image.w, self.image.h
        if k == "new":
            (x0, x1), (y0, y1) = sorted((start[0], now[0])), sorted((start[1], now[1]))
        elif k == "move":
            w, h = old[2] - old[0], old[3] - old[1]
            x0 = float(np.clip(old[0] + now[0] - start[0], 0, W - w))
            y0 = float(np.clip(old[1] + now[1] - start[1], 0, H - h))
            return x0, y0, x0 + w, y0 + h
        else:
            x0, y0, x1, y1 = old
            if "l" in k:
                x0 = min(now[0], x1 - LEAST)
            if "r" in k:
                x1 = max(now[0], x0 + LEAST)
            if "t" in k:
                y0 = min(now[1], y1 - LEAST)
            if "b" in k:
                y1 = max(now[1], y0 + LEAST)
        return max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)

    def mouseReleaseEvent(self, e):
        if not self._grab:
            return super().mouseReleaseEvent(e)
        old = self._grab[2]
        if self.tool == "区域" and not self.region:           # 只点了一下
            self._undo()
        elif self.tool == "区域":
            x0, y0, x1, y1 = self.region
            if self._small():                                # 点了一下或画得太小：不算，恢复原样
                if max(x1 - x0, y1 - y0) * self.k() > 8:
                    self.refused.emit(f"框太小了，宽和高都至少要 {LEAST} 像素（刚才画的是 {x1 - x0:.0f} × {y1 - y0:.0f}）")
                self._undo()
            elif self.region != old[0]:
                self.region = tuple(round(v) for v in self.region)
                self.regionEdited.emit(self.region)
        elif self.tool == "四角":
            self.cornersEdited.emit(self.corners)
        elif math.dist(self.ruler[:2], self.ruler[2:]) < 20:
            self._undo()
        else:
            self.rulerEdited.emit(self.ruler)
        self._grab = None
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self.tool == "看图":
            super().mouseDoubleClickEvent(e)
        else:                                                # 微调一下马上再按住，也算普通的按下
            self.mousePressEvent(e)

    # 绘制
    def draw(self, p):
        a, b = self.to_image(QPointF(0, 0)), self.to_image(QPointF(self.width(), self.height()))
        x0, y0 = max(0.0, a.x()), max(0.0, a.y())
        x1, y1 = min(float(self.image.w), b.x()), min(float(self.image.h), b.y())
        if x1 <= x0 or y1 <= y0:
            return
        img = self.image.pick(self.scale)
        kx, ky = img.width() / self.image.w, img.height() / self.image.h
        p.drawImage(QRectF(self.to_screen(QPointF(x0, y0)), self.to_screen(QPointF(x1, y1))), img,
                    QRectF(x0 * kx, y0 * ky, (x1 - x0) * kx, (y1 - y0) * ky))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        whole = QRectF(self.to_screen(QPointF(0, 0)), self.to_screen(QPointF(self.image.w, self.image.h)))
        if self.region and self.tool != "四角":
            r = QRectF(self.to_screen(QPointF(*self.region[:2])), self.to_screen(QPointF(*self.region[2:])))
            shade = QPainterPath()
            shade.addRect(whole)
            hole = QPainterPath()
            hole.addRect(r)
            p.fillPath(shade - hole, QColor(0, 0, 0, 110))
            style = Qt.PenStyle.DashLine if self.suggested else Qt.PenStyle.SolidLine
            _stroke(p, hole, WARN if self.tool == "区域" and self._small() else MARK, style=style)
        elif self.region and not self.suggested:               # 四角工具下，自己画的框仍然起作用，淡淡地画出来
            r = QRectF(self.to_screen(QPointF(*self.region[:2])), self.to_screen(QPointF(*self.region[2:])))
            p.setPen(QPen(QColor(255, 255, 255, 150), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
        if self.polygon is not None and self.tool == "看图":
            path = QPainterPath()
            path.addPolygon(QPolygonF([self.to_screen(QPointF(x, y)) for x, y in self.polygon]))
            path.closeSubpath()
            _stroke(p, path, QColor(255, 214, 64), 1.4)
        if self.corners and (self.tool == "四角" or self.tool == "看图" and self.use_corners):
            path = QPainterPath()
            path.addPolygon(QPolygonF([self.to_screen(QPointF(x, y)) for x, y in self.corners]))
            path.closeSubpath()
            _stroke(p, path)
        if self.ruler and (self.tool == "量长度" or self.tool == "看图" and self.use_ruler):
            path = QPainterPath(self.to_screen(QPointF(*self.ruler[:2])))
            path.lineTo(self.to_screen(QPointF(*self.ruler[2:])))
            _stroke(p, path, WARN)
        for k, (x, y) in self._handles().items():
            _dot(p, self.to_screen(QPointF(x, y)), bool(self._grab) and self._grab[0] == k)
        if self._grab and self.tool in ("四角", "量长度"):
            self._loupe(p, *self._handles()[self._grab[0]])

    def _loupe(self, p, x, y, size=150, zoom=4):
        """放大镜：拖控制点时，在旁边把附近放大，方便对准。"""
        d = self.devicePixelRatioF()
        n = size * d / zoom / max(1.0, self.scale / 2)
        at = self.to_screen(QPointF(x, y))
        cx = at.x() + size * .75 if at.x() + size * 1.4 < self.width() else at.x() - size * .75
        cy = at.y() - size * .75 if at.y() - size * 1.4 > 0 else at.y() + size * .75
        box = QRectF(cx - size / 2, cy - size / 2, size, size)
        clip = QPainterPath()
        clip.addEllipse(box)
        p.save()
        p.setClipPath(clip)
        p.fillRect(box, BACK)
        img = self.image.levels[0]
        p.drawImage(box, img, QRectF(x - n / 2, y - n / 2, n, n))
        p.setPen(QPen(WARN, 1))
        p.drawLine(QPointF(cx - size / 2, cy), QPointF(cx + size / 2, cy))
        p.drawLine(QPointF(cx, cy - size / 2), QPointF(cx, cy + size / 2))
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawEllipse(box)


class TileView(Canvas):
    """贴图无限平铺。只存一张贴图和它的缩小图，用纹理画刷铺满窗口。"""

    def __init__(self, parent=None):
        super().__init__("处理完成后，在这里看平铺效果", parent)
        self.tile = self.before = None
        self.seam = self.heat = None
        self.show_seam = self.show_border = self.show_heat = self.compare = False
        self.mm = None                     # (宽, 高) 毫米
        self.count = 5
        self.split = 0.5
        self._dragging = False

    def set_result(self, tile, before, seam, heat, mm):
        first = self.tile is None or (tile.w, tile.h) != (self.tile.w, self.tile.h)
        self.tile, self.before, self.seam, self.heat, self.mm = tile, before, seam, heat, mm
        if first:
            self.repeat(self.count)
        self.update()

    def clear(self):
        self.tile = self.before = self.seam = self.heat = self.mm = None
        self.update()

    def extent(self):
        return QRectF(0, 0, self.tile.w * self.count, self.tile.h * self.count) if self.tile else None

    def repeat(self, n):
        self.count = n
        self.fit()

    def corner(self):
        """四个角碰头的地方，原始大小。"""
        if self.tile:
            self.look(1.0, QPointF(self.tile.w, self.tile.h))

    def spot(self, xy):
        if self.tile:
            self.look(1.0, QPointF(self.tile.w + xy[0], self.tile.h + xy[1]))

    def _brush(self, img):
        b = QBrush(img)
        o = self.to_screen(QPointF(0, 0))
        k = self.k()
        b.setTransform(QTransform(k * self.tile.w / img.width(), 0, 0, k * self.tile.h / img.height(), o.x(), o.y()))
        return b

    def draw(self, p):
        whole = QRectF(self.rect())
        p.fillRect(whole, self._brush(self.tile.pick(self.scale)))
        if self.compare and self.before:
            x = round(self.split * self.width())
            p.fillRect(QRectF(0, 0, x, self.height()), self._brush(self.before.pick(self.scale)))
        if self.show_heat and self.heat:
            p.setOpacity(0.72)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.fillRect(whole, self._brush(self.heat))
            p.setOpacity(1)
        if self.show_seam and self.seam:
            n = 0
            while n + 1 < len(self.seam) and self.scale * 2 ** (n + 1) <= 1.0:
                n += 1
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            p.fillRect(whole, self._brush(self.seam[n]))
        if self.show_border:
            self._borders(p)
        if self.compare and self.before:
            self._divider(p, x)
        if self.mm:
            self._bar(p)

    def _borders(self, p):
        a, b = self.to_image(QPointF(0, 0)), self.to_image(QPointF(self.width(), self.height()))
        for w, lo, hi, line in ((self.tile.w, a.x(), b.x(), True), (self.tile.h, a.y(), b.y(), False)):
            if w * self.k() < 6:
                continue
            for i in range(math.ceil(lo / w), math.floor(hi / w) + 1):
                s = self.to_screen(QPointF(i * w, i * w))
                q = (QPointF(s.x(), 0), QPointF(s.x(), self.height())) if line else (QPointF(0, s.y()), QPointF(self.width(), s.y()))
                p.setPen(QPen(QColor(0, 0, 0, 140), 3))
                p.drawLine(*q)
                p.setPen(QPen(MARK, 1))
                p.drawLine(*q)

    def _divider(self, p, x):
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        for text, r, side in (("处理前", QRectF(x - 78, 10, 70, 24), Qt.AlignmentFlag.AlignCenter),
                              ("处理后", QRectF(x + 8, 10, 70, 24), Qt.AlignmentFlag.AlignCenter)):
            p.fillRect(r, QColor(0, 0, 0, 150))
            p.drawText(r, side, text)

    def _bar(self, p):
        """比例尺。"""
        per = self.tile.w / self.mm[0] * self.k()                   # 每毫米几个屏幕像素
        want = 140 / per
        e = 10 ** math.floor(math.log10(want))
        n = max(v for v in (1, 2, 5) if v * e <= want) * e
        w, y = n * per, self.height() - 22
        r = QRectF(16, y - 22, w + 20, 34)
        p.fillRect(r, QColor(0, 0, 0, 150))
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(QPointF(26, y + 4), QPointF(26 + w, y + 4))
        for x in (26, 26 + w):
            p.drawLine(QPointF(x, y), QPointF(x, y + 8))
        p.drawText(QRectF(r.x(), y - 21, r.width(), 18), Qt.AlignmentFlag.AlignCenter, f"{n:g} mm")

    # 对照分隔线可以左右拖
    def _near_split(self, pos):
        return self.compare and self.before and abs(pos.x() - self.split * self.width()) < GRAB

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._near_split(e.position()):
            self._dragging = True
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._dragging:
            self.split = float(np.clip(e.position().x() / max(1, self.width()), 0.02, 0.98))
            self.update()
            return
        super().mouseMoveEvent(e)
        if not self._pan:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._near_split(e.position()) else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e):
        self._dragging = False
        super().mouseReleaseEvent(e)


def seam_layers(mask, colour=(255, 40, 40)):
    """接缝线做成透明底的图，各级缩小时保持看得见。"""
    out = []
    m = mask.astype(np.uint8)
    while True:
        a = np.zeros((*m.shape, 4), np.uint8)
        a[m > 0] = (colour[2], colour[1], colour[0], 255)
        out.append(QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_ARGB32).copy())
        if max(m.shape) <= 96 or min(m.shape) < 8:
            return out
        m = cv2.dilate(m, np.ones((2, 2), np.uint8))[:m.shape[0] // 2 * 2, :m.shape[1] // 2 * 2][::2, ::2]
