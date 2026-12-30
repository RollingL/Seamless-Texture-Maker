"""预览图：平铺、四角交汇、差异、明暗热力图。只画需要的大小，不拼出完整的大图。"""
import cv2
import numpy as np

from .color import display


def tiled(tile, n, size=1600):
    """n×n 平铺后的缩小图。先缩小再重复，内存占用与 n 无关。"""
    h, w = tile.shape[:2]
    k = size / (n * max(h, w))
    if k < 1:
        small = cv2.resize(tile, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    else:
        small = tile
    return display(np.tile(small, (n, n, 1)))


def corner(tile, size=900, centre=None):
    """四角交汇处的 100% 视图：把贴图横竖各环绕平移半幅，边界就到了画面中间。"""
    h, w = tile.shape[:2]
    cy, cx = centre or (0, 0)
    ys = (np.arange(size) - size // 2 + cy) % h
    xs = (np.arange(size) - size // 2 + cx) % w
    return display(tile[np.ix_(ys, xs)])


def difference(before, after, boost=4.0, size=1400):
    """处理前后的差异，放大显示。灰色表示没有变化，偏亮、偏暗表示变亮、变暗。"""
    d = display(after) - display(before)
    k = size / max(d.shape[:2])
    if k < 1:
        d = cv2.resize(d, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return np.clip(0.5 + boost * d, 0, 1)


def heat(low, limit=0.06):
    """明暗不均热力图：蓝色偏暗，红色偏亮，白色表示和平均值一致。"""
    t = np.clip(low / limit, -1, 1)[..., None]
    red, blue, white = np.array([0.78, 0.16, 0.12]), np.array([0.12, 0.32, 0.72]), np.ones(3)
    return np.where(t > 0, white + (red - white) * t, white + (blue - white) * -t).astype(np.float32)


def fit(rgb, size=1400):
    k = size / max(rgb.shape[:2])
    if k < 1:
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return display(rgb)


def outline(rgb, polygon, size=1400):
    """在缩小的原图上画出选中的区域。polygon 是原图坐标。"""
    k = min(1.0, size / max(rgb.shape[:2]))
    v = np.ascontiguousarray(fit(rgb, size))
    p = np.round((np.asarray(polygon) + 0.5) * k * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(v, [p], True, (0, 0, 0), 5, cv2.LINE_AA, shift=4)
    cv2.polylines(v, [p], True, (1.0, 0.85, 0.1), 2, cv2.LINE_AA, shift=4)
    return v


def fit_map(v, size=700):
    k = size / max(v.shape[:2])
    return cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
