"""推荐可用区域：在整张照片里找一块又大又均匀的长方形。

接缝两侧质感不同，多半是因为照片一边清楚一边模糊、一边粗纹一边细纹，或者拍进了缝线、标签和背景。
这些靠后面的计算补不回来，只能一开始就避开。明暗和偏色能校正，所以只轻轻扣分。
"""
from __future__ import annotations

import cv2
import numpy as np

from .color import LUMA

CELLS = 56                 # 短边大约分成这么多格
LEAST = 0.30               # 推荐区域的边长不小于照片的这个比例
SMALLEST = 200             # 照片和区域的边长至少要这么多像素
BANDS = (1.0, 2.5, 6.0, 14.0)
SHARE = {"细节": (0.40, 0.30, 0.15, 0.15)}       # 最细的两档反映清晰度，拼在一起最显眼
# 每项在区域里起伏这么多，算 1 分
UNIT = {"细节": 0.12, "走向": 0.15, "明暗": 0.40, "颜色": 0.05}
EDGE = 0.25                # 对边质感不同的扣分：左边和右边、上边和下边将来要接在一起
AREA = 1.0                 # 面积每缩小到 1/e，扣这么多分
LINE = 13                  # 连续这么多格都偏离周围，就当作缝线
ODD = 3.0                  # 不该出现的小格（缝线、标签、破损）每占 1%，扣这么多分


def _shrink(v, size):
    return cv2.resize(v, size, interpolation=cv2.INTER_AREA)


def measure(rgb):
    """把照片分成小格，量每格的明暗、颜色、四个粗细档的纹理强弱和走向。返回 (格子边长, 各项)。"""
    H, W = rgb.shape[:2]
    c = max(12, round(min(H, W) / CELLS))
    size = (W // c, H // c)
    rgb = rgb[:size[1] * c, :size[0] * c]
    lum = np.sqrt(np.maximum(rgb @ LUMA, 0))                  # 开方后的数值更接近人眼
    mean = np.maximum(_shrink(lum, size), 0.02)
    out = {"明暗": [2 * np.log(mean)], "细节": [], "颜色": [], "走向": []}
    prev = lum
    for i, s in enumerate(BANDS):
        k = 2 ** max(0, i - 1)                                # 粗的档先缩小再算，省时间
        base = prev if i < 2 else _shrink(prev, (lum.shape[1] // k, lum.shape[0] // k))
        low = cv2.GaussianBlur(base, (0, 0), s / k)
        band = base - low
        out["细节"].append(0.5 * np.log(_shrink(band * band, size) / mean ** 2 + 1e-6))
        if i == 1:
            gx, gy = cv2.Sobel(low, cv2.CV_32F, 1, 0), cv2.Sobel(low, cv2.CV_32F, 0, 1)
            xx, yy, xy = (cv2.GaussianBlur(_shrink(v, size), (0, 0), 1.0) for v in (gx * gx, gy * gy, gx * gy))
            out["走向"] = [(xx - yy) / (xx + yy + 1e-9), 2 * xy / (xx + yy + 1e-9)]
        prev = low
    small = np.maximum(_shrink(rgb, size), 1e-5)
    out["颜色"] = [np.log(small[..., k] / small.sum(axis=2)) for k in (0, 1, 2)]
    return c, out


def _odd(maps):
    """和周围明显不一样的小格：缝线、标签、破损、背景的边。"""
    bad = np.zeros(maps["明暗"][0].shape, bool)
    lines = {(1, LINE): [], (LINE, 1): []}
    for name, least, floor in (("细节", 0.5, 0.04), ("明暗", 0.5, 0.02), ("颜色", 0.15, 0.006)):
        for f in maps[name]:
            around = f.astype(np.float32)
            for _ in range(3):
                around = cv2.medianBlur(around, 5)
            d = f - around
            bad |= np.abs(d) > max(least, 6 * 1.48 * float(np.median(np.abs(d))))
            for size, found in lines.items():
                run = cv2.blur(d, size, borderType=cv2.BORDER_REFLECT)
                found.append(run / max(floor, 1.48 * float(np.median(np.abs(run)))))
    for found in lines.values():          # 细长的缝线、拼缝：单格不明显，十几格都朝一个方向偏才看得出
        line = np.sqrt(np.mean(np.square(found), axis=0)) > 3.5
        bad |= cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # 离缝线远一点
    return bad


def check_size(rgb):
    H, W = rgb.shape[:2]
    if min(H, W) < SMALLEST:
        raise ValueError(f"照片太小（{W}×{H}），宽和高都至少要 {SMALLEST} 像素")


def recommend(rgb, need=(0, 0)):
    """返回 ((x0, y0, x1, y1), 起伏分)，原图像素。整张都均匀时就是整张照片。

    need 是至少要有的宽和高：规则花纹要留够重复次数。起伏分越小越均匀，2 以上说明照片哪里都不太均匀。
    """
    check_size(rgb)
    H, W = rgb.shape[:2]
    c, maps = measure(rgb)
    nh, nw = maps["明暗"][0].shape
    blur = max(1.0, min(nh, nw) / 22)
    layers = []
    for name, fs in maps.items():
        for f, part in zip(fs, SHARE.get(name, [1 / len(fs)] * len(fs))):
            f = cv2.GaussianBlur(cv2.medianBlur(f.astype(np.float32), 3), (0, 0), blur, borderType=cv2.BORDER_REPLICATE)
            layers.append((cv2.integral(f, sdepth=cv2.CV_64F), cv2.integral(f * f, sdepth=cv2.CV_64F),
                           part / UNIT[name] ** 2))
    odd = cv2.integral(_odd(maps).astype(np.uint8), sdepth=cv2.CV_64F)

    def box(I, y, x, h, w):
        return I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x]
    best = None
    for fh in np.linspace(1, LEAST, 15):
        for fw in np.linspace(1, LEAST, 15):
            h, w = max(4, round(nh * fh)), max(4, round(nw * fw))
            if not 0.33 <= h / w <= 3 and (fh < 1 and fw < 1) or w * c < min(need[0], (nw - 1) * c) \
                    or h * c < min(need[1], (nh - 1) * c) or w < nw and w * c < SMALLEST or h < nh and h * c < SMALLEST:
                continue
            Y, X = np.meshgrid(np.arange(nh - h + 1), np.arange(nw - w + 1), indexing="ij")
            n = h * w
            spread = 0
            a, b = max(1, w // 5), max(1, h // 5)
            for I, I2, k in layers:
                m = box(I, Y, X, h, w) / n
                spread = spread + k * np.maximum(box(I2, Y, X, h, w) / n - m * m, 0)
                side = (box(I, Y, X, h, a) - box(I, Y, X + w - a, h, a)) / (h * a)
                ends = (box(I, Y, X, b, w) - box(I, Y + h - b, X, b, w)) / (b * w)
                spread = spread + EDGE * k * (side * side + ends * ends)
            cost = np.sqrt(spread) + ODD * 100 * box(odd, Y, X, h, w) / n - AREA * np.log(n / (nh * nw))
            i = np.unravel_index(np.argmin(cost), cost.shape)
            if best is None or cost[i] < best[0]:
                best = (float(cost[i]), float(np.sqrt(spread[i])), int(X[i]), int(Y[i]), w, h)
    _, spread, x, y, w, h = best
    return (0 if x == 0 else x * c, 0 if y == 0 else y * c,
            W if x + w >= nw else (x + w) * c, H if y + h >= nh else (y + h) * c), round(spread, 2)
