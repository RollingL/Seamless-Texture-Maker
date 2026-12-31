"""推荐可用区域：在整张照片里找一块做出来看不出接缝的长方形，在这个前提下尽量大。

贴图的左边和右边、上边和下边将来要接在一起。接缝显眼，多半是因为两边的质感不同：一边清楚一边模糊、
一边粗纹一边细纹、纹路朝向不同。这些靠后面的计算补不回来，只能一开始就挑两边像的地方。
各项的轻重和 VISIBLE 这条线，是用 156 张盲评打过分的皮革、麂皮、织物贴图定出来的：差别在 0.3 以内的
51 张里 46 张没有显眼的接缝，超过 0.5 的 38 张里 34 张有。石材、木纹、墙面的 78 张上没有这么准，只能当参考。
"""
from __future__ import annotations

import cv2
import numpy as np

from . import align
from .color import LUMA, display

CELLS = 56                 # 短边大约分成这么多格
LEAST = 0.30               # 推荐区域的边长不小于照片短边的这个比例
FEW = 500                  # 也尽量不小于这么多像素，太小了一眼就看出重复
SMALLEST = 200             # 照片和区域的边长至少要这么多像素
BANDS = (1.0, 2.5, 6.0, 14.0)
DETAIL = (0.71, 0.71, 0.35, 0.35)                # 从细到粗四档纹理强弱的分量：最细的两档反映清晰度，最显眼
TURN, TONE = 0.35, 0.30    # 纹路走向、明暗的分量
INSIDE = 0.5               # 区域内部起伏的分量
SIGHT = 64                 # 人眼在原始大小下比较的是多大一片（像素）
BAND = 0.17                # 重叠带占区域边长的比例
PARALLEL = (2.0, 0.6)      # 木纹、拉丝：两边的纹路会一条条对上，纹理差一点看不出来，明暗差一点却很显眼。明暗、纹理各乘这么多
VISIBLE, WIDTH = 0.38, 0.10       # 差别是 VISIBLE 时，看得出和看不出接缝各占一半；差一个 WIDTH 就明显偏向一边
AREA = (0.18, 0.85)        # 面积越大重复越疏：面积每缩小到 1/e，要多换来这么多（对数）把握才值得。细纹、大块花纹各一个
LINE = 13                  # 连续这么多格都偏离周围，就当作缝线
SLANT = 5.0                # 斜着的缝线门槛高一些，免得把皱褶当成缝
ODD = 0.10                 # 不该出现的小格（缝线、标签、破损）每占 1%，等于差别多了这么多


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


def _strokes():
    """各个方向的细长窗口：横、竖，以及中间每隔约 11 度一个。"""
    out, half = [], LINE // 2
    for a in np.pi * np.arange(16) / 16:
        k = np.zeros((LINE, LINE), np.float32)
        end = np.array([np.cos(a), np.sin(a)]) * half
        cv2.line(k, *(tuple(int(round(v * 16)) for v in half + s * end) for s in (-1, 1)), 1.0, 1, cv2.LINE_AA, 4)
        out.append(k / k.sum())
    return out


def _odd(maps):
    """和周围明显不一样的小格：缝线、标签、破损、背景的边。"""
    bad = np.zeros(maps["明暗"][0].shape, bool)
    lines = [[] for _ in range(16)]
    for name, least, floor in (("细节", 0.5, 0.04), ("明暗", 0.5, 0.02), ("颜色", 0.15, 0.006)):
        for f in maps[name]:
            around = f.astype(np.float32)
            for _ in range(3):
                around = cv2.medianBlur(around, 5)
            d = f - around
            bad |= np.abs(d) > max(least, 6 * 1.48 * float(np.median(np.abs(d))))
            for k, found in zip(_strokes(), lines):
                run = cv2.filter2D(d, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
                found.append(run / max(floor, 1.48 * float(np.median(np.abs(run)))))
    for i, found in enumerate(lines):    # 细长的缝线、拼缝：单格不明显，十几格都朝一个方向偏才看得出
        line = np.sqrt(np.mean(np.square(found), axis=0)) > (3.5 if i % 8 == 0 else SLANT)
        bad |= cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # 离缝线远一点
    return bad


def _uneven(v):
    """几格到十几格大小的块之间差多少（个别特别的块不算）。"""
    v = v.astype(np.float32)
    band = cv2.GaussianBlur(v, (0, 0), 1, borderType=cv2.BORDER_REPLICATE) \
        - cv2.GaussianBlur(v, (0, 0), 6, borderType=cv2.BORDER_REPLICATE)
    return 1.48 * float(np.median(np.abs(band - np.median(band))))


def _patchy(maps):
    """花纹是不是一大块一大块的：皮革、织物多在 0.6 以下，石材、灰泥、拼花多在 1 以上，太小了一眼就看出重复。

    看两样，取大的：大块深浅和细纹相比有多强；粗糙和光滑是不是成块变化（抹过的灰泥，深浅差不多，粗糙处不同）。
    """
    wide = _uneven(maps["明暗"][0]) / 2
    fine = np.sqrt(np.mean([np.exp(2 * np.median(v)) for v in maps["细节"][:2]]))
    rough = np.mean([_uneven(v) for v in maps["细节"]])
    return max(wide / fine, 10 * rough - 0.8)


def nature(rgb, maps=None):
    """这是什么样的材质：(面积值多少, 是不是平行纹路)。整张照片只判断一次，挑区域和定大小都用它，免得前后不一致。

    选大小时，面积的对数乘以第一个数，减去看得出接缝的风险，取最大。
    """
    return float(np.interp(_patchy(maps or measure(rgb)[1]), (0.6, 1.4), AREA)), parallel(rgb)


def check_size(rgb):
    H, W = rgb.shape[:2]
    if min(H, W) < SMALLEST:
        raise ValueError(f"照片太小（{W}×{H}），宽和高都至少要 {SMALLEST} 像素")


def _box(I, y, x, h, w):
    return I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x]


class Match:
    """接缝两侧的质感差别。先把照片按小格量好，之后任意大小和位置的长方形都能很快算出来。"""

    def __init__(self, rgb, cell, parallel=False):
        H, W = rgb.shape[:2]
        self.cell, size = cell, (W // cell, H // cell)
        soft = max(SIGHT / cell, 0.6)

        def low(v):
            return cv2.GaussianBlur(v, (0, 0), soft, borderType=cv2.BORDER_REPLICATE)
        base = np.sqrt(np.maximum(rgb[:size[1] * cell, :size[0] * cell] @ LUMA, 0)).astype(np.float32)
        mean = np.maximum(_shrink(base, size), 0.02)
        tone, fine = PARALLEL if parallel else (1.0, 1.0)
        maps = [tone * TONE * low(2 * np.log(mean))]
        gx, gy = np.diff(base, axis=1, append=base[:, -1:]), np.diff(base, axis=0, append=base[-1:])
        xx, yy, xy = (low(_shrink(v, size)) for v in (gx * gx, gy * gy, gx * gy))
        maps += [fine * TURN * (xx - yy) / (xx + yy + 1e-9), fine * TURN * 2 * xy / (xx + yy + 1e-9)]      # 最细的纹路：虚焦会拖成斜丝
        for part in DETAIL:                                   # 每档比上一档粗一倍
            blur = cv2.GaussianBlur(base, (0, 0), 1.4)
            band = base - blur
            maps.append(fine * part * low(0.5 * np.log(_shrink(band * band, size) / mean ** 2 + 1e-7)))
            gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)
            xx, yy, xy = (low(_shrink(v, size)) for v in (gx * gx, gy * gy, gx * gy))
            maps += [fine * TURN * (xx - yy) / (xx + yy + 1e-9), fine * TURN * 2 * xy / (xx + yy + 1e-9)]
            base = blur[::2, ::2]
        self.maps = np.stack(maps, -1)
        self._cache = {}

    def _spread(self, h, w, Y, X):
        """长方形内部的起伏：各项标准差合在一起。中间夹着一块虚焦或反光，对边再像也不行。"""
        if "内部" not in self._cache:
            m = self.maps - self.maps.mean(axis=(0, 1))
            self._cache["内部"] = ([cv2.integral(m[..., k], sdepth=cv2.CV_64F) for k in range(m.shape[2])],
                                 cv2.integral(np.square(m).sum(axis=2), sdepth=cv2.CV_64F))
        one, two = self._cache["内部"]
        n = h * w
        return np.sqrt(np.maximum(_box(two, Y, X, h, w) / n - sum((_box(I, Y, X, h, w) / n) ** 2 for I in one), 0))

    def at(self, x, y):
        """换到另一张网格上（转正、拉直以后的画面）。x、y 是每个新格子的中心在原画面里的像素位置。"""
        new = object.__new__(Match)
        x, y = (((v + 0.5) / self.cell - 0.5).astype(np.float32) for v in (x, y))
        new.maps = np.dstack([cv2.remap(self.maps[..., k:k + 4], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                              for k in range(0, self.maps.shape[2], 4)])
        new._cache = {}
        return new

    def _pair(self, axis, step, band):
        """相隔 step 的两条重叠带，沿接缝每一小段的差别（四次方的累加表，差得最多的几段说了算）。"""
        if (axis, step, band) not in self._cache:
            m = self.maps if axis == 1 else np.swapaxes(self.maps, 0, 1)
            S = np.cumsum(np.pad(m, ((0, 0), (1, 0), (0, 0))), axis=1, dtype=np.float64)
            m = ((S[:, band:] - S[:, :-band]) / band).astype(np.float32)
            d = np.square(m[:, step:] - m[:, :m.shape[1] - step]).sum(axis=2) ** 2
            self._cache[axis, step, band] = np.cumsum(np.pad(d, ((1, 0), (0, 0))), axis=0, dtype=np.float64)
        return self._cache[axis, step, band]

    def gap(self, w, h, bw, bh, Y, X):
        """贴图宽 w 高 h、重叠带 bw 和 bh（都以格为单位）放在 (X, Y) 时，较差那条接缝的差别，加上内部的起伏。"""
        a, b = self._pair(1, w, bw), self._pair(0, h, bh)
        left = np.maximum(a[Y + h, X] - a[Y, X], 0) / h
        top = np.maximum(b[X + w, Y] - b[X, Y], 0) / w
        return np.maximum(left, top) ** 0.25 + INSIDE * self._spread(h + bh, w + bw, Y, X)

    def risk(self, w, h, bw, bh, Y, X, unit):
        """贴图放在各个位置时看得出接缝的风险。参数以缩小图像素为单位，unit 是每个缩小图像素合多少格。"""
        gh, gw = self.maps.shape[:2]
        w, h, bw, bh = (max(1, round(v * unit)) for v in (w, h, bw, bh))
        bw, bh = min(bw, gw - 1), min(bh, gh - 1)
        w, h = min(w, gw - bw), min(h, gh - bh)
        Y, X = (np.minimum(np.round(v * unit).astype(int), top) for v, top in ((Y, gh - h - bh), (X, gw - w - bw)))
        return risk(self.gap(w, h, bw, bh, Y, X))


def risk(gap):
    """看得出接缝的风险：差别小的时候接近 0，过了 VISIBLE 以后越来越大。"""
    return np.logaddexp(0, (gap - VISIBLE) / WIDTH)


def parallel(rgb):
    """是不是木纹、拉丝这类互相平行的纹路。"""
    H, W = rgb.shape[:2]
    k = max(1.0, max(H, W) / 900)
    small = _shrink(rgb, (max(1, int(W / k)), max(1, int(H / k))))
    return align.parallel(*align.grain_direction(display(small).mean(axis=2)))


def recommend(rgb, need=(0, 0)):
    """返回 ((x0, y0, x1, y1), 起伏分)，原图像素。整张都合适时就是整张照片。

    need 是至少要有的宽和高：规则花纹要留够重复次数。起伏分是接缝两侧的差别除以 VISIBLE：
    不到 1 多半看不出接缝，超过 1 说明照片里哪里都不够均匀。
    """
    check_size(rgb)
    H, W = rgb.shape[:2]
    c, maps = measure(rgb)
    nh, nw = maps["明暗"][0].shape
    odd = cv2.integral(_odd(maps).astype(np.uint8), sdepth=cv2.CV_64F)
    area, grained = nature(rgb, maps)
    match = Match(rgb, c, grained)
    best = None
    short = LEAST * min(H, W)
    for fh in np.linspace(1, short / H, 22):
        for fw in np.linspace(1, short / W, 22):
            h, w = max(4, round(nh * fh)), max(4, round(nw * fw))
            if not 0.33 <= h / w <= 3 and (fh < 1 and fw < 1) or w * c < min(max(need[0], FEW), (nw - 1) * c) \
                    or h * c < min(max(need[1], FEW), (nh - 1) * c) or w < nw and w * c < SMALLEST or h < nh and h * c < SMALLEST:
                continue
            Y, X = np.meshgrid(np.arange(nh - h + 1), np.arange(nw - w + 1), indexing="ij")
            n = h * w
            bw, bh = max(1, round(BAND * w)), max(1, round(BAND * h))
            gap = match.gap(w - bw, h - bh, bw, bh, Y, X)
            cost = risk(gap + ODD * 100 * _box(odd, Y, X, h, w) / n) - area * np.log(n / (nh * nw))
            i = np.unravel_index(np.argmin(cost), cost.shape)
            if best is None or cost[i] < best[0]:
                best = (float(cost[i]), float(gap[i]), int(X[i]), int(Y[i]), w, h)
    _, gap, x, y, w, h = best
    return (0 if x == 0 else x * c, 0 if y == 0 else y * c,
            W if x + w >= nw else (x + w) * c, H if y + h >= nh else (y + h) * c), round(gap / VISIBLE, 2)
