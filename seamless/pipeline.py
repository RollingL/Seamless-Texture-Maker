"""一张样品的完整处理：光照 → 测周期 → 拉直选区 → 一次重采样 → 接缝 → 检查。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy.interpolate import RectBivariateSpline

from . import lattice as lat
from .color import LUMA
from . import align, lighting, metrics, region, seam
from .perf import Timer

MAX_SIDE = 8192
FINE_PATTERN = 12          # 重复间距小于这么多像素的细密织纹，当作随机纹理找接缝就够了
CALM = 0.012               # 扫描件大范围明暗起伏在这个比例以内，平铺后看不出格子，原样保留
LINE_GUIDE = 0.03          # 接缝走在砖面上而不是砖缝里的附加代价
ROUTES = {"规则", "混合", "随机", "自动"}


@dataclass
class Options:
    route: str = "自动"
    usable: tuple | None = None          # 可用区域 (x0, y0, x1, y1)，原图像素；不填时自动推荐
    corners: list | None = None          # 四点校正：矩形的四个角，左上起顺时针
    corner_size: tuple | None = None     # 该矩形的 (宽, 高)，毫米；或只有比例
    corner_is_mm: bool = False
    px_per_mm: float | None = None       # 原图每毫米像素数
    scale_source: str = ""               # 标定来源的说明
    ruler: tuple | None = None           # 照片上一段已知长度的两个端点 (x0, y0, x1, y1)，原图像素
    ruler_mm: float | None = None        # 这段的真实长度（毫米）
    period_mm: float | None = None       # 已知的最短孔距（毫米）
    light: float | None = None           # 光照校正强度，0 为不校正；不填时照片用 1，扫描件和有灰卡的只在起伏大时轻轻调匀
    scanned: bool = False                # 扫描件：光线本来就均匀，明暗变化是材质自己的
    light_scale: float | None = None     # 分析范围，占可用区域短边的比例，默认 0.25
    light_limits: tuple = (0.5, 2.0)
    tint: float | None = None            # 大范围偏色的校正强度；不填时照片用 1，扫描件和有灰卡的跟匀光用同样的力度
    whole: bool = False                  # 不自动推荐，直接用整张照片
    max_side: int = MAX_SIDE
    straighten: float = 1.6              # 测量变形时的平均窗口，单位是周期


@dataclass
class Result:
    tile: np.ndarray
    before: np.ndarray                   # 同样几何、没有调光照和接缝的图
    route: str
    info: dict
    source: np.ndarray                   # 每个像素来自重叠带的哪一侧
    mixed: np.ndarray                    # 融合程度，0 表示原始像素
    protect: np.ndarray | None
    polygon: np.ndarray                  # 选中的区域在原图里的轮廓
    gain: np.ndarray                     # 光照增益（缩小图）
    warnings: list = field(default_factory=list)
    recipe: dict = field(default_factory=dict)      # 复现同一份几何和接缝要用的数据，存进工程文件


class Plane:
    """分析用的平面：可用区域，或四点校正后的矩形。记录它和原图坐标的关系。"""

    def __init__(self, rgb, opt):
        H, W = rgb.shape[:2]
        self.homography = None
        self.cropped = False
        self.px_per_mm = opt.px_per_mm
        if opt.corners:
            src = np.array(opt.corners, np.float64)
            if src.shape != (4, 2) or opt.corner_size is None:
                raise ValueError("四点校正需要四个角的坐标，以及这个矩形的宽和高")
            rw, rh = opt.corner_size
            if (src < -5).any() or (src[:, 0] > W + 5).any() or (src[:, 1] > H + 5).any():
                raise ValueError(f"“四角”有的点在照片外面。照片是 {W}×{H} 像素，请在原始大小的照片上量坐标")
            edge = np.roll(src, -1, axis=0) - src
            turn = edge[:, 0] * np.roll(edge[:, 1], -1) - edge[:, 1] * np.roll(edge[:, 0], -1)
            if not (turn > 0).all():
                raise ValueError("“四角”的顺序不对，要按 左上、右上、右下、左下 填")
            if src[0].sum() > src.sum(1).min() + 0.25 * np.ptp(src.sum(1)):
                raise ValueError("“四角”要从左上角开始填，顺序是 左上、右上、右下、左下")
            top = np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3])
            side = np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1])
            k = max(top / 2 / rw, side / 2 / rh)                 # 不缩小，保住原图精度
            seen = (top / side) / (rw / rh)
            if not 0.5 < seen < 2 or abs(np.log(seen)) > abs(np.log(top / side * rw / rh)) + 0.2:
                raise ValueError(f"“四角宽高毫米”和照片里的形状对不上：照片里宽是高的 {top / side:.2f} 倍，"
                                 f"填的是 {rw / rh:.2f} 倍。请检查宽和高是不是写反了")
            w, h = rw * k, rh * k
            if min(w, h) < 200:
                raise ValueError("“四角”围成的区域太小，至少要 200×200 像素")
            dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
            self.homography = cv2.getPerspectiveTransform(dst.astype(np.float32), src.astype(np.float32))
            size = (int(np.floor(w)), int(np.floor(h)))
            self.image = cv2.warpPerspective(rgb, self.homography, size,
                                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                             borderMode=cv2.BORDER_REFLECT)
            if opt.corner_is_mm:
                self.px_per_mm = k
            self.offset = np.zeros(2)
            if opt.usable:
                # 可用区域换算到校正后的平面上，取完全落在里面的最大正放矩形
                x0, y0, x1, y1 = opt.usable
                q = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float) @ np.linalg.inv(self.homography).T
                q = q[:, :2] / q[:, 2:]
                a, b = max(0, q[0, 0], q[3, 0]), max(0, q[0, 1], q[1, 1])
                c, d = min(size[0], q[1, 0], q[2, 0]), min(size[1], q[2, 1], q[3, 1])
                if c - a < 200 or d - b < 200:
                    raise ValueError("可用区域和四个角围成的矩形重叠太少，至少要 200×200 像素")
                a, b, c, d = int(np.ceil(a)), int(np.ceil(b)), int(c), int(d)
                self.image = self.image[b:d, a:c]
                self.offset = np.array([a, b], float)
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in (opt.usable or (0, 0, W, H))]
            x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            if x0 >= W or y0 >= H:
                raise ValueError(f"“可用区域”在照片外面。照片是 {W}×{H} 像素")
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            self.cropped = bool(opt.usable) and (opt.usable[2] > W + 5 or opt.usable[3] > H + 5)
            if x1 - x0 < 200 or y1 - y0 < 200:
                raise ValueError("可用区域太小，至少要 200×200 像素")
            self.image = rgb[y0:y1, x0:x1]
            self.offset = np.array([x0, y0], float)
        if opt.ruler and not (opt.corners and opt.corner_is_mm):
            p = np.array(opt.ruler, float).reshape(2, 2)
            if (p < -5).any() or (p[:, 0] > W + 5).any() or (p[:, 1] > H + 5).any():
                raise ValueError(f"“量长度”的端点在照片外面。照片是 {W}×{H} 像素")
            if self.homography is not None:                   # 四角只给了比例时，在摆正后的平面上量
                p = np.c_[p, np.ones(2)] @ np.linalg.inv(self.homography).T
                p = p[:, :2] / p[:, 2:]
            length = float(np.linalg.norm(p[1] - p[0]))
            if length < 20 or not opt.ruler_mm:
                raise ValueError("“量长度”的两个点离得太近，或没有填这段的真实长度。请在照片上量一段尽量长的已知长度")
            self.px_per_mm = length / opt.ruler_mm

    def to_photo(self, p):
        p = p + self.offset
        if self.homography is None:
            return p
        q = p @ self.homography[:, :2].T + self.homography[:, 2]
        return q[..., :2] / q[..., 2:]


def _resample(photo, nodes, step, shape):
    """在原图上只做这一次重采样。nodes 是稀疏网格上的原图坐标，按行分块展开。

    插值在开方后的数值上做：直接对线性光插值，锐利的暗部边缘会过冲成负数，出现原图没有的纯黑点。
    """
    h, w = shape
    ys, xs = np.arange(nodes.shape[0]) * step, np.arange(nodes.shape[1]) * step
    sx = RectBivariateSpline(ys, xs, nodes[..., 0])
    sy = RectBivariateSpline(ys, xs, nodes[..., 1])
    out = np.empty((h, w, photo.shape[2]), np.float32)
    col = np.arange(w)
    for y in range(0, h, 512):
        rows = np.arange(y, min(h, y + 512))
        mx, my = sx(rows, col), sy(rows, col)
        x0, x1 = (int(np.clip(v, 0, photo.shape[1])) for v in (np.floor(mx.min()) - 8, np.ceil(mx.max()) + 9))
        y0, y1 = (int(np.clip(v, 0, photo.shape[0])) for v in (np.floor(my.min()) - 8, np.ceil(my.max()) + 9))
        x0, y0 = min(x0, photo.shape[1] - 16), min(y0, photo.shape[0] - 16)
        part = np.sqrt(np.maximum(photo[y0:max(y1, y0 + 16), x0:max(x1, x0 + 16)], 0))
        mx, my = (mx - x0).astype(np.float32), (my - y0).astype(np.float32)
        floor = cv2.remap(cv2.erode(part, np.ones((3, 3), np.uint8)), mx, my, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT)
        part = cv2.remap(part, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        np.maximum(part, 0.7 * floor, out=part)                   # 不会比周围最暗的原始像素暗一半以上
        out[y:y + 512] = part * part
    return out


def _features(view, sharp=None):
    """缩小图上每个位置的亮度、颜色和质感，用来判断两处画面像不像。sharp 是在原始大小下量的细节强弱。

    质感包括纹理强弱、走向，以及是亮纹还是暗纹：同一块皮，迎光处是亮的褶、背光处是暗的褶，
    亮度调到一样以后拼在一起仍然看得出来。
    """
    d = seam.display(view)
    lum = d.mean(axis=2)
    sigma = max(1.5, min(lum.shape) / 60)

    def low(v, s=sigma):
        return cv2.GaussianBlur(v, (0, 0), s)
    tint = [low(d[..., k] - lum) * 3 for k in (0, 2)]
    fine = lum - low(lum, 1.5)
    strength = low(np.abs(fine))
    level = low(lum) + 0.02
    skew = np.cbrt(low(fine ** 3)) / (np.sqrt(low(fine ** 2)) + 0.002)
    gx, gy = (cv2.Sobel(low(lum, 1.0), cv2.CV_32F, k, 1 - k, ksize=3) for k in (1, 0))
    xx, yy, xy = low(gx * gx, 2 * sigma), low(gy * gy, 2 * sigma), low(gx * gy, 2 * sigma)
    total = xx + yy + 1e-5
    more = [] if sharp is None else [0.12 * np.log(low(sharp) / level + 0.005)]
    return [lum, *tint, strength * 4, 0.12 * np.log(strength / level + 0.01),
            0.06 * skew.astype(np.float32), 0.10 * (xx - yy) / total, 0.20 * xy / total, *more]


def _choose_place(view, valid, sizes, bands, stride, sharp=None, risk=None, by_risk=False):
    """在缩小图上逐个尝试大小和位置，挑重叠带两侧最接近的。

    sizes 里是 (宽, 高, 面积得分)，单位为缩小图像素。返回 (分数, 宽, 高, x, y, 横带, 纵带)。
    risk(宽, 高, 横带, 纵带, Y, X) 给出每个位置看得出接缝的风险。by_risk：取多大只看风险和面积，
    和推荐区域时同一套算法；缩小图上的差别只用来在同样大小里挑位置，它总是偏向小的。
    """
    H, W = valid.shape
    bad = cv2.integral((~valid).astype(np.uint8), sdepth=cv2.CV_64F)
    feats = _features(view, sharp)
    cache = {}

    def box(I, y, x, h, w):
        return I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x]

    def shifted(axis, n):
        if (axis, n) not in cache:
            d = np.zeros((H, W), np.float32)
            for f in feats:
                if axis == 1:
                    d[:, :W - n] += np.abs(f[:, n:] - f[:, :-n])
                else:
                    d[:H - n] += np.abs(f[n:] - f[:-n])
            cache[axis, n] = cv2.integral(d, sdepth=cv2.CV_64F)
        return cache[axis, n]
    # 区域内部的明暗、颜色、纹理强弱也要均匀，否则平铺后会出现格子
    soft = [cv2.GaussianBlur(feats[0], (0, 0), max(1.5, min(H, W) / 25)), *feats[1:]]
    sums = [(cv2.integral(f, sdepth=cv2.CV_64F), cv2.integral(f * f, sdepth=cv2.CV_64F)) for f in soft]
    found = []
    for (w, h, bonus), (bw, bh) in zip(sizes, bands):
        if w + bw > W or h + bh > H:
            continue
        ys = np.arange(0, H - h - bh + 1, stride)
        xs = np.arange(0, W - w - bw + 1, stride)
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        ok = box(bad, Y, X, h + bh, w + bw) <= 0.002 * (h + bh) * (w + bw)
        if not ok.any():
            continue
        Y, X = Y[ok], X[ok]
        e = box(shifted(1, w), Y, X, h + bh, bw) / ((h + bh) * bw) \
            + box(shifted(0, h), Y, X, bh, w) / (bh * w)
        n = (h + bh) * (w + bw)
        for I, I2 in sums:
            m = box(I, Y, X, h + bh, w + bw) / n
            e = e + np.sqrt(np.maximum(box(I2, Y, X, h + bh, w + bw) / n - m * m, 0))
        more = np.zeros(len(e)) if risk is None else risk(w, h, bw, bh, Y, X)
        i = int(np.argmin(e / max(float(np.median(e)), 1e-9) + more))
        found.append((float(e[i]), bonus - float(more[i]), w, h, int(X[i]), int(Y[i]), bw, bh))
    if not found:
        return None
    norm = float(np.median([f[0] for f in found])) + 1e-9
    e, bonus, *rest = min(found, key=lambda f: -f[1] if by_risk else f[0] / norm - f[1])
    return (e / norm - bonus, *rest)


def _lattice_plan(plane, opt, info, warnings, timer):
    """规则和混合路线：测周期和变形，选出两个方向都能闭合的区域。"""
    with timer.step("周期检测"):
        found = lat.detect(plane.image)
        if opt.route == "自动" and not lat.is_regular(found.strength, found.support):
            raise lat.LatticeNotFound("重复规律太弱")
        if opt.route == "自动" and np.linalg.norm(found.basis, axis=0).min() < FINE_PATTERN:
            raise lat.LatticeNotFound("花纹太细，逐格对齐没有意义")
    with timer.step("变形测量"):
        f = lat.measure_field(plane.image, found, smooth=opt.straighten)
    B = f.basis
    a, b = np.linalg.norm(B, axis=0)
    info["周期"] = {"重复向量像素": np.round(B.T, 3).tolist(), "长度像素": [round(a, 3), round(b, 3)],
                  "夹角度": round(float(np.degrees(np.arccos(np.clip(B[:, 0] @ B[:, 1] / (a * b), -1, 1)))), 2),
                  "明显程度": round(found.strength, 2), "各处一致程度": round(min(found.support, 99), 1)}
    X, Y = np.meshgrid(f.xs, f.ys)
    ok = f.quality > 0
    lin = np.stack([X, Y], -1) @ np.linalg.inv(B).T
    dev = (f.s - lin)[ok]
    dev = (dev - dev.mean(0)) @ B.T
    info["拉直前的变形像素"] = round(float(np.percentile(np.hypot(*dev.T), 95)), 2)
    spread = _scale_spread(X, Y, f.s, ok)
    info["照片各处比例相差"] = round(spread, 3)
    if spread > 0.06:
        warnings.append(f"照片有透视或弯曲，各处比例相差约 {spread:.0%}，已拉直，但毫米尺寸可能有百分之几的误差。"
                        "要尺寸准确，请用四角标定，或正对着重拍、用扫描仪")
    with timer.step("选区"):
        units = lat.rectangular_units(B)
        plans = []
        for area, _, N, shear in units[:40]:
            P, Q = B @ N[:, 0], B @ N[:, 1]
            p, q = np.linalg.norm(P), np.linalg.norm(Q)
            uv = f.s @ np.linalg.inv(N).T * (p, q)
            sel = uv[ok]
            u0, v0 = np.percentile(sel, 0.3, axis=0)
            u1, v1 = np.percentile(sel, 99.7, axis=0)
            if u1 - u0 > 1.25 * p and v1 - v0 > 1.25 * q:
                plans.append((shear, N, p, q, u0, v0, u1, v1, uv))
                break
        if not plans:
            raise lat.LatticeNotFound("找不到两个方向都能闭合、又放得进照片的矩形区域。请换一块更大的区域")
        shear, N, p, q, u0, v0, u1, v1, uv = plans[0]
        if abs(shear) > 0.6:
            warnings.append(f"两个重复方向不是严格的直角（差 {abs(shear):.2f}°），已校正成直角，图案会有轻微变形")
        # 缩小的拉直图，用来挑位置
        k = max(1.0, max(u1 - u0, v1 - v0) / 1100)
        k = min(k, max(1.0, min(a, b) / 5))
        k = max(k, np.sqrt((u1 - u0) * (v1 - v0) / 2.2e6))        # 花纹很细的大图，控制内存
        nu, nv = int((u1 - u0) / k), int((v1 - v0) / k)
        dirs = np.stack([N[:, 0] / p, N[:, 1] / q], 1).astype(float)
        org = N @ np.array([u0 / p, v0 / q])
        gs = 6
        nodes = lat.invert_field(f, dirs * k, org, nu // gs + 5, nv // gs + 5, gs)
        view = _resample(cv2.GaussianBlur(plane.image, (0, 0), max(0.3, k / 2.5)), nodes, gs, (nv, nu))
        # 有效范围：照片以内，并且测量可信
        ys, xs = np.arange(nodes.shape[0]) * gs, np.arange(nodes.shape[1]) * gs
        px = RectBivariateSpline(ys, xs, nodes[..., 0])(np.arange(nv), np.arange(nu))
        py = RectBivariateSpline(ys, xs, nodes[..., 1])(np.arange(nv), np.arange(nu))
        h0, w0 = plane.image.shape[:2]
        valid = (px >= 1) & (py >= 1) & (px <= w0 - 2) & (py <= h0 - 2)
        step = f.xs[1] - f.xs[0]
        good = cv2.remap(ok.astype(np.float32), ((px - f.xs[0]) / step).astype(np.float32),
                         ((py - f.ys[0]) / (f.ys[1] - f.ys[0])).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        valid &= good > 0.5
        cell = float(max(a, b))
        best = None
        fine = max(2, min(nu, nv) // 70)                       # 质感差别在原始大小下量，再搬到拉直后的画面上比
        half = fine // 2
        match = region.Match(plane.image, max(12, round(min(h0, w0) / region.CELLS))).at(
            px[half::fine, half::fine], py[half::fine, half::fine])

        def risk(*place):
            return match.risk(*place, 1 / fine)
        for shrink in (1.25, 1.0, 0.7):
            sizes, bands = [], []
            pk, qk = p / k, q / k
            top_area = None
            mx, my = min(int(nu / pk), int(opt.max_side / p)), min(int(nv / qk), int(opt.max_side / q))
            for kx in range(mx, 0, -max(1, mx // 40)):         # 重复很多次时不必逐个试
                for ky in range(my, 0, -max(1, my // 40)):
                    bw = min(max(shrink * cell, 0.10 * kx * p, 24), 0.45 * kx * p, 640)
                    bh = min(max(shrink * cell, 0.10 * ky * q, 24), 0.45 * ky * q, 640)
                    if kx * pk + bw / k > nu or ky * qk + bh / k > nv:
                        continue
                    sizes.append((kx, ky, bw, bh))
            sizes.sort(key=lambda t: -(t[0] * t[1]))
            # 从大到小找第一个放得下的，再在它附近的大小里挑接缝最好的
            lst, bnd, keep = [], [], []
            I = cv2.integral((~valid).astype(np.uint8), sdepth=cv2.CV_64F)
            for kx, ky, bw, bh in sizes:
                if top_area and kx * ky < 0.72 * top_area:
                    break
                w, h, bwk, bhk = round(kx * pk), round(ky * qk), max(2, round(bw / k)), max(2, round(bh / k))
                if h + bhk > nv or w + bwk > nu:
                    continue
                s = I[h + bhk:, w + bwk:] - I[:-(h + bhk), w + bwk:] - I[h + bhk:, :-(w + bwk)] \
                    + I[:-(h + bhk), :-(w + bwk)]
                if s.min() > 0.002 * (h + bhk) * (w + bwk):
                    continue
                top_area = top_area or kx * ky
                lst.append((w, h, 0.5 * kx * ky / top_area))
                bnd.append((bwk, bhk))
                keep.append((kx, ky, bw, bh))
                if len(lst) >= 24:
                    break
            if lst:
                best = _choose_place(view, valid, lst, bnd, max(1, min(nu, nv) // 160), risk=risk)
                if best:
                    i = next(i for i, (l, bb) in enumerate(zip(lst, bnd))
                             if (l[0], l[1], *bb) == (best[1], best[2], best[5], best[6]))
                    kx, ky, bw, bh = keep[i]
                    break
        if best is None:
            raise lat.LatticeNotFound("可信范围内放不下一个完整的矩形重复区域。请换一块更平整、更大的区域")
    origin = org + dirs @ (np.array([best[3], best[4]]) * k)
    n_cells = abs(round(np.linalg.det(N)))
    if kx * ky * n_cells < 6:
        raise lat.LatticeNotFound(f"照片里的图案重复次数太少，只够取 {kx * ky * n_cells} 个重复单元，做出来会对不齐。"
                                  "请拍大一点的范围，让孔或花纹至少重复 6 次")
    lean = float(np.degrees(np.arctan2(*(B @ N[:, 0])[::-1])))
    if abs(lean) > 10:
        warnings.append(f"图案相对照片斜了 {lean:.0f}°，贴图里的皮纹或织纹方向也会跟着斜。最好把材料摆正再拍")
    info["选区"] = {"最小矩形单元像素": [round(p, 3), round(q, 3)], "单元内的格子数": n_cells,
                  "横向单元数": kx, "纵向单元数": ky, "两方向偏离直角度": round(shear, 3),
                  "贴图横向在照片里的倾斜角": round(lean, 2)}
    shortest = min(a, b)
    if min(kx * p, ky * q) < 6 * shortest:
        warnings.append(f"贴图里的重复单元偏少（约 {kx * p / a:.0f}×{ky * q / b:.0f} 个孔距），平铺后容易看出重复")
    exact = (kx * p, ky * q)
    size = (round(exact[0]), round(exact[1]))
    cells = N * np.array([kx, ky])                       # 列：贴图宽、高各跨过的格子
    dirs = cells / np.array(size, float)                 # 整块取整：每个输出像素对应的格子增量
    band = (int(round(bw)), int(round(bh)))

    def locate(nu, nv, step):
        return lat.invert_field(f, dirs, origin, nu, nv, step)
    return dict(size=size, exact=exact, band=band, locate=locate, cells=cells, origin=origin, dirs=dirs,
                basis=B, repeat=(kx, ky), shortest=shortest, longest=max(a, b), step=max(8, int(min(a, b) / 4)))

def _scale_spread(X, Y, s, ok):
    """照片各处的放大比例差多少：最大处和最小处之比减一。用平滑曲面算，不受局部误差影响。"""
    n = max(X.max() - X.min(), Y.max() - Y.min()) / 2 + 1e-9
    x, y = (X[ok] - X.mean()) / n, (Y[ok] - Y.mean()) / n
    T = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    c = np.linalg.lstsq(T, s[ok], rcond=None)[0]
    dx = c[1] + 2 * x[:, None] * c[3] + y[:, None] * c[4]
    dy = c[2] + x[:, None] * c[4] + 2 * y[:, None] * c[5]
    area = np.sqrt(np.abs(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]))
    lo, hi = np.percentile(area, (1, 99))
    return float(hi / max(lo, 1e-12) - 1)

def _random_plan(plane, opt, info, warnings, timer, least, nature, own):
    """随机路线：在可用区域里挑大小和位置，让重叠带两侧尽量接近。

    least 是边长至少占可用区域的多少，nature 见 region.nature，own 表示范围是使用者自己定的。
    """
    with timer.step("选区"):
        h, w = plane.image.shape[:2]
        k = max(1.0, max(h, w) / 900)
        view = cv2.resize(plane.image, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        H, W = view.shape[:2]
        sharp = np.empty((H, W), np.float32)            # 缩小图看不出虚焦，细节强弱要在原始大小下量
        lum = np.sqrt(np.maximum(plane.image @ LUMA, 0))
        cv2.resize(np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 1.2)), (W, H), sharp, interpolation=cv2.INTER_AREA)
        del lum
        angle, along = align.grain_direction(seam.display(view).mean(axis=2))
        turn = (angle + 45) % 90 - 45                  # 离横平竖直差多少度
        grain = None
        R = np.eye(2)
        cell = max(12, round(min(h, w) / region.CELLS))
        # 光照增益到了上下限的地方（几乎全黑或反光）校正不过来，尽量不选
        ok = cv2.resize(plane.usable.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        inside = np.ones((H, W), bool)
        area, grained = nature
        if align.parallel(angle, along, 0.8 * align.GRAIN if grained else align.GRAIN):      # 整张看是木纹，局部弱一点也算
            grain = "竖向" if abs(angle) > 45 else "横向"
            info["纹路走向"] = {"方向": grain, "一致程度": round(along, 2), "转正角度": round(turn, 2)}
        match = region.Match(plane.image, cell, grain is not None)
        if grain:
            if abs(turn) > 0.2:                        # 纹路没摆正，转正以后再取，接缝才对得上
                c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
                R = np.array([[c, -s], [s, c]])
                mid = np.array([(W - 1) / 2, (H - 1) / 2])
                M = np.c_[R, mid - R @ mid]
                view = cv2.warpAffine(view, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REFLECT)
                full = np.array([(w - 1) / 2, (h - 1) / 2])
                gh, gw = match.maps.shape[:2]
                grid = np.stack(np.meshgrid(np.arange(gw), np.arange(gh)), -1) * cell + (cell - 1) / 2
                match = match.at(*np.moveaxis((grid - full) @ R.T + full, -1, 0))
                sharp = cv2.warpAffine(sharp, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_REFLECT)
                inside = cv2.warpAffine(np.ones((H, W), np.float32), M, (W, H),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.99
                ok = inside & (cv2.warpAffine(ok.astype(np.float32), M, (W, H),
                                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.5)
        stride = max(1, min(H, W) // 100)

        def risk(*place):
            return match.risk(*place, k / cell)

        def choose(low_w, low_h, side=0, shape=99.0):
            """边长从整块缩到 low_w、low_h 倍。side 是最少多少像素，shape 是长边最多是短边的几倍。"""
            sizes, bands = [], []
            for fw in np.linspace(1.0, low_w, 16):
                for fh in np.linspace(1.0, low_h, 16):
                    bw = min(max(0.17 * w * fw, 48), 900, 0.3 * w * fw)
                    bh = min(max(0.17 * h * fh, 48), 900, 0.3 * h * fh)
                    tw = min(w * fw - bw - 4, opt.max_side)
                    th = min(h * fh - bh - 4, opt.max_side)
                    if min(tw, th) < side + k or max(tw, th) > shape * min(tw, th):
                        continue
                    sizes.append((int(tw / k), int(th / k), area * float(np.log(fw * fh))))
                    bands.append((max(2, int(bw / k)), max(2, int(bh / k))))
            return _choose_place(view, ok, sizes, bands, stride, sharp, risk, True) \
                or _choose_place(view, inside, sizes, bands, stride, sharp, risk, True)
        # 照片明暗差别大时，宁可小一点也要均匀；木纹有醒目的山形纹，太小了一眼就看出重复
        least = max(least, 0.55) if grain else least
        best = choose(least, least, region.SMALLEST)
        if best is None and not R[0, 1]:                      # 可用的地方本来就窄：照样尽量用满，长条不要截短
            best = choose(least, least)
        if best is None:           # 框窄、纹路又斜，转正以后放不下这么大的一块：长边缩到和短边差不多，短边尽量留着
            low = 0.1 * min(w, h) / w, 0.1 * min(w, h) / h
            best = choose(*low, region.SMALLEST, 3) or choose(*low, 0, 2) or choose(*low)
            if best is None:
                raise ValueError("可用的地方太窄，纹路又是斜的，转正以后放不下一块贴图。请把框画宽一点，或者用纹路摆正的照片")
        size = (min(opt.max_side, int(best[1] * k)), min(opt.max_side, int(best[2] * k)))
        band = (int(best[5] * k), int(best[6] * k))
        ox = min(best[3] * k, w - size[0] - band[0] - 1)
        oy = min(best[4] * k, h - size[1] - band[1] - 1)
        origin = np.floor(np.array([max(0, ox), max(0, oy)]))
    info["选区"] = {"起点像素": origin.tolist(), "贴图横向在照片里的倾斜角": round(turn, 2) if R[0, 1] else 0.0}
    if min(size) < region.SMALLEST:
        warnings.append(f"贴图只有 {size[0]}×{size[1]} 像素，平铺后重复会很明显。"
                        + ("请把框画大一点" if own and not opt.whole else "这张照片能用的地方太小，请换一张大一点的")
                        + ("，或者把纹路摆正再拍" if R[0, 1] else ""))
    elif own and max(size) < opt.max_side and size[0] * size[1] < 0.4 * w * h:
        share = f"{size[0] * size[1] / (w * h):.0%}"
        warnings.append(f"纹路斜了 {abs(turn):.0f} 度，转正以后只用上了所选范围的约 {share}（照片上画出来的那块）。"
                        "想用得更满，请把框的短边画宽一点，或者用纹路摆正的照片" if R[0, 1] else
                        f"所选范围里各处质感不太一致，只取了其中约 {share} 做贴图（照片上画出来的那块）。想用得更满，请选更均匀的地方")

    mid = np.array([(w - 1) / 2, (h - 1) / 2])

    def locate(nu, nv, step):
        u, v = np.meshgrid(np.arange(nu) * step, np.arange(nv) * step)
        p = np.stack([u, v], -1) + origin
        return p if R[0, 1] == 0 else (p - mid) @ R.T + mid
    return dict(size=size, exact=size, band=band, locate=locate, cells=None, step=64, grain=grain)

def _check_uniform(before, warnings):
    """照片本身的问题：偏色不均、部分虚焦或反光不同。这些靠算法补不回来，要提醒重拍。"""
    k = max(1.0, max(before.shape[:2]) / 1600)
    v = cv2.resize(before, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    d = seam.display(v)
    lum = d.mean(axis=2)
    n = 5
    H, W = lum.shape
    fine = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 1.5))
    cells = [(slice(i * H // n, (i + 1) * H // n), slice(j * W // n, (j + 1) * W // n))
             for i in range(n) for j in range(n)]
    detail = np.array([fine[c].mean() / max(lum[c].mean(), 1e-3) for c in cells])
    mean = np.array([v[c].reshape(-1, 3).mean(0) for c in cells])
    tint = np.log(np.maximum(mean, 1e-5) / np.maximum(mean.sum(1, keepdims=True), 1e-5))
    spread = float(np.ptp(tint, axis=0).max())
    ratio = float(np.percentile(detail, 95) / max(np.percentile(detail, 5), 1e-6))
    if spread > 0.10:
        warnings.append(f"照片不同位置的颜色相差较大（约 {spread:.0%}），平铺后会看出色带。"
                        "只调亮度去不掉，建议用均匀灯光重拍，或加拍一张灰卡（在“更多设置”里选）")
    if ratio > 1.8:
        warnings.append(f"照片各处的清晰度或反光强弱不一致（相差 {ratio:.1f} 倍），接缝两侧质感会不同。"
                        "可能是局部虚焦或反光造成的，建议重拍或换一块区域")
    return {"大范围颜色差": round(spread, 3), "清晰度差别倍数": round(ratio, 2)}

def _cell_statistics(ext, plan):
    """把所有格子叠在一起求平均，得到孔或纱线的典型样子；再算出图案里有多少是严格重复的。"""
    h, w = ext.shape[:2]
    k = max(1, int(plan["shortest"] / 40))
    small = cv2.resize(ext, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else ext
    g = lat.contrast_signal(small, 2.5 * plan["shortest"] / k)
    y, x = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    fx, fy = w / g.shape[1], h / g.shape[0]
    x, y = (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5
    d = plan["dirs"].astype(np.float32)
    s = np.stack([d[0, 0] * x + d[0, 1] * y, d[1, 0] * x + d[1, 1] * y], -1)
    n = int(np.clip(plan["shortest"] / k, 12, 48))
    i = np.floor((s - np.floor(s)) * n).astype(int) % n
    idx = i[..., 1] * n + i[..., 0]
    cnt = np.bincount(idx.ravel(), minlength=n * n)
    mean = (np.bincount(idx.ravel(), g.ravel(), n * n) / np.maximum(cnt, 1)).reshape(n, n)
    fit = mean[i[..., 1], i[..., 0]]
    # 孔本身总是严格重复的，要看孔以外的部分：编织物也重复，皮纹不重复
    hole = _hole_mask(mean)[0]
    rest = ~(cv2.dilate(np.tile(hole.astype(np.uint8), (3, 3)), np.ones((5, 5), np.uint8))[n:2 * n, n:2 * n] > 0)
    rest = rest[i[..., 1], i[..., 0]]
    explained = float(fit[rest].var() / max(g[rest].var(), 1e-9)) if rest.mean() > 0.1 else 1.0
    return mean, explained

def _hole_mask(mean):
    """平均格子里明显偏离底色的紧凑区域就是孔。返回 (格子里的孔, 占比, 孔中心)。"""
    base = np.median(mean)
    dev = mean - base
    k = np.unravel_index(np.argmax(np.abs(dev)), dev.shape)
    amp = dev[k]
    m = dev * np.sign(amp) > 0.4 * abs(amp)
    return m, float(m.mean()), np.sign(amp), abs(float(amp))

def _holes_per_cell(mean):
    """花纹重复一次里有几个孔。大小孔交替、孔成对排列时不止一个，那时“最近的孔距”不等于重复一次的距离。"""
    n = mean.shape[0]
    m = np.tile(_hole_mask(mean)[0].astype(np.uint8), (3, 3))
    _, _, stat, centre = cv2.connectedComponentsWithStats(m, connectivity=8)
    inside = ((centre[1:] >= n) & (centre[1:] < 2 * n)).all(axis=1)
    return int((inside & (stat[1:, 4] > 0.1 * stat[1:, 4].max(initial=1))).sum())

def _connected(m):
    """这块结构和相邻格子里的连成一片吗？是就说明它是缝线，不是孔。"""
    n = m.shape[0]
    k, lab, stat, _ = cv2.connectedComponentsWithStats(np.tile(m.astype(np.uint8), (3, 3)), connectivity=8)
    for i in range(1, k):
        rows, cols = np.nonzero(lab == i)
        if max(np.ptp(rows), np.ptp(cols)) >= 2 * n:
            return True
        # 差一点就连上的长条也是缝线：长度超过半格，而且比宽度长得多
        if len(rows) >= 0.02 * n * n:
            ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([rows, cols]))), 0) * 12) + 1
            if ev[1] > 0.6 * n and ev[1] > 3.5 * ev[0]:
                return True
    return False

def _find_holes(ext, plan, mean):
    """在拉直后的图里逐个找出孔的实际范围（而不是按理想位置画圆）。"""
    m, frac, sign, amp = _hole_mask(mean)
    h, w = ext.shape[:2]
    n = mean.shape[0]
    lum = np.log(np.maximum(ext.max(axis=2), 1e-3))
    period = plan["shortest"]
    f = max(1, int(period / 60))
    small = cv2.resize(lum, (w // f, h // f), interpolation=cv2.INTER_AREA)
    base = cv2.medianBlur((np.clip((small + 7) / 7, 0, 1) * 255).astype(np.uint8),
                          2 * int(min(period / f * 0.6, 120)) + 1).astype(np.float32) / 255 * 7 - 7
    rel = (small - base) * sign
    hh, ww = small.shape
    y, x = np.mgrid[0:hh, 0:ww].astype(np.float32)
    x, y = (x + 0.5) * w / ww - 0.5, (y + 0.5) * h / hh - 0.5
    d = plan["dirs"].astype(np.float32)
    s0, s1 = d[0, 0] * x + d[0, 1] * y, d[1, 0] * x + d[1, 1] * y
    grown = cv2.dilate(np.tile(m.astype(np.uint8), (3, 3)), np.ones((3, 3), np.uint8), iterations=max(1, n // 10))
    grown = grown[n:2 * n, n:2 * n] > 0
    near = grown[(np.floor((s1 - np.floor(s1)) * n).astype(int) % n), (np.floor((s0 - np.floor(s0)) * n).astype(int) % n)]
    core = m[(np.floor((s1 - np.floor(s1)) * n).astype(int) % n), (np.floor((s0 - np.floor(s0)) * n).astype(int) % n)]
    level = float(np.median(rel[core])) if core.any() else 0.0
    hole = near & (rel > 0.5 * level)
    hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    hole = cv2.resize(hole, (w, h), interpolation=cv2.INTER_LINEAR if f > 1 else cv2.INTER_NEAREST)
    margin = max(2, int(0.035 * period))
    guard = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2))
    zc = np.exp(2j * np.pi * (np.stack(np.nonzero(m)[::-1]) + 0.5) / n).mean(axis=1)
    centre = np.angle(zc) / (2 * np.pi)
    return hole.astype(np.float32), guard.astype(np.float32), centre

def _use_area(opt, area, spread, rgb, info):
    """采用推荐的区域。整张照片都均匀时不必裁。"""
    H, W = rgb.shape[:2]
    info["推荐区域"] = {"左上右下像素": [int(v) for v in area], "占照片": round((area[2] - area[0]) * (area[3] - area[1]) / (H * W), 2),
                    "起伏分": spread}
    return opt if area == (0, 0, W, H) else replace(opt, usable=area)

def _light_plane(rgb, opt, strength, timer):
    """取出要处理的平面，匀光、校正偏色。返回 (平面, 缩小的增益图, 分析范围像素, (匀光强度, 偏色强度))。

    strength 是 None 时（扫描件）：天然的深浅尽量原样保留，只有起伏大到平铺会看出格子，才压到刚好看不出来。
    """
    tint = opt.tint
    with timer.step("光照校正"):
        plane = Plane(rgb, opt)
        scale = (opt.light_scale or 0.25) * min(plane.image.shape[:2])
        log_light = lighting.estimate_light(plane.image, scale) if strength is None or strength > 0 else None
        if strength is None:
            strength = float(np.clip(1 - CALM / max(float(log_light.std()), 1e-6), 0, 1))
            strength = 0.0 if strength < 0.1 else round(strength, 2)
        tint = min(strength, 1.0) if tint is None else tint
        if strength > 0:
            gain = lighting.gain_map(log_light, log_light.shape, strength, opt.light_limits)
            up = cv2.resize(gain, plane.image.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            plane.image = plane.image * up[:, :, None]
        else:
            gain = np.ones((8, 8), np.float32)
        lo, hi = opt.light_limits
        plane.usable = (gain < hi * 0.98) & (gain > lo * 1.02)
        gain = np.repeat(gain[..., None], 3, axis=2)
        if tint > 0:
            t = lighting.tint_gain(plane.image, scale, tint)
            plane.image = plane.image * cv2.resize(t, plane.image.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            if gain.shape != t.shape:
                gain = cv2.resize(gain, t.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            gain = gain * t
    return plane, gain, scale, (strength, tint)

def _period(rgb):
    """整张照片里花纹的重复间距（像素）。没有可靠的重复就返回 None。"""
    try:
        found = lat.detect(rgb)
    except (lat.LatticeNotFound, np.linalg.LinAlgError):
        return None
    short, long = np.sort(np.linalg.norm(found.basis, axis=0))
    return float(long) if lat.is_regular(found.strength, found.support) and short >= FINE_PATTERN else None

def _try_lattice(plane, opt, info, warnings, timer):
    """按规则或混合路线规划。返回 (方案, 没做成的原因)，两者只有一个不是 None。"""
    kept = len(warnings)
    try:
        return _lattice_plan(plane, opt, info, warnings, timer), None
    except (lat.LatticeNotFound, np.linalg.LinAlgError) as e:
        del warnings[kept:]
        e.seen = info.pop("周期", None)                       # 找到过重复花纹，只是没法对齐
        info.pop("拉直前的变形像素", None)
        return None, e

def _without_lattice(e, opt, warnings):
    """格子路线做不成：指定了路线，或花纹很明显，就停下来说清楚；否则改走随机路线。"""
    if isinstance(e, np.linalg.LinAlgError):
        if opt.route != "自动":
            raise lat.LatticeNotFound("没有找到可靠的重复花纹，请把路线改成“随机”或“自动”") from None
        return
    if opt.route != "自动" or (e.seen or {}).get("明显程度", 0) > 0.35:
        raise e
    if e.seen:
        warnings.append(f"照片里有重复花纹，但没法按格子对齐（{e}）。已改按随机纹理处理，花纹在接缝处可能对不上")

def process(photo, opt: Options, flat=None, timer=None) -> Result:
    timer = timer or Timer()
    if opt.route not in ROUTES:
        raise ValueError(f"路线只能是 {'、'.join(sorted(ROUTES))}")
    region.check_size(photo)
    info, warnings = {}, []
    even = flat is None and not opt.scanned                       # 普通照片：光线不均匀，默认匀光、校正偏色
    wish = opt.light if opt.light is not None else 1.0 if even else None
    opt = replace(opt, tint=1.0 if opt.tint is None and even else opt.tint)
    rgb = photo
    if flat is not None:
        with timer.step("光照校正"):
            rgb = lighting.flat_field(rgb, flat)
            info["平场校正"] = True
    free = opt.usable is None and opt.corners is None and not opt.whole
    if free:
        with timer.step("推荐区域"):
            area, spread = region.recommend(rgb)
            opt = _use_area(opt, area, spread, rgb, info)
    plane, gain, scale, dose = _light_plane(rgb, opt, wish, timer)
    if plane.cropped:
        warnings.append(f"填的可用区域超出了照片（照片是 {photo.shape[1]}×{photo.shape[0]} 像素），已裁到照片以内，请核对坐标")

    route, plan = opt.route, None
    kept = len(warnings)
    if route != "随机":
        plan, why = _try_lattice(plane, opt, info, warnings, timer)
        if free and opt.usable and (plan is None or min(plan["exact"]) < 7 * plan["longest"]):
            # 推荐的区域里重复次数不够：先在整张照片上找规律，再推荐一块放得下 9 个重复的
            with timer.step("周期检测"):
                period = _period(rgb)
            if period:
                area, spread = region.recommend(rgb, (9 * period, 9 * period))
                old = plan, plane, gain, scale, dose, opt, dict(info), list(warnings)
                del warnings[kept:]                           # 第一块区域的提醒不算数了；退回去时 old 里另有一份
                opt = _use_area(replace(opt, usable=None), area, spread, rgb, info)
                plane, gain, scale, dose = _light_plane(rgb, opt, wish, timer)
                plan, why = _try_lattice(plane, opt, info, warnings, timer)
                if plan is None and old[0] is not None:
                    plan, plane, gain, scale, dose, opt, info, warnings = old
        if plan is None:
            _without_lattice(why, opt, warnings)
    if plan is None:
        route = "随机"
        small = np.sqrt(np.prod(plane.image.shape[:2]) / np.prod(rgb.shape[:2])) if free else 1.0
        with timer.step("选区"):
            # 自己画的框、四个角：只看里面，周围的桌面不能影响结果
            nature = region.nature(rgb if free or opt.whole else plane.image)
        # 使用者自己定的范围，尽量用满
        plan = _random_plan(plane, opt, info, warnings, timer, float(np.clip(0.30 / small, 0.40 if free else 0.60, 0.85)), nature, not free)

    (w, h), (bw, bh) = plan["size"], plan["band"]
    with timer.step("重采样"):
        step = plan["step"]
        nu, nv = (w + bw) // step + 5, (h + bh) // step + 5
        recipe = {}
        flat_nodes = plan["locate"](nu, nv, step)
        ext = _resample(rgb, plane.to_photo(flat_nodes), step, (h + bh, w + bw))
        def moved(shift):
            """位移加在采样坐标上，重新从原图取样，不对贴图做第二次重采样。"""
            ys, xs = np.arange(nv) * step, np.arange(nu) * step
            tx, ty = shift(*np.meshgrid(xs.astype(float), ys.astype(float)))
            new = np.stack([RectBivariateSpline(ys, xs, flat_nodes[..., k])(ty, tx, grid=False) for k in (0, 1)], -1)
            return new, _resample(rgb, plane.to_photo(new), step, (h + bh, w + bw))

        def closure():
            off = align.closure(ext, (w, h), (bw, bh), plan["shortest"])
            return off, max([np.hypot(*d) / plan["shortest"] for d in off if d] or [0.0])
        shift = None
        if plan["cells"] is not None:
            off, worst = closure()
            if 0.03 < worst < 0.4:
                # 整体差几个像素：均匀摊到整张贴图上，不到百分之一，看不出变形
                (ax, ay), (cx, cy) = (d or (0.0, 0.0) for d in off)
                new, ext2 = moved(lambda x, y: (x + ax * x / w + cx * y / h, y + ay * x / w + cy * y / h))
                old, ext = ext, ext2
                again = closure()[1]
                if again < 0.7 * worst:
                    flat_nodes = new
                    plan["exact"] = (plan["exact"][0] + ax, plan["exact"][1] + cy)
                    info["整体闭合修正像素"] = {"左右": [round(ax, 1), round(ay, 1)], "上下": [round(cx, 1), round(cy, 1)]}
                else:
                    ext = old
                del old, ext2
            shift, note = align.measure(ext, (w, h), (bw, bh), plan["shortest"])
        elif plan["grain"]:
            shift, note = align.grain(ext, (w, h), (bw, bh), plan["grain"] == "竖向")
        if plan["cells"] is not None or plan["grain"]:
            if note:
                info["接缝局部对齐"] = note
            if shift:
                flat_nodes, ext = moved(shift)
        if plan["cells"] is not None:
            off, worst = closure()
            info["接缝处花纹错位（占孔距）"] = [None if d is None else round(float(np.hypot(*d) / plan["shortest"]), 3) for d in off]
            if worst > 0.08:
                warnings.append(f"接缝两侧的花纹没有完全对上（差孔距的 {worst:.0%}），请放大看四角交汇处；"
                                "可能是重复规律没认准，或材料本身排列不齐")
        # 光照增益很平缓，单独按同样的几何取样，再乘上去
        gh, gw = gain.shape[:2]
        ph, pw = plane.image.shape[:2]
        gn = np.stack([(flat_nodes[..., 0] + 0.5) * gw / pw - 0.5, (flat_nodes[..., 1] + 0.5) * gh / ph - 0.5], -1)
        g = cv2.GaussianBlur(gain, (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)
        gv = cv2.remap(g, gn[..., 0].astype(np.float32), gn[..., 1].astype(np.float32), cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
        before = ext[:h, :w].copy()
        yy = np.arange(h + bh) / step
        xx = np.arange(w + bw) / step
        mx, my = np.meshgrid(xx.astype(np.float32), yy.astype(np.float32))
        ext *= cv2.remap(gv, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        del mx, my
        used = gv.mean(axis=2)
        near = opt.light_scale or 0.25
        # 选中的区域比照片小很多时，按整张照片估计的光照不够细，在区域内再匀一次；小得越多，力度越大
        extra = dose[0] * float(np.clip((0.75 - min(h, w) / min(plane.image.shape[:2])) / 0.25, 0, 1))
        reach = near * min(h, w)
        if plan["cells"] is not None:
            reach = max(reach, 3 * plan["longest"])          # 至少跨 3 个重复，免得把花纹本身匀掉
        if extra > 0.05 and reach < 0.5 * max(h, w):
            fine = lighting.estimate_light(ext, reach)
            again = lighting.gain_map(fine, fine.shape, extra, (0.7, 1.43))
            recipe["二次增益"] = again
            ext *= cv2.resize(again, ext.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
            info["区域内二次匀光"] = {"增益最小": round(float(again.min()), 3), "增益最大": round(float(again.max()), 3)}
        info["光照校正"] = {"强度": dose[0], "分析范围像素": round(scale), "偏色校正强度": dose[1],
                        "增益最小": round(float(used.min()), 3), "增益最大": round(float(used.max()), 3)}
        lo, hi = opt.light_limits
        if dose[0] > 0 and (used.max() >= hi * 0.98 or used.min() <= lo * 1.02):
            warnings.append("选中的区域里仍有过暗或反光的部分，光照校正到了上下限，建议改善布光后重拍")
        nodes = plane.to_photo(flat_nodes)
        recipe |= {"原图坐标": nodes, "网格间隔": step, "增益": gv, "尺寸": (w, h), "重叠带": (bw, bh)}
    analysis_shape = plane.image.shape
    plane.image = None

    hole = guard = None
    if plan["cells"] is not None:
        with timer.step("保护区域"):
            mean, explained = _cell_statistics(ext, plan)
            _, frac, _, amp = _hole_mask(mean)
            info["孔以外部分的重复比例"] = round(explained, 2)
            clear = frac < 0.4 and amp > 0.8
            lines = clear and _connected(_hole_mask(mean)[0])
            compact = clear and not lines and frac < 0.3
            if opt.period_mm and compact and _holes_per_cell(mean) > 1:
                warnings.append("花纹重复一次里可能有不止一个孔（大小孔交替，或孔成对排列），毫米尺寸可能不对。这种图案，孔距要填"
                                "花纹重复一次的最短距离（大孔量到最近的大孔，成对的孔量到下一对的同一个孔），也可以改用量长度")
            if route == "自动":
                route = "混合" if (compact or lines) and explained < 0.45 else "规则"
            if route == "混合":
                if compact:
                    hole, guard, centre = _find_holes(ext, plan, mean)
                elif lines:
                    # 砖缝这类连成网的线：不是避开，而是引导接缝沿着它走，少从砖面中间穿过
                    info["结构"] = "连成网的缝线（砖、瓷砖）"
                    guard = LINE_GUIDE * (1 - _find_holes(ext, plan, mean)[0])
                else:
                    warnings.append("没有找到清楚的孔或突出结构，接缝按差异最小处理，没有设保护区域")
    same = plan["cells"] is not None and "结构" not in info         # 每个重复都一样；砖和瓷砖不算，每块颜色本来就不同
    with timer.step("接缝"):
        tile, guard_t, s = seam.make_tile(ext, (w, h), (bw, bh), guard, plan.get("grain"), same)
        recipe |= {"左右接缝": s["seam_x"], "上下接缝": s["seam_y"]}
        if max(dose) > 0:
            rest = lighting.settle(tile, *(min(v, 1.0) for v in dose), least=plan.get("longest", 0),
                                   cells=plan["repeat"] if same else None, grain=plan.get("grain"))
            if rest is not None:
                tile = lighting.apply_wrapped(tile, rest)
                recipe["收尾增益"] = rest
                info["收尾匀光"] = {"增益最小": round(float(rest.min()), 3), "增益最大": round(float(rest.max()), 3)}
    with timer.step("检查"):
        line = seam.seam_lines(s["source"])
        info["接缝交叉位置"] = seam.crossing(s["source"], (bw, bh))
        info["最可疑位置"] = _worst(s, metrics.worst_spot(tile, line), (w, h), (bw, bh))
        vis = metrics.seam_visibility(tile, line)
        jump = metrics.border_jump(tile)
        _, low = metrics.low_frequency_map(tile)
        info["接缝显眼程度"] = {f"{k} 像素尺度" if k else "单像素": round(v[0], 2) for k, v in vis.items()}
        info["边界相邻像素差（与内部最大值之比）"] = [round(v, 2) for v in jump]
        info["缓慢明暗起伏"] = round(low, 4)
        info["融合改动的像素占比"] = round(float((s["mixed"] > 0.05).mean()), 4)
        info["细节强度（处理后/处理前）"] = round(metrics.fidelity(before, tile), 3)
        gap = np.concatenate([s["gap_x"], s["gap_y"]])
        info["接缝两侧质感差"] = {"平均": round(float(gap.mean()), 2), "最差一成": round(float(np.percentile(gap, 90)), 2)}
        if np.percentile(gap, 90) > 0.6:
            warnings.append("接缝有一段两侧的质感明显不同，请重点看“接缝最可疑处”")
        if hole is not None:
            hole = _compose(hole, s["source"], (w, h))
            expected = abs(round(np.linalg.det(plan["cells"])))
            hc = metrics.hole_check(hole, plan["cells"].astype(float), expected, centre)
            if hc and abs(hc["实有孔数"] - expected) <= max(1, 0.03 * expected) and hc["孔位偏差中位数"] < 0.06 * hc["孔距"]:
                if hc["实有孔数"] != expected:                # 逐个位置复查，免得把浅一点的孔当成缺孔
                    hc["实有孔数"] = expected - metrics.empty_sites(tile, plan["cells"].astype(float), centre)
                info["孔阵检查"] = hc
                if hc["实有孔数"] != expected:
                    warnings.append(f"孔数对不上：应有 {expected} 个，找到 {hc['实有孔数']} 个，请放大检查")
                if hc["孔位偏差最大"] > 0.12 * hc["孔距"]:
                    warnings.append(f"有的孔偏离应有位置较多（最多 {hc['孔位偏差最大']:.0f} 像素，孔距 {hc['孔距']:.0f}），请放大检查")
            else:
                info["孔阵检查"] = "孔的内容不一致，自动数孔不可靠，请人工查看"
                warnings.append("规则排列的小图案深浅不一，程序没法自动核对数量。如果是打孔材质，请看一下四角交汇处有没有缺孔、半个孔")
            crossed = float((guard_t[line] > 0.5).mean()) if line.any() else 0.0
            info["接缝穿过保护区域的比例"] = round(crossed, 4)
            if crossed > 0.02 and isinstance(info["孔阵检查"], dict):
                warnings.append(f"接缝有 {crossed:.0%} 从孔上穿过，请检查有没有拼坏的孔")
    info["照片均匀性"] = _check_uniform(tile if dose[1] > 0 else before, warnings)
    info["路线"] = route
    info["像素"] = {"宽": w, "高": h}
    info["重叠带像素"] = [bw, bh]
    ppm = plane.px_per_mm
    source = opt.scale_source
    if opt.ruler:
        source = f"照片上量了一段 {opt.ruler_mm:g} mm 的长度"
    if opt.corner_is_mm and opt.corners:
        source = "四点校正的已知矩形"
        if opt.px_per_mm:
            warnings.append("同时填了四角尺寸和每毫米像素，按四角尺寸计算，每毫米像素没有用上")
    if opt.period_mm and plan["cells"] is None:
        warnings.append("没有找到规则的孔或花纹，填写的最短孔距用不上")
    elif opt.period_mm:
        found = plan["shortest"] / opt.period_mm
        if ppm and abs(found / ppm - 1) > 0.015:
            warnings.append(f"两种标定对不上：按最短孔距算是每毫米 {found:.2f} 像素，另一种填法是 {ppm:.2f}，相差 "
                            f"{abs(found / ppm - 1):.1%}。已按最短孔距计算，请核对；错行排列时要量最近的两个孔，不一定是同一行的")
        ppm = found
        source = f"已知最短孔距 {opt.period_mm} mm"
    ex, ey = plan["exact"]
    if ppm:
        mm = (ex / ppm, ey / ppm)
        info["毫米"] = {"宽": round(mm[0], 3), "高": round(mm[1], 3)}
        info["每毫米像素"] = {"横向": round(w / mm[0], 4), "纵向": round(h / mm[1], 4)}
        info["标定"] = {"状态": "已标定", "来源": source or "使用者提供的每毫米像素数"}
        if plan["cells"] is not None:
            info["周期"]["长度毫米"] = [round(float(v) / ppm, 3) for v in np.linalg.norm(plan["basis"], axis=0)]
            info["选区"]["最小矩形单元毫米"] = [round(v / ppm, 3) for v in info["选区"]["最小矩形单元像素"]]
    else:
        info["毫米"] = {"宽": None, "高": None}
        info["每毫米像素"] = {"横向": None, "纵向": None}
        info["标定"] = {"状态": "未标定", "来源": ""}
    uv = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    pts = []
    for i in range(4):                                  # 轮廓跟着实际变形走
        for t in np.linspace(0, 1, 16, endpoint=False):
            pts.append(uv[i] * (1 - t) + uv[(i + 1) % 4] * t)
    pts = np.array(pts) / step
    poly = np.stack([RectBivariateSpline(np.arange(nv), np.arange(nu), nodes[..., j])(
        pts[:, 1], pts[:, 0], grid=False) for j in (0, 1)], -1)
    info["分析平面像素"] = [analysis_shape[1], analysis_shape[0]]
    return Result(tile, before, route, info, s["source"], s["mixed"], hole, poly, gain, warnings, recipe)

def _worst(s, spot, size, band):
    """接缝最可疑的位置：有质感突变就看突变最大的地方，否则看局部跳变最大的地方。"""
    def peak(v):
        k = max(3, len(v) // 40)
        m = np.convolve(v, np.ones(k) / k, mode="same")
        return int(np.argmax(m)), float(m.max())
    (y, gx), (x, gy) = peak(s["gap_x"]), peak(s["gap_y"])
    if max(gx, gy) < 0.35:
        return spot
    if gx >= gy:
        return [int(s["seam_x"][y]), y % size[1]]
    return [x, int(s["seam_y"][x])]

def _compose(ext, source, size):
    """按接缝的来源标记，把扩展图上的蒙版拼到贴图上。"""
    w, h = size
    right = (source & 1).astype(bool)
    down = (source & 2).astype(bool)
    y, x = np.mgrid[0:h, 0:w]
    return ext[y + h * down, x + w * right]
