"""规则结构的测量：找重复周期、测局部变形、选两个方向都能闭合的矩形区域。

坐标约定：x 向右，y 向下，像素中心是整数。周期和坐标全部用 64 位浮点，保留小数。
“格子坐标” s 指以重复向量为单位的坐标，相邻两个孔的 s 相差 1。
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.fft as sfft
import scipy.ndimage as ndi

from .color import luminance


class LatticeNotFound(ValueError):
    """图里没有可靠的重复结构，或者找不到能闭合的矩形区域。"""


def contrast_signal(rgb, sigma):
    """去掉大范围明暗、统一局部对比度后的灰度信号，周期检测都在它上面做。"""
    g = np.log(np.maximum(luminance(rgb), 1e-3)).astype(np.float32)
    f = max(1, int(sigma // 8))
    small = cv2.resize(g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    size = (g.shape[1], g.shape[0])
    low = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / f), size, interpolation=cv2.INTER_LINEAR)
    g = g - low
    small = cv2.resize(g * g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    std = np.sqrt(cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / f), size,
                             interpolation=cv2.INTER_LINEAR))
    return np.clip(g / (std + 0.05 * float(std.mean()) + 1e-6), -4, 4)


def autocorrelation(g, lag):
    """位移在 ±lag 以内的自相关，已修正重叠面积的影响。中心是 (lag, lag)。"""
    h, w = g.shape
    g = g - g.mean()
    shape = [sfft.next_fast_len(n + lag, real=True) for n in (h, w)]
    F = sfft.rfft2(g, s=shape, workers=-1)
    ac = sfft.irfft2(F.real ** 2 + F.imag ** 2, s=shape, workers=-1)
    iy = np.arange(-lag, lag + 1)
    c = ac[np.ix_(iy % shape[0], iy % shape[1])]
    c = c / np.outer(h - np.abs(iy), w - np.abs(iy))
    return c / c[lag, lag]


def _parabola(c, y, x):
    def off(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d >= 0 else float(np.clip(0.5 * (m - p) / d, -1, 1))
    return x + off(c[y, x - 1], c[y, x], c[y, x + 1]), y + off(c[y - 1, x], c[y, x], c[y + 1, x])


def reduce_basis(B):
    """把两个重复向量换成最短的一组，并让第一个大致朝右、第二个大致朝下。"""
    a, b = B[:, 0].copy(), B[:, 1].copy()
    while True:
        if a @ a > b @ b:
            a, b = b, a
        k = round((a @ b) / (a @ a))
        if k == 0:
            break
        b = b - k * a
    if abs(a[0]) < abs(b[0]):
        a, b = b, a
    a = a if a[0] > 0 else -a
    b = b if a[0] * b[1] - a[1] * b[0] > 0 else -b
    return np.stack([a, b], 1)


def _score(c, lag, B, reach):
    """格点上的平均相关，以及它比格子中间高出多少。

    三个半格位置（横、竖、对角）都要明显低于格点才算重复。只看平均会把砖缝这类长直线
    误认成重复：沿着直线挪多远都很像。
    """
    n = int(np.ceil(reach / max(np.linalg.norm(B, axis=0).min(), 1))) + 1
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    ij = np.stack([i.ravel(), j.ravel()]).astype(float)
    p = B @ ij
    ok = (np.hypot(*p) < reach) & (ij != 0).any(0)
    if ok.sum() < 4:
        return -1.0, -1.0

    def at(q):
        q = q[:, (np.abs(q) < lag - 1).all(0)]
        return c[np.round(q[1]).astype(int) + lag, np.round(q[0]).astype(int) + lag]
    on = float(at(p[:, ok]).mean())
    off = [float(at((p + B @ np.array([[u], [v]]))[:, ok]).mean()) for u, v in ((0.5, 0.5), (0.5, 0), (0, 0.5))]
    return on, on - max(off)


def _merit(on, diff):
    """综合得分：相关程度，乘以格点是否突出。"""
    return on * min(1.0, diff / max(0.22 * on, 1e-6)) if on > 0 and diff > 0 else 0.0


@dataclass
class Lattice:
    basis: np.ndarray        # 两个重复向量（列），原图像素
    strength: float          # 0～1，越大重复结构越明显
    contrast: float
    support: float = 9.9     # 照片四个半边里最差的一处，重复结构有多突出


def _detect_at(g, max_lag):
    h, w = g.shape
    lag = int(min(max_lag, min(h, w) * 0.55))
    if lag < 16:
        return None
    c = autocorrelation(g, lag)
    cs = cv2.GaussianBlur(c, (0, 0), 1.0)
    peak = ndi.maximum_filter(cs, size=7)
    ys, xs = np.nonzero((cs == peak))
    r = np.hypot(xs - lag, ys - lag)
    keep = (r > 5) & (xs > 2) & (ys > 2) & (xs < 2 * lag - 2) & (ys < 2 * lag - 2) \
        & ((ys > lag) | ((ys == lag) & (xs > lag)))
    ys, xs, r = ys[keep], xs[keep], r[keep]
    v = cs[ys, xs]
    if len(v) < 2 or v.max() < 0.05:
        return None
    strong = v > max(0.04, 0.35 * v.max())
    ys, xs, r, v = ys[strong], xs[strong], r[strong], v[strong]
    pick = np.unique(np.r_[np.argsort(r)[:28], np.argsort(-v)[:28]])
    pts = np.array([_parabola(cs, ys[i], xs[i]) for i in pick]) - lag
    near = ndi.maximum_filter(cs, size=3)
    found = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            B = np.stack([pts[i], pts[j]], 1)
            area = abs(np.linalg.det(B))
            la, lb = np.linalg.norm(B, axis=0)
            if area < 0.25 * la * lb or area < 30:
                continue
            B = reduce_basis(B)
            reach = min(lag - 2, 3.2 * np.linalg.norm(B, axis=0).max())
            on, diff = _score(near, lag, B, reach)
            if on > 0 and diff > 0:
                found.append((on, diff, area, B))
    if not found:
        return None
    best = max(_merit(f[0], f[1]) for f in found)
    good = [f for f in found if _merit(f[0], f[1]) >= 0.86 * best]
    on, diff, _, B = min(good, key=lambda f: f[2])
    # 用附近所有的峰做最小二乘，得到小数精度的周期
    for reach in (2.5, 4.5):
        n = 8
        ij, p = [], []
        for a in range(-n, n + 1):
            for b in range(-n, n + 1):
                q = B @ (a, b)
                if (a, b) == (0, 0) or np.hypot(*q) > reach * np.linalg.norm(B, axis=0).max():
                    continue
                x0, y0 = np.round(q + lag).astype(int)
                m = 4
                if not (m + 1 < x0 < 2 * lag - m - 1 and m + 1 < y0 < 2 * lag - m - 1):
                    continue
                patch = cs[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1]
                dy, dx = np.unravel_index(np.argmax(patch), patch.shape)
                if patch[dy, dx] < 0.3 * on or dy in (0, 2 * m) or dx in (0, 2 * m):
                    continue
                ij.append((a, b))
                p.append(np.array(_parabola(cs, y0 - m + dy, x0 - m + dx)) - lag)
        if len(ij) >= 4 and np.linalg.matrix_rank(np.array(ij, float)) == 2:
            B = np.linalg.lstsq(np.array(ij, float), np.array(p), rcond=None)[0].T
    return on, diff, B


def _support(g, B):
    """重复规律在左右、上下四个半边是否都成立，返回最差半边的峰值突出程度。

    真正规则的图案处处成立，一般在 1.7 以上；大理石、皮纹偶然相似的地方只在局部成立。
    """
    h, w = g.shape
    short = float(np.linalg.norm(B, axis=0).min())
    r, R = max(2, int(0.05 * short)), max(5, int(0.35 * short))
    halves = ((slice(0, h), slice(0, w // 2)), (slice(0, h), slice(w // 2, w)),
              (slice(0, h // 2), slice(0, w)), (slice(h // 2, h), slice(0, w)))
    worst = []
    for sl in halves:
        part = g[sl]
        lag = int(min(part.shape) * 0.6)
        c = autocorrelation(part, lag)
        peaks = []
        for v in (B[:, 0], B[:, 1], B[:, 0] + B[:, 1], B[:, 0] - B[:, 1]):
            if np.abs(v).max() > lag - 8:
                continue
            y, x = int(round(v[1])) + lag, int(round(v[0])) + lag
            top = c[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].max()
            ring = c[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
            peaks.append((top - np.median(ring)) / (ring.std() + 1e-6))
        if len(peaks) >= 2:
            worst.append(float(np.min(peaks)))
    return min(worst) if len(worst) >= 2 else 0.0


def _refine(views, B):
    """用相隔好几个重复的位置再校准一次周期：隔得越远，同样的读数误差分摊下来越小。"""
    short, longest = (fn(np.linalg.norm(B, axis=0)) for fn in (np.min, np.max))
    g, k = next((v for v in views if short / v[1] >= 8), views[-1])
    lag = int(0.6 * min(g.shape))
    c = cv2.GaussianBlur(autocorrelation(g, lag), (0, 0), 1.0)
    n = 12
    i, j = (v.ravel() for v in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)))
    use = (j > 0) | ((j == 0) & (i > 0))
    ij = np.stack([i[use], j[use]], 1).astype(float)
    r = int(np.clip(0.12 * short / k, 2, 12))
    Bk = B / k
    for reach in (1.6, 2.6, 4.5, 8.0):                    # 从近到远，每一步的预测都足够准
        p = ij @ Bk.T
        near = (np.abs(p) < lag - r - 2).all(1) & (np.hypot(*p.T) < reach * longest / k)
        got, at, weight = [], [], []
        for q, (x, y) in zip(ij[near], np.round(p[near]).astype(int) + lag):
            box = c[y - r:y + r + 1, x - r:x + r + 1]
            dy, dx = np.unravel_index(int(np.argmax(box)), box.shape)
            if dy in (0, 2 * r) or dx in (0, 2 * r) or box[dy, dx] < 0.04:
                continue
            got.append(q)
            at.append(np.array(_parabola(c, y - r + dy, x - r + dx)) - lag)
            weight.append(float(box[dy, dx] - np.median(box)))
        if len(got) < 3 or np.linalg.matrix_rank(np.array(got)) < 2:
            continue
        w = np.sqrt(np.maximum(weight, 1e-6))[:, None]
        new = np.linalg.lstsq(np.array(got) * w, np.array(at) * w, rcond=None)[0].T
        if np.abs(np.linalg.solve(Bk, new) - np.eye(2)).max() < 0.03:
            Bk = new
    return Bk * k


def _full_repeat(views, B):
    """检查是不是只找到了半个重复。

    错缝铺的砖，挪半块砖也有点像，但挪一整块才真的一样。正常情况下离得近的格点更像；
    如果近处有一个反而明显不如远处的每一个，就说明完整的重复要大一倍。
    """
    one = [(1, j) for j in (-1, 0, 1)]
    two = [(2, j) for j in (-1, 0, 1)]
    flip = lambda v: [(b, a) for a, b in v]
    cases = (((2, 0), (0, 1)), one, two), (((1, 0), (0, 2)), flip(one), flip(two)), \
        (((1, 1), (1, -1)), [(1, 0), (0, 1)], [(1, 1), (1, -1), (2, 0), (0, 2)])
    for _ in range(2):
        short, longest = (fn(np.linalg.norm(B, axis=0)) for fn in (np.min, np.max))
        g, k = next((v for v in views if short / v[1] >= 8), views[-1])
        lag = int(min(3.3 * longest / k + 8, 0.6 * min(g.shape)))
        c = ndi.maximum_filter(autocorrelation(g, lag), size=2 * max(1, int(0.04 * short / k)) + 1)

        def like(points):
            p = np.array(points, float) @ B.T / k
            p = np.round(p[(np.abs(p) < lag - 1).all(1)]).astype(int)
            return c[p[:, 1] + lag, p[:, 0] + lag]
        best = None
        for sub, near, far in cases:
            a, b = like(far), like(near)
            if len(a) < 2 or len(b) < len(near) or a.mean() <= 0.08:
                continue
            ratio = float(b.min() / max(a.min(), 1e-6))
            if best is None or ratio < best[0]:
                best = ratio, np.array(sub, float).T
        if best is None or best[0] > 0.7:
            return B
        B = reduce_basis(B @ best[1])
    return B


def is_regular(strength, support):
    """图案够不够规则，可以按格子对齐。门槛由真实样张定出：规则织物和砖墙都通过，大理石和皮革都不通过。"""
    return (strength >= 0.18 and support >= 1.5) or (strength >= 0.12 and support >= 2.2) \
        or (strength >= 0.05 and support >= 3.0)


def detect(rgb, max_period=None):
    """找出两个方向的重复向量。缩小的整图和原始大小的中心部分各找一次，再放到整图上比较。"""
    h, w = rgb.shape[:2]
    f = max(1.0, max(h, w) / 1600)
    whole = rgb if f == 1 else cv2.resize(rgb, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    # 大窗口适合一般花纹；每块砖深浅不同的砖墙、瓷砖要用小窗口，否则会把几块砖当成一个重复
    views = [(contrast_signal(whole, min(whole.shape[:2]) / n), f) for n in (8, 25)]
    if f > 1.4:
        n = 1536
        y0, x0 = max(0, (h - n) // 2), max(0, (w - n) // 2)
        part = rgb[y0:y0 + n, x0:x0 + n]
        views.append((contrast_signal(part, min(part.shape[:2]) / 8), 1.0))
    tries = []
    for g, k in views:
        s = min(g.shape)
        res = _detect_at(g, (max_period * 3 / k) if max_period else s * 0.5)
        if res:
            on, diff, B = res
            B = reduce_basis(B)
            # 花纹在整图上太细时，就在原始大小的中心部分验证
            fine = np.linalg.norm(B, axis=0).min() * k / f < 8
            check, kc = views[-1] if fine else (g, k) if k == f else views[0]
            tries.append((_merit(on, diff), _support(check, B * k / kc), diff, B * k))
    if not tries:
        raise LatticeNotFound("没有找到重复的图案")

    def worth(t):
        return t[0] * float(np.clip(t[1], 0.1, 3.0))
    top = max(map(worth, tries))
    s, sup, diff, B = min((t for t in tries if worth(t) >= 0.7 * top), key=lambda t: abs(np.linalg.det(t[3])))
    B = _full_repeat(views, B)
    B = _refine(views, B)
    return Lattice(B, float(np.clip(s, 0, 1)), float(diff), float(sup))


# ---------------------------------------------------------------- 局部变形

@dataclass
class Field:
    """格子坐标场：在稀疏网格上记录每个位置的 s，以及测量是否可信。"""
    xs: np.ndarray
    ys: np.ndarray
    s: np.ndarray            # (ny, nx, 2)
    quality: np.ndarray      # (ny, nx)，0～1
    basis: np.ndarray        # 可信范围内的平均重复向量

    def spline(self):
        from scipy.interpolate import RectBivariateSpline
        return [RectBivariateSpline(self.ys, self.xs, self.s[..., k], kx=3, ky=3) for k in (0, 1)]


def _unwrap(phase, quality):
    """从最可信的位置向外逐圈展开相位，避免 2π 跳变。先走可信度高的地方，再补低的。"""
    out = np.zeros(phase.shape)
    done = np.zeros(phase.shape, bool)
    seed = np.unravel_index(np.argmax(quality), quality.shape)
    out[seed], done[seed] = phase[seed], True
    levels = [quality >= np.quantile(quality, q) for q in (0.75, 0.5, 0.25, 0.1)] + [np.ones_like(done)]
    for allowed in levels:
        while True:
            grew = False
            for axis, move in ((0, 1), (0, -1), (1, 1), (1, -1)):
                near = np.roll(done, move, axis)
                edge = [slice(None)] * 2
                edge[axis] = 0 if move == 1 else -1
                near[tuple(edge)] = False                   # 不跨图像边缘
                new = near & ~done & allowed
                if new.any():
                    ref = np.roll(out, move, axis)[new]
                    out[new] = phase[new] - 2 * np.pi * np.round((phase[new] - ref) / (2 * np.pi))
                    done |= new
                    grew = True
            if not grew:
                break
    return out


def _poly_terms(x, y, degree):
    return np.stack([x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)


def _fit_poly(X, Y, val, weight, degree):
    T = _poly_terms(X.ravel(), Y.ravel(), degree)
    sw = np.sqrt(weight.ravel())[:, None]
    coef = np.linalg.lstsq(T * sw, val.reshape(-1, val.shape[-1]) * sw, rcond=None)[0]
    return (T @ coef).reshape(val.shape)


def measure_field(rgb, lattice, smooth=1.6, rounds=4, valid=None, max_degree=4):
    """测量每个位置的格子坐标，也就是照片残余的透视和弯曲。

    做法：图案重复时，它的每个谐波在局部是一个平面波；比较局部相位和理想格子的相位，
    就得到该处的位移，精度可以到百分之一个周期。smooth 是平均窗口，单位是周期。
    """
    H, W = rgb.shape[:2]
    B = lattice.basis.copy()
    period = float(np.sqrt(abs(np.linalg.det(B))))
    longest = float(np.linalg.norm(B, axis=0).max())
    # 分析时把周期缩到 12～28 像素；重复次数很多的大图取小一些，结果够准而且快
    f = max(1.0, min(period / 12, max(period / 28, np.sqrt(H * W / 2.5e6))))
    # 要给出确切的目标大小：只给倍数时，实际倍数和 W/w 差零点几个百分点，整张图会累积出几个像素的漂移
    small = cv2.resize(rgb, (round(W / f), round(H / f)), interpolation=cv2.INTER_AREA) if f > 1 else rgb
    h, w = small.shape[:2]
    fx, fy = W / w, H / h
    p = period / f
    count = min(H, W) / longest
    if count < 10:
        # 重复次数少时，每块砖自己的花色会盖过规律；只留砖缝、孔缘这类细结构
        g = contrast_signal(small, 0.12 * p)
        g = np.clip(g / (1.4826 * float(np.median(np.abs(g))) + 1e-6), -3, 3).astype(np.float32)
    else:
        g = contrast_signal(small, 2.5 * p)
    keep = np.ones((h, w), np.float32)
    if valid is not None:
        x0, y0, x1, y1 = valid
        keep[:] = 0
        keep[max(0, round(y0 / fy)):round(y1 / fy), max(0, round(x0 / fx)):round(x1 / fx)] = 1
    g = g * keep
    d = max(1, int(p / 5))                  # 解调后只剩缓慢变化的量，先按 d×d 平均再模糊
    step = max(1, int(max(p / 3, max(h, w) / 300)) // d) * d
    ny, nx = -(-h // d), -(-w // d)
    sub = step // d
    gx = (np.arange(0, nx, sub) * d + (d - 1) / 2).astype(float)
    gy = (np.arange(0, ny, sub) * d + (d - 1) / 2).astype(float)
    GX, GY = np.meshgrid(gx, gy)
    OX, OY = (GX + 0.5) * fx - 0.5, (GY + 0.5) * fy - 0.5        # 小图坐标 → 原图坐标
    cx, cy = W / 2, H / 2
    Gm = np.linalg.inv(B)
    shift = np.zeros(GX.shape + (2,))       # 各轮累计的修正量，以周期为单位
    sig = max(smooth * p, step, min(0.9 * longest / f, min(h, w) / 7))

    def pool(a):
        """按 d×d 平均再模糊，取出网格点上的值。"""
        a = cv2.copyMakeBorder(a, 0, ny * d - h, 0, nx * d - w, cv2.BORDER_CONSTANT, value=0)
        a = cv2.resize(a, (nx, ny), interpolation=cv2.INTER_AREA) if d > 1 else a
        return a

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sig / d, borderType=cv2.BORDER_CONSTANT)[::sub, ::sub]

    norm = blur(pool(keep))
    energy = blur(pool(g * g)) + 1e-6
    # 重复次数少时测量点少，只允许透视一级的平缓变形，免得把花色差别当成变形
    top_degree = min(max_degree, 4 if count >= 10 else 3 if count >= 7 else 2 if count >= 3.5 else 1)
    local = float(np.clip((count - 6) / 8, 0, 1)) if max_degree == 4 else 0.0
    waves = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2), (2, -1), (1, -2),
             (2, 2), (2, -2), (3, 0), (0, 3), (3, 1), (1, 3), (3, -1), (1, -3), (4, 0), (0, 4)]
    Gs = np.linalg.inv(B / f)
    waves = [k for k in waves if np.hypot(*(np.array(k) @ Gs)) <= 0.35]    # 频率太高的谐波不可靠
    if h * w > 6e6:
        waves = waves[:10]
    if len(waves) < 2:
        raise LatticeNotFound("图案太细，超出了可以测量的范围")

    def lerp(n, grid):
        t = np.clip((n - grid[0]) / max(grid[1] - grid[0], 1e-9) if len(grid) > 1 else n * 0.0,
                    0, len(grid) - 1)
        i = np.minimum(t.astype(int), max(len(grid) - 2, 0))
        return i, np.minimum(i + 1, len(grid) - 1), t - i

    ix0, ix1, tx = lerp(np.arange(w, dtype=float), gx)
    colx = (np.arange(w) + 0.5) * fx - 0.5 - cx

    def demodulate(ks):
        """把图像乘以各谐波的反相波并平均，结果的相位就是局部位移。"""
        out = {k: np.empty((ny, nx), np.complex64) for k in ks}
        rows = max(d, (256 // d) * d)

        def work(r0):
            r = np.arange(r0, min(h, r0 + rows))
            iy0, iy1, ty = lerp(r.astype(float), gy)
            ty = ty[:, None, None]
            a = shift[iy0] * (1 - ty) + shift[iy1] * ty
            a = a[:, ix0] * (1 - tx[:, None]) + a[:, ix1] * tx[:, None]
            oy = ((r + 0.5) * fy - 0.5 - cy)[:, None]
            s0 = a[..., 0] + Gm[0, 0] * colx + Gm[0, 1] * oy
            s1 = a[..., 1] + Gm[1, 0] * colx + Gm[1, 1] * oy
            part = g[r0:r0 + len(r)]
            n = -(-len(r) // d)
            for k in ks:
                t = -(k[0] * s0 + k[1] * s1)
                re, im = cv2.polarToCart(part, ((t - np.floor(t)) * 2 * np.pi).astype(np.float32))
                pad = (0, n * d - len(r), 0, nx * d - w)
                re = cv2.copyMakeBorder(re, *pad, cv2.BORDER_CONSTANT, value=0)
                im = cv2.copyMakeBorder(im, *pad, cv2.BORDER_CONSTANT, value=0)
                if d > 1:
                    re = cv2.resize(re, (nx, n), interpolation=cv2.INTER_AREA)
                    im = cv2.resize(im, (nx, n), interpolation=cv2.INTER_AREA)
                out[k][r0 // d:r0 // d + n] = re + 1j * im
        with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            list(ex.map(work, range(0, h, rows)))
        res = {}
        for k, a in out.items():
            D = blur(np.ascontiguousarray(a.real)) + 1j * blur(np.ascontiguousarray(a.imag))
            res[k] = (D, 2 * np.abs(D) ** 2 / (energy * np.maximum(norm, 1e-6)))
        return res

    qual = None
    for it in range(rounds):
        res = demodulate(waves)
        # 选两个最强且线性无关的谐波，优先行列式为 1 的组合
        power = {k: float(np.percentile(q, 70)) for k, (D, q) in res.items()}
        ks = sorted(power, key=power.get, reverse=True)
        waves = ks[:8 if h * w < 1.2e7 else 5]      # 后面几轮只用最强的几个谐波
        k1 = ks[0]
        k2 = max((k for k in ks if k1[0] * k[1] - k1[1] * k[0] != 0),
                 key=lambda k: power[k] / abs(k1[0] * k[1] - k1[1] * k[0]))
        K = np.array([k1, k2], float)
        ph = np.stack([_unwrap(np.angle(res[k][0]), res[k][1]) for k in (k1, k2)], -1) / (2 * np.pi)
        delta = np.einsum("ij,...j->...i", np.linalg.inv(K), ph)
        if it == rounds - 1:
            A = np.zeros(delta.shape + (2,))
            b = np.zeros(delta.shape)
            for k, (D, q) in res.items():
                kv = np.array(k, float)
                a = np.angle(D) / (2 * np.pi)
                pred = delta @ kv
                r = a - pred
                r0 = np.angle(np.sum(q ** 2 * np.exp(2j * np.pi * r))) / (2 * np.pi)   # 该谐波自己的固定相位
                r = r - r0
                r -= np.round(r)
                ww = q ** 2 * (np.abs(r) < 0.2)
                A += ww[..., None, None] * np.outer(kv, kv)
                b += (ww * r)[..., None] * kv
            A += 1e-6 * np.eye(2)
            delta = delta + np.linalg.solve(A, b[..., None])[..., 0]
        q = np.clip(sum(sorted((v[1] for v in res.values()), key=lambda v: -np.percentile(v, 70))[:4]), 0, 1)
        q = q * (norm > 0.45)
        good = q > 0.3 * np.percentile(q[norm > 0.9] if (norm > 0.9).any() else q, 80)
        wt = np.where(good, q, 0) + 1e-9
        nxy = max(W, H) / 2
        PX, PY = (OX - cx) / nxy, (OY - cy) / nxy
        # 先假设照片是平整的，加一级弯曲要能明显减小误差才采用；照片边缘只看得到半个图案，会有假的变形
        whole = shift + delta
        trial = [_fit_poly(PX, PY, whole, wt, n) for n in range(min(1 + it, top_degree) + 1)]
        miss = [float(np.percentile(np.hypot(*np.moveaxis((whole - t)[good] @ B.T, -1, 0)), 70)) for t in trial] \
            if good.any() else [0.0]
        enough = next(n for n, v in enumerate(miss) if v <= min(miss) + (0.008 if count < 10 else 0.004) * period)
        fit = trial[enough]
        # 可信处用实测值，不可信处用平滑曲面外推
        if it >= rounds - 2:
            resid = whole - fit
            good &= (np.abs(resid) < 0.35).all(-1) & (np.hypot(*np.moveaxis(resid @ B.T, -1, 0)) < 0.35 * period)
            m = good.astype(np.float64)
            sg = max(1.0, 0.8 * p / step)
            den = ndi.gaussian_filter(m, sg)
            fill = np.stack([ndi.gaussian_filter(np.where(good, resid[..., k], 0), sg) for k in (0, 1)], -1)
            resid = np.where(good[..., None], resid, 0) * den[..., None] + fill * (1 - den[..., None])
            # 可信度低的地方少信实测、多信平滑曲面
            trust = q / (q + 0.12)
            # 平整的扫描件上，残差只是皮纹造成的噪声；残差明显大于噪声时才当成真的变形
            size = float(np.sqrt(np.mean((resid[good] @ B.T) ** 2))) if good.any() else 0.0
            real = size ** 2 / (size ** 2 + (0.012 * period) ** 2)
            resid = resid * ndi.gaussian_filter(trust, sg)[..., None] * local * real
            total = fit + resid
        else:
            total = fit
        shift = total
        qual = q * good
    # 零星的低可信小块被可信区域包围时，用周围的平滑结果就够了，不必绕开
    solid = qual > 0
    r = max(1, int(np.ceil(1.2 * longest / f / step)))
    pad = np.pad(solid, r, mode="edge")
    closed = ndi.binary_closing(pad, iterations=r)[r:-r, r:-r]
    if solid.any():
        qual = np.where(closed & ~solid, 0.2 * np.median(qual[solid]), qual)
    grid_s = np.stack([OX - cx, OY - cy], -1) @ Gm.T + shift
    # 可信范围内的平均重复向量：s 对 (x, y) 的最小二乘斜率
    wt = (qual.ravel() ** 2)[:, None]
    T = np.stack([np.ones(OX.size), OX.ravel() - cx, OY.ravel() - cy], -1)
    sw = np.sqrt(wt)
    coef = np.linalg.lstsq(T * sw, grid_s.reshape(-1, 2) * sw, rcond=None)[0]
    if solid.sum() < 6 or abs(np.linalg.det(coef[1:].T @ lattice.basis)) < 0.2:
        raise LatticeNotFound("没有找到可靠的重复花纹，请把路线改成“随机”，或换一块区域")
    Bm = np.linalg.inv(coef[1:].T)
    # 平均重复向量不会和整图检测的结果差很多；差多了说明测量被花色带偏，换更保守的模型
    if np.abs(np.linalg.solve(lattice.basis, Bm) - np.eye(2)).max() > 0.04:
        if max_degree > 1:
            return measure_field(rgb, lattice, smooth, rounds, valid, max_degree=max_degree // 2)
        flat = np.stack([OX - cx, OY - cy], -1) @ np.linalg.inv(lattice.basis).T
        return Field(OX[0], OY[:, 0], flat, np.where(norm > 0.45, 1.0, 0.0), lattice.basis)
    return Field(OX[0], OY[:, 0], grid_s, qual, Bm)


# ---------------------------------------------------------------- 选区

def rectangular_units(B, max_index=8, tol_deg=2.0):
    """列出两个方向接近垂直的重复单元，不倾斜、角度准、面积小的排在前面。"""
    n = np.arange(-max_index, max_index + 1)
    i, j = np.meshgrid(n, n)
    v = np.stack([i.ravel(), j.ravel()])
    v = v[:, np.gcd(v[0], v[1]) == 1]
    p = B @ v
    L = np.hypot(*p)
    right = (p[0] > 0) & (np.abs(p[1]) <= p[0] * 1.0001)
    down = (p[1] > 0) & (np.abs(p[0]) <= p[1] * 1.0001)
    out = []
    for a in np.nonzero(right)[0]:
        cos = (p[:, a] @ p[:, down]) / (L[a] * L[down])
        for idx in np.nonzero(np.abs(cos) < np.sin(np.radians(tol_deg)))[0]:
            b = np.nonzero(down)[0][idx]
            shear = float(np.degrees(np.arcsin(cos[idx])))
            tilt = float(np.degrees(np.arctan2(p[1, a], p[0, a])))
            out.append((L[a] * L[b], abs(shear), np.stack([v[:, a], v[:, b]], 1), shear, tilt))
    # 首先要和照片横平竖直：皮纹、织纹有方向，斜着选会让贴图里的纹理也跟着斜；
    # 其次接近直角、单元小。一两度的直角偏差多半来自透视，可以校正。
    out.sort(key=lambda t: np.sqrt(t[0]) * (1 + t[1] ** 2) * (1 + (t[4] / 8) ** 2))
    return [t[:4] for t in out]


def invert_field(field, unit_vectors, origin, nu, nv, step):
    """矩形平面上的规则网格 → 照片坐标。unit_vectors 的列是每前进一个像素时 s 的变化。"""
    sp = field.spline()
    u, v = np.meshgrid(np.arange(nu) * step, np.arange(nv) * step)
    s = origin + u[..., None] * unit_vectors[:, 0] + v[..., None] * unit_vectors[:, 1]
    B = field.basis
    c = np.average(np.stack([sp[k](field.ys, field.xs) for k in (0, 1)], -1).reshape(-1, 2),
                   axis=0, weights=field.quality.ravel() ** 2 + 1e-12)
    X, Y = np.meshgrid(field.xs, field.ys)
    wq = field.quality.ravel() ** 2 + 1e-12
    c0 = np.array([np.average(X.ravel(), weights=wq), np.average(Y.ravel(), weights=wq)])
    p = c0 + (s - c) @ B.T
    x0, x1, y0, y1 = field.xs[0], field.xs[-1], field.ys[0], field.ys[-1]
    for _ in range(12):
        q = np.stack([np.clip(p[..., 0], x0, x1), np.clip(p[..., 1], y0, y1)], -1)
        now = np.stack([sp[k](q[..., 1], q[..., 0], grid=False) for k in (0, 1)], -1)
        # 超出测量范围的部分按平均周期外推
        now = now + (p - q) @ np.linalg.inv(B).T
        d = (s - now) @ B.T
        p = p + d
        if np.abs(d).max() < 1e-3:
            break
    return p
