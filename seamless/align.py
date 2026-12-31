"""接缝处的局部对齐：砖缝、孔这类结构本身就有几个像素的铺设误差，拼接前先把两侧对上。

只量出位移，不直接搬动像素；调用方把位移加到采样坐标上，仍然从原图只重采样一次。
"""
import cv2
import numpy as np
import scipy.ndimage as ndi

from .lattice import contrast_signal

GRAIN = 0.55               # 纹路一致程度超过这个值，就当作木纹这类有走向的材质


def _match(left, right, m, axis_prior):
    """right 相对 left 的位移，亚像素。返回 (dx, dy, 可信度)。right 比 left 每边多出 m 个像素。"""
    if left.std() < 1e-3:
        return 0.0, 0.0, 0.0
    score = cv2.matchTemplate(right, left, cv2.TM_CCOEFF_NORMED)
    score = score - axis_prior
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    peak = float(score[y, x])

    def sub(a, b, c):
        d = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) if d < -1e-9 else 0.0
    fx = sub(score[y, x - 1], peak, score[y, x + 1]) if 0 < x < score.shape[1] - 1 else 0.0
    fy = sub(score[y - 1, x], peak, score[y + 1, x]) if 0 < y < score.shape[0] - 1 else 0.0
    return x + fx - m, y + fy - m, max(0.0, peak - 0.25)


def _along(img, size, band, length, m, window, closed):
    """沿接缝逐段量位移。img 横向是跨接缝方向。返回 (每段中心, 位移 n×2, 可信度)。"""
    m = max(2, int(m))
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    prior = (0.02 * (xx ** 2 + yy ** 2) / m ** 2).astype(np.float32)      # 证据不足时宁可不动
    H = img.shape[0]
    if closed:
        img = np.concatenate([img[length - window:length], img[:length], img[:window]], axis=0)
        off, H = window, length + 2 * window
    else:
        off = 0
    centres = np.linspace(0, length, max(2, int(np.ceil(length / (window / 2)))) + 1)
    if closed:
        centres = centres[:-1]
    d, q = [], []
    for c in centres:
        y0 = int(np.clip(round(c) + off - window // 2, m, H - window - m))
        a = img[y0:y0 + window, m:band - m]
        b = img[y0 - m:y0 + window + m, size:size + band]
        dx, dy, k = _match(a, b, m, prior)
        d.append((dx, dy))
        q.append(k)
    return centres, np.array(d), np.array(q)


def _smooth(d, q, closed):
    mode = "wrap" if closed else "nearest"
    w = q ** 2
    den = ndi.gaussian_filter1d(w, 1.0, mode=mode) + 0.01
    return np.stack([ndi.gaussian_filter1d(w * d[:, k], 1.0, mode=mode) / den for k in (0, 1)], -1)


def measure(ext, size, band, period, limit=0.06):
    """量出两个方向接缝处的位移。

    返回 (函数, 说明)。函数把扩展图上的坐标 (x, y) 映射成应当采样的坐标；位移太小时返回 (None, 说明)。
    """
    (w, h), (bw, bh) = size, band
    limit_px = float(np.clip(limit * period, 0, 48))
    if limit_px < 2:
        return None, None
    f = max(1.0, limit_px / 12, period / 160)
    small = cv2.resize(ext, (round(ext.shape[1] / f), round(ext.shape[0] / f)), interpolation=cv2.INTER_AREA) \
        if f > 1 else ext
    g = contrast_signal(small, 0.2 * period / f)
    s = 1.4826 * float(np.median(np.abs(g))) + 1e-6
    g = np.clip(g / s, -3, 3).astype(np.float32)
    kx, ky = g.shape[1] / ext.shape[1], g.shape[0] / ext.shape[0]
    W, H = round(w * kx), round(h * ky)
    BW, BH = min(round(bw * kx), g.shape[1] - W), min(round(bh * ky), g.shape[0] - H)
    m = max(2, int(np.ceil(limit_px * kx)))
    window = int(np.clip(period * kx, 24, min(H, W) // 2))
    if min(BW, BH) < 4 * m or window < 8:
        return None, None

    def ramp(t, start, full):
        t = np.clip((t - start) / (full - start), 0, 1)
        return t * t * (3 - 2 * t)
    # 先对齐左右：位移从接缝往里逐渐减小到 0，变形摊开以后看不出来
    c1, d1, q1 = _along(g, W, BW, g.shape[0], m, window, False)
    d1 = _smooth(d1, q1, False)
    d1[:, 0] += W - w * kx                          # 比较时位置取了整，把零头补回来
    L1, L2 = min(0.6 * W, 3 * window), min(0.6 * H, 3 * window)

    def first(x, y):
        r = ramp(x, W - L1, W)
        return x + r * np.interp(y, c1, d1[:, 0]), y + r * np.interp(y, c1, d1[:, 1])
    X, Y = np.meshgrid(np.arange(g.shape[1], dtype=np.float64), np.arange(g.shape[0], dtype=np.float64))
    ax, ay = first(X, Y)
    g1 = cv2.remap(g, ax.astype(np.float32), ay.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # 再对齐上下：位移沿横向首尾相接，不破坏刚对齐的左右
    c2, d2, q2 = _along(g1.T, H, BH, W, m, window, True)
    d2 = _smooth(d2, q2, True)
    d2[:, 0] += H - h * ky

    def second(x, y):
        r = ramp(y, H - L2, H)
        t = np.mod(x, W)
        dy = np.interp(t, c2, d2[:, 0], period=W)          # 转置过：第 0 列是跨接缝方向，也就是 y
        dx = np.interp(t, c2, d2[:, 1], period=W)
        return x + r * dx, y + r * dy

    def mapping(x, y):
        x, y = second(x * kx, y * ky)
        x, y = first(x, y)
        return x / kx, y / ky
    size1, size2 = np.hypot(*d1.T) / kx, np.hypot(*d2.T) / ky
    note = {"左右最大像素": round(float(size1.max()), 2), "上下最大像素": round(float(size2.max()), 2)}
    if max(size1.max(), size2.max()) < 0.4:
        return None, note
    return mapping, note


def closure(ext, size, band, period):
    """规则花纹在两条接缝处还差多少没对上，像素：[左右接缝的 (dx, dy), 上下接缝的 (dx, dy)]。量不出来的是 None。

    用半个周期的搜索范围重新量，所以整体错位也能发现；接缝会绕开错位的地方，光看接缝是看不出来的。
    """
    (w, h), (bw, bh) = size, band
    f = max(1.0, period / 40)
    small = cv2.resize(ext, (round(ext.shape[1] / f), round(ext.shape[0] / f)), interpolation=cv2.INTER_AREA) \
        if f > 1 else ext
    g = contrast_signal(small, 0.5 * period / f)
    g = np.clip(g / (1.4826 * float(np.median(np.abs(g))) + 1e-6), -3, 3).astype(np.float32)
    kx, ky = g.shape[1] / ext.shape[1], g.shape[0] / ext.shape[0]
    out = []
    for flip, v, n, b, k in ((False, g, w * kx, bw * kx, kx), (True, g.T, h * ky, bh * ky, ky)):
        b = min(int(b), v.shape[1] - round(n))
        m = max(2, int(min(0.45 * period * k, b / 6)))
        if b < 4 * m or v.shape[0] < 6 * m:
            out.append(None)
            continue
        # 整条接缝一起比：左侧一条，去右侧上下左右各 m 个像素的范围里找最像的位置
        score = cv2.matchTemplate(v[:, round(n):round(n) + b], v[m:-m, m:b - m], cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[y, x] < 0.08:
            out.append(None)
            continue
        better = score[y, x] - score[m, m]                       # 挪过去没有明显变好，就算对上了
        if better <= 0.04:
            out.append((0.0, 0.0))
            continue
        d = float(x - m + round(n) - n) / k, float(y - m) / k
        out.append(d[::-1] if flip else d)
    return out


def grain_direction(lum):
    """整张图纹路的走向和一致程度。返回 (角度, 一致程度)：角度是纹路和横向的夹角（-90~90 度，向右下为正），
    一致程度 1 表示所有纹路平行，0 表示没有方向。粗细不同的纹路各看一遍，取方向最一致的。"""
    lum = lum.astype(np.float32)
    # 先减去更大范围的平均：光线的渐变也有“方向”，不能当成纹路
    found = [_direction(lum - cv2.GaussianBlur(lum, (0, 0), 3 * s), s) for s in (1.0, 2.2, 5.0, 10.0)]
    found[-1] = found[-1][0], 0.9 * found[-1][1]               # 最粗的一档容易混进光线，打个折扣
    angle, along = max(found, key=lambda v: v[1])
    if all(abs((a - angle + 90) % 180 - 90) < 10 for a, _ in found):
        along = max(along, min(v for _, v in found) / 0.7)     # 细木纹单看哪一档都不突出，但粗细各档的方向完全一致
    return angle, min(along, 1.0)


def parallel(angle, along, least=GRAIN):
    """纹路是不是木纹、拉丝这类互相平行的，而且离横平竖直不远。"""
    return along > least and abs((angle + 45) % 90 - 45) <= 20


def _direction(lum, blur):
    g = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), blur)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    s = max(3.0, min(lum.shape) / 25)
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), s) for v in (gx * gx, gy * gy, gx * gy))
    t = np.sqrt(xx + yy) + 1e-6                    # 开方后再平均，免得个别节疤、划痕说了算
    xx, yy, xy = float((xx / t).sum()), float((yy / t).sum()), float((xy / t).sum())
    angle = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90      # 梯度方向转 90 度就是纹路方向
    angle = (angle + 90) % 180 - 90
    return float(angle), float(np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-12))


def grain(ext, size, band, vertical=False, limit=0.02):
    """木纹这类平行纹路：在顺着纹路的那条接缝两侧，逐段微调，让一条条纹路对上。

    vertical=False 表示纹路是横向的，要对的是左右接缝。返回值和 measure 一样。
    """
    if vertical:
        m, note = grain(np.swapaxes(ext, 0, 1), size[::-1], band[::-1], False, limit)
        if m is None:
            return None, note

        def turned(x, y):
            b, a = m(y, x)
            return a, b
        return turned, note
    (w, h), bw = size, band[0]
    H = ext.shape[0]
    reach = float(np.clip(limit * h, 4, 90))                       # 最多挪这么多像素
    f = max(1.0, reach / 40)
    n, cols = int(H / f), 10

    def strips(a):
        return cv2.resize(a, (cols, n), interpolation=cv2.INTER_AREA)
    pad = int(bw * 0.15)
    a, b = (np.sqrt(np.maximum(strips(v[:, pad:bw - pad]), 0)) for v in (ext[:, :bw], ext[:, w:w + bw]))
    s = max(4.0, 1.5 * reach / f)
    a, b = (v - cv2.GaussianBlur(v, (0, 0), sigmaX=0.01, sigmaY=s) for v in (a, b))
    a, b = (cv2.GaussianBlur(v, (0, 0), sigmaX=1.0, sigmaY=0.7) for v in (a, b))
    m = int(np.ceil(reach / f))
    shifts = np.arange(-m, m + 1)
    block = 6                                                      # 每 6 行最多错开 1 行，拉伸不超过六分之一
    rows = n // block
    B = cv2.copyMakeBorder(b, m, m, 0, 0, cv2.BORDER_REPLICATE)
    if B.ndim == 2:
        a, B = a[..., None], B[..., None]
    C = np.stack([np.abs(a - B[m + d:m + d + n]).mean(axis=(1, 2))[:rows * block].reshape(rows, block).mean(1)
                  for d in shifts], 1)
    unit = float(np.median(C)) + 1e-9
    C = C / unit + 0.10 * (shifts / m) ** 2
    back = np.zeros((rows, len(shifts)), np.int8)
    M = C[0].copy()
    for i in range(1, rows):
        stay = M
        up = np.r_[np.inf, M[:-1]] + 0.35
        down = np.r_[M[1:], np.inf] + 0.35
        pick = np.argmin(np.stack([stay, up, down]), axis=0)
        back[i] = pick
        M = np.choose(pick, [stay, up, down]) + C[i]
    k = int(np.argmin(M))
    path = np.empty(rows, int)
    for i in range(rows - 1, -1, -1):
        path[i] = k
        k += (0, -1, 1)[back[i, k]]
    d = ndi.gaussian_filter1d(shifts[path].astype(float), 1.5, mode="nearest") * (H / n)
    centres = (np.arange(rows) + 0.5) * block * (H / n) - 0.5
    raw = C[np.arange(rows), m].mean()
    note = {"纹路对齐最大像素": round(float(np.abs(d).max()), 1),
            "对齐后两侧差别": round(float(C[np.arange(rows), path].mean() / raw), 2)}
    if np.abs(d).max() < 0.5 or raw <= 0:
        return None, note
    span = 0.75 * w

    def mapping(x, y):
        t = np.clip((x - (w - span)) / span, 0, 1)
        return x, y + t * t * (3 - 2 * t) * np.interp(y, centres, d)
    return mapping, note
