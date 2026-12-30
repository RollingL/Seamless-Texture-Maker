"""合成测试图：周期、尺寸、光照和变形都有标准答案，用来检验算法。"""
import cv2
import numpy as np
import scipy.ndimage as ndi


def _noise(rng, h, w, lo, hi):
    n = rng.standard_normal((h, w)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), lo) - cv2.GaussianBlur(n, (0, 0), hi)
    return n / n.std()


def leather_grain(h, w, cell=14.0, seed=0):
    """皮革颗粒：随机点的最近邻分区，分区边界是凹下去的细纹。返回高度，约 0～1。"""
    rng = np.random.default_rng(seed)
    n = int(h * w / cell ** 2)
    pts = np.full((h, w), 255, np.uint8)
    pts[rng.integers(0, h, n), rng.integers(0, w, n)] = 0
    dist, lab = cv2.distanceTransformWithLabels(pts, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    tone = rng.random(int(lab.max()) + 1).astype(np.float32)[lab]
    edge = np.zeros((h, w), np.float32)
    edge[:, 1:] += lab[:, 1:] != lab[:, :-1]
    edge[1:] += lab[1:] != lab[:-1]
    edge = cv2.GaussianBlur(np.minimum(edge, 1), (0, 0), 1.1)
    return np.clip(0.75 - 1.1 * edge + 0.12 * (tone - 0.5), 0, 1)


def _lattice_coords(h, w, basis, warp):
    """每个像素对应的格子坐标。warp(x, y) → 变形前的位置。"""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    if warp is not None:
        x, y = warp(x, y)
    G = np.linalg.inv(basis)
    return G[0, 0] * x + G[0, 1] * y, G[1, 0] * x + G[1, 1] * y


def basis_from(period, spacing, tilt_deg=0.0, stagger=0.0):
    """行内周期、行间距、倾斜角、隔行错位比例 → 两个重复向量（列向量）。"""
    t = np.deg2rad(tilt_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return R @ np.array([[period, period * stagger], [0.0, spacing]])


def perforated_leather(h, w, basis, hole_px=22.0, warp=None, light=None, seed=0,
                       colour=(0.42, 0.24, 0.15), grain_cell=14.0, stains=0.0, noise=0.004):
    """打孔皮革：规则孔阵 + 随机皮纹。返回线性光 RGB。"""
    rng = np.random.default_rng(seed + 1)
    g = leather_grain(h, w, grain_cell, seed)
    s, t = _lattice_coords(h, w, basis, warp)
    ds, dt = s - np.round(s), t - np.round(t)
    dx = basis[0, 0] * ds + basis[0, 1] * dt
    dy = basis[1, 0] * ds + basis[1, 1] * dt
    r = np.hypot(dx, dy)
    rad = hole_px / 2
    hole = np.clip((rad - r) / 1.5 + 0.5, 0, 1)
    rim = np.exp(-((r - rad * 1.25) / (rad * 0.22)) ** 2)
    tone = (0.55 + 0.45 * g) * (1 - 0.25 * rim * (dy < 0) + 0.12 * rim * (dy >= 0))
    if stains:
        tone = tone * (1 + stains * _noise(rng, h, w, min(h, w) / 30, min(h, w) / 10))
    img = tone[..., None] * np.array(colour) * (1 - hole[..., None]) + 0.008 * hole[..., None]
    if light is not None:
        img = img * light[..., None]
    img += noise * rng.standard_normal(img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def twill(h, w, tow_px=24.0, tilt_deg=0.0, warp=None, light=None, seed=0, noise=0.004):
    """2×2 斜纹碳纤维。返回 (图, 两个重复向量)。"""
    rng = np.random.default_rng(seed)
    base = basis_from(tow_px, tow_px, tilt_deg)
    u, v = _lattice_coords(h, w, base, warp)
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    over = np.mod(iu + iv, 4) < 2
    fibre = _noise(rng, h, w, 0.7, 2.0) * 0.012
    a = 0.10 + 0.10 * np.sin(np.pi * fu)
    b = 0.05 + 0.05 * np.sin(np.pi * fv)
    img = np.where(over, a, b) + fibre
    if light is not None:
        img = img * light
    img = img[..., None] + noise * rng.standard_normal((h, w, 3))
    basis = base @ np.array([[1.0, 0.0], [-1.0, 4.0]])
    return np.clip(img, 0, 1).astype(np.float32), basis


def random_leather(h, w, seed=0, colour=(0.35, 0.2, 0.12), light=None, stains=0.05, grain_cell=14.0):
    rng = np.random.default_rng(seed + 7)
    tone = (0.5 + 0.5 * leather_grain(h, w, grain_cell, seed))
    if stains:
        tone = tone * (1 + stains * _noise(rng, h, w, min(h, w) / 30, min(h, w) / 10))
    img = tone[..., None] * np.array(colour)
    if light is not None:
        img = img * light[..., None]
    return np.clip(img + 0.004 * rng.standard_normal(img.shape), 0, 1).astype(np.float32)


def uneven_light(h, w, slope=0.4, vignette=0.25):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / (max(h, w) / 2) ** 2
    return (1 + slope * (x / w - 0.5)) * (1 - vignette * r2)


def bend(h, w, keystone=0.03, bow_px=6.0):
    """透视加弯曲：返回 warp(x, y)，把照片里的位置映射回没有变形时的位置。"""
    H = np.array([[1 + keystone, 0.01, 0], [0.004, 1, 0], [keystone / w, 0.4 * keystone / h, 1.0]])

    def warp(x, y):
        d = H[2, 0] * x + H[2, 1] * y + 1
        X = (H[0, 0] * x + H[0, 1] * y) / d
        Y = (H[1, 0] * x + H[1, 1] * y) / d
        return X + bow_px * np.sin(np.pi * y / h), Y + bow_px * np.sin(np.pi * x / w)
    return warp


def tiles(h, w, pitch=(260.0, 260.0), grout=14.0, stagger=0.0, wobble=0.0, seed=0, colour=(0.45, 0.24, 0.14)):
    """瓷砖或砖墙：规则的砖缝，每块砖颜色不同。wobble 是砖缝的铺设误差（像素）。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    rows, cols = int(h / pitch[1]) + 3, int(w / pitch[0]) + 4
    ey = rng.normal(0, wobble, rows)
    r = np.zeros((h, w), int)
    for i in range(1, rows):
        r[y >= i * pitch[1] + ey[i]] = i
    top = np.arange(rows) * pitch[1] + ey
    x = x + (r % 2) * stagger * pitch[0]
    c = np.floor(x / pitch[0]).astype(int)
    gap = np.minimum(x - c * pitch[0], y - top[r])
    shade = rng.uniform(0.6, 1.3, (rows, cols))[r, c]
    img = (shade * (0.8 + 0.4 * leather_grain(h, w, 9.0, seed)))[..., None] * np.array(colour)
    img = np.where((gap < grout)[..., None], 0.12, img)
    return np.clip(img + 0.004 * rng.standard_normal(img.shape), 0, 1).astype(np.float32)


def wood(h, w, tilt_deg=0.0, line=26.0, wander=0.03, seed=0, colour=(0.38, 0.22, 0.11)):
    """直纹木纹：一条条顺着横向的深浅纹路，间距不等，缓慢起伏；纹路里还有细小的导管短线。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.radians(tilt_deg)
    u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
    bend = cv2.resize(rng.normal(size=(5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    v = v + wander * h * 0.25 * bend
    n = int(1.6 * (h + w))
    profile = sum(k * ndi.gaussian_filter1d(rng.normal(size=n), s, mode="wrap") * np.sqrt(s)
                  for k, s in ((1.0, line / 5), (1.2, line / 2)))
    profile = np.tanh(profile / profile.std())
    ring = np.interp((v + n / 2 - h / 2).ravel(), np.arange(n), profile).reshape(h, w)
    pores = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), sigmaX=line, sigmaY=0.8)
    if tilt_deg:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -tilt_deg, 1.0)
        pores = cv2.warpAffine(pores, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    tone = np.exp(0.22 * ring + 0.06 * pores / pores.std())
    img = tone[..., None] * np.array(colour) + 0.003 * rng.standard_normal((h, w, 3))
    return np.clip(img, 0, 1).astype(np.float32)
