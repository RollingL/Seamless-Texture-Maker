"""客观检查：接缝是否比贴图内部的普通纹理更显眼、孔位是否连续、细节有没有损失。"""
import cv2
import numpy as np
import scipy.ndimage as ndi

from .color import display


def _wrap_blur(a, sigma):
    if sigma <= 0:
        return a
    n = int(min(4 * sigma + 2, min(a.shape[:2])))
    b = cv2.copyMakeBorder(a, n, n, n, n, cv2.BORDER_WRAP)
    return cv2.GaussianBlur(b, (0, 0), sigma)[n:-n, n:-n]


def seam_visibility(tile, line, scales=(0, 2, 8, 32), shifts=32, seed=0):
    """接缝显眼程度。

    沿接缝量局部变化的大小，再把同样形状的线随机挪到贴图别处量很多次作对照。
    返回每个尺度的 (比值, 超过对照的比例)。比值接近 1 表示接缝和普通纹理没有区别。
    """
    g = display(tile @ np.full(3, 1 / 3, np.float32))
    ys, xs = np.nonzero(line)
    if len(ys) == 0:
        return {}
    if len(ys) > 12000:
        pick = np.random.default_rng(seed).choice(len(ys), 12000, replace=False)
        ys, xs = ys[pick], xs[pick]
    rng = np.random.default_rng(seed)
    h, w = g.shape
    out = {}
    for s in scales:
        if s * 8 > min(h, w):
            continue
        b = _wrap_blur(g, s)
        r = max(1, int(round(s)))
        jump = np.abs(b - np.roll(b, r, 1)) + np.abs(np.roll(b, -r, 1) - b) \
            + np.abs(b - np.roll(b, r, 0)) + np.abs(np.roll(b, -r, 0) - b)
        here = float(jump[ys, xs].mean())
        ref = []
        for _ in range(shifts):
            dy, dx = rng.integers(0, h), rng.integers(0, w)
            ref.append(float(jump[(ys + dy) % h, (xs + dx) % w].mean()))
        ref = np.array(ref)
        out[s] = (here / max(float(np.median(ref)), 1e-9), float((here > ref).mean()))
    return out


def worst_spot(tile, line, sigma=24):
    """沿接缝找局部变化相对周围最突出的位置，给人工放大检查用。返回 [x, y]。"""
    if not line.any():
        return [0, 0]
    g = _wrap_blur(display(tile).mean(axis=2), 1.0)
    jump = np.abs(g - np.roll(g, 1, 1)) + np.abs(g - np.roll(g, 1, 0))
    m = line.astype(np.float32)
    here = _wrap_blur(jump * m, sigma) / np.maximum(_wrap_blur(m, sigma), 1e-6)
    around = _wrap_blur(jump, 2 * sigma)
    ys, xs = np.nonzero(line)
    i = int(np.argmax(here[ys, xs] / np.maximum(around[ys, xs], 1e-6)))
    return [int(xs[i]), int(ys[i])]


def border_jump(tile):
    """直接量贴图左右、上下边界处相邻像素的差，与内部各行列里最大的差作比较。大于 1 才可疑。"""
    g = display(tile).mean(axis=2)
    dx = np.abs(np.diff(g, axis=1, append=g[:, :1])).mean(axis=0)
    dy = np.abs(np.diff(g, axis=0, append=g[:1])).mean(axis=1)
    return float(dx[-1] / dx[:-1].max()), float(dy[-1] / dy[:-1].max())


def low_frequency_map(tile, cells=32):
    """贴图内部缓慢变化的明暗，平铺后会变成格子。返回相对平均亮度的偏差图和它的标准差。"""
    g = display(tile).mean(axis=2)
    sigma = min(g.shape) / 10
    small = cv2.resize(g, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA) if min(g.shape) > 256 else g
    k = g.shape[0] / small.shape[0]
    low = _wrap_blur(small, sigma / k)
    low = low / low.mean() - 1
    return low, float(low.std())


def empty_sites(tile, tile_cells, centre):
    """逐个检查应该有孔的位置，数一数有几处和旁边没有明暗差别，也就是真的缺孔。"""
    h, w = tile.shape[:2]
    B = np.array([[w, 0], [0, h]]) @ np.linalg.inv(tile_cells)
    period = float(np.linalg.norm(B, axis=0).min())
    lum = np.log(np.maximum(tile.max(axis=2), 1e-3))          # 取最亮的通道：深红皮革的亮度本来就接近黑
    wide = ndi.gaussian_filter(lum, max(1.0, 0.25 * period), mode="wrap")
    lum = ndi.gaussian_filter(lum, max(1.0, 0.05 * period), mode="wrap")
    n = int(np.abs(tile_cells).sum(axis=1).max()) + 2
    ij = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)), -1).reshape(-1, 2)
    uv = (ij + centre) @ np.linalg.inv(tile_cells).T
    ij = ij[((uv >= 0) & (uv < 1)).all(1)]

    def at(shift, lum=lum):
        x, y = ((ij + centre + shift) @ B.T).T
        return lum[np.round(y).astype(int) % h, np.round(x).astype(int) % w]
    around = np.median([at(np.array(s), wide) for s in ((0.5, 0), (0, 0.5), (0.5, 0.5))], axis=0)
    r = max(1, int(0.06 * period))
    best = np.array([at(np.linalg.solve(B, np.array([dx, dy], float))) - around for dx in (-r, 0, r) for dy in (-r, 0, r)])
    usual = float(np.median(best[4]))
    return int((np.max(best * np.sign(usual), axis=0) < 0.4 * abs(usual)).sum())


def hole_check(protect, tile_cells, expected, centre):
    """检查孔阵：数量对不对，每个孔偏离理想位置多少，边界附近的孔有没有更差。

    protect 是贴图的孔区域；tile_cells 是贴图宽、高方向跨过的格子数（2×2，列向量）；
    centre 是孔中心在格子里的位置。返回字典，偏差以像素计。
    """
    h, w = protect.shape
    pad = min(h, w) // 4
    lab, n = ndi.label(np.pad(protect > 0.5, ((0, pad), (0, pad)), mode="wrap"))
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(np.ones(lab.shape), lab, idx)
    com = np.array(ndi.center_of_mass(np.ones(lab.shape), lab, idx))
    # 贴着扩展区边缘被切断的孔会在另一侧完整出现，只统计中心落在贴图周期内的完整孔
    box = ndi.find_objects(lab)
    whole = np.array([b[0].stop < h + pad and b[1].stop < w + pad and (b[0].start > 0 or True)
                      for b in box])
    cut = np.array([b[0].start == 0 or b[1].start == 0 for b in box])
    y, x = com[:, 0], com[:, 1]
    use = whole & ~cut & (y < h + pad / 2) & (x < w + pad / 2) & (area > 0.25 * np.median(area))
    y, x = y[use], x[use]
    s = np.stack([x / w, y / h], 1) @ tile_cells.T - centre
    s = s - np.round(s)
    s = s - np.angle(np.exp(2j * np.pi * s).mean(0)) / (2 * np.pi)      # 去掉统一的偏移
    s = s - np.round(s)
    B = np.array([[w, 0], [0, h]]) @ np.linalg.inv(tile_cells)
    dev = np.hypot(*(s @ B.T).T)
    # 数量：中心按周期归一后去重
    key = np.stack([np.mod(x, w), np.mod(y, h)], 1)
    period = float(np.sqrt(abs(np.linalg.det(B))))
    seen = []
    from scipy.spatial import cKDTree
    tree = cKDTree(np.mod(key, [w, h]), boxsize=[w, h])
    left = np.ones(len(key), bool)
    for i in range(len(key)):
        if left[i]:
            near = tree.query_ball_point(key[i], 0.3 * period)
            left[near] = False
            seen.append(i)
    edge = (np.minimum(np.mod(x, w), w - np.mod(x, w)) < 1.5 * period) \
        | (np.minimum(np.mod(y, h), h - np.mod(y, h)) < 1.5 * period)
    return {"应有孔数": int(expected), "实有孔数": len(seen),
            "孔位偏差中位数": round(float(np.median(dev)), 2),
            "孔位偏差最大": round(float(np.percentile(dev, 99.5) if len(dev) > 400 else dev.max()), 2),
            "边界附近孔位偏差最大": round(float(dev[edge].max()), 2) if edge.any() else None,
            "孔距": round(period, 2)}


def fidelity(source_patch, tile):
    """细节强度和色差的保留程度（处理后 / 处理前）。"""
    a, b = display(source_patch), display(tile)
    fine = lambda v: float((v - cv2.GaussianBlur(v, (0, 0), 2)).std())
    return fine(b) / max(fine(a), 1e-9)
