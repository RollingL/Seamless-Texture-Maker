"""光照均匀化：只调亮度，红绿蓝乘同一个增益，不改变颜色。"""
import cv2
import numpy as np

from .color import LUMA, luminance


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def smooth_field(values, weight, sigma):
    """带权的局部线性拟合：每个位置用周围的点拟合一个小平面。

    普通模糊在图像边缘会偏（只看得到一侧），局部拟合平面没有这个问题。
    """
    h, w = values.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x = (x - w / 2) / sigma
    y = (y - h / 2) / sigma
    f = values.astype(np.float64)
    m = weight.astype(np.float64)
    b = {k: _blur(m * v, sigma) for k, v in {
        "1": np.ones_like(x), "x": x, "y": y, "xx": x * x, "xy": x * y, "yy": y * y,
        "f": f, "fx": f * x, "fy": f * y}.items()}
    # 把坐标原点移到每个像素自己身上
    m0 = np.maximum(b["1"], 1e-9)
    mx, my = b["x"] - x * m0, b["y"] - y * m0
    mxx = b["xx"] - 2 * x * b["x"] + x * x * m0
    myy = b["yy"] - 2 * y * b["y"] + y * y * m0
    mxy = b["xy"] - x * b["y"] - y * b["x"] + x * y * m0
    fx, fy = b["fx"] - x * b["f"], b["fy"] - y * b["f"]
    ridge = 1e-3 * m0
    A = np.stack([np.stack([m0, mx, my], -1), np.stack([mx, mxx + ridge, mxy], -1),
                  np.stack([my, mxy, myy + ridge], -1)], -2)
    rhs = np.stack([b["f"], fx, fy], -1)[..., None]
    return np.linalg.solve(A, rhs)[..., 0, 0].astype(np.float32)


def dark_spots(lum, window):
    """比周围典型亮度暗得多的小块：孔、深缝。它们是材质本身的结构，不能算成光线暗。"""
    top = float(np.percentile(lum, 99.5)) + 1e-6
    code = np.round(np.sqrt(np.clip(lum / top, 0, 1)) * 255).astype(np.uint8)
    k = int(np.clip(window, 3, 0.8 * min(lum.shape))) // 2 * 2 + 1
    base = (cv2.medianBlur(code, k).astype(np.float32) / 255) ** 2 * top
    spots = (lum < 0.5 * base).astype(np.uint8)
    return cv2.dilate(spots, np.ones((3, 3), np.uint8)) > 0


def estimate_light(rgb, scale_px, work=256, detail=1280):
    """估计缓慢变化的亮度。scale_px 越大，只有越大范围的明暗才算光照。

    孔和深缝自动排除在外；大块特别深或特别亮的地方（深色拼块、大片污渍）降低比重，避免周围出现光晕。
    返回缩小的对数亮度图。
    """
    h, w = rgb.shape[:2]
    f = max(1.0, max(h, w) / work)
    size = (max(8, round(w / f)), max(8, round(h / f)))
    lum = luminance(rgb)
    k = max(1.0, max(h, w) / detail)
    if k > 1:
        lum = cv2.resize(lum, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA)
    keep = (~dark_spots(lum, 0.5 * scale_px / k)).astype(np.float32)
    num = cv2.resize(lum * keep, size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(keep, size, interpolation=cv2.INTER_AREA)
    # 先平均再取对数：皮纹深浅的变化不会被当成亮度变化
    small = np.log(np.maximum(num / np.maximum(den, 1e-3), 1e-4))
    small = np.where(den > 0.05, small, 0)
    den = np.where(den > 0.05, den, 0)
    sigma = max(1.5, scale_px / f)
    weight = den
    for i in range(3):
        light = smooth_field(small, weight, sigma)
        light = light + smooth_field(small - light, weight, sigma)   # 再估一次，补回暗角这类弯曲的明暗
        off = small - light
        off = off - np.median(off[den > 0]) if (den > 0).any() else off
        weight = den / (1 + (off / 0.4) ** 4)
    return light


def gain_map(log_light, shape, strength=1.0, limits=(0.5, 2.0)):
    """由光照图算出逐像素增益，基准是光照的中位数。"""
    g = np.exp(strength * (np.median(log_light) - log_light)).astype(np.float32)
    g = cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(g, *limits)


def even_out(rgb, scale_px=None, strength=1.0, limits=(0.5, 2.0)):
    """返回 (校正后的图, 增益图)。scale_px 默认取短边的四分之一，只处理大范围的明暗。"""
    scale_px = scale_px or min(rgb.shape[:2]) / 4
    if strength <= 0:
        return rgb, np.ones(rgb.shape[:2], np.float32)
    g = gain_map(estimate_light(rgb, scale_px), rgb.shape[:2], strength, limits)
    return rgb * g[:, :, None], g


def tint_gain(rgb, scale_px, strength=1.0, limit=1.3, work=256):
    """可选：压平大范围的偏色（例如反光造成的一边偏黄一边偏灰）。默认不开，因为会同时压平天然色差。

    返回缩小的三通道增益，按材质当地的颜色归一，只改颜色不改明暗。
    """
    h, w = rgb.shape[:2]
    f = max(1.0, max(h, w) / work)
    small = cv2.resize(rgb, (max(8, round(w / f)), max(8, round(h / f))), interpolation=cv2.INTER_AREA)
    lum = np.maximum(luminance(small), 1e-5)
    one = np.ones(lum.shape, np.float32)
    g = []
    for k in range(3):
        ratio = np.log(np.maximum(small[..., k], 1e-5) / lum)
        low = smooth_field(ratio, one, max(1.5, scale_px / f))
        g.append(np.exp(strength * (np.median(low) - low)))
    g = np.clip(np.stack(g, -1), 1 / limit, limit).astype(np.float32)
    s = max(1.5, scale_px / f)
    base = np.stack([smooth_field(small[..., k], one, s) for k in range(3)], -1)
    base = np.maximum(base, 1e-5)
    return (g * (luminance(base) / luminance(base * g))[..., None]).astype(np.float32)


def flat_field(rgb, flat, smooth_px=None):
    """平场校正：除以同样条件下拍的灰卡照片。

    灰卡本身没有颜色，所以三个通道都校正到同一个亮度，灯光的明暗和偏色一起去掉。
    """
    if flat.shape != rgb.shape:
        raise ValueError("灰卡照片和样品照片的尺寸不同，必须是同一台相机、同样设置拍的")
    clipped = float((flat.max(axis=2) > 0.985).mean())
    if clipped > 0.001:
        raise ValueError(f"灰卡照片过曝（{clipped:.1%} 的像素到顶），不能用来校正")
    smooth_px = smooth_px or min(rgb.shape[:2]) / 40
    f = max(1.0, max(rgb.shape[:2]) / 1024)
    small = cv2.resize(flat, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, smooth_px / f), borderType=cv2.BORDER_REFLECT)
    gain = float(luminance(small).mean()) / np.maximum(small, 1e-4)
    return rgb * cv2.resize(gain, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)


def _wrap(v, s):
    """首尾相接的模糊：压平以后左右、上下仍然接得上。"""
    n = min(int(3 * s) + 2, *v.shape[:2])
    v = cv2.copyMakeBorder(v, n, n, n, n, cv2.BORDER_WRAP)
    return cv2.GaussianBlur(v, (0, 0), s)[n:-n, n:-n]


def _split(colour):
    """这种材质的红绿蓝各占多少亮度，用来把一个变化拆成明暗和颜色两部分。"""
    w = LUMA * colour
    return w / w.sum()


def _drift(small, cells, light, tint):
    """规则花纹横竖各重复了 cells 次：每个重复的平均亮度本该一样，缓慢变化的部分只能是光线。返回压平它的增益。

    只管整张贴图里起伏一两个来回的那部分，平铺后的格子就是它造成的；每根纱自己的深浅不动。
    """
    nx, ny = cells
    a, b = min(2, ny // 4), min(2, nx // 4)                   # 重复太少时分不清是光线还是各块自己的深浅，不动
    if not (a or b):
        return None
    h, w = small.shape[:2]
    m = max(4, min(32, int(min(h / ny, w / nx))))
    v = cv2.resize(small, (nx * m, ny * m), interpolation=cv2.INTER_AREA).reshape(ny, m, nx, m, 3)
    mean = luminance(v.mean(axis=(0, 2)))
    solid = mean > 0.5 * np.median(mean)                      # 孔里透出来的东西和表面的光线无关，不算
    v = np.log(np.maximum(v.transpose(0, 2, 1, 3, 4)[:, :, solid].mean(axis=2), 1e-5))      # 每个重复一个值
    F = np.fft.fft2(v, axes=(0, 1)) / (nx * ny)
    y, x = (np.arange(h) + 0.5) / h - 0.5 / ny, (np.arange(w) + 0.5) / w - 0.5 / nx
    out = np.zeros((h, w, 3))
    for i in range(-a, a + 1):
        for j in range(-b, b + 1):
            if i or j:
                wave = np.exp(2j * np.pi * i * y)[:, None] * np.exp(2j * np.pi * j * x)
                out += (wave[..., None] * F[i, j]).real
    level = (out @ _split(np.exp(v.mean(axis=(0, 1)))))[..., None]
    return np.clip(np.exp(-light * level - tint * (out - level)), 0.6, 1.6).astype(np.float32)


def _sway(v, grain=None, times=1):
    """横跨整张贴图只起伏一个（或 times 个）来回的那部分，平铺后的格子主要是它造成的。

    木纹横着看，宽窄深浅本来就不同，只算顺着纹路方向的。
    """
    h, w = v.shape[:2]
    F = np.fft.fft2(v, axes=(0, 1))
    keep = np.zeros((h, w), np.float32)
    few = range(-times, times + 1)
    keep[np.ix_(few, few)] = 1
    keep[0, 0] = 0
    if grain == "竖向":
        keep[:, 1:] = 0
    elif grain == "横向":
        keep[1:] = 0
    return np.fft.ifft2(F * (keep if v.ndim == 2 else keep[..., None]), axes=(0, 1)).real


def settle(tile, light=1.0, tint=1.0, work=400, reach=0.06, least=0, cells=None, grain=None):
    """成品上最后压平一次残留的缓慢明暗和偏色，它们平铺后会连成格子。

    细纹为主的材质（皮革、绒面、织物、磨砂膜），缓慢起伏和最细的纹理相比不到三分之一，可以放心全部压平。
    大理石、木纹、幻彩膜这类材质，大块的深浅或颜色就是花纹本身，只压掉横跨整张贴图的那一个来回
    （颜色两个来回：幻彩的颜色变得快）。返回缩小的三通道增益，不需要处理时返回 None。
    """
    h, w = tile.shape[:2]
    k = max(1.0, min(h, w) / work)
    size = (round(w / k), round(h / k))
    small = cv2.resize(tile, size, interpolation=cv2.INTER_AREA)
    first = _drift(small, cells, light, tint) if cells else None
    near = max(reach * min(size), least / k)                  # 规则花纹：至少跨一个重复，免得把花纹本身匀掉
    if least and near > 0.2 * min(size):                      # 重复太少，分不清花纹和光线
        return first
    # 毛孔、孔洞、深缝不算在内，不然孔密的地方会被当成阴影提亮，材料的底色反而变花
    f = max(1.0, min(h, w) / 1280)
    mid = cv2.resize(tile, (round(w / f), round(h / f)), interpolation=cv2.INTER_AREA) if f > 1 else tile
    keep = ~dark_spots(cv2.GaussianBlur(luminance(mid), (0, 0), 2.0), 2 * near * k / f)       # 单个的暗像素是纹理，不是孔
    keep = np.where(keep.mean() > 0.75, keep, True).astype(np.float32)                       # 暗的地方太多，也是纹理本身
    solid = cv2.resize(mid * keep[..., None], size, interpolation=cv2.INTER_AREA)
    keep = cv2.resize(keep, size, interpolation=cv2.INTER_AREA)
    if first is not None:
        small, solid = small * first, solid * first

    def slow(s):
        low = np.maximum(_wrap(solid, s) / np.maximum(_wrap(keep, s), 1e-3)[..., None], 1e-5)
        lum = luminance(low)
        return np.log(lum), np.log(low / lum[..., None])
    log = np.log(np.maximum(luminance(small), 1e-4))
    fine = max(float((log - _wrap(log, 2.0)).std()), 1e-6)
    level, colour = slow(near)
    share, stain = float(level.std()) / fine, float(colour.std(axis=(0, 1)).max())
    # 纹理颗粒有多大：哪一档粗细的起伏最强。压平的范围至少是颗粒的几倍，免得把颗粒本身抹平
    sizes, prev, power = 2.0 ** np.arange(6), log, []
    for s in sizes:
        low = _wrap(log, s)
        power.append(float((prev - low).var()))
        prev = low
    s = near if least else max(near, 2.5 * sizes[int(np.argmax(power))])
    dose = 0.0 if grain or s > 0.2 * min(size) else float(np.clip((0.44 - share) / 0.12, 0, 1))
    whole = least == 0                                        # 规则花纹另有办法，见 _drift
    if not whole and dose * max(light, tint) < 0.05:
        return first

    def pick(v, near, dose, times):
        return dose * (v - v.mean(axis=(0, 1))) + (whole and (1 - dose) * _sway(near, grain, times))
    low, hue = slow(s) if dose else (level, colour)
    g = np.exp(-light * pick(low, level, dose, 1)[..., None]
               - tint * pick(hue, colour, dose * float(np.clip((0.08 - stain) / 0.03, 0, 1)), 2))
    return np.clip(g if first is None else g * first, 0.6, 1.6).astype(np.float32)


def apply_wrapped(tile, gain):
    """把缩小的增益放大乘上去，边界按首尾相接插值。"""
    h, w = tile.shape[:2]
    gh, gw = gain.shape[:2]
    big = cv2.copyMakeBorder(gain, 2, 2, 2, 2, cv2.BORDER_WRAP)
    x = ((np.arange(w) + 0.5) * gw / w + 1.5).astype(np.float32)
    y = ((np.arange(h) + 0.5) * gh / h + 1.5).astype(np.float32)
    out = np.empty_like(tile)
    for a in range(0, h, 1024):
        mx, my = np.meshgrid(x, y[a:a + 1024])
        out[a:a + 1024] = tile[a:a + 1024] * cv2.remap(big, mx, my, cv2.INTER_LINEAR)
    return out
