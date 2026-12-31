"""接缝：在重叠带里找差异最小的路径，沿路径拼合，融合只发生在路径附近。

贴图的两个方向依次处理。第二个方向的接缝路径首尾相接，所以四角交汇处自动闭合。
"""
import cv2
import numpy as np

from .color import display

PROTECT = 50.0            # 接缝穿过保护区域（孔缘）的代价，远大于普通像素差


def difference_cost(a, b, protect=None):
    """两侧画面在每个像素的差别：颜色差加上纹理走向的差。输入是线性光 RGB。"""
    da, db = display(a), display(b)
    diff = np.abs(da - db).sum(axis=2)
    ga, gb = da.mean(axis=2), db.mean(axis=2)
    for k in (0, 1):
        dx = cv2.Sobel(ga - gb, cv2.CV_32F, k, 1 - k, ksize=3, scale=0.25)
        diff += np.abs(dx)
    cost = cv2.GaussianBlur(diff, (0, 0), 1.0)
    cost = cost / (np.median(cost) + 1e-6)
    if protect is not None:
        cost = cost + PROTECT * protect
    return cost.astype(np.float32)


def _sweep(cost, start=None):
    """自上而下的动态规划。路径每行可以横向走任意远，横向经过的像素也计代价。

    返回每一行的累计代价。start 给定时，路径必须从第一行的这个位置出发。
    """
    h, w = cost.shape
    M = np.empty((h, w), np.float64)
    prev = np.zeros(w)
    if start is not None:
        prev[:] = 1e12
        prev[start] = 0.0
    c = cost.astype(np.float64) + 0.05
    S = np.cumsum(c, axis=1)
    for y in range(h):
        s = S[y]
        before = s - c[y]
        # 从左边走过来：沿途每个像素都计入代价；从右边走过来同理
        left = s + np.minimum.accumulate(prev - before)
        right = -before + np.minimum.accumulate((prev + s)[::-1])[::-1]
        prev = np.minimum(left, right)
        M[y] = prev
    return M


def _trace(cost, M, start=None, end=None):
    """回溯出每一行的路径位置。"""
    h, w = cost.shape
    c = cost.astype(np.float64) + 0.05
    path = np.empty(h, np.int32)
    x = int(np.argmin(M[-1])) if end is None else int(end)
    for y in range(h - 1, -1, -1):
        path[y] = x
        if y == 0:
            break
        s = np.cumsum(c[y])
        before = s - c[y]
        prev = M[y - 1]
        total = np.empty(w)
        total[:x + 1] = prev[:x + 1] + s[x] - before[:x + 1]
        total[x:] = np.minimum(prev[x:] + s[x:] - before[x], np.r_[total[x], np.full(w - x - 1, np.inf)])
        x = int(np.argmin(total))
    return path


def find_seam(cost, closed=False):
    """返回 (每行的接缝位置, 平均代价)。

    路径可以在一行里横向移动，记录的是离开该行时的位置。closed=True 时，路径从最后一行的位置
    进入第一行，所以首尾环绕衔接，横向移动的代价也算在内。
    """
    if not closed:
        M = _sweep(cost)
        path = _trace(cost, M)
        return path, float(M[-1].min() / len(path))
    h = cost.shape[0]
    n = min(h, 1024)
    wide = np.vstack([cost[-n:], cost, cost[:n]])        # 先看环绕后的自然走向，定出接头位置
    guess = _trace(wide, _sweep(wide))
    best = None
    for k in {int(guess[n]), int(guess[n + h - 1]), int((guess[n] + guess[n + h - 1]) // 2)}:
        M = _sweep(cost, start=k)
        if best is None or M[-1, k] < best[0]:
            best = (M[-1, k], k, _trace(cost, M, end=k))
    return best[2], float(best[0] / h)


def _smooth_ratio(a, b, protect, sigma, closed=False):
    """两侧大范围亮度和颜色的比值。孔不参与计算。

    closed=True 时行方向首尾相接：先把两头各接上一段再模糊，否则贴图边界上会留下一条明暗台阶。
    """
    if closed:
        n = min(a.shape[0], int(3 * sigma) + 1)
        a, b = (np.concatenate([v[-n:], v, v[:n]]) for v in (a, b))
        protect = None if protect is None else np.concatenate([protect[-n:], protect, protect[:n]])
        return _smooth_ratio(a, b, protect, sigma)[n:-n]
    keep = np.ones(a.shape[:2], np.float32) if protect is None else (protect < 0.1).astype(np.float32)
    f = max(1, int(sigma // 4))
    size = (max(1, a.shape[1] // f), max(1, a.shape[0] // f))

    def low(v):
        v = cv2.resize(v * keep[..., None], size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(v, (0, 0), sigma / f, borderType=cv2.BORDER_REFLECT)
    k = cv2.GaussianBlur(cv2.resize(keep, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / f,
                         borderType=cv2.BORDER_REFLECT)[..., None]
    r = (low(a) + 1e-4 * k + 1e-7) / (low(b) + 1e-4 * k + 1e-7)
    r = cv2.resize(r, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(r, 0.7, 1.43)


def _match_detail(a, b, protect, sigma, ramp, closed=False):
    """两侧的清晰度、颗粒强弱不同时，在整个重叠带里平缓过渡，避免一边清楚一边模糊的硬边。

    按细、中两档分别比较纹理强弱，再各自向对方靠拢；差别在一成以内的不动，保留原始像素。
    a 是右侧多出来的部分，b 是左侧，都是线性光；ramp 为 0 处全用 a，为 1 处全用 b。
    """
    if closed:
        n = min(a.shape[0], int(3 * sigma) + 16)
        wrap = lambda v: None if v is None else np.concatenate([v[-n:], v, v[:n]])
        a, b = _match_detail(wrap(a), wrap(b), wrap(protect), sigma, ramp)
        return a[n:-n], b[n:-n]
    keep = np.ones(a.shape[:2], np.float32) if protect is None else (protect < 0.1).astype(np.float32)
    f = max(1, int(sigma // 4))
    size = (max(1, a.shape[1] // f), max(1, a.shape[0] // f))

    def low(v):
        return cv2.GaussianBlur(cv2.resize(v, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / f,
                                borderType=cv2.BORDER_REFLECT)
    weight = low(keep) + 1e-4
    layers = []
    for v in (a, b):
        fine, mid = cv2.GaussianBlur(v, (0, 0), 1.2), cv2.GaussianBlur(v, (0, 0), 5.0)
        base = mid.mean(axis=2) + 1e-3
        parts = (v - fine, fine - mid)
        layers.append((mid, parts, [low(np.abs(p.mean(axis=2)) / base * keep) / weight + 2e-3 for p in parts]))
    (ma, pa, ea), (mb, pb, eb) = layers
    if max(float(np.abs(np.log(x / y)).max()) for x, y in zip(ea, eb)) < 0.1:
        return a, b
    oa, ob = ma, mb
    for x, y, ka, kb in zip(pa, pb, ea, eb):
        q = np.log(ka / kb)
        q = np.sign(q) * np.maximum(np.abs(q) - 0.1, 0)
        q = cv2.resize(q, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        oa = oa + x * np.exp(np.clip(-ramp * q, -1.1, 0.45))[..., None]
        ob = ob + y * np.exp(np.clip((1 - ramp) * q, -1.1, 0.45))[..., None]
    return np.maximum(oa, 0), np.maximum(ob, 0)


def _fibres(cost, length, seed=7):
    """木纹这类材质顺着纹路错开拼接：把接缝分成高低不等的细条，每条各自找差别小的位置。

    相邻两条错开的那一段要顺着纹路走，经过的地方差别大（例如节疤）就不许错开，免得把节疤切成碎条。
    cost 每行顺着纹路。返回每行的接缝位置。用固定的随机数，同一张图每次结果相同。
    """
    h, w = cost.shape
    rng = np.random.default_rng(seed)
    lo, hi = max(3, h // 400), max(8, h // 70)
    cuts = [0]
    while cuts[-1] < h - lo:
        cuts.append(cuts[-1] + int(rng.integers(lo, hi + 1)))
    cuts[-1] = h
    S = cv2.integral(cost, sdepth=cv2.CV_64F)
    half = length // 2
    at = np.arange(half, w - half)
    scale = float(np.median(cost)) + 1e-9
    M, steps = None, []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mean = (S[b, at + half] - S[a, at + half] - S[b, at - half] + S[a, at - half]) / ((b - a) * 2 * half * scale)
        noise = np.interp(at, np.linspace(at[0], at[-1], 8), rng.random(8))
        here = (b - a) * (mean + 0.8 * noise)
        if M is None:
            M = here
            continue
        # 在两条的交界处横向移动的代价：0.15 × 沿途的差别
        r0, r1 = max(0, a - 2), min(h, a + 3)
        c = np.cumsum(cost[r0:r1, half:w - half].mean(axis=0)) * 0.15 / scale
        L, R = M - c, (M + c)[::-1]
        kl, kr = _running_argmin(L), len(M) - 1 - _running_argmin(R)[::-1]
        go_left = M[kl] - c[kl] + c <= M[kr] + c[kr] - c
        back = np.where(go_left, kl, kr)
        M = np.where(go_left, M[kl] - c[kl] + c, M[kr] + c[kr] - c) + here
        steps.append(back)
    seam = np.empty(h, np.int32)
    k = int(np.argmin(M))
    for n in range(len(cuts) - 2, -1, -1):
        seam[cuts[n]:cuts[n + 1]] = at[k]
        if n:
            k = int(steps[n - 1][k])
    return seam


def _running_argmin(v):
    """每个位置之前（含自己）最小值所在的下标。"""
    m = np.minimum.accumulate(v)
    idx = np.where(v == m, np.arange(len(v)), 0)
    return np.maximum.accumulate(idx)


def _keep_contrast(a, b, s):
    """两层互不相关的细纹叠在一起会变淡，按叠加比例把细纹的强弱补回来。a、b 是线性光，s 是 b 的占比。"""
    la, lb = (cv2.GaussianBlur(v, (0, 0), 3.0) for v in (a, b))
    fa, fb = a - la, b - lb
    rho = float(np.clip((fa * fb).mean() / (np.sqrt((fa ** 2).mean() * (fb ** 2).mean()) + 1e-12), 0, 1))
    k = 1 / np.sqrt(s ** 2 + (1 - s) ** 2 + 2 * rho * s * (1 - s))
    return np.maximum(la * (1 - s) + lb * s + (fa * (1 - s) + fb * s) * k, 0)


def _blend(a, b, d, closed=False):
    """规则花纹的分粗细拼合：细节沿接缝切开，保持清楚；反光和色调在宽一些的范围里过渡，不留硬边。

    a、b 是对齐好的同样大小的两层，d 是离接缝的距离（小于 0 用 a，大于 0 用 b）。两层是同一种花纹，
    粗的差别只能来自光线，一律平缓过渡；细的几档要看对不对得上，对不上（孔之间的皮纹）仍然切开，免得叠出重影。
    随机纹理不用这个办法：石子、皱褶这些东西切开看着自然，平缓过渡反而像半透明的重影。
    """
    h, w = d.shape
    n = min(h, 128) if closed else 0
    if n:
        a, b, d = (np.concatenate([v[-n:], v, v[:n]]) for v in (a, b, d))
    x = np.arange(w, dtype=np.float32)
    edge = max(w / 6, 1.0)
    lo, hi = (np.clip(v / edge, 0, 1) for v in (x + 0.5, w - x - 0.5))
    lo, hi = lo * lo * (3 - 2 * lo), hi * hi * (3 - 2 * hi)      # 重叠带的两边必须完全用回原来那一层
    hard = (d > 0).astype(np.float32)

    def blur(v, s):
        k = max(1, int(s // 4))
        if k == 1:
            return cv2.GaussianBlur(v, (0, 0), s, borderType=cv2.BORDER_REFLECT)
        small = cv2.resize(v, (max(1, v.shape[1] // k), max(1, v.shape[0] // k)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), s / k, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
    narrow = cv2.GaussianBlur(hard, (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)
    out, pa, pb = 0, a, b
    last = narrow
    for s in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        if s > w / 7:
            break
        la, lb = blur(a, s), blur(b, s)
        fa, fb = pa - la, pb - lb
        ga, gb = fa.mean(axis=2), fb.mean(axis=2)
        same = blur(ga * gb, 3 * s) / (np.sqrt(blur(ga * ga, 3 * s) * blur(gb * gb, 3 * s)) + 1e-9)
        last = 1 - (1 - blur(hard, s) * lo) * hi
        m = last if s >= 16 else narrow + (last - narrow) * np.clip((same - 0.5) / 0.35, 0, 1)
        rho = np.clip(same, 0, 1)                              # 对不上的两层叠在一起会变淡，补回来
        k = 1 / np.sqrt(np.maximum(m * m + (1 - m) ** 2 + 2 * rho * m * (1 - m), 0.4))
        out = out + fa * ((1 - m) * k)[..., None] + fb * (m * k)[..., None]
        pa, pb = la, lb
    out = out + pa * (1 - last[..., None]) + pb * last[..., None]
    # 浅色块旁边的细缝配上深色块的底子会变成死黑或发青：结果不许超出两层原来的范围
    out = np.clip(out, 0.9 * np.minimum(a, b), 1.1 * np.maximum(a, b))
    return out[n:-n] if n else out


def join(img, size, band, protect=None, closed=False, feather=1.0, fibres=False, aligned=False):
    """把图像右侧多出来的 band 列叠到左侧，得到横向可以无缝平铺的图。

    img 宽 size + band。返回 (结果, 结果的保护区域, 接缝位置, 平均代价, 每个像素被改动的程度)。
    """
    left, right = img[:, :band], img[:, size:size + band]
    prot = None if protect is None else np.maximum(protect[:, :band], protect[:, size:size + band])
    cost = difference_cost(left, right, prot)
    edge = max(1, band // 32)                   # 接缝不贴着重叠带的边走，给融合留出位置
    cost[:, :edge] += 5
    cost[:, -edge:] += 5
    if fibres:
        length = max(8, band // 4)
        seam = _fibres(cost, length)
        mean_cost = float(cost[np.arange(len(seam)), seam].mean())
    else:
        seam, mean_cost = find_seam(cost, closed)
    x = np.arange(band, dtype=np.float32)[None, :]
    d = x - seam[:, None].astype(np.float32) + 0.5          # 小于 0 用 right，大于 0 用 left
    if fibres:
        t = np.clip(d / length + 0.5, 0, 1)
        soft = t * t * (3 - 2 * t)
        soft = cv2.copyMakeBorder(soft, 4, 4, 0, 0, cv2.BORDER_WRAP if closed else cv2.BORDER_REPLICATE)
        soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=0.01, sigmaY=0.8)[4:-4]
    elif closed:
        soft = cv2.copyMakeBorder((d > 0).astype(np.float32), 16, 16, 0, 0, cv2.BORDER_WRAP)
        soft = cv2.GaussianBlur(soft, (0, 0), feather, borderType=cv2.BORDER_REPLICATE)[16:-16]
    else:
        soft = cv2.GaussianBlur((d > 0).astype(np.float32), (0, 0), feather, borderType=cv2.BORDER_REPLICATE)
    # 大范围的亮度差在整个重叠带里平缓过渡，避免接缝两侧一深一浅
    t = (x + 0.5) / band
    ramp = (t * t * (3 - 2 * t))[..., None]                 # 0：全用 right；1：全用 left
    ratio = _smooth_ratio(right, left, prot, band / 2.5, closed)    # right / left，只取大范围的差
    r2 = right * ratio ** (-ramp)
    l2 = left * ratio ** (1 - ramp)
    r2, l2 = _match_detail(r2, l2, prot, band / 2.5, ramp[..., 0], closed)
    soft = soft[..., None]
    out = img[:, :size].copy()
    out[:, :band] = _keep_contrast(r2, l2, soft) if fibres else _blend(r2, l2, d, closed) if aligned \
        else r2 * (1 - soft) + l2 * soft
    prot_out = None
    if protect is not None:
        prot_out = protect[:, :size].copy()
        prot_out[:, :band] = right_left_mix(protect[:, size:size + band], protect[:, :band], d)
    mixed = np.zeros(out.shape[:2], np.float32)
    mixed[:, :band] = 1 - np.abs(2 * soft[..., 0] - 1)
    return out, prot_out, seam, mean_cost, mixed, texture_gap(left, right, seam)


def texture_gap(left, right, seam, sigma=14.0):
    """沿接缝比较两侧的质感：细节强弱和颜色。返回每行的差别，0 表示一样，0.5 约等于差五成。

    单看相邻像素的差，看不出“一边是龟裂纹、一边是细纹”这种突变。
    """
    def soft(v):
        d = display(v)
        lum = d.mean(axis=2)
        fine = cv2.GaussianBlur(np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 1.5)), (0, 0), sigma)
        mid = np.abs(cv2.GaussianBlur(lum, (0, 0), 1.5) - cv2.GaussianBlur(lum, (0, 0), 6))
        tone = cv2.GaussianBlur(d, (0, 0), sigma)
        return np.log(fine + 0.004), np.log(cv2.GaussianBlur(mid, (0, 0), sigma) + 0.004), tone
    fa, ma, ta = soft(left)
    fb, mb, tb = soft(right)
    gap = np.maximum(np.abs(fa - fb), np.abs(ma - mb)) + 4 * np.abs(ta - tb).max(axis=2)
    return gap[np.arange(len(seam)), seam]


def right_left_mix(right, left, d):
    return np.where(d > 0, left, right)


def make_tile(img, size, band, protect=None, grain=None, aligned=False):
    """img 是 (高 + 纵向重叠, 宽 + 横向重叠) 的图，返回两个方向都能无缝平铺的贴图和接缝信息。

    grain 是纹路走向（横向、竖向或 None），横切纹路的那条接缝改用顺着纤维错开的拼法。
    aligned 表示两侧的花纹是按格子对齐的，反光和色调可以平缓过渡。
    """
    (w, h), (bw, bh) = size, band
    a, pa, seam_x, cost_x, mix_a, gap_x = join(img, w, bw, protect, fibres=grain == "横向", aligned=aligned)

    def turn(v):
        return None if v is None else np.ascontiguousarray(np.swapaxes(v, 0, 1))
    b, pb, seam_y, cost_y, mix_b, gap_y = join(turn(a), h, bh, turn(pa), closed=True, fibres=grain == "竖向",
                                               aligned=aligned)
    # 第一条接缝在第二步里也被搬动了：记录最终贴图上的接缝位置
    lab = np.zeros((h + bh, w), bool)
    lab[:, :bw] = np.arange(bw)[None] < seam_x[:, None]      # True：来自右侧多出来的部分
    top = np.arange(bh)[:, None] < seam_y[None, :]           # True：来自下方多出来的部分
    lab_t = lab[:h].copy()
    lab_t[:bh] = np.where(top, lab[h:h + bh], lab[:bh])
    src = lab_t.astype(np.uint8)
    src[:bh] += 2 * top.astype(np.uint8)
    mix = mix_a[:h].copy()
    mix[:bh] = np.where(top, mix_a[h:h + bh], mix_a[:bh])
    mix = np.maximum(mix, turn(mix_b))
    return turn(b), turn(pb), dict(source=src, mixed=mix, cost=(cost_x, cost_y), seam_x=seam_x, seam_y=seam_y,
                                 gap_x=gap_x, gap_y=gap_y)


def crossing(source, band):
    """两条接缝交叉的位置 (x, y)。接缝在重叠带里，不在贴图边界上：边界两侧在原图里本来就相邻，看不出毛病。"""
    source = source[:band[1] + 1, :band[0] + 1]
    a = [source[:-1, :-1], source[:-1, 1:], source[1:, :-1], source[1:, 1:]]
    kinds = sum(np.any([v == k for v in a], axis=0).astype(np.uint8) for k in range(4))
    y, x = np.nonzero(kinds >= 3)
    return (int(x[0]) + 1, int(y[0]) + 1) if len(x) else (band[0] // 2, band[1] // 2)


def seam_lines(source):
    """由来源标记得到接缝经过的像素。贴图边界两侧在原图里本来就相邻，不算接缝。"""
    e = np.zeros(source.shape, bool)
    e[:, 1:] |= source[:, 1:] != source[:, :-1]
    e[1:] |= source[1:] != source[:-1]
    return e
