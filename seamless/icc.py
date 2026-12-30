"""颜色配置（ICC）换算：把带 RGB 配置的整数像素换成 sRGB 原色的线性光。

用“相对色度”意图：配置里的白换算后仍是白。全程没有 8 位的中间步骤。
- “曲线加三原色”的配置（Adobe RGB、Display P3、ProPhoto RGB 等）自己算：查一次曲线，再乘一个 3×3 矩阵。
- 带查找表的配置（多见于扫描仪和相机）交给 Little CMS 逐点算，用浮点输出。
每次都先请 Little CMS 算几千个颜色作对照：它打不开说明配置不能用；和自己算的对不上，就整张图都用它算。
"""
from __future__ import annotations

import io
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import imagecodecs
import numpy as np
from PIL import ImageCms

from .color import decode_table, linear_to_srgb

ROWS = 64                              # 每块的行数；小块能留在处理器缓存里
MARGIN = 0.002                         # 超出 0～1 不到这么多时，算作舍入误差
# sRGB 的三原色（每列一个）在 ICC 的参考白 D50（0.9642, 1, 0.8249）下的 XYZ
SRGB_XYZ = np.array([[0.43604125, 0.38511291, 0.14304584],
                     [0.22248454, 0.71690508, 0.06061038],
                     [0.01392019, 0.09706724, 0.71391257]])


def to_srgb(pixels, icc):
    """pixels：H×W×3 的 uint8 或 uint16；icc：配置的原始字节。返回 (线性光 float32, 说明)。

    线性光已截到 0～1，“超出比例”是截之前超出 sRGB 范围的像素占多少。配置不能用时抛 ValueError。
    """
    name = _profile_name(icc)
    bits = 8 * pixels.dtype.itemsize
    curves, matrix = _shaper(icc, 1 << bits)
    colors = np.random.default_rng(0).integers(0, 1 << bits, (1, 4096, 3), pixels.dtype)
    reference = _convert(_by_lcms(icc), colors)
    shown = linear_to_srgb(np.clip(reference, 0, 1).astype(np.float64))
    is_srgb = bool(np.abs(shown - colors / ((1 << bits) - 1)).max() < 2 / 255)
    if is_srgb:                        # 各家的 sRGB 配置有细微出入，统一用标准曲线，原样存回才不会变
        how, step = "本来就是 sRGB，按标准曲线读取", _by_table([decode_table(bits)] * 3, np.eye(3))
    elif curves and np.abs(_convert(_by_table(curves, matrix), colors) - reference).max() < 5e-4:
        how, step = "按配置里的曲线和三原色换算", _by_table(curves, matrix)
    else:
        how, step = "由 Little CMS 逐点换算", _by_lcms(icc)
    linear, outside = _run(step, pixels)
    return linear, {"名称": name, "方式": how, "是sRGB": is_srgb, "超出比例": outside}


def _profile_name(icc):
    """检查是不是 RGB 配置，返回它的名称。"""
    if len(icc) < 132 or icc[36:40] != b"acsp":
        raise ValueError("颜色配置已损坏，无法读取")
    if icc[16:20] != b"RGB ":
        raise ValueError("颜色配置不是给 RGB 图片用的")
    try:                               # imagecodecs 读不出中文名，这里用 Pillow
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc)))
    except (ImageCms.PyCMSError, OSError):
        name = ""
    return name.replace("\x00", "").strip() or "名称无法识别的配置"


def gray_table(icc, bits):
    """灰度配置（扫描的黑白图）：编码值 → 线性光的查找表；读不懂时返回 None。"""
    try:
        with np.errstate(all="ignore"):
            v = _curve(_tags(icc)[b"kTRC"], 1 << bits)
    except (struct.error, KeyError, IndexError, ValueError, ZeroDivisionError):
        return None
    if not np.isfinite(v).all() or v[-1] <= v[0]:
        return None
    return np.maximum.accumulate(np.clip(v, 0, 1)).astype(np.float32)


def _tags(icc):
    entries = [struct.unpack(">4sII", icc[i:i + 12]) for i in
               range(132, 132 + 12 * min(100, *struct.unpack(">I", icc[128:132])), 12)]
    return {sig: icc[start:start + size] for sig, start, size in entries}


def _shaper(icc, levels):
    """读出三条明暗曲线（各 levels 个点）和到线性 sRGB 的矩阵；带查找表或读不懂时返回 (None, None)。"""
    try:
        tags = _tags(icc)
        if any(sig[:3] in (b"A2B", b"D2B") for sig in tags):
            return None, None
        with np.errstate(all="ignore"):                        # 坏数据算出无穷大也不要紧，后面会和 Little CMS 对
            curves = [np.clip(_curve(tags[sig], levels), 0, 1) for sig in (b"rTRC", b"gTRC", b"bTRC")]
        xyz = [struct.unpack(">3i", tags[sig][8:20]) for sig in (b"rXYZ", b"gXYZ", b"bXYZ")]
        return curves, np.linalg.solve(SRGB_XYZ, np.transpose(xyz) / 65536)
    except (struct.error, KeyError, IndexError, ValueError, ZeroDivisionError):
        return None, None


def _curve(tag, levels):
    """一条明暗曲线：编码值 → 线性光，均匀取 levels 个点。"""
    x = np.linspace(0, 1, levels)
    if tag[:4] == b"curv":
        n = struct.unpack(">I", tag[8:12])[0]
        points = np.array(struct.unpack(f">{n}H", tag[12:12 + 2 * n]))
        if n == 0:
            return x
        return x ** (points[0] / 256) if n == 1 else np.interp(x, np.linspace(0, 1, n), points / 65535)
    if tag[:4] != b"para":
        raise ValueError("不认识的曲线")
    kind = struct.unpack(">H", tag[8:10])[0]
    n = (1, 3, 4, 5, 7)[kind]
    g, a, b, c, d, e, f = [*np.array(struct.unpack(f">{n}i", tag[12:12 + 4 * n])) / 65536, *[0] * 7][:7]
    if kind == 0:
        return x ** g
    power = np.maximum(a * x + b, 0) ** g
    if kind < 3:                       # 分界点在 -b/a，两边都加常数 c
        return np.where(a * x + b >= 0, power, 0) + c
    return np.where(x >= d, power + e, c * x + f)


def _by_table(curves, matrix):
    """换算函数：每个通道查曲线，再乘矩阵。"""
    curves = [c.astype(np.float32) for c in curves]
    matrix = np.asarray(matrix, np.float32).T

    def step(part, out):
        light = np.empty(part.shape, np.float32)
        for c in range(3):
            light[..., c] = curves[c][part[..., c]]
        np.matmul(light, matrix, out=out)
    return step


def _by_lcms(icc):
    """换算函数：交给 Little CMS，整数进、浮点出，允许结果超出 0～1。"""
    target = imagecodecs.cms_profile("linearrgb")
    intent = imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC

    def step(part, out):               # 要写明不是分层排列，否则 3 行的块会被看错
        try:
            imagecodecs.cms_transform(np.ascontiguousarray(part), icc, target, colorspace="rgb", planar=False,
                                      outcolorspace="rgb", outplanar=False, intent=intent, out=out)
        except imagecodecs.CmsError:
            raise ValueError("颜色配置已损坏或缺少内容，无法用来换算颜色") from None
    return step


def _convert(step, colors):
    out = np.empty(colors.shape, np.float32)
    step(colors, out)
    return out


def _run(step, pixels):
    """按行分块、最多 4 个线程换算，直接写进结果，不占多余内存。返回 (线性光, 超出比例)。"""
    linear = np.empty(pixels.shape, np.float32)

    def work(y):
        part = linear[y:y + ROWS]
        step(pixels[y:y + ROWS], part)
        inside = cv2.countNonZero(cv2.inRange(part, (-MARGIN,) * 3, (1 + MARGIN,) * 3))
        np.clip(part, 0, 1, out=part)
        return part.shape[0] * part.shape[1] - inside

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        outside = sum(pool.map(work, range(0, len(pixels), ROWS)))
    return linear, outside / (pixels.shape[0] * pixels.shape[1])
