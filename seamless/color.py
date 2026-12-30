"""颜色换算：sRGB 编码值和线性光之间的转换，以及亮度。"""
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def srgb_to_linear(v):
    v = np.asarray(v)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v):
    v = np.maximum(v, 0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def decode_table(bits):
    """整数像素值 → 线性光的查找表。查表比逐像素做乘方快得多。"""
    n = 1 << bits
    return srgb_to_linear(np.arange(n, dtype=np.float64) / (n - 1)).astype(np.float32)


def encode(linear, bits, curve=None):
    """线性光 → 整数像素值，按行分块以控制内存。curve 给定时用它的反函数代替 sRGB 曲线。"""
    peak = (1 << bits) - 1
    out = np.empty(linear.shape, np.uint8 if bits == 8 else np.uint16)
    for y in range(0, linear.shape[0], 512):
        part = np.clip(linear[y:y + 512], 0, 1).astype(np.float64)
        part = linear_to_srgb(part) if curve is None else np.interp(part, curve, np.linspace(0, 1, len(curve)))
        out[y:y + 512] = np.round(part * peak)
    return out


def luminance(linear):
    return linear @ LUMA


def display(linear):
    """线性光 → 0～1 的显示值（浮点），用于比较人眼看到的差别。"""
    return linear_to_srgb(np.clip(linear, 0, 1)).astype(np.float32)
