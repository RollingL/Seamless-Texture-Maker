"""图像读写：8/16 位 PNG、TIFF（读取时也接受 JPEG），识别颜色配置（ICC）。

内部统一用 32 位浮点的线性光 RGB。写出 16 位文件时不经过 8 位。
"""
from __future__ import annotations

import hashlib
import io
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

from .color import decode_table, encode

Image.MAX_IMAGE_PIXELS = None          # 允许导入超过 8K 的原图
MAX_PIXELS = 400_000_000               # 约 20000×20000，防止误开超大文件把内存占满
READABLE = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}


@dataclass
class Photo:
    path: Path
    rgb: np.ndarray                    # 线性光 RGB，float32
    bits: int
    icc: bytes | None
    icc_name: str                      # 配置文件里写的名字；没有则为空
    sha256: str
    notes: list[str] = field(default_factory=list)
    curve: np.ndarray | None = None    # 颜色配置自带的明暗曲线（65536 点）；None 表示用标准 sRGB 曲线

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]


def _icc_name(icc):
    try:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return ImageCms.getProfileDescription(prof).strip().replace("\x00", "")
    except Exception:
        return "无法识别的配置"


def _icc_curve(icc):
    """读出颜色配置里“编码值 → 线性光”的曲线，返回 65536 点的表；读不懂时返回 None。"""
    x = np.arange(65536) / 65535.0
    try:
        for i in range(struct.unpack(">I", icc[128:132])[0]):
            sig, off, size = struct.unpack(">4sII", icc[132 + 12 * i:144 + 12 * i])
            if sig not in (b"kTRC", b"gTRC"):
                continue
            t = icc[off:off + size]
            if t[:4] == b"curv":
                n = struct.unpack(">I", t[8:12])[0]
                if n == 0:
                    return x
                v = np.frombuffer(t[12:12 + 2 * n], ">u2").astype(float)
                return x ** (v[0] / 256) if n == 1 else np.interp(x, np.linspace(0, 1, n), v / 65535)
            if t[:4] == b"para":
                kind = struct.unpack(">H", t[8:10])[0]
                n = (1, 3, 4, 5, 7)[kind]
                g, a, b, c, d, e, f = [*(v / 65536 for v in struct.unpack(f">{n}i", t[12:12 + 4 * n])), *[0] * 7][:7]
                if kind == 0:
                    return x ** g
                if kind in (1, 2):                      # 分界点在 -b/a，常数项是 c
                    return np.where(x >= -b / a, np.maximum(a * x + b, 0) ** g, 0) + (c if kind == 2 else 0)
                return np.where(x >= d, np.maximum(a * x + b, 0) ** g + e, c * x + f)
    except (struct.error, ZeroDivisionError, IndexError, ValueError):
        pass
    return None


def _orient(a, code):
    """按 EXIF 方向把图转正。"""
    return {2: lambda: a[:, ::-1], 3: lambda: a[::-1, ::-1], 4: lambda: a[::-1],
            5: lambda: a.swapaxes(0, 1), 6: lambda: a.swapaxes(0, 1)[:, ::-1],
            7: lambda: a.swapaxes(0, 1)[::-1, ::-1],
            8: lambda: a.swapaxes(0, 1)[::-1]}.get(code, lambda: a)()


def _read_raw(path):
    """返回 (整数像素数组, ICC, EXIF 方向)，数组为 H×W 或 H×W×C，通道顺序 RGB。"""
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tf:
            if len(tf.pages) == 0:
                raise ValueError("文件不完整，可能没有拷贝完，请重新复制一份")
            page = max(tf.pages[:8], key=lambda p: p.imagewidth * p.imagelength)     # 第一页有时只是缩略图
            end = path.stat().st_size
            if any(o + n > end for o, n in zip(page.dataoffsets, page.databytecounts)):
                raise ValueError("文件不完整，可能没有拷贝完，请重新复制一份")
            a = page.asarray()
            if page.photometric == tifffile.PHOTOMETRIC.PALETTE:
                a = np.moveaxis(page.colormap[:, a], 0, -1)
            elif page.photometric not in (tifffile.PHOTOMETRIC.RGB, tifffile.PHOTOMETRIC.MINISBLACK,
                                          tifffile.PHOTOMETRIC.YCBCR):
                raise ValueError(f"不支持的 TIFF 颜色模式：{page.photometric.name}，请另存为 RGB")
            if a.ndim == 3 and page.planarconfig == tifffile.PLANARCONFIG.SEPARATE:
                a = np.moveaxis(a, 0, -1)
            tag = page.tags.get(34675)
            ori = page.tags.get(274)
            return a, (bytes(tag.value) if tag else None), (int(ori.value) if ori else 1)
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError(f"图片太大（{im.width}×{im.height}），请先裁切到 2 万像素以内")
        icc = im.info.get("icc_profile")
        ori = int(im.getexif().get(274, 1) or 1)
        if suffix == ".png":
            a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            if a is None:
                raise ValueError("PNG 文件损坏，无法解码")
            if a.ndim == 3:
                a = a[:, :, [2, 1, 0] + ([3] if a.shape[2] == 4 else [])]
            return a, icc, ori
        if im.mode == "CMYK":
            raise ValueError("CMYK 图片不能直接处理，请另存为 RGB")
        return np.asarray(im.convert("RGB")), icc, ori


def load(path) -> Photo:
    path = Path(path)
    if path.suffix.lower() not in READABLE:
        raise ValueError(f"不支持的格式：{path.suffix}。请用 PNG、TIFF 或 JPEG")
    a, icc, ori = _read_raw(path)
    notes = []
    if a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"不支持的像素类型：{a.dtype}。请另存为 8 位或 16 位整数")
    if ori not in (0, 1):
        a = _orient(a, ori)
        notes.append("已按照片里记录的方向把图转正")
    if a.ndim == 2 or a.shape[2] == 1:
        a = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, axis=2)
        notes.append("输入是灰度图")
    elif a.shape[2] == 2:
        a = np.repeat(a[:, :, :1], 3, axis=2)
        notes.append("输入是灰度图，已忽略透明通道")
    elif a.shape[2] > 3:
        a = a[:, :, :3]
        notes.append("已忽略透明通道")
    bits = 8 if a.dtype == np.uint8 else 16
    if path.suffix.lower() in (".jpg", ".jpeg"):
        notes.append("输入是 JPEG（有压缩损失），建议以后用 16 位 TIFF")
    name = _icc_name(icc) if icc else ""
    had_profile = bool(icc)
    curve = _icc_curve(icc) if icc else None
    table = decode_table(bits)
    if curve is not None:
        curve = np.maximum.accumulate(np.clip(curve, 0, 1)).astype(np.float64)
        # 和标准曲线只差一点点时按 sRGB 处理，否则用它自己的曲线，匀光才不会偏色
        if np.abs(np.cbrt(curve) - np.cbrt(decode_table(16))).max() < 0.02 or np.any(np.diff(curve[256:]) <= 0):
            curve = None
        else:
            table = curve[np.arange(1 << bits) * (65535 // ((1 << bits) - 1))].astype(np.float32)
    if icc and icc[16:20] == b"GRAY":
        # 灰度配置放进彩色文件里别的软件读不了；曲线已经用来换算，输出改成标准 sRGB
        notes.append(f"输入带灰度颜色配置“{name}”，已换算成 sRGB 输出")
        icc, name, curve = None, "", None
    elif icc and icc[16:20] != b"RGB ":
        notes.append(f"文件里的颜色配置“{name}”不是给 RGB 图片用的，已忽略，按 sRGB 处理")
        icc, name, curve = None, "", None
    if icc and "srgb" not in name.lower():
        notes.append(f"颜色配置是“{name}”，不是 sRGB。第 0 步不做转换，原样带到输出文件里；"
                     "在 VRED 里打开“使用 ICC 配置文件”即可正确显示")
    elif not icc and not had_profile:
        notes.append("图片没有颜色配置，按 sRGB 处理")
    rgb = table[a]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return Photo(path, rgb, bits, icc, name, digest, notes, curve)


def _png_with_icc(png, icc):
    """把颜色配置插进 PNG（紧跟在文件头之后），OpenCV 自己不会写。"""
    body = b"ICC Profile\x00\x00" + zlib.compress(icc)
    chunk = struct.pack(">I", len(body)) + b"iCCP" + body
    chunk += struct.pack(">I", zlib.crc32(b"iCCP" + body))
    return png[:33] + chunk + png[33:]            # 8 字节签名 + 25 字节 IHDR


def save(path, linear, bits=16, icc=None, curve=None):
    """把线性光 RGB 存成 PNG 或 TIFF，返回写出的整数像素。curve 是读取时用的明暗曲线。"""
    path = Path(path)
    a = encode(linear, bits, curve)
    if path.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(path, a, photometric="rgb", compression="deflate", predictor=True,
                         iccprofile=icc)
    else:
        ok, buf = cv2.imencode(".png", a[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise OSError("PNG 编码失败")
        data = buf.tobytes()
        path.write_bytes(_png_with_icc(data, icc) if icc else data)
    return a


def save_preview(path, display_rgb, quality=88):
    """写 8 位预览图（JPEG 或 PNG），输入是 0～1 的显示值。用 imencode 以支持中文路径。"""
    path = Path(path)
    a = np.round(np.clip(display_rgb, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 3:
        a = a[:, :, ::-1]
    opts = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() == ".jpg" else []
    ok, buf = cv2.imencode(path.suffix, a, opts)
    if not ok:
        raise OSError("预览图编码失败")
    path.write_bytes(buf.tobytes())
