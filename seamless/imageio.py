"""图像读写：8/16 位 PNG、TIFF（读取时也接受 JPEG）。带颜色配置（ICC）的先换算成 sRGB。

内部统一用 32 位浮点的线性光 RGB。写出的都是 sRGB，并带上标准的 sRGB 配置，别的软件不用猜。
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagecodecs
import numpy as np
import tifffile
from PIL import Image

from .color import decode_table, encode
from .icc import gray_table, to_srgb

Image.MAX_IMAGE_PIXELS = None          # 允许导入超过 8K 的原图
MAX_PIXELS = 400_000_000               # 约 20000×20000，防止误开超大文件把内存占满
TOO_BIG = "图片太大（{}×{}），请先裁切到 2 万像素以内"
READABLE = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
SRGB = imagecodecs.cms_profile("srgb")  # 写进每张贴图的标准 sRGB 配置，588 字节


@dataclass
class Photo:
    path: Path
    rgb: np.ndarray                    # 线性光 RGB，float32
    bits: int
    sha256: str
    notes: list[str] = field(default_factory=list)
    color: dict = field(default_factory=dict)       # 原来的颜色配置和换算办法；没有配置则为空

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]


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
            if page.imagewidth * page.imagelength > MAX_PIXELS:
                raise ValueError(TOO_BIG.format(page.imagewidth, page.imagelength))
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
            raise ValueError(TOO_BIG.format(im.width, im.height))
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
    rgb, color = None, {}
    kind = icc[16:20] if icc else b""
    if kind == b"RGB ":
        try:
            rgb, color = to_srgb(a, icc)
        except ValueError as e:
            notes.append(f"{e}，已按 sRGB 处理")
        else:
            if not color["是sRGB"]:
                notes.append(f"照片的颜色配置是“{color['名称']}”，已换算成 sRGB")
            if color["超出比例"] > 0.001:
                notes.append(f"有 {color['超出比例']:.1%} 的地方颜色太鲜艳，超出 sRGB 能表示的范围，会略微变淡")
    elif kind == b"GRAY":
        table = gray_table(icc, bits)
        if table is not None:
            rgb = table[a]
            notes.append("照片带灰度颜色配置，已换算成 sRGB")
    elif icc:
        notes.append("文件里的颜色配置不是给 RGB 图片用的，已忽略，按 sRGB 处理")
    else:
        notes.append("图片没有颜色配置，按 sRGB 处理")
    if rgb is None:
        rgb = decode_table(bits)[a]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return Photo(path, rgb, bits, digest, notes, color)


def _png_with_icc(png, icc):
    """把颜色配置插进 PNG（紧跟在文件头之后），OpenCV 自己不会写。"""
    body = b"ICC Profile\x00\x00" + zlib.compress(icc)
    chunk = struct.pack(">I", len(body)) + b"iCCP" + body
    chunk += struct.pack(">I", zlib.crc32(b"iCCP" + body))
    return png[:33] + chunk + png[33:]            # 8 字节签名 + 25 字节 IHDR


def save(path, linear, bits=16):
    """把线性光 RGB 存成 sRGB 的 PNG 或 TIFF，返回写出的整数像素。"""
    a = encode(linear, bits)
    write(path, a)
    return a


def write(path, a):
    """把 sRGB 整数像素（8 或 16 位）写成 PNG 或 TIFF。"""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        tifffile.imwrite(path, a, photometric="rgb", compression="deflate", predictor=True,
                         iccprofile=SRGB)
    else:
        ok, buf = cv2.imencode(".png", a[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise OSError("PNG 编码失败")
        data = buf.tobytes()
        path.write_bytes(_png_with_icc(data, SRGB))


def read_dpi(path):
    """文件里写的分辨率（dpi）。平板扫描仪会如实写上；相机写的数没有意义。没有就返回 None。"""
    try:
        with Image.open(path) as im:
            x = float(im.info.get("dpi", (0, 0))[0])
    except (OSError, ValueError, TypeError, ZeroDivisionError):
        return None
    return round(x, 2) if x >= 1 else None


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
