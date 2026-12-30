"""工程文件：一个 .seamless 文件，里面是 JSON（设置、尺寸、校验值）加 NPZ（形变场、接缝、增益、保护区域）。

照片本身不放进去，只记下位置和校验值。重开时用同一张照片和同样的设置重新计算，再核对结果是否一致。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__

EXT = ".seamless"
FORMAT = 1


def tile_sha(tile):
    """贴图像素的校验值。tile 是写进文件的整数像素。"""
    return hashlib.sha256(np.ascontiguousarray(tile)).hexdigest()


def thumb(tile, size=256):
    """很小的 8 位缩略图：换了电脑或版本，结果差几个最低位时，用它判断是不是还算同一张。"""
    k = size / max(tile.shape[:2])
    a = cv2.resize(tile, (max(1, round(tile.shape[1] * k)), max(1, round(tile.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return np.round(a / 257).astype(np.uint8) if a.dtype == np.uint16 else a


def pack(recipe, protect=None):
    """把复现数据整理成能存进 NPZ 的数组。"""
    out = {k: np.asarray(v) for k, v in recipe.items()}
    if protect is not None:
        out["保护区域"] = np.packbits(protect > 0.5, axis=1)
    return out


def save(path, photo_path, settings, record, arrays, sha, small, photo_sha):
    """写工程文件。先写到旁边的临时文件，成功后再替换，中途出错不会弄坏旧工程。"""
    path, photo_path = Path(path), Path(photo_path).resolve()
    try:
        near = Path(os.path.relpath(photo_path, path.resolve().parent)).as_posix()
    except ValueError:                                       # Windows 上不在同一个盘
        near = ""
    head = {"格式版本": FORMAT, "软件版本": __version__, "计算库": {"numpy": np.__version__, "opencv": cv2.__version__},
            "保存时间": datetime.now().isoformat(timespec="seconds"),
            "照片": {"位置": str(photo_path), "相对工程文件的位置": near, "SHA256": photo_sha},
            "设置": settings, "结果": record, "贴图校验值": sha}
    part = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("工程.json", json.dumps(head, ensure_ascii=False, indent=2))
            if arrays:
                buf = io.BytesIO()
                np.savez_compressed(buf, **arrays)
                z.writestr("数据.npz", buf.getvalue())
            if small is not None:
                ok, png = cv2.imencode(".png", small[:, :, ::-1])
                z.writestr("缩略图.png", png.tobytes())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def load(path):
    """读工程文件。返回 (JSON 内容, 数组, 缩略图)。"""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as z:
            head = json.loads(z.read("工程.json"))
            names = z.namelist()
            arrays = {}
            if "数据.npz" in names:
                with np.load(io.BytesIO(z.read("数据.npz")), allow_pickle=False) as d:
                    arrays = {k: d[k] for k in d.files}
            small = None
            if "缩略图.png" in names:
                small = cv2.imdecode(np.frombuffer(z.read("缩略图.png"), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as e:
        raise ValueError(f"“{path.name}”不是有效的工程文件，或者已经损坏") from e
    if not isinstance(head, dict) or not isinstance(head.get("设置"), dict) or "照片" not in head:
        raise ValueError(f"“{path.name}”不是有效的工程文件，或者已经损坏")
    if head.get("格式版本", 0) > FORMAT:
        raise ValueError("这个工程是用更新的版本保存的，请先更新软件")
    return head, arrays, small


def find_photo(path, head):
    """按工程里记的位置找照片：先找相对位置（整个文件夹搬走也能找到），再找原来的位置。找不到返回 None。"""
    where = head["照片"]
    near = where.get("相对工程文件的位置")
    tries = [Path(path).resolve().parent / near] if near else []
    tries += [Path(where["位置"]), Path(path).resolve().parent / Path(where["位置"].replace("\\", "/")).name]
    return next((Path(os.path.normpath(p)) for p in tries if p.is_file()), None)


def same_result(head, small, tile):
    """重新计算的贴图和保存时一样吗？返回 (是否放心, 给使用者看的话)。"""
    if not head.get("贴图校验值"):
        return True, ""
    if tile_sha(tile) == head["贴图校验值"]:
        return True, "结果和保存时完全一致"
    now = thumb(tile)
    if small is not None and now.shape == small.shape:
        worst = float(np.percentile(np.abs(now.astype(int) - small.astype(int)), 99.9))
        if worst <= 2:
            return True, "结果和保存时有极细微的数值差别，肉眼看不出来（电脑或计算库的版本不同）"
    return False, "结果和保存时不一样。可能是软件换了版本，请重新检查接缝和尺寸"
