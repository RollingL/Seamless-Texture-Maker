"""工程文件：一个 .seamless 文件，里面是 JSON（设置、尺寸、校验值）加 NPZ（形变场、接缝、增益、保护区域）。

照片本身不放进去，只记下位置和校验值。重开时用同一张照片和同样的设置重新计算，再核对结果是否一致。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import zipfile
import zlib
from datetime import datetime
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
from PIL import Image

from . import __version__

EXT = ".seamless"
FORMAT = 1
LIMIT = {"工程.json": 16 << 20, "缩略图.png": 4 << 20, "数据.npz": 1 << 30}      # 解压后的大小上限，坏文件不会占满内存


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


def bundle(record, arrays, sha, small):
    """把一次处理的结果整理成要存进工程的样子：(记录, 贴图校验值, {文件名: 内容})。"""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    ok, png = cv2.imencode(".png", small[:, :, ::-1])
    return record, sha, {"数据.npz": buf.getvalue(), "缩略图.png": png.tobytes()}


def save(path, photo_path, settings, photo_sha, done=None, draft=None):
    """写工程文件。done 是 bundle 的结果，没有就只存设置。draft 是界面上填了一半的内容。先写到旁边的临时文件，成功后再替换，中途出错不会弄坏旧工程。"""
    path, photo_path = Path(path), Path(photo_path).resolve()
    record, sha, files = done or (None, "", {})
    try:
        near = Path(os.path.relpath(photo_path, path.resolve().parent)).as_posix()
    except ValueError:                                       # Windows 上不在同一个盘
        near = ""
    head = {"格式版本": FORMAT, "软件版本": __version__, "计算库": {"numpy": np.__version__, "opencv": cv2.__version__},
            "保存时间": datetime.now().isoformat(timespec="seconds"),
            "照片": {"位置": str(photo_path), "相对工程文件的位置": near, "SHA256": photo_sha},
            "设置": settings, "界面": draft, "结果": record, "贴图校验值": sha}
    part = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("工程.json", json.dumps(head, ensure_ascii=False, indent=2))
            for name, data in files.items():
                z.writestr(name, data)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def load(path):
    """读工程文件。返回 (JSON 内容, {文件名: 内容})。内容不对、大得离谱都算损坏，不会把坏设置带进界面。"""
    from .job import options_from_row
    path = Path(path)
    broken = f"“{path.name}”不是有效的工程文件，或者已经损坏"
    data = io.BytesIO(path.read_bytes())                     # 打不开、没权限的错误照原样报
    try:
        with zipfile.ZipFile(data) as z:
            sizes = {i.filename: i.file_size for i in z.infolist()}
            if any(sizes.get(n, 0) > most for n, most in LIMIT.items()):
                raise ValueError(broken)
            head = json.loads(z.read("工程.json"))
            files = {n: z.read(n) for n in ("数据.npz", "缩略图.png") if n in sizes}
        photo, settings = head["照片"], head["设置"]
        if not all(isinstance(v, str) for v in (photo["位置"], photo.get("相对工程文件的位置", ""), *settings.values())):
            raise ValueError(broken)
        if head.get("格式版本", 0) <= FORMAT:
            options_from_row(settings, path.parent)
    except (zipfile.BadZipFile, zlib.error, struct.error, KeyError, ValueError, TypeError, AttributeError, EOFError,
            OSError, RuntimeError, NotImplementedError) as e:
        raise ValueError(broken) from e
    if head.get("格式版本", 0) > FORMAT:
        raise ValueError("这个工程是用更新的版本保存的，请先更新软件")
    return head, files


def arrays(files):
    """工程里的形变场、接缝路径、增益和保护区域。"""
    with np.load(io.BytesIO(files["数据.npz"]), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def picture(files):
    """工程里的缩略图；没有或读不了时返回 None。"""
    try:
        with Image.open(io.BytesIO(files["缩略图.png"])) as im:
            return np.asarray(im.convert("RGB")) if max(im.size) <= 2048 else None
    except (KeyError, OSError, ValueError, SyntaxError):
        return None


def is_network(where):
    return where.replace("/", "\\").startswith("\\\\")


def find_photo(path, head, network=False):
    """按工程里记的位置找照片：先找相对位置（整个文件夹搬走也能找到），再找原来的位置。

    有好几张同名的就用内容对得上的那张。原来的位置在网络上时，network 为真才去找。找不到返回 None。
    """
    where, here = head["照片"], Path(path).resolve().parent
    near, old = where.get("相对工程文件的位置", ""), where["位置"]
    tries = [here / near] if near and not PureWindowsPath(near).anchor else []
    tries += [Path(old)] if network or not is_network(old) else []
    tries.append(here / PureWindowsPath(old).name)
    found = list(dict.fromkeys(Path(os.path.normpath(p)) for p in tries if p.is_file()))
    if len(found) > 1:
        for p in found:
            with open(p, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == where.get("SHA256"):
                    return p
    return found[0] if found else None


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
