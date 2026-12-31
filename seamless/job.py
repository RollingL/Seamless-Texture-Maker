"""处理一张样品并写出所有文件：贴图、同名 JSON、预览图。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__, imageio, metrics, preview, seam
from .perf import Timer, peak_memory_bytes
from .pipeline import Options, process


def _numbers(text, count, what):
    parts = [p for p in str(text).replace("，", ",").replace(";", ",").replace("；", ",")
             .replace(" ", ",").replace("x", ",").replace("×", ",").split(",") if p]
    try:
        v = [float(p) for p in parts]
    except ValueError:
        v = []
    if len(v) != count or not np.isfinite(v).all():
        raise ValueError(f"“{what}”要填 {count} 个数字，用逗号分开，现在是：{text}")
    return v


def _one_number(text, what, low, high):
    v = _numbers(text, 1, what)[0]
    if not low <= v <= high:                             # NaN 也会落到这里
        raise ValueError(f"“{what}”要在 {low:g} 到 {high:g} 之间，现在填的是：{text}")
    return v


def options_from_row(row, folder):
    """把清单里的一行（中文列名）变成处理选项。空格子用默认值。"""
    g = lambda k: str(row.get(k) or "").strip()
    opt = Options(route=g("路线") or "自动")
    if g("可用区域") in ("整张", "全部"):
        opt.whole = True
    elif g("可用区域"):
        opt.usable = tuple(_numbers(g("可用区域"), 4, "可用区域"))
    if g("四角"):
        v = _numbers(g("四角"), 8, "四角")
        opt.corners = [v[i:i + 2] for i in range(0, 8, 2)]
        if g("四角宽高毫米"):
            opt.corner_size, opt.corner_is_mm = tuple(_numbers(g("四角宽高毫米"), 2, "四角宽高毫米")), True
        elif g("四角宽高比"):
            opt.corner_size = tuple(_numbers(g("四角宽高比").replace(":", ",").replace("：", ","), 2, "四角宽高比"))
        else:
            raise ValueError("填了“四角”，还要填“四角宽高毫米”，例如 100,80")
        if min(opt.corner_size) <= 0:
            raise ValueError("“四角宽高毫米”必须是大于 0 的数字")
    if g("每毫米像素"):
        opt.px_per_mm = _one_number(g("每毫米像素"), "每毫米像素", 0.01, 2000)
        opt.scale_source = g("标定来源")
    if g("量长度"):
        opt.ruler = tuple(_numbers(g("量长度"), 4, "量长度"))
        opt.ruler_mm = _one_number(g("量长度毫米"), "量长度毫米", 0.01, 100000)
    if g("最短孔距毫米"):
        opt.period_mm = _one_number(g("最短孔距毫米"), "最短孔距毫米", 0.01, 10000)
    if g("光照强度"):
        opt.light = _one_number(g("光照强度"), "光照强度", 0, 1.5)
    opt.scanned = "扫描" in g("采集方式")
    if g("光照范围"):
        opt.light_scale = _one_number(g("光照范围"), "光照范围", 0.05, 2)
    if g("偏色校正"):
        opt.tint = _one_number(g("偏色校正"), "偏色校正", 0, 1)
    flat = (Path(folder) / g("灰卡照片")) if g("灰卡照片") else None
    return opt, flat


def _split(before, after, size):
    """左半边处理前，右半边处理后，用来看颜色和细节有没有变。"""
    h, w = before.shape[:2]
    n = min(size, h, w)
    y, x = (h - n) // 2, (w - n) // 2
    v = preview.display(before[y:y + n, x:x + n]).copy()
    a = preview.display(after[y:y + n, x:x + n])
    v[:, n // 2:] = a[:, n // 2:]
    v[:, n // 2 - 1:n // 2 + 1] = (1.0, 0.85, 0.1)
    return v


def make_record(photo, opt, res, tile_name, bits=16):
    """贴图旁边那份 JSON 的内容。命令行和界面共用。"""
    return {
        "贴图": tile_name,
        "像素": res.info["像素"], "毫米": res.info["毫米"], "每毫米像素": res.info["每毫米像素"],
        "标定": res.info["标定"], "路线": res.route,
        "纹理方向": "贴图横向对应照片里的 %.2f° 方向" % res.info["选区"].get("贴图横向在照片里的倾斜角", 0.0),
        "颜色": {"编码": "sRGB", "位深": bits, "原图颜色配置": photo.color.get("名称"),
               "换算": photo.color.get("方式", "没有配置，按 sRGB 读取")},
        "原图": {"文件": photo.path.name, "像素": list(photo.size), "位深": photo.bits, "SHA256": photo.sha256},
        "处理参数": {k: v for k, v in vars(opt).items() if v is not None and v is not False and v != ""},
        "测量结果": {k: v for k, v in res.info.items()
                 if k not in ("像素", "毫米", "每毫米像素", "标定", "路线")},
        "提醒": photo.notes + res.warnings,
        "软件版本": __version__, "处理时间": datetime.now().isoformat(timespec="seconds"),
    }


def _keep_other_photo(out_dir, record_file, sha):
    """换了照片但名字相同：上一张的成品改名留着，不悄悄盖掉。"""
    try:
        old = json.loads(record_file.read_text(encoding="utf-8"))["原图"]["SHA256"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if old != sha:
        n = 1
        while (to := out_dir.with_name(f"{out_dir.name}_旧照片{n}")).exists():
            n += 1
        out_dir.rename(to)
        out_dir.mkdir()


def run(path, out_dir, row=None, folder=None):
    path, out_dir = Path(path), Path(out_dir)
    row = row or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    opt, flat_path = options_from_row(row, folder or path.parent)
    with timer.step("读取"):
        photo = imageio.load(path)
        flat = imageio.load(flat_path).rgb if flat_path else None
    res = process(photo.rgb, opt, flat, timer)
    name = row.get("样本编号") or path.stem
    tile_file = out_dir / f"{name}_无缝.png"
    _keep_other_photo(out_dir, tile_file.with_suffix(".json"), photo.sha256)
    part = tile_file.with_name(name + ".tmp.png")
    with timer.step("写入贴图"):
        try:
            imageio.save(part, res.tile, 16)
            part.replace(tile_file)                          # 写完整了才换上去，磁盘满也不会弄坏旧成品
        finally:
            part.unlink(missing_ok=True)
    record = make_record(photo, opt, res, tile_file.name)
    # 贴图和 JSON 是交付内容；预览只供检查，单独计时
    side = Timer()
    with side.step("预览"):
        line = seam.seam_lines(res.source)
        bw, bh = res.info["重叠带像素"]
        h, w = line.shape
        n = min(900, h, w)
        here = (bh // 2, bw // 2)
        imageio.save_preview(out_dir / "1_原图和选区.jpg", preview.outline(photo.rgb, res.polygon))
        corner = preview.corner(res.tile, n, here)
        imageio.save_preview(out_dir / "2_四角交汇处_原始大小.jpg", corner, 93)
        ys = (np.arange(n) - n // 2 + here[0]) % h
        xs = (np.arange(n) - n // 2 + here[1]) % w
        marked = corner.copy()
        marked[line[np.ix_(ys, xs)]] = (1, 0.1, 0.1)
        imageio.save_preview(out_dir / "3_接缝的实际位置.jpg", marked, 90)
        wx, wy = res.info["最可疑位置"]
        imageio.save_preview(out_dir / "4_接缝最可疑处_原始大小.jpg", preview.corner(res.tile, min(600, h, w), (wy, wx)), 93)
        imageio.save_preview(out_dir / "5_平铺5x5.jpg", preview.tiled(res.tile, 5), 90)
        imageio.save_preview(out_dir / "6_平铺10x10.jpg", preview.tiled(res.tile, 10), 90)
        imageio.save_preview(out_dir / "7_处理前后对照_左前右后.jpg", _split(res.before, res.tile, 900), 93)
        imageio.save_preview(out_dir / "8_差异图.jpg", preview.difference(res.before, res.tile), 88)
        low, _ = metrics.low_frequency_map(res.tile)
        imageio.save_preview(out_dir / "9_明暗不均热力图.png", preview.fit_map(preview.heat(low)))
    record["性能"] = {"各步耗时秒": {k: round(v, 2) for k, v in timer.steps.items()},
                    "自动处理总耗时秒": round(timer.total, 2), "预览耗时秒": round(side.total, 2),
                    "峰值内存GiB": round(peak_memory_bytes() / 2 ** 30, 2)}
    (out_dir / f"{name}_无缝.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
