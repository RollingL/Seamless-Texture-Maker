"""把结果做成一页网页：先讲结论和各类通过率，再逐张列出三联图。

用法：python tools/make_results_page.py 输出目录
读取 results/预评.csv（样本编号, 名称, 组, 等级, 说明, 批次, 原图）和各批次结果里的 JSON、预览图。
没有生成贴图的样张只放原图。网页开头和结尾的文字在 results/报告开头.html、results/报告结尾.html。
每一组的三联图拼成一张长图，网页按行显示，文件少、打开快。
"""
import csv
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "results"
N = 480
HERO = [("第一轮/半真实-灰纳帕-错行孔", 0.42), ("第一轮/woven-twill-black-smlscan-01", 0.55),
        ("第一轮/leather-red02-polyhaven-8k", 0.4), ("第一轮/grey-oak-straight-polyhaven-4k", 0.5),
        ("第一轮/woven-hessian230-polyhaven-4k", 0.5), ("第一轮/floor-tiles-polyhaven-01", 0.12)]
Image.MAX_IMAGE_PIXELS = None


def panel(path, crop):
    im = Image.open(path).convert("RGB")
    if crop:
        w, h = im.size
        k = min(N, w, h)
        return im.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k)).resize((N, N), Image.LANCZOS)
    im.thumbnail((N, N), Image.LANCZOS)
    c = Image.new("RGB", (N, N), (236, 234, 230))
    c.paste(im, ((N - im.width) // 2, (N - im.height) // 2))
    return c


def strip(folder, original=""):
    out = Image.new("RGB", (3 * N, N), (236, 234, 230))
    for i, (f, crop) in enumerate((("1_原图和选区.jpg", 0), ("2_四角交汇处_原始大小.jpg", 1), ("5_平铺5x5.jpg", 0))):
        if (folder / f).exists():
            out.paste(panel(folder / f, crop), (i * N, 0))
    if original and not (folder / "1_原图和选区.jpg").exists():
        out.paste(panel(ROOT.parent / original, 0), (0, 0))
    return out


def swatches(names, path, w=1800, h=600):
    """开头的一排样布：每条取自成品贴图，平铺后截一段，接缝就在里面。"""
    out = Image.new("RGB", (w, h))
    for i, (name, k) in enumerate(names):
        t = Image.open(next((ROOT / name).glob("*_无缝.png")))
        if t.mode != "RGB":
            t = t.convert("RGB")
        t = t.resize((max(1, round(t.width * k)), max(1, round(t.height * k))), Image.LANCZOS)
        a, b = i * w // len(names), (i + 1) * w // len(names)
        s = Image.new("RGB", (b - a, h))
        for x in range(-t.width // 2, b - a, t.width):
            for y in range(-t.height // 2, h, t.height):
                s.paste(t, (x, y))
        out.paste(s, (a, 0))
    out.save(path, quality=84, optimize=True)


def collect():
    rows = []
    for r in csv.DictReader(open(ROOT / "预评.csv", encoding="utf-8-sig")):
        folder = ROOT / r["批次"] / r["样本编号"]
        f = next(iter(folder.glob("*_无缝.json")), None)
        r["folder"], r["json"] = folder, json.loads(f.read_text(encoding="utf-8")) if f else None
        rows.append(r)
    return rows


def facts(j):
    if not j:
        return "没有生成贴图"
    mm = j["毫米"]
    size = f"，{mm['宽']:.1f} × {mm['高']:.1f} mm" if mm["宽"] else ""
    return f"{j['路线']}路线，{j['像素']['宽']} × {j['像素']['高']} 像素{size}"


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = collect()
    groups = {}
    for r in rows:
        groups.setdefault(r["组"], []).append(r)
    data = []
    for n, (name, items) in enumerate(groups.items()):
        sheet = Image.new("RGB", (3 * N, N * len(items)))
        for i, r in enumerate(items):
            sheet.paste(strip(r["folder"], r.get("原图")), (0, i * N))
        file = f"sheet-{n:02d}.jpg"
        sheet.save(out / file, quality=80, optimize=True)
        data.append({"name": name, "file": file, "items": [
            {"name": r["名称"], "grade": r["等级"], "note": r["说明"], "facts": facts(r["json"]),
             "warn": [w for w in (r["json"] or {}).get("提醒", []) if "JPEG" not in w and "没有颜色配置" not in w]}
            for r in items]})
    page = (Path(__file__).with_name("results_page.html")).read_text(encoding="utf-8")
    for mark, f in (("<!--TOP-->", "报告开头.html"), ("<!--BOTTOM-->", "报告结尾.html")):
        page = page.replace(mark, (ROOT / f).read_text(encoding="utf-8"))
    swatches(HERO, out / "swatches.jpg")
    page = page.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (out / "index.html").write_text(page, encoding="utf-8")
    for g in data:
        c = [sum(i["grade"] == k for i in g["items"]) for k in "ABC"]
        print(g["name"], len(g["items"]), "张  A/B/C", *c)
    print(round(sum(f.stat().st_size for f in out.iterdir()) / 2 ** 20, 1), "MiB")


if __name__ == "__main__":
    main(sys.argv[1])
