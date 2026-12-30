"""汇总：记录表（验收人填等级）和一页可以直接打开的报告。"""
import csv
import html
import json
import shutil
from pathlib import Path
from urllib.parse import quote

VIEWS = [("1_原图和选区.jpg", "原图，黄框是选中的区域"), ("2_四角交汇处_原始大小.jpg", "四角交汇处，原始大小"),
         ("4_接缝最可疑处_原始大小.jpg", "接缝上最可疑的一处，原始大小"), ("3_接缝的实际位置.jpg", "同一位置，红线是接缝"),
         ("5_平铺5x5.jpg", "5×5 平铺"), ("6_平铺10x10.jpg", "10×10 平铺"),
         ("7_处理前后对照_左前右后.jpg", "左边处理前，右边处理后"), ("8_差异图.jpg", "差异图：灰色是没变，亮暗表示调亮调暗"),
         ("9_明暗不均热力图.png", "明暗不均：红色偏亮，蓝色偏暗")]


def load(out, row):
    stem = row.get("样本编号") or Path(row["文件"]).stem
    f = Path(out) / stem / f"{stem}_无缝.json"
    bad = Path(out) / stem / "失败原因.txt"
    if bad.exists():
        return stem, None, (bad.read_text(encoding="utf-8").splitlines() or ["原因没有记录下来，可能是磁盘满了"])[0]
    return stem, (json.loads(f.read_text(encoding="utf-8")) if f.exists() else None), ""


def write_records(out, rows, columns):
    """写记录表。已经填过的验收结果会保留。"""
    path = Path(out) / "验收记录.csv"
    old = {}
    if path.exists():
        from .__main__ import read_table
        try:
            names, table = read_table(path)
        except (ValueError, OSError):
            names, table = [], []
        if "样本编号" in names:
            old = {r["样本编号"]: r for r in table if r.get("样本编号")}
        else:                                            # 看不懂的旧表留一份备份，不直接盖掉
            shutil.copy(path, path.with_name("验收记录_旧表备份.csv"))
            print("旧的“验收记录.csv”读不懂，已另存为“验收记录_旧表备份.csv”")
    keep = columns[-5:]
    fresh = []
    for row in rows:
        stem, r, err = load(out, row)
        line = {"样本编号": stem, "分组": row.get("分组", ""), "材质": row.get("材质", ""),
                "采集方式": row.get("采集方式", "")}
        if r:
            mm = r["毫米"]
            line |= {"路线": r["路线"], "输出像素": f"{r['像素']['宽']}×{r['像素']['高']}",
                     "输出毫米": f"{mm['宽']}×{mm['高']}" if mm["宽"] else "未标定",
                     "自动耗时秒": r["性能"]["自动处理总耗时秒"], "峰值内存GiB": r["性能"]["峰值内存GiB"],
                     "提醒": "；".join(r["提醒"])}
        else:
            line |= {"路线": row.get("路线", ""), "提醒": f"没有做成：{err}"}
        for k in keep:
            line[k] = old.get(stem, {}).get(k, "")
        fresh.append(line)
    names = {f["样本编号"] for f in fresh}
    fresh += [r for k, r in old.items() if k not in names]
    try:
        fh = open(path, "w", encoding="utf-8-sig", newline="")
    except PermissionError:                              # Windows 上 Excel 正开着这个文件
        path = path.with_name("验收记录_新.csv")
        print("“验收记录.csv”正在别的软件里打开，这次的记录先写到“验收记录_新.csv”。关掉 Excel 再运行一次即可合并")
        fh = open(path, "w", encoding="utf-8-sig", newline="")
    with fh:
        w = csv.DictWriter(fh, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(fresh)


def write_report(out, rows):
    e = html.escape
    parts = []
    for row in rows:
        stem, r, err = load(out, row)
        title = e(row.get("材质") or stem)
        if not r:
            parts.append(f"<section><h2>{title}</h2><p class='bad'>没有做成：{e(err)}</p></section>")
            continue
        mm = r["毫米"]
        size = f"{mm['宽']} × {mm['高']} mm" if mm["宽"] else "未标定"
        facts = [f"{r['路线']}路线", f"{r['像素']['宽']} × {r['像素']['高']} 像素", size,
                 f"{r['性能']['自动处理总耗时秒']} 秒", f"内存 {r['性能']['峰值内存GiB']} GiB"]
        notes = "".join(f"<li>{e(n)}</li>" for n in r["提醒"])
        figs = "".join(f"<figure><a href='{e(quote(f'{stem}/{f}'))}'><img loading='lazy' src='{e(quote(f'{stem}/{f}'))}'></a>"
                       f"<figcaption>{e(c)}</figcaption></figure>" for f, c in VIEWS)
        parts.append(f"<section><h2>{title}</h2><p class='sub'>{e(stem)}</p><p>{' · '.join(map(e, facts))}</p>"
                     f"<ul>{notes}</ul><div class='grid'>{figs}</div></section>")
    page = f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>无缝贴图验证报告</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{{font:15px/1.6 "Microsoft YaHei","PingFang SC",sans-serif;margin:0 auto;max-width:1500px;padding:24px;color:#222;background:#fff}}
section{{border-top:1px solid #ccc;padding:16px 0}}h2{{margin:0}}.sub{{color:#666;margin:0}}.bad{{color:#b00020}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}figure{{margin:0}}
img{{width:100%;height:300px;object-fit:contain;background:#eee}}figcaption{{font-size:13px;color:#444}}</style>
<h1>无缝贴图验证报告</h1><p>点图片看原始大小。验收结果填在同一文件夹的“验收记录.csv”里。</p>{''.join(parts)}</html>"""
    (Path(out) / "报告.html").write_text(page, encoding="utf-8")
