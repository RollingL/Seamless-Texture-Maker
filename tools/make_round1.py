"""由来源核对表生成样张清单。被核对为 reject 的不测；材质、木纹、场景、半真实分开统计。

盲测样张（调参时没看过的）单独一份清单，只用来做最后检查。
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "samples"
FIELDS = ["文件", "材质", "分组", "路线", "可用区域", "每毫米像素", "标定来源", "最短孔距毫米", "采集方式"]
SIZE = {  # 文件名里的字 → (每毫米像素, 来源)
    "leather-fabric01": (8192 / 400, "来源网站标注 400 mm"), "leather-brown-poly": (8192 / 400, "来源网站标注 400 mm"),
    "suede-scuba": (4096 / 285.22, "来源网站标注"), "hessian230": (4096 / 268.75, "来源网站标注"),
    "wafflepique": (4096 / 280.79, "来源网站标注"), "herringbone-poly": (4096 / 270.08, "来源网站标注"),
    "grate-rusty": (4096 / 500, "来源网站标注 500 mm"), "smlscan": (1200 / 25.4, "扫描仪 1200 dpi"),
    "brick-wall-poly": (8192 / 1400, "来源网站标注 1400 mm"), "floor-tiles": (8192 / 1700, "来源网站标注 1700 mm"),
    "interlocking": (8192 / 2500, "来源网站标注 2500 mm"), "mosaic-parquet": (8192 / 2250, "来源网站标注 2250 mm"),
    "concrete-floor": (8192 / 3000, "来源网站标注 3000 mm"), "plaster-wall": (8192 / 2000, "来源网站标注 2000 mm")}
GROUP = {"perforated": "打孔", "dot-lattice": "打孔", "grate": "打孔", "leather": "皮革", "suede": "麂皮绒面",
         "woven": "织物", "carbon": "碳纤维", "embossed": "压纹",
         "wood": "木纹", "marble": "场景", "brick": "场景", "tile": "场景", "floor": "场景", "wall": "场景", "stone": "场景",
         "concrete": "场景", "granite": "场景", "plaster": "场景", "stucco": "场景", "paver": "场景"}


def read(name, group=None):
    rows = []
    if (ROOT / name).exists():
        for r in csv.DictReader(open(ROOT / name, encoding="utf-8-sig")):
            if (r.get("verdict") or "").startswith("reject"):
                continue
            f = r["file"]
            stem = Path(f).stem
            kind = group or r.get("group") or next((v for k, v in GROUP.items() if stem.startswith(k)), "其他")
            ppm, src = ("", "") if "px_per_mm" in r else next((v for k, v in SIZE.items() if k in stem), ("", ""))
            if (r.get("px_per_mm") or "").strip().replace(".", "", 1).isdigit():
                ppm, src = float(r["px_per_mm"]), "来源网站标注的实际尺寸"
            scan = any(k in f for k in ("polyhaven", "ambientcg", "smlscan", "-scan-"))
            rows.append({"文件": f, "材质": r["material"][:60], "分组": kind, "路线": "", "可用区域": r["usable_rect"],
                         "每毫米像素": round(ppm, 5) if ppm else "", "标定来源": src, "采集方式": "扫描" if scan else "照片"})
    return rows


def write(name, rows):
    with open(ROOT / name, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "张")


def main():
    rows = read("sources.csv") + read("sources_wood.csv", "木纹") + read("sources_scene.csv", "场景")
    truth = json.loads((ROOT / "semi" / "标准答案.json").read_text(encoding="utf-8"))
    for name, t in truth.items():
        row = {"文件": f"semi/{name}.png", "材质": "真皮扫描＋合成孔", "分组": "半真实打孔皮革", "采集方式": "半真实"}
        if "灰纳帕-错行" in name:                       # 用已知孔距标定，走和实际使用一样的流程
            row["最短孔距毫米"] = round(((t["孔距毫米"] * t["错位"]) ** 2 + t["行距毫米"] ** 2) ** 0.5, 4)
        else:
            row.update(每毫米像素=t["每毫米像素"], 标定来源="合成时设定")
        rows.append(row)
    write("样张清单.csv", rows)
    blind = read("sources_holdout.csv")
    if blind:
        write("样张清单_盲测.csv", blind)


if __name__ == "__main__":
    main()
