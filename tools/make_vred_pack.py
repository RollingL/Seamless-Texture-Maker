"""做 VRED 尺寸检查包：一张尺寸校验图，加几张标定过毫米的贴图和一页检查步骤。

用法：python tools/make_vred_pack.py 结果文件夹 输出文件夹 [样品名片段 ...]
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_scale_chart

DEFAULT = ["灰纳帕-错行孔", "leather-nappa", "wafflepique", "walnut-straight"]
TEXT = """VRED 尺寸检查（约 10 分钟）

目的：确认贴图导入 VRED 以后，毫米尺寸是准的。

一、先查尺寸校验图（最重要）
1. 新建一块平面，边长设成 500 mm × 500 mm。
2. 在材质编辑器里新建一个“塑料材质”（Plastic），拖到这块平面上。
3. 展开“漫反射纹理”（Diffuse Texture），打开“使用纹理”，载入“0_尺寸校验图.png”。
4. “映射类型”（Mapping Type）选“三切面”（Triplanar）。这种方式不依赖模型的 UV，最不容易出错。
5. “纹理大小”（Texture Size）的宽和高都填 100，单位是毫米。
   “重复模式”（Repeat Mode）选重复；下面 X、Y、Z 的重复系数都保持 1，旋转和偏移都是 0。
6. 数一数：平面上每个方向应该正好 5 张图，红线之间正好 100 mm。
   可以用 VRED 的测量工具量两条红线的距离，应为 100 mm。
7. 看箭头：UP 朝上、RIGHT 朝右，字没有左右颠倒。

二、再查真实贴图
同样的做法换成下面的贴图，“纹理大小”照表填：

{table}

看三件事：接缝看不看得出来；颜色和用看图软件打开时是否一致；图案大小对不对。
第一张打孔皮革最好量：离得最近的两个孔，中心距离应为 4.30 mm。
它是 16 位的 PNG，顺便确认 VRED 能正常读取；另外几张为了省空间是 8 位的。
打孔皮革的孔是用程序画在真实皮革扫描图上的，只用来检查，不要当成正式材质。

三、注意
1. 先不要勾“使用无限平铺”（Use Infinite Tiling）。它会自动打乱重复，看不出贴图本身对不对，规则花纹还会被打乱。
2. 这些贴图没有内嵌颜色配置，按 sRGB 颜色贴图使用。
3. 如果改用模型自己的 UV，要先在 UV 编辑器里让 UV 和真实尺寸对应，否则毫米数不准，这不是贴图的问题。
4. 界面上的名称不同版本略有差别，找不到时告诉我你的 VRED 版本号。

四、把结果告诉我
校验图是不是每个方向正好 5 张、方向对不对、有没有哪张贴图看得出接缝。截图最好。
"""


def main(results, out, *names):
    results, out = Path(results), Path(out)
    if out.exists():
        shutil.rmtree(out)
    make_scale_chart.main(out)
    rows = []
    for name in names or DEFAULT:
        found = [d for d in sorted(results.iterdir()) if d.is_dir() and name in d.name]
        js = next(iter(found[0].glob("*_无缝.json")), None) if found else None
        if js is None:
            print("跳过，没有结果：", name)
            continue
        info = json.loads(js.read_text(encoding="utf-8"))
        mm = info["毫米"]
        if not mm["宽"]:
            print("跳过，没有毫米尺寸：", name)
            continue
        shutil.copy(js, out / js.name)
        image = js.with_name(info["贴图"])
        if rows:                                         # 第一张保留 16 位，顺便确认 VRED 能读；其余转 8 位省空间
            a = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_UNCHANGED)
            a = np.round(a / 257).astype(np.uint8) if a.dtype == np.uint16 else a
            cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tofile(out / image.name)
        else:
            shutil.copy(image, out / image.name)
        rows.append(f"  {info['贴图']}\n      宽 {mm['宽']:.2f} mm，高 {mm['高']:.2f} mm")
    text = TEXT.format(table="\n".join(rows))
    (out / "检查步骤.txt").write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    print(out, len(rows), "张贴图，", round(sum(f.stat().st_size for f in out.iterdir()) / 2 ** 20), "MiB")


if __name__ == "__main__":
    main(*sys.argv[1:])
