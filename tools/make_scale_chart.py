"""做一张 100×100 mm 的尺寸校验图：10 mm 方格、方向箭头，四边可以无缝相接。"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PPM = 20                                   # 每毫米 20 像素
MM = 100


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = PPM * MM
    im = Image.new("RGB", (n, n), (200, 200, 200))
    d = ImageDraw.Draw(im)
    for i in range(10):
        for j in range(10):
            if (i + j) % 2:
                d.rectangle([i * 10 * PPM, j * 10 * PPM, (i + 1) * 10 * PPM - 1, (j + 1) * 10 * PPM - 1], fill=(150, 150, 150))
    w = PPM // 2                           # 0.5 mm 宽的红线画在贴图边界两侧，平铺后是 1 mm
    for box in ([0, 0, w - 1, n], [n - w, 0, n, n], [0, 0, n, w - 1], [0, n - w, n, n]):
        d.rectangle(box, fill=(190, 40, 40))
    font = next((f for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf")
                 if Path(f).exists()), None)
    big = ImageFont.truetype(font, 150) if font else ImageFont.load_default(150)
    small = ImageFont.truetype(font, 100) if font else ImageFont.load_default(100)
    c = n // 2
    d.text((c, c), "100 x 100 mm", font=big, fill=(20, 20, 20), anchor="mm")
    d.text((c, c + 200), "1 square = 10 mm", font=small, fill=(20, 20, 20), anchor="mm")
    d.polygon([(c, 200), (c - 100, 400), (c + 100, 400)], fill=(20, 60, 160))
    d.rectangle([c - 35, 400, c + 35, 640], fill=(20, 60, 160))
    d.text((c + 160, 420), "UP", font=big, fill=(20, 60, 160), anchor="lm")
    d.polygon([(n - 200, c + 460), (n - 400, c + 360), (n - 400, c + 560)], fill=(30, 120, 50))
    d.rectangle([n - 640, c + 425, n - 400, c + 495], fill=(30, 120, 50))
    d.text((n - 900, c + 460), "RIGHT", font=small, fill=(30, 120, 50), anchor="mm")
    im.save(out / "0_尺寸校验图.png", dpi=(PPM * 25.4,) * 2)
    (out / "0_尺寸校验图.json").write_text(json.dumps(
        {"贴图": "0_尺寸校验图.png", "像素": {"宽": n, "高": n}, "毫米": {"宽": MM, "高": MM}}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
