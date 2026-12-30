"""用真实皮革扫描图加合成的孔，做“半真实”打孔皮革：皮纹是真的，孔位有标准答案。

这些图只用来测算法，不能当作真实打孔皮革的结果。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seamless import imageio, synth  # noqa: E402


def punch(leather, basis, hole_px, seed=0, jitter=0.0, warp=None, light=None):
    """在平整的皮革上打孔，再加上拍摄时的透视、弯曲和明暗。"""
    rng = np.random.default_rng(seed)
    h, w = leather.shape[:2]
    s, t = synth._lattice_coords(h, w, basis, None)
    i, j = np.round(s).astype(int), np.round(t).astype(int)
    i -= i.min()
    j -= j.min()
    n = (j.max() + 1, i.max() + 1)
    jx, jy = rng.normal(0, max(jitter, 1e-6), n), rng.normal(0, max(jitter, 1e-6), n)
    size = rng.normal(1.0, 0.02, n)
    ds, dt = s - np.round(s), t - np.round(t)
    dx = basis[0, 0] * ds + basis[0, 1] * dt - jx[j, i]
    dy = basis[1, 0] * ds + basis[1, 1] * dt - jy[j, i]
    a = np.arctan2(dy, dx)
    r = np.hypot(dx, dy) / (size[j, i] * (1 + 0.02 * np.sin(3 * a + (i * 7 + j * 3) % 6)))
    R = hole_px / 2
    edge = np.clip((r - R) / (0.05 * hole_px) + 0.5, 0, 1)               # 孔口的过渡
    bevel = np.exp(-((r - 1.15 * R) / (0.16 * R)) ** 2)                   # 孔边往下陷，朝光一侧亮、背光一侧暗
    shade = 1 + 0.22 * bevel * np.sin(a) - 0.12 * bevel
    wall = 0.05 + 0.10 * np.clip(dy / R, 0, 1) * (r < R)                  # 孔里能看到一点孔壁
    img = leather * (shade * edge + wall * (1 - edge))[..., None]
    if warp is not None:
        y, x = np.mgrid[0:h, 0:w].astype(np.float64)
        mx, my = warp(x, y)
        img = cv2.remap(img.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_REFLECT)
    if light is not None:
        img = img * light[..., None]
    return np.clip(img, 0, 1).astype(np.float32)


def main():
    root = Path(__file__).resolve().parents[1] / "samples"
    out = root / "semi"
    out.mkdir(exist_ok=True)
    truth = {}
    jobs = [  # 名字, 皮革, 裁切, 每毫米像素, 孔距 mm, 行距 mm, 倾斜, 错位, 孔径 mm, 透视, 弯曲, 明暗
        ("半真实-灰纳帕-错行孔", "candidates/web/leather-nappa-grey-smlscan-01.tif", (100, 100, 4500, 4300), 47.244,
         5.0, 3.5, 1.3, 0.5, 1.0, 0.02, 10, 0.35),
        ("半真实-灰纳帕-直排孔", "candidates/web/leather-nappa-grey-smlscan-01.tif", (300, 200, 4600, 4500), 47.244,
         4.0, 4.0, -0.8, 0.0, 0.9, 0.0, 0, 0.0),
        ("半真实-棕皮-错行孔-有透视", "candidates/scans/leather-brown-polyhaven-8k.png", (900, 700, 5300, 4000), 20.48,
         6.0, 5.0, 2.0, 0.5, 1.2, 0.05, 14, 0.5),
        ("半真实-红皮-细密孔", "candidates/scans/leather-red02-polyhaven-8k.png", (500, 1200, 4500, 4600), 13.653,
         3.0, 2.598, 0.6, 0.5, 0.8, 0.02, 6, 0.3),
    ]
    for k, (name, src, (x0, y0, x1, y1), ppm, pitch, row, tilt, stagger, hole, key, bow, slope) in enumerate(jobs):
        a = imageio.load(root / src).rgb[y0:y1, x0:x1]
        h, w = a.shape[:2]
        B = synth.basis_from(pitch * ppm, row * ppm, tilt, stagger)
        warp = synth.bend(h, w, key, bow) if key or bow else None
        light = synth.uneven_light(h, w, slope, slope * 0.6) if slope else None
        img = punch(a, B, hole * ppm, seed=k, jitter=0.015 * ppm, warp=warp, light=light)
        imageio.save(out / f"{name}.png", img, 16)
        truth[name] = dict(每毫米像素=ppm, 孔距毫米=pitch, 行距毫米=row, 错位=stagger, 孔径毫米=hole, 透视=key, 弯曲像素=bow)
    (out / "标准答案.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
