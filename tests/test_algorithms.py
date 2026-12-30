"""算法测试：合成图有标准答案，逐项核对。"""
import heapq

import cv2
import numpy as np
import pytest

from seamless import align, lattice, lighting, metrics, pipeline, seam, synth

H, W = 1100, 1400


def leather(period=90.36, spacing=70.72, tilt=2.37, stagger=0.5, warp=True, seed=0, **kw):
    B = synth.basis_from(period, spacing, tilt, stagger)
    img = synth.perforated_leather(H, W, B, hole_px=17, seed=seed, warp=synth.bend(H, W) if warp else None,
                                   light=synth.uneven_light(H, W), grain_cell=11, **kw)
    return img, B


def test_lattice_period_is_subpixel_accurate():
    img, B = leather(warp=False)
    f = lattice.measure_field(img, lattice.detect(img))
    M = np.linalg.inv(B) @ f.basis
    assert abs(abs(np.linalg.det(np.round(M))) - 1) < 1e-9          # 同一个格子
    assert np.abs(f.basis - B @ np.round(M)).max() < 0.05


def test_random_texture_has_no_lattice():
    img = synth.random_leather(H, W, light=synth.uneven_light(H, W))
    try:
        found = lattice.detect(img)
        assert not lattice.is_regular(found.strength, found.support)
    except lattice.LatticeNotFound:
        pass


def _tile_breaks(tile, pitch):
    """沿贴图量横向砖缝的高低：平铺后同一条砖缝在左右边界两侧应该在同一高度。"""
    t = np.roll(tile, (tile.shape[0] // 2, tile.shape[1] // 2), (0, 1)).mean(2)
    dark = np.abs(t - 0.12) < 0.03
    cols = [np.argmax(cv2.blur(dark[:, x:x + 24].mean(1).reshape(-1, 1), (1, 15))[:pitch]) for x in
            range(0, t.shape[1] - 24, 24)]
    return np.ptp(np.unwrap(np.array(cols) * 2 * np.pi / pitch)) * pitch / 2 / np.pi


def test_tiles_keep_straight_grout_and_seam_follows_it():
    img = synth.tiles(1500, 1700, wobble=3.0)
    r = pipeline.process(img, pipeline.Options(light=0))
    assert r.route == "混合" and "缝线" in r.info["结构"]
    assert r.info["选区"]["贴图横向在照片里的倾斜角"] == pytest.approx(0, abs=0.5)
    assert abs(r.tile.shape[1] / 260 - round(r.tile.shape[1] / 260)) < 0.03
    grout = np.abs(r.tile.mean(2) - 0.12) < 0.03
    line = seam.seam_lines(r.source)
    assert grout[line].mean() > 3 * grout.mean()                     # 接缝大多走在砖缝里
    assert _tile_breaks(r.tile, 260) < 8


def test_too_few_repeats_is_refused():
    img, _ = leather(period=520, spacing=450, warp=False)
    with pytest.raises(lattice.LatticeNotFound, match="重复|矩形"):
        pipeline.process(img, pipeline.Options(route="混合"))


def test_region_follows_photo_axes():
    """三角排列的孔有好几种矩形取法，要选不倾斜的那种，否则皮纹方向会变。"""
    img, _ = leather(period=80, spacing=66.7, tilt=2.0)
    r = pipeline.process(img, pipeline.Options())
    assert abs(r.info["选区"]["贴图横向在照片里的倾斜角"]) < 5


def test_seam_alignment_closes_small_offsets():
    """两侧相差几个像素的条纹，量出的位移要能把它们对上。"""

    w, h, bw, bh, off = 900, 700, 200, 180, 5.0
    y, x = np.mgrid[0:h + bh, 0:w + bw].astype(np.float32)
    shift = off * np.clip((x - 0.5 * w) / (0.5 * w), 0, 1)
    img = 0.3 + 0.2 * np.cos(2 * np.pi * (y + shift) / 100) + 0.05 * np.cos(2 * np.pi * x / 100)
    ext = np.repeat(img[..., None], 3, 2).astype(np.float32)
    mapping, note = align.measure(ext, (w, h), (bw, bh), 100.0)
    mx, my = mapping(x.astype(float), y.astype(float))
    out = cv2.remap(ext, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    inside = (slice(60, h), slice(20, bw - 20))
    before = np.abs(ext[:, :bw] - ext[:, w:])[inside].mean()
    after = np.abs(out[:, :bw] - out[:, w:])[inside].mean()
    assert after < 0.35 * before, note


def test_period_not_confused_with_yarn_spacing():
    """斜纹的完整重复是 4 根纱线，不能把 1 根纱线的间距当成周期。"""
    img, B = synth.twill(H, W, 20.0, 1.2)
    M = np.linalg.inv(B) @ lattice.detect(img).basis
    assert np.abs(M - np.round(M)).max() < 0.05
    assert abs(round(np.linalg.det(M))) == 1


@pytest.mark.parametrize("stagger", [0.0, 0.5])
def test_mixed_route_keeps_holes_continuous(stagger):
    img, _ = leather(stagger=stagger)
    r = pipeline.process(img, pipeline.Options())
    assert r.route == "混合"
    c = r.info["孔阵检查"]
    assert c["实有孔数"] == c["应有孔数"]
    assert c["孔位偏差最大"] < 0.03 * c["孔距"]
    assert r.info["接缝穿过保护区域的比例"] == 0
    if stagger:                                                      # 隔行错位：行数必须是偶数
        assert r.info["选区"]["单元内的格子数"] == 2


def test_known_period_gives_true_millimetres():
    """真实孔距 5 mm：贴图的毫米宽度必须等于孔数乘以孔距。照片没有透视时误差应小于 0.1%。"""
    img, B = leather(period=90.36, spacing=70.72, stagger=0.0, warp=False)
    mm = 70.72 / 90.36 * 5.0                                          # 较短的那个周期对应的毫米数
    r = pipeline.process(img, pipeline.Options(route="混合", period_mm=mm))
    sel = r.info["选区"]
    assert r.info["毫米"]["宽"] == pytest.approx(sel["横向单元数"] * 5.0, rel=1e-3)
    assert r.info["毫米"]["高"] == pytest.approx(sel["纵向单元数"] * mm, rel=1e-3)
    ratio = (r.info["像素"]["宽"] / r.info["像素"]["高"]) / (r.info["毫米"]["宽"] / r.info["毫米"]["高"])
    assert ratio == pytest.approx(1, abs=2e-3)                        # 圆孔不会变成椭圆


def test_overlap_is_removed_from_millimetres():
    """随机路线裁掉的重叠带不能算进毫米尺寸。"""
    img = synth.random_leather(H, W)
    r = pipeline.process(img, pipeline.Options(route="随机", px_per_mm=20.0))
    assert r.info["毫米"]["宽"] == pytest.approx(r.info["像素"]["宽"] / 20.0, abs=1e-3)
    assert r.info["像素"]["宽"] + r.info["重叠带像素"][0] <= W
    assert r.info["标定"]["状态"] == "已标定"


def test_uncalibrated_leaves_millimetres_empty():
    r = pipeline.process(synth.random_leather(500, 600), pipeline.Options(route="随机"))
    assert r.info["毫米"] == {"宽": None, "高": None}
    assert r.info["标定"]["状态"] == "未标定"


def test_four_corner_correction_recovers_size():
    """拍歪的照片，用四个角和已知尺寸校正后，孔距应回到真实值。"""
    B = synth.basis_from(60.0, 60.0, 0.0, 0.0)
    flat = synth.perforated_leather(H, W, B, hole_px=14, grain_cell=11)
    src = np.float32([[100, 80], [1300, 80], [1300, 980], [100, 980]])          # 平面上的矩形，60×45 mm
    dst = np.float32([[160, 130], [1270, 60], [1330, 1010], [90, 960]])
    photo = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_CUBIC)
    opt = pipeline.Options(corners=dst.tolist(), corner_size=(60.0, 45.0), corner_is_mm=True)
    r = pipeline.process(photo, opt)
    s = r.info["选区"]
    assert r.info["毫米"]["宽"] / s["横向单元数"] == pytest.approx(3.0, rel=4e-3)      # 60 像素 = 3 mm
    assert r.info["毫米"]["高"] / s["纵向单元数"] == pytest.approx(3.0, rel=4e-3)


def test_output_side_limit():
    img, _ = leather()
    r = pipeline.process(img, pipeline.Options(max_side=700))
    assert max(r.tile.shape[:2]) <= 700
    r = pipeline.process(synth.random_leather(H, W), pipeline.Options(route="随机", max_side=700))
    assert max(r.tile.shape[:2]) <= 700


def test_tile_wraps_exactly_like_neighbouring_pixels():
    """贴图左右、上下边界两侧的像素在原图里本来就相邻，差别不会超过内部。"""
    for img in (leather()[0], synth.random_leather(H, W, light=synth.uneven_light(H, W))):
        r = pipeline.process(img, pipeline.Options())
        assert max(r.info["边界相邻像素差（与内部最大值之比）"]) <= 1.0
        assert r.info["接缝显眼程度"]["单像素"] < 1.15


# ---------------------------------------------------------------- 光照

def test_lighting_keeps_colour_and_flattens():
    light = synth.uneven_light(H, W, 0.6, 0.35)
    img = synth.random_leather(H, W, light=light, stains=0.0)
    out, gain = lighting.even_out(img)
    a = img.reshape(-1, 3)[::997]
    b = out.reshape(-1, 3)[::997]
    np.testing.assert_allclose(b[:, 0] * a[:, 2], b[:, 2] * a[:, 0], rtol=2e-4, atol=1e-6)      # 通道比例不变
    rest = gain * light
    assert rest.std() / rest.mean() < 0.03 < light.std() / light.mean()


def test_lighting_keeps_natural_stains():
    """比分析范围小的天然色斑必须保留。"""
    plain = synth.random_leather(H, W, stains=0.0)
    y, x = np.mgrid[0:H, 0:W]
    spot = 1 - 0.25 * np.exp(-((x - 700) ** 2 + (y - 500) ** 2) / (2 * 60.0 ** 2)).astype(np.float32)
    out, _ = lighting.even_out(plain * spot[..., None])
    inside, outside = out[470:530, 670:730].mean(), out[470:530, 1000:1060].mean()
    inside0, outside0 = plain[470:530, 670:730].mean(), plain[470:530, 1000:1060].mean()
    kept = (1 - (inside / inside0) / (outside / outside0)) / (1 - spot[470:530, 670:730].mean())
    assert kept > 0.85


def test_gain_limits_protect_dark_areas():
    img = synth.random_leather(400, 400, stains=0.0)
    img = img * np.linspace(0.02, 1, 400, dtype=np.float32)[None, :, None]
    _, g = lighting.even_out(img, limits=(0.6, 1.5))
    assert g.max() <= 1.5 and g.min() >= 0.6


def test_flat_field_removes_colour_cast_and_checks_input():
    light = synth.uneven_light(400, 500)[..., None] * np.array([1.0, 0.9, 0.7], np.float32)
    img = synth.random_leather(400, 500, stains=0.0)
    out = lighting.flat_field(img * light, 0.5 * light)
    ratio = out / np.maximum(img, 1e-3)
    assert ratio[40:-40, 40:-40].std() < 0.02
    with pytest.raises(ValueError, match="尺寸不同"):
        lighting.flat_field(img, light[:100])
    with pytest.raises(ValueError, match="过曝"):
        lighting.flat_field(img, np.ones_like(img))


# ---------------------------------------------------------------- 接缝

def _dijkstra(cost):
    h, w = cost.shape
    c = cost + 0.05
    D = np.full((h, w), np.inf)
    D[0] = c[0]
    heap = [(c[0, x], 0, x) for x in range(w)]
    heapq.heapify(heap)
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > D[y, x]:
            continue
        for dy, dx in ((0, 1), (0, -1), (1, 0)):
            a, b = y + dy, x + dx
            if 0 <= a < h and 0 <= b < w and d + c[a, b] < D[a, b] - 1e-12:
                D[a, b] = d + c[a, b]
                heapq.heappush(heap, (D[a, b], a, b))
    return D


def test_seam_search_finds_true_minimum():
    rng = np.random.default_rng(1)
    for _ in range(25):
        cost = rng.random((14, 9)) ** 3
        np.testing.assert_allclose(seam._sweep(cost), _dijkstra(cost))


def test_closed_seam_wraps_and_is_near_optimal():
    """环绕接缝：从最后一行的位置进入第一行；代价要接近逐个起点穷举的最小值。"""
    rng = np.random.default_rng(2)
    for _ in range(10):
        cost = rng.random((60, 20)) ** 2
        path, mean_cost = seam.find_seam(cost, closed=True)
        c = cost + 0.05
        total, x = 0.0, path[-1]
        for y in range(60):
            lo, hi = sorted((x, path[y]))
            total += c[y, lo:hi + 1].sum()
            x = path[y]
        assert total / 60 == pytest.approx(mean_cost)
        best = min(seam._sweep(cost, start=k)[-1, k] for k in range(20)) / 60
        assert mean_cost <= best * 1.1


def test_wrong_inputs_are_explained():
    img = synth.random_leather(500, 600)
    with pytest.raises(ValueError, match="路线"):
        pipeline.process(img, pipeline.Options(route="斜着"))
    with pytest.raises(ValueError, match="可用区域太小"):
        pipeline.process(img, pipeline.Options(usable=(0, 0, 100, 100)))
    with pytest.raises(lattice.LatticeNotFound):
        pipeline.process(img, pipeline.Options(route="规则"))


@pytest.mark.parametrize("tilt", [-6.0, 0.0])
def test_wood_grain_is_straightened_and_lines_join(tilt):
    """木纹：歪的要转正；横切纹路的接缝两侧，深浅纹路要对得上。"""
    img = synth.wood(900, 1200, tilt, seed=2)
    r = pipeline.process(img, pipeline.Options(light=0))
    assert r.route == "随机" and r.info["纹路走向"]["方向"] == "横向"
    assert r.info["纹路走向"]["转正角度"] == pytest.approx(tilt, abs=0.8)
    w = r.tile.shape[1]
    lum = cv2.GaussianBlur(seam.display(np.tile(r.tile, (1, 2, 1))).mean(2), (0, 0), 3)
    gap = r.info["重叠带像素"][0]
    near = np.corrcoef(lum[:, w - 5], lum[:, w + gap + 5])[0, 1]     # 跨过整个接缝带，同一条纹路还在
    assert near > 0.6
    assert r.info["细节强度（处理后/处理前）"] == pytest.approx(1, abs=0.08)


def test_wood_is_the_only_kind_treated_as_directional():
    for img in (synth.random_leather(700, 900), synth.random_leather(700, 900, seed=5, grain_cell=22)):
        _, along = align.grain_direction(seam.display(img).mean(2))
        assert along < 0.3


# ---- 以下每一项都来自独立复查发现的问题

def test_holes_are_not_mistaken_for_shade():
    """黑孔不是光线暗：均匀光照下拍的打孔板，匀光之后仍然均匀；真有明暗时也要校正得准。"""
    y, x = np.mgrid[0:900, 0:1200].astype(np.float32)
    hole = np.hypot((x % 60) - 30, (y % 60) - 30) < 15
    plate = np.where(hole, 0.004, 0.3)[..., None] * np.ones(3)
    g = lighting.even_out(plate.astype(np.float32))[1]
    assert np.ptp(np.log(g)) < 0.02
    light = np.exp(0.8 * (x / 1200 - 0.5)).astype(np.float32)
    out = lighting.even_out((plate * light[..., None]).astype(np.float32))[0]
    assert np.log(out[~hole][:, 0]).std() < 0.03


def test_dark_block_gets_no_halo():
    img = np.full((800, 800, 3), 0.3, np.float32)
    img[:240, :240] = 0.08
    g = lighting.even_out(img)[1]
    assert np.abs(np.log(g[300:, 300:])).max() < 0.06


def test_tint_correction_keeps_brightness():
    img = synth.random_leather(500, 700, colour=(0.4, 0.06, 0.05))
    x = np.linspace(-1, 1, 700, dtype=np.float32)[None, :, None]
    cast = img * np.exp(x * np.array([0.15, 0, -0.15], np.float32))
    g = lighting.tint_gain(cast, 125)
    g = cv2.resize(g, (700, 500), interpolation=cv2.INTER_LINEAR)
    lum = cv2.GaussianBlur(cast, (0, 0), 40) @ [0.2126, 0.7152, 0.0722]
    after = cv2.GaussianBlur(cast * g, (0, 0), 40) @ [0.2126, 0.7152, 0.0722]
    assert np.abs(np.log(after / lum)).max() < 0.02


def test_flat_card_and_scans_skip_blind_correction():
    img = synth.random_leather(500, 600)
    card = np.full_like(img, 0.4)
    assert pipeline.process(img, pipeline.Options(route="随机"), flat=card).info["光照校正"]["强度"] == 0
    assert pipeline.process(img, pipeline.Options(route="随机", scanned=True)).info["光照校正"]["强度"] == 0
    assert pipeline.process(img, pipeline.Options(route="随机")).info["光照校正"]["强度"] == 1


def test_resampling_adds_no_black_specks():
    rng = np.random.default_rng(0)
    img = np.repeat(np.where(rng.random((300, 300, 1)) < 0.3, 0.01, 0.6), 3, 2).astype(np.float32)
    step = 16
    y, x = np.mgrid[0:20, 0:20].astype(float) * step
    a = np.radians(0.7)
    nodes = np.stack([x * np.cos(a) - y * np.sin(a) + 6, x * np.sin(a) + y * np.cos(a) + 3], -1)
    out = pipeline._resample(img, nodes, step, (280, 280))
    assert (out <= 1e-6).mean() < 0.002


def test_level_transition_closes_around_the_tile():
    """上下接缝的亮度过渡，在贴图左右边界处要接得上，不能留一条明暗台阶。"""
    y, x = np.mgrid[0:560, 0:600].astype(np.float32)
    lum = 0.3 * np.exp(0.25 * np.sin(2 * np.pi * (x / 600)) * (y / 560))        # 横向已经是周期的
    img = np.repeat(lum[..., None], 3, 2)
    out = seam.join(np.swapaxes(img, 0, 1).copy(), 460, 100, closed=True)[0]
    edge = np.abs(np.log(out[0] / out[-1])).max()
    inside = np.abs(np.diff(np.log(out[:, :, 0]), axis=0)).max()
    assert edge < 2 * inside


def test_running_bond_needs_the_full_repeat():
    """错缝铺的砖，挪半块有点像，挪整块才一样，周期要认成整块。"""
    img = synth.tiles(1300, 1600, pitch=(200, 100), grout=9, stagger=0.5, wobble=1.0)
    M = np.linalg.inv(np.array([[200.0, 100.0], [0.0, 100.0]])) @ lattice.detect(img).basis
    assert np.abs(M - np.round(M)).max() < 0.03
    assert abs(abs(np.linalg.det(M)) - 1) < 0.05


def test_field_measurement_has_no_drift():
    """两个方向都不能有系统性的比例误差，否则毫米数会错、越远错得越多。"""
    img = synth.tiles(1450, 2510, pitch=(300, 290), grout=12)
    f = lattice.measure_field(img, lattice.Lattice(np.array([[300.0, 0.0], [0.0, 290.0]]), 1, 1))
    assert np.abs(np.diag(f.basis) / (300, 290) - 1).max() < 0.0008


def test_misaligned_pattern_is_reported():
    img = synth.tiles(1100, 1300, pitch=(200, 200), grout=12)
    good = align.closure(img, (800, 800), (260, 260), 200)
    bad = align.closure(img, (830, 800), (260, 260), 200)
    assert max(np.hypot(*d) for d in good) < 5
    assert bad[0] == pytest.approx((-30, 0), abs=5)


def test_wrong_period_is_corrected_at_the_seam(monkeypatch):
    """周期量错 1.5% 时，贴图也要能对上，毫米数跟着修正。"""
    real = lattice.measure_field

    def wrong(*a, **k):
        f = real(*a, **k)
        s = f.s / np.array([1.015, 1.0])
        return lattice.Field(f.xs, f.ys, s, f.quality, f.basis * np.array([1.015, 1.0]))
    monkeypatch.setattr(lattice, "measure_field", wrong)
    r = pipeline.process(synth.tiles(1300, 1500, pitch=(150, 150), grout=10), pipeline.Options(light=0, px_per_mm=10))
    n = r.info["毫米"]["宽"] / 15.0
    assert "整体闭合修正像素" in r.info and abs(n - round(n)) < 0.03 * 1.0
    assert max(v or 0 for v in r.info["接缝处花纹错位（占孔距）"]) < 0.05


def test_missing_hole_is_noticed_and_present_holes_are_not():
    y, x = np.mgrid[0:600, 0:600].astype(np.float32)
    tile = np.where(np.hypot((x % 60) - 30, (y % 60) - 30) < 12, 0.02, 0.3)
    cells, centre = np.array([[10.0, 0], [0, 10.0]]), np.array([0.5, 0.5])
    assert metrics.empty_sites(np.repeat(tile[..., None], 3, 2), cells, centre) == 0
    tile[120:180, 240:300] = 0.3
    assert metrics.empty_sites(np.repeat(tile[..., None], 3, 2), cells, centre) == 1


def test_calibration_conflicts_are_reported():
    img, _ = leather(warp=False)
    true = 85.8                                         # 最近的两个孔（斜着的）相距的像素数大约是这个
    r = pipeline.process(img, pipeline.Options(px_per_mm=20.0, period_mm=true / 20 * 1.05))
    assert any("对不上" in w for w in r.warnings)
    r = pipeline.process(synth.random_leather(500, 600), pipeline.Options(period_mm=5.0))
    assert any("用不上" in w for w in r.warnings) and r.info["毫米"]["宽"] is None


@pytest.mark.parametrize("corners, size, word", [
    ([(100, 100), (900, 100), (100, 700), (900, 700)], (80, 60), "顺序"),
    ([(900, 100), (100, 100), (100, 700), (900, 700)], (80, 60), "顺序"),
    ([(2000, 100), (2900, 100), (2900, 700), (2000, 700)], (80, 60), "外面"),
    ([(100, 100), (900, 100), (900, 500), (100, 500)], (40, 80), "写反")])
def test_wrong_corners_are_refused(corners, size, word):
    img = synth.random_leather(800, 1000)
    with pytest.raises(ValueError, match=word):
        pipeline.process(img, pipeline.Options(corners=corners, corner_size=size, corner_is_mm=True))


def test_usable_area_also_applies_with_corners():
    img = synth.random_leather(800, 1000)
    opt = pipeline.Options(corners=[(100, 60), (900, 100), (880, 740), (120, 700)], corner_size=(80, 64),
                           corner_is_mm=True, usable=(300, 250, 750, 650))
    p = pipeline.process(img, opt).polygon
    assert p[:, 0].min() > 295 and p[:, 0].max() < 755 and p[:, 1].min() > 245 and p[:, 1].max() < 655


def test_period_is_right_over_many_repeats():
    """周期差千分之几，隔十个重复就会错开好几个像素，所以要在整张图上校准。"""
    y, x = np.mgrid[0:1500, 0:2600].astype(np.float32)
    rng = np.random.default_rng(1)
    noise = cv2.GaussianBlur(rng.normal(size=x.shape).astype(np.float32), (0, 0), 6)
    img = 0.3 + 0.1 * np.sign(np.sin(2 * np.pi * x / 243.7)) * np.sin(2 * np.pi * y / 51.3) + 0.6 * noise
    B = lattice.detect(np.repeat(np.clip(img, 0.01, 1)[..., None], 3, 2).astype(np.float32)).basis
    M = np.linalg.solve(np.diag([243.7, 51.3]), B)
    M = M if abs(M[0, 0] * 2 - round(M[0, 0] * 2)) < 0.01 else M
    assert np.abs(2 * M - np.round(2 * M)).max() < 0.004
