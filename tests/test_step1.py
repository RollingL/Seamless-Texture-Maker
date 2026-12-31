"""第 1 步新增的计算部分：推荐区域、量长度、后台进程、工程保存与重开。"""
import json
import shutil

import cv2
import numpy as np
import pytest

from seamless import imageio, job, lighting, project, region, seam, worker
from seamless.color import srgb_to_linear
from seamless.pipeline import Options, process


def grain(h, w, seed=0, coarse=3.0):
    """像皮革那样的随机细纹，0～1 的显示值。"""
    a = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal((h, w)).astype(np.float32), (0, 0), coarse)
    return 0.5 + 0.09 * a / a.std()


def rgb(v):
    return srgb_to_linear(np.clip(np.repeat(v[..., None], 3, 2) * (1.0, 0.85, 0.7), 0, 1)).astype(np.float32)


def test_region_avoids_glare_blur_and_seams():
    v = grain(1200, 1600)
    v[:, :400] = cv2.GaussianBlur(v[:, :400], (0, 0), 9)                # 左边虚焦
    y, x = np.mgrid[0:1200, 0:1600]
    v += 0.5 * np.exp(-((x - 1500) ** 2 + (y - 150) ** 2) / 2 / 160 ** 2)   # 右上角反光
    v[880:900] = 0.05                                                   # 一道车缝
    (x0, y0, x1, y1), _ = region.recommend(rgb(v))
    assert x0 >= 380 and (y1 <= 900 or y0 >= 880)
    assert x1 <= 1500 - 160 or y0 >= 150 + 160                          # 反光的外圈很淡，匀光能校正，中心要避开
    assert (x1 - x0) * (y1 - y0) > 0.15 * 1200 * 1600


def test_region_leaves_out_a_soft_patch_in_the_middle():
    """框的四边都像，中间夹着一块虚焦也不行：平铺后那一块会反复出现。"""
    v = grain(1200, 1600)
    v[450:750, 650:950] = cv2.GaussianBlur(v, (0, 0), 9)[450:750, 650:950]
    (x0, y0, x1, y1), _ = region.recommend(rgb(v))
    inside = max(0, min(x1, 950) - max(x0, 650)) * max(0, min(y1, 750) - max(y0, 450))
    assert inside < 0.1 * 300 * 300 and (x1 - x0) * (y1 - y0) > 0.2 * 1200 * 1600


def test_region_prefers_matching_sides_over_size():
    """颗粒从左到右越来越粗：整张做接缝两侧粗细不同，要缩小到两侧差不多的一块。均匀的照片不缩。"""
    fine, coarse = grain(1200, 1600, 1, 2.0), grain(1200, 1600, 1, 7.0)
    k = np.linspace(0, 1, 1600)[None]
    (x0, y0, x1, y1), score = region.recommend(rgb(fine * (1 - k) + coarse * k))
    assert x1 - x0 < 0.6 * 1600 and y1 - y0 > 0.6 * 1200


def test_even_photo_keeps_nearly_everything():
    (x0, y0, x1, y1), spread = region.recommend(rgb(grain(900, 1200)))
    assert (x1 - x0) * (y1 - y0) > 0.75 * 900 * 1200 and spread < 1.5


def test_region_is_not_chosen_when_the_user_drew_one():
    p = rgb(grain(700, 900))
    assert "推荐区域" in process(p, Options(route="随机")).info
    assert "推荐区域" not in process(p, Options(route="随机", usable=(100, 100, 800, 600))).info
    whole = process(p, Options(route="随机", whole=True))
    assert "推荐区域" not in whole.info and whole.polygon.min() > -1e-6


def test_measured_length_gives_millimetres():
    p = rgb(grain(700, 900))
    r = process(p, Options(route="随机", whole=True, ruler=(100, 50, 400, 450), ruler_mm=50.0))      # 500 像素 = 50 mm
    px, mm = r.info["像素"], r.info["毫米"]
    assert abs(mm["宽"] - px["宽"] / 10) < 0.01 and abs(mm["高"] - px["高"] / 10) < 0.01
    with pytest.raises(ValueError):
        process(p, Options(route="随机", whole=True, ruler=(100, 50, 105, 50), ruler_mm=50.0))


def test_scan_is_only_levelled_when_it_would_show():
    """扫描件默认不动颜色；明暗起伏大到平铺会露出格子时才调匀。"""
    v = grain(800, 800)
    calm = process(rgb(v), Options(route="随机", scanned=True, whole=True)).info["光照校正"]
    wavy = process(rgb(v + 0.12 * np.sin(np.linspace(0, 6, 800))[None]), Options(route="随机", scanned=True, whole=True)).info["光照校正"]
    assert calm["强度"] == 0 and calm["偏色校正强度"] == 0 and wavy["强度"] > 0.5


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    d = tmp_path_factory.mktemp("工程 测试")
    cv2.imencode(".png", np.round(grain(700, 900)[..., None] * (150, 200, 255)).clip(0, 255).astype(np.uint8))[1].tofile(d / "皮 革.png")
    return d


def compute(photo, out, settings, capsys):
    out.mkdir()
    (out / "任务.json").write_text(json.dumps({"照片": str(photo), "设置": settings, "结果文件夹": str(out)}), encoding="utf-8")
    code = worker.main([str(out / "任务.json")])
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    return code, lines


def test_worker_matches_the_command_line(shot, tmp_path, capsys):
    s = {"路线": "随机", "量长度": "100,50,400,450", "量长度毫米": "50"}
    code, lines = compute(shot / "皮 革.png", tmp_path / "a", s, capsys)
    assert not code and lines[-1].get("完成")
    steps = [x["进度"] for x in lines if "进度" in x]
    assert steps == sorted(steps) and len(steps) > 5
    tile = np.load(tmp_path / "a" / "贴图.npy")
    job.run(shot / "皮 革.png", tmp_path / "b", s)
    assert np.array_equal(tile[:, :, ::-1], cv2.imdecode(np.fromfile(next((tmp_path / "b").glob("*_无缝.png")), np.uint8), -1))
    r = json.loads((tmp_path / "a" / "结果.json").read_text("utf-8"))
    assert r["贴图校验值"] == project.tile_sha(tile) and r["记录"]["毫米"]["宽"] == pytest.approx(tile.shape[1] / 10, abs=.01)


def test_worker_explains_failures(shot, tmp_path, capsys):
    (tmp_path / "坏.png").write_bytes(b"not an image")
    code, lines = compute(tmp_path / "坏.png", tmp_path / "a", {}, capsys)
    assert code and lines[-1]["出错"] and not (tmp_path / "a" / "结果.json").exists()


def test_project_reproduces_the_result_after_moving(shot, tmp_path, capsys):
    a = tmp_path / "原处"
    shutil.copytree(shot, a)
    s = {"路线": "随机", "可用区域": "50,40,850,660"}
    compute(a / "皮 革.png", tmp_path / "一", s, capsys)
    tile = np.load(tmp_path / "一" / "贴图.npy")
    r = json.loads((tmp_path / "一" / "结果.json").read_text("utf-8"))
    with np.load(tmp_path / "一" / "数据.npz") as d:
        arrays = {k: d[k] for k in d.files}
    f = a / "我的.seamless"
    done = project.bundle(r["记录"], arrays, r["贴图校验值"], project.thumb(tile))
    project.save(f, a / "皮 革.png", s, imageio.load(a / "皮 革.png").sha256, done)
    assert sorted(p.name for p in a.iterdir()) == ["我的.seamless", "皮 革.png"]
    a.rename(tmp_path / "搬走了")                              # 整个文件夹换个地方，照样找得到照片
    f = tmp_path / "搬走了" / "我的.seamless"
    head, files = project.load(f)
    back, small = project.arrays(files), project.picture(files)
    photo = project.find_photo(f, head)
    assert photo == tmp_path / "搬走了" / "皮 革.png" and head["设置"] == s
    assert all(np.array_equal(arrays[k], back[k]) for k in arrays)
    compute(photo, tmp_path / "二", head["设置"], capsys)
    again = np.load(tmp_path / "二" / "贴图.npy")
    assert np.array_equal(tile, again) and project.same_result(head, small, again) == (True, "结果和保存时完全一致")
    assert not project.same_result(head, small, np.roll(again, 90, 1))[0]
    photo.unlink()
    assert project.find_photo(f, head) is None


def test_bad_project_files_are_explained(tmp_path):
    (tmp_path / "a.seamless").write_bytes(b"PK broken")
    with pytest.raises(ValueError, match="不是有效的工程文件"):
        project.load(tmp_path / "a.seamless")


def test_failed_save_keeps_the_old_project(tmp_path, monkeypatch):
    f = tmp_path / "a.seamless"
    project.save(f, tmp_path / "x.png", {"路线": "随机"}, "")
    old = f.read_bytes()
    monkeypatch.setattr(project.zipfile.ZipFile, "writestr", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "满了")))
    with pytest.raises(OSError):
        project.save(f, tmp_path / "x.png", {}, "")
    assert f.read_bytes() == old and list(tmp_path.iterdir()) == [f]


def test_damaged_or_hostile_projects_are_refused(tmp_path):
    """改坏的字节、不合理的设置、压缩炸弹：都说“已经损坏”，不崩溃，也不占满内存。"""
    import io
    import zipfile
    f = tmp_path / "a.seamless"
    small = np.zeros((8, 8, 3), np.uint8)
    project.save(f, tmp_path / "x.png", {"路线": "随机"}, "", project.bundle({"a": 1}, {"网格": np.zeros((9, 9))}, "abc", small))
    good, rng = f.read_bytes(), np.random.default_rng(0)
    for _ in range(300):
        bad = bytearray(good)
        for i in rng.integers(0, len(bad), 2):
            bad[i] = rng.integers(0, 256)
        f.write_bytes(bad)
        try:
            head, files = project.load(f)
            project.picture(files)
        except ValueError as e:
            assert "工程" in str(e)
    for change in ({"设置": {"可用区域": "1,2,3"}}, {"设置": {"光照强度": "很强"}}, {"照片": ["x"]}, {"设置": [1]}):
        with zipfile.ZipFile(io.BytesIO(good)) as z:
            head = json.loads(z.read("工程.json")) | change
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("工程.json", json.dumps(head))
        with pytest.raises(ValueError, match="已经损坏"):
            project.load(f)
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("工程.json", b" " * (20 << 20))
    with pytest.raises(ValueError, match="已经损坏"):
        project.load(f)


def test_right_photo_is_found_among_same_names(shot, tmp_path):
    for d in ("甲", "乙"):
        (tmp_path / d).mkdir()
    shutil.copy(shot / "皮 革.png", tmp_path / "甲" / "1.png")
    (tmp_path / "乙" / "1.png").write_bytes(b"other")
    sha = imageio.load(tmp_path / "甲" / "1.png").sha256
    project.save(tmp_path / "甲" / "a.seamless", tmp_path / "甲" / "1.png", {}, sha)
    shutil.copy(tmp_path / "甲" / "a.seamless", tmp_path / "乙")
    head, _ = project.load(tmp_path / "乙" / "a.seamless")
    assert project.find_photo(tmp_path / "乙" / "a.seamless", head) == tmp_path / "甲" / "1.png"
    head["照片"] = {"位置": r"\\1.2.3.4\s\2.png", "相对工程文件的位置": r"\\1.2.3.4\s\2.png", "SHA256": ""}
    assert project.is_network(head["照片"]["位置"]) and project.find_photo(tmp_path / "a.seamless", head) is None


def test_batch_keeps_results_of_another_photo_with_the_same_name(shot, tmp_path):
    shutil.copy(shot / "皮 革.png", tmp_path / "1.png")
    job.run(tmp_path / "1.png", tmp_path / "结果" / "1", {"路线": "随机"})
    first = (tmp_path / "结果" / "1" / "1_无缝.png").read_bytes()
    cv2.imencode(".png", np.round(grain(600, 600, 5) * 255).astype(np.uint8))[1].tofile(tmp_path / "1.png")
    job.run(tmp_path / "1.png", tmp_path / "结果" / "1", {"路线": "随机"})
    assert (tmp_path / "结果" / "1_旧照片1" / "1_无缝.png").read_bytes() == first
    assert (tmp_path / "结果" / "1" / "1_无缝.png").read_bytes() != first


def test_huge_tiff_is_refused_before_reading(tmp_path):
    import tifffile
    tifffile.imwrite(tmp_path / "a.tif", np.zeros((300, 300), np.uint8))
    with tifffile.TiffFile(tmp_path / "a.tif", mode="r+b") as t:
        for tag in (256, 257):
            t.pages[0].tags[tag].overwrite(30000)
    with pytest.raises(ValueError, match="图片太大"):
        imageio.load(tmp_path / "a.tif")


@pytest.mark.parametrize("w,h", [(200, 200), (210, 210), (205, 300), (400, 400), (853, 640), (640, 300)])
def test_small_photos_never_get_an_impossible_region(w, h):
    v = grain(h, w) + 0.25 * np.linspace(-1, 1, w)[None] ** 3                       # 左右明暗不匀，容易推荐出很小的一块
    (x0, y0, x1, y1), _ = region.recommend(rgb(v))
    assert min(x1 - x0, y1 - y0) >= 200


def test_too_small_photos_are_explained():
    for w, h in ((150, 150), (3000, 10), (199, 900)):
        with pytest.raises(ValueError, match="照片太小"):
            process(np.full((h, w, 3), 0.3, np.float32), Options())


def holes(kind, w=1100, h=900, d=60):
    """正拍的打孔皮革，10 像素/mm。返回照片和花纹重复一次的最短距离（毫米）。"""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    m = np.zeros((h, w), np.float32)
    for i in range(-1, w // d + 2):
        for j in range(-1, h // d + 2):
            r = 7 if kind == "大小孔" and (i + j) % 2 else 12
            m = np.maximum(m, 1 / (1 + np.exp(np.clip((np.hypot(x - i * d, y - j * d) - r) / 0.8, -50, 50))))
    v = grain(h, w, 1, 2.5)
    return rgb(v * (1 - m) + 0.06 * m), d / 10 * (2 ** 0.5 if kind == "大小孔" else 1)


@pytest.mark.parametrize("kind", ["一样大", "大小孔"])
def test_hole_pitch_warns_when_a_repeat_has_several_holes(kind):
    p, repeat = holes(kind)
    r = process(p, Options(period_mm=repeat, whole=True))
    assert r.info["毫米"]["宽"] == pytest.approx(r.info["像素"]["宽"] / 10, rel=0.005)
    assert any("不止一个孔" in w for w in r.warnings) == (kind == "大小孔")


def test_warnings_describe_the_final_area_only():
    """第一次推荐的区域重复不够、换了一块以后，不能还留着第一块的提醒。"""
    p, _ = holes("一样大", 1300, 1100, 70)
    r = process(p, Options(px_per_mm=10))
    many = [w for w in r.warnings if "重复单元偏少" in w]
    few = min(r.info["选区"]["横向单元数"], r.info["选区"]["纵向单元数"])
    assert len(many) == (few < 6), (r.info["选区"], r.warnings)
    assert len(r.warnings) == len(set(r.warnings))


def test_tint_follows_a_hand_set_light_strength_on_scans():
    v, x = grain(500, 700), np.linspace(-0.5, 0.5, 700)[None, :, None]
    p = rgb(v) * (1 + 0.2 * x) * (1 + 0.15 * x * np.array([1, 0, -1], np.float32))
    for light, tint in ((1.0, 1.0), (0.5, 0.5), (0.0, 0.0)):
        done = process(p.astype(np.float32), Options(route="随机", whole=True, scanned=True, light=light)).info["光照校正"]
        assert (done["强度"], done["偏色校正强度"]) == (light, tint)


def test_zero_strength_is_written_down(shot, tmp_path):
    job.run(next(shot.glob("*.png")), tmp_path / "o", {"路线": "随机", "光照强度": "0", "偏色校正": "0"})
    used = json.loads(next((tmp_path / "o").glob("*_无缝.json")).read_text("utf-8"))["处理参数"]
    assert used["light"] == 0 and used["tint"] == 0


def _wavy(h, w):
    """首尾相接的缓慢明暗，最亮和最暗差一成多。"""
    y, x = np.mgrid[0:h, 0:w]
    return 1 + 0.12 * np.sin(2 * np.pi * x / w) * np.cos(2 * np.pi * y / h)


def test_leftover_patches_are_evened_without_a_new_seam():
    """细纹材质的成品上残留的缓慢明暗会连成格子，要压平；压平以后边界仍然接得上，细纹不变。"""
    even = rgb(grain(700, 900))
    tile = (even * _wavy(700, 900)[..., None]).astype(np.float32)
    gain = lighting.settle(tile)
    out = lighting.apply_wrapped(tile, gain)

    def slow(v):
        return cv2.GaussianBlur(np.tile(v.mean(axis=2), (3, 3)), (0, 0), 60)[700:1400, 900:1800].std() / v.mean()
    assert slow(out) < 0.25 * slow(tile)
    change = out / tile
    assert np.abs(change[:, 0] - change[:, -1]).max() < 0.01 and np.abs(change[0] - change[-1]).max() < 0.01
    ratio = out / even
    assert ratio.std() / ratio.mean() < 0.03


def test_big_patterns_are_not_evened_away():
    """大理石这类大块深浅就是花纹的材质：只压掉横跨整张的一个来回，花纹的形状和深浅基本不变。"""
    a = cv2.GaussianBlur(np.random.default_rng(3).standard_normal((700, 900)).astype(np.float32), (0, 0), 25)
    stone = rgb(0.5 + 0.05 * a / a.std() + 0.1 * (grain(700, 900) - 0.5))
    out = lighting.apply_wrapped(stone, lighting.settle(stone))
    before, after = (np.log(cv2.GaussianBlur(v[..., 1], (0, 0), 8)) for v in (stone, out))
    assert np.corrcoef(before.ravel(), after.ravel())[0, 1] > 0.93 and after.std() > 0.85 * before.std()
    edge = [np.fft.fft2(v - v.mean())[[0, 1], [1, 0]] for v in (before, after)]
    assert np.abs(edge[1]).max() < 0.2 * np.abs(edge[0]).max()


def _squares(h, w, d=60):
    y, x = np.mgrid[0:h, 0:w]
    return 0.45 + 0.2 * np.sign(np.sin(2 * np.pi * x / d) * np.sin(2 * np.pi * y / d))


def test_tone_differences_fade_on_aligned_patterns():
    """金属反光让同一块花纹一侧偏亮：花纹对齐以后，格子里面不能留下亮度台阶，花纹的边也不能糊。"""
    h, w = 600, 400
    q = _squares(h, w).astype(np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = x - w / 2 + 0.5 + 20 * np.sin(y / 25)
    a, b = (np.repeat((q * k)[..., None], 3, 2) for k in (1.25, 1.0))
    out = seam._blend(a, b, d)[..., 0]
    jump, edge = np.abs(np.diff(out, axis=1)), np.abs(np.diff(q, axis=1)) > 0.1
    near = cv2.dilate(edge.astype(np.uint8), np.ones((3, 9), np.uint8)) > 0
    assert jump[~near].max() < 0.03                                      # 直接切开会有 0.06 到 0.16 的台阶
    assert np.median(jump[edge]) > 0.35                                 # 花纹的边还是一步到位
    assert np.allclose(out[:, 0], a[:, 0, 0]) and np.allclose(out[:, -1], b[:, -1, 0])      # 重叠带两边完全用回原来的
    assert np.allclose(seam._blend(b, b, d), b, atol=1e-5)               # 两层一样时什么都不变


def test_large_patterns_get_a_larger_area(monkeypatch):
    """大块花纹（石材）取太小一眼就看出重复：同一张照片，认出是大块花纹时要比当成细纹时取得大。"""
    k = np.linspace(0, 1, 1600)[None]
    a = cv2.GaussianBlur(np.random.default_rng(6).standard_normal((1200, 1600)).astype(np.float32), (0, 0), 45)
    fine = grain(1200, 1600, 5, 2.0) * (1 - k) + grain(1200, 1600, 5, 5.0) * k
    stone = rgb(0.3 * (fine - 0.5) + 0.5 + 0.10 * a / a.std())
    assert region._patchy(region.measure(stone)[1]) > max(1, 1.3 * region._patchy(region.measure(rgb(fine))[1]))

    def size():
        (x0, y0, x1, y1), _ = region.recommend(stone)
        return (x1 - x0) * (y1 - y0)
    large = size()
    monkeypatch.setattr(region, "_patchy", lambda maps: 0.0)
    assert large > size()


def test_slanted_brushing_in_a_small_area_still_works():
    """拉丝斜了十几度、框又窄，转正以后放不下原来要求的大小：要自动取小一点，不能报错。"""
    y, x = np.mgrid[0:900, 0:700].astype(np.float32)
    a = np.random.default_rng(8).standard_normal(4000).astype(np.float32)
    a = np.interp(x * np.cos(0.3) + y * np.sin(0.3) + 300, np.arange(4000), cv2.GaussianBlur(a[None], (0, 0), 1.5)[0])
    p = rgb(0.6 + 0.08 * a / a.std())
    r = process(p, Options(route="随机", usable=(100, 50, 420, 850)))
    assert abs(r.info["选区"]["贴图横向在照片里的倾斜角"]) > 10 and min(r.tile.shape[:2]) > 60


def test_parallel_grain_is_judged_by_tone_more_than_by_texture():
    """木纹的接缝会逐条对上：纹理粗细差一点可以忍，明暗差一点不行。皮革正相反。"""
    y, x = np.mgrid[0:900, 0:1400].astype(np.float32)
    a = np.random.default_rng(3).standard_normal((40, 900)).astype(np.float32)
    lines = cv2.resize(cv2.GaussianBlur(a, (0, 0), 2), (900, 1400), interpolation=cv2.INTER_CUBIC).T
    wood = 0.4 + 0.05 * lines / lines.std()
    assert region.parallel(rgb(wood)) and not region.parallel(rgb(grain(900, 1400) * 0.05 + 0.4))
    place = (30, 30, 8, 8, np.array(5), np.array(5))
    fade, shade = 0.4 + (wood - 0.4) * (0.6 + 0.8 * x / 1400), wood * (0.6 + 0.8 * x / 1400)

    def gap(v, parallel):
        return float(region.Match(rgb(v), 16, parallel).gap(*place))
    assert gap(fade, True) < gap(fade, False) and gap(shade, True) > gap(shade, False)


def test_colour_drift_is_removed_from_large_repeating_patterns():
    """大花纹的几何膜：左边偏灰右边偏黄是光线造成的，要压平；花纹本身的明暗和颜色一点都不能少。"""
    y, x = np.mgrid[0:360, 0:720].astype(np.float32)
    disc = (np.hypot(x % 120 - 60, y % 120 - 60) < 45).astype(np.float32)[..., None]
    pattern = 0.2 + disc * np.array([0.3, 0.25, 0.15], np.float32)
    wave = np.sin(2 * np.pi * x / 720)[..., None] * np.array([0.10, 0.04, -0.12], np.float32)
    tile = pattern * np.exp(wave)
    g = lighting.settle(tile, least=120, cells=(6, 3))
    out = lighting.apply_wrapped(tile, g)
    before, after = (np.abs(np.log(v / pattern) - np.log(v / pattern).mean(axis=(0, 1))).max() for v in (tile, out))
    assert before > 0.1 and after < 0.25 * before
    assert np.allclose(lighting.apply_wrapped(pattern, lighting.settle(pattern, least=120, cells=(6, 3))), pattern, atol=0.004)


def test_dark_gaps_between_different_tones_stay_clean():
    """接缝旁边两层深浅不同的时候，中间的深色细缝不能变成死黑，也不能发青。"""
    y, x = np.mgrid[0:400, 0:160].astype(np.float32)
    gap = (np.abs(y % 100 - 50) < 5)[..., None]
    a, b = (np.where(gap, 0.12, np.array(c, np.float32)).astype(np.float32) for c in ((0.6, 0.45, 0.3), (0.2, 0.2, 0.22)))
    out = seam._blend(a, b, x - 80)
    inside = out[np.repeat(gap, 160, 1)[..., 0] if gap.shape[1] == 1 else gap[..., 0]]
    assert inside.min() > 0.1 and np.ptp(inside, axis=1).max() < 0.03


def test_finishing_keeps_colour_patches_and_even_base_under_pores():
    """幻彩、双色材质的色块是花纹，不能洗淡；毛孔有疏有密时，底色不能跟着变花。"""
    y, x = np.mgrid[0:800, 0:800].astype(np.float32)
    fine = (0.3 * np.exp(0.2 * np.random.default_rng(0).standard_normal((800, 800)).astype(np.float32)))[..., None]
    blob = np.sin(2 * np.pi * x / 160) * np.sin(2 * np.pi * y / 160)
    g = lighting.settle(fine * np.exp(0.25 * blob[..., None] * np.array([1, 0, -1], np.float32)))
    assert g is None or np.ptp(np.log(g[..., 0] / g[..., 2])) < 0.05         # 花纹本身是 1.0
    pores = np.random.default_rng(1).random((80, 80)) < 0.1 + 0.08 * np.sin(2 * np.pi * np.arange(80) / 80)
    base = np.where(np.repeat(np.repeat(pores, 10, 0), 10, 1) & (np.hypot(x % 10 - 5, y % 10 - 5) < 4.5), 0.03, 0.4)
    base = np.repeat((base * np.exp(0.05 * np.random.default_rng(2).standard_normal((800, 800))))[..., None], 3, 2)
    g = lighting.settle(base.astype(np.float32))
    assert g is None or np.ptp(g) < 0.06


def test_stone_tile_stays_large_in_the_final_choice_too():
    """石材这类大块花纹，推荐区域和处理时真正取的大小要用同一套标准，不能第二步又缩到很小。"""
    blobs = cv2.GaussianBlur(np.random.default_rng(5).standard_normal((900, 1300)).astype(np.float32), (0, 0), 25)
    stone = rgb(np.clip(0.5 + 0.08 * blobs / blobs.std() + 0.03 * (grain(900, 1300) - 0.5) / 0.09, 0.05, 0.95))
    r = process(stone, Options(route="随机", whole=True))
    assert r.tile.shape[0] * r.tile.shape[1] > 0.35 * 900 * 1300


@pytest.mark.parametrize("w,h,degrees", [(3000, 240, 18), (2500, 220, 19.5)])
def test_long_narrow_slanted_strip_gives_a_tile_or_a_plain_message(w, h, degrees):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.random.default_rng(8).standard_normal(6000).astype(np.float32)
    t = np.radians(degrees)
    v = np.interp(y * np.cos(t) - x * np.sin(t) + 3000, np.arange(6000), cv2.GaussianBlur(a[None], (0, 0), 1.5)[0])
    try:
        r = process(rgb(0.6 + 0.08 * v / a.std()), Options(route="随机", whole=True))
    except ValueError as e:
        assert "太窄" in str(e)
    else:
        assert min(r.tile.shape[:2]) >= 200 or any("重复会很明显" in s for s in r.warnings)
        assert min(r.tile.shape[:2]) > 60


def test_wood_keeps_its_stripes_but_loses_shading_along_the_grain():
    """木纹横着看宽窄深浅不一是花纹；顺着纹路方向一头亮一头暗是光线，平铺后会连成横带。"""
    y, x = np.mgrid[0:600, 0:900].astype(np.float32)
    stripes = np.exp(0.2 * np.sin(2 * np.pi * x / 900)) * np.exp(0.1 * np.sin(2 * np.pi * x / 30))
    shade = np.exp(0.15 * np.cos(2 * np.pi * y / 600))
    tile = np.repeat((0.3 * stripes * shade)[..., None], 3, 2).astype(np.float32)
    out = lighting.apply_wrapped(tile, lighting.settle(tile, grain="竖向"))
    left = np.log(out[..., 0] / (0.3 * stripes))
    assert np.ptp(left) < 0.03


def test_contrasty_fine_grain_is_not_mistaken_for_pores():
    """黑色皮革、绒面里到处是单个的暗像素，那是纹理不是毛孔：该压平的明暗照样压平，不能自己造出明暗。"""
    y, x = np.mgrid[0:1000, 0:1000].astype(np.float32)
    n = cv2.GaussianBlur(np.random.default_rng(4).standard_normal((1000, 1000)).astype(np.float32), (0, 0), 1)
    s = 0.4 + 0.3 * x / 1000                               # 左边纹理淡、右边纹理重，但平均一样亮
    even = np.exp(s * n / n.std() - s * s / 2) * 0.1
    g = lighting.settle(np.repeat(even[..., None], 3, 2).astype(np.float32))
    assert g is None or np.ptp(np.log(g)) < 0.12
    shade = np.exp(0.1 * np.sin(2 * np.pi * x / 1000))
    out = np.repeat((even * shade)[..., None], 3, 2).astype(np.float32)
    out = lighting.apply_wrapped(out, lighting.settle(out))[..., 0]
    columns = out.mean(axis=0).reshape(10, 100).mean(axis=1)
    assert np.ptp(np.log(columns)) < 0.05


def test_changing_hole_colour_does_not_tint_the_leather():
    """打孔皮革的孔里一边深一边浅，皮面完全均匀：压平的时候不能把孔里的变化画到皮面上。"""
    y, x = np.mgrid[0:480, 0:1200].astype(np.float32)
    hole = np.hypot(x % 60 - 30, y % 60 - 30) < 13
    inside = np.array([0.004, 0.002, 0.0005], np.float32) * np.exp(np.sin(2 * np.pi * x / 1200)[..., None] * 1.2)
    tile = np.where(hole[..., None], inside, np.array([0.42, 0.24, 0.15], np.float32)).astype(np.float32)
    g = lighting.settle(tile, least=60, cells=(20, 8))
    assert g is None or np.ptp(np.log(g[~cv2.resize(hole.astype(np.uint8), g.shape[1::-1]).astype(bool)]), axis=0).max() < 0.02


@pytest.mark.parametrize("size,least", [((900, 1300), 0.5), ((300, 300), 0.5), ((360, 640), 0.4)])
def test_even_fine_texture_uses_most_of_the_area(size, least):
    """均匀的细纹材质没有理由缩小；小照片也不能缩到二百像素以下，再怪使用者框画小了。"""
    r = process(rgb(grain(*size)), Options(route="随机", whole=True))
    h, w = r.tile.shape[:2]
    assert h * w > least * size[0] * size[1] and min(h, w) >= 200
    assert not any("重复会很明显" in s or "只取了其中" in s for s in r.warnings)


def test_own_area_is_used_well_or_explained():
    """自己选了范围，结果只用了一小块的时候要说出来。"""
    y, x = np.mgrid[0:900, 0:1300].astype(np.float32)
    v = 0.5 + (grain(900, 1300, coarse=2) - 0.5) * (0.4 + 1.6 * x / 1300)
    r = process(rgb(v), Options(route="随机", whole=True))
    share = r.tile.shape[0] * r.tile.shape[1] / v.size
    assert share > 0.2 and (share >= 0.4 or any("只取了其中" in s for s in r.warnings))


def striped(h, w, seed=3):
    """竖纹木头：粗细条纹，加上很碎的导管，近看方向不明显。"""
    rng = np.random.default_rng(seed)
    wide = cv2.GaussianBlur(rng.standard_normal((1, w)).astype(np.float32), (0, 0), sigmaX=w / 90, sigmaY=0.01)
    dots = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=1.6)
    return 0.45 + 0.045 * wide / wide.std() + 0.05 * dots / dots.std()


def test_noisy_wood_is_recognised_but_shading_is_not():
    """木纹近看很碎，放远了才看出是竖条；反过来，磨砂膜上的光线渐变虽然也有“方向”，不是纹路。"""
    y, x = np.mgrid[0:1000, 0:1400].astype(np.float32)
    assert region.nature(rgb(striped(1000, 1400)))[1]
    assert not region.nature(rgb(grain(1000, 1400, coarse=1.5) * 0.06 + 0.3 + 0.25 * x / 1400))[1]


def test_grain_flag_reaches_both_choices(monkeypatch):
    """推荐区域和处理时定大小，都要按木纹的轻重来算。"""
    seen, make = [], region.Match.__init__
    monkeypatch.setattr(region.Match, "__init__", lambda self, p, cell, parallel=False: (seen.append(bool(parallel)), make(self, p, cell, parallel))[1])
    r = process(rgb(striped(700, 1000)), Options(route="随机"))
    assert seen == [True, True] and r.info["纹路走向"]["方向"] == "竖向"


def test_surroundings_do_not_change_a_drawn_box():
    """皮革放在木桌上拍，只框皮革：结果要和单独一张皮革照片一样，不能被桌面带偏。"""
    y, x = np.mgrid[0:600, 0:900].astype(np.float32)
    leather = rgb(0.4 + (grain(600, 900, coarse=1.5) - 0.5) * (0.5 + 1.2 * x / 900))
    table = rgb(0.45 + 3 * (striped(1100, 1500) - 0.45))
    table[250:850, 300:1200] = leather
    assert region.nature(table) != region.nature(leather)
    alone = process(leather, Options(route="随机", usable=(0, 0, 900, 600)))
    boxed = process(table, Options(route="随机", usable=(300, 250, 1200, 850)))
    assert boxed.tile.shape == alone.tile.shape and "纹路走向" not in boxed.info


def test_narrow_strip_keeps_its_length():
    """短边只有两百多像素的长条：长度照样用上，不能截成一小块。"""
    r = process(rgb(grain(240, 1600)), Options(route="随机", whole=True))
    assert r.tile.shape[1] > 900 and r.tile.shape[0] > 150


def test_slanted_board_is_told_to_straighten():
    """木板没摆正，转正后用不满：要说纹路斜了，不能说质感不均匀。"""
    wood = rgb(striped(1500, 1500).T)
    M = cv2.getRotationMatrix2D((750, 750), 9, 1.0)
    wood = cv2.warpAffine(wood, M, (1500, 1500), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    r = process(wood, Options(route="随机", usable=(200, 550, 1300, 890)))
    assert "纹路走向" in r.info and not any("质感不太一致" in s for s in r.warnings)
    assert any("纹路斜了" in s or "摆正" in s for s in r.warnings)
