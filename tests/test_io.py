"""读写测试：16 位不能变成 8 位，颜色配置要换算对，方向和通道要处理对。"""
import io

import cv2
import imagecodecs
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from seamless import imageio


def gradient16():
    a = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    return np.dstack([a, a[::-1], a.T])


@pytest.mark.parametrize("ext", [".png", ".tif"])
def test_16bit_round_trip_is_exact(tmp_path, ext):
    want = gradient16()
    src = tmp_path / f"渐变{ext}"
    if ext == ".png":
        cv2.imencode(".png", want[:, :, ::-1])[1].tofile(src)
    else:
        tifffile.imwrite(src, want, photometric="rgb")
    p = imageio.load(src)
    assert p.bits == 16
    out = tmp_path / f"输出{ext}"
    imageio.save(out, p.rgb, 16)
    back = tifffile.imread(out) if ext == ".tif" else cv2.imdecode(np.fromfile(out, np.uint8), -1)[:, :, ::-1]
    assert back.dtype == np.uint16
    assert np.array_equal(back, want)


def test_8bit_round_trip_is_exact(tmp_path):
    a = np.arange(256, dtype=np.uint8).reshape(16, 16)
    a = np.dstack([a, a.T, a[::-1]])
    Image.fromarray(a).save(tmp_path / "a.png")
    p = imageio.load(tmp_path / "a.png")
    imageio.save(tmp_path / "b.png", p.rgb, 8)
    assert np.array_equal(np.asarray(Image.open(tmp_path / "b.png")), a)


@pytest.mark.parametrize("ext", [".png", ".tif"])
def test_other_profiles_are_converted_and_output_says_srgb(tmp_path, ext):
    """Adobe RGB 的照片要换算成 sRGB 的数值，贴图里带的是 sRGB 配置，不是原来那份。"""
    icc = imagecodecs.cms_profile("adobergb")
    a = np.full((32, 32, 3), (90, 140, 200), np.uint8)
    Image.fromarray(a).save(tmp_path / f"a{ext}", icc_profile=icc)
    p = imageio.load(tmp_path / f"a{ext}")
    want = ImageCms.profileToProfile(Image.fromarray(a), ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"))
    imageio.save(tmp_path / f"b{ext}", p.rgb, 8)
    with Image.open(tmp_path / f"b{ext}") as im:
        assert np.abs(np.asarray(im.convert("RGB")).astype(int) - np.asarray(want)).max() <= 1
        assert im.info["icc_profile"] == imageio.SRGB
    assert any("已换算成 sRGB" in n for n in p.notes)
    again = imageio.load(tmp_path / f"b{ext}")
    assert again.color["是sRGB"] and not again.notes


def test_broken_profile_does_not_stop_the_work(tmp_path):
    Image.fromarray(np.full((32, 32, 3), 90, np.uint8)).save(tmp_path / "a.png", icc_profile=b"x" * 300)
    p = imageio.load(tmp_path / "a.png")
    assert p.rgb.shape == (32, 32, 3) and any("颜色配置" in n for n in p.notes)


def test_scanner_resolution_is_read(tmp_path):
    im = Image.new("RGB", (30, 30))
    im.save(tmp_path / "a.tif", dpi=(1200, 1200))
    im.save(tmp_path / "b.png")
    assert imageio.read_dpi(tmp_path / "a.tif") == 1200 and imageio.read_dpi(tmp_path / "b.png") is None


@pytest.mark.parametrize("code", range(1, 9))
def test_exif_orientation_matches_reference(tmp_path, code):
    from PIL import ImageOps
    y, x = np.mgrid[0:48, 0:80]
    a = np.dstack([x * 3, y * 5, np.full_like(x, 60)]).astype(np.uint8)
    im = Image.fromarray(a)
    ex = im.getexif()
    ex[274] = code
    im.save(tmp_path / "a.jpg", quality=100, subsampling=0, exif=ex)
    with Image.open(tmp_path / "a.jpg") as j:
        want = np.asarray(ImageOps.exif_transpose(j).convert("RGB")).astype(int)
    p = imageio.load(tmp_path / "a.jpg")
    from seamless.color import encode
    assert np.abs(encode(p.rgb, 8).astype(int) - want).max() <= 1


def test_gray_and_alpha(tmp_path):
    Image.fromarray(np.full((30, 40), 100, np.uint8)).save(tmp_path / "g.png")
    assert imageio.load(tmp_path / "g.png").rgb.shape == (30, 40, 3)
    Image.fromarray(np.full((30, 40, 4), (10, 20, 30, 128), np.uint8)).save(tmp_path / "a.png")
    p = imageio.load(tmp_path / "a.png")
    assert p.rgb.shape == (30, 40, 3) and p.rgb[0, 0, 0] < p.rgb[0, 0, 2]


def test_unsupported_files_say_why(tmp_path):
    (tmp_path / "a.bmp").write_bytes(b"x")
    with pytest.raises(ValueError, match="不支持的格式"):
        imageio.load(tmp_path / "a.bmp")
    tifffile.imwrite(tmp_path / "f.tif", np.zeros((8, 8, 3), np.float32), photometric="rgb")
    with pytest.raises(ValueError, match="像素类型"):
        imageio.load(tmp_path / "f.tif")
