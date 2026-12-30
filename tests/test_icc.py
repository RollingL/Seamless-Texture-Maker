"""颜色配置换算测试：和按公式独立算的结果比，也和 Pillow 的 8 位结果比。配置都在这里现做，不需要外部文件。"""
import io
import struct
import tracemalloc

import numpy as np
import pytest
from PIL import Image, ImageCms

from seamless.color import decode_table, encode
from seamless.icc import to_srgb

D50 = np.array([0.9642, 1, 0.8249])
D65 = (0.3127, 0.3290)
ADOBE = [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)]
SRGB = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]


def fixed(*v):
    return struct.pack(f">{len(v)}i", *np.round(np.array(v) * 65536).astype(int))


# 下面三种曲线都返回 (配置里的字节, 同一条曲线的公式)；公式用的是配置里存得下的精度
def gamma(g):
    return b"curv\0\0\0\0" + struct.pack(">IH", 1, round(g * 256)), lambda x: x ** (round(g * 256) / 256)


def table(values):
    v = np.round(values * 65535).astype(">u2")
    return (b"curv\0\0\0\0" + struct.pack(">I", len(v)) + v.tobytes(),
            lambda x: np.interp(x, np.linspace(0, 1, len(v)), v / 65535))


def line_and_power(*v):
    """暗部是直线 c·x，其余是 (a·x + b) 的 g 次方，分界点是 d。"""
    g, a, b, c, d = np.round(np.array(v) * 65536) / 65536
    return (b"para\0\0\0\0" + struct.pack(">HH", 3, 0) + fixed(*v),
            lambda x: np.where(x < d, c * x, (a * x + b) ** g))


def make_profile(name, tags, pcs=b"XYZ ", space=b"RGB "):
    """拼一个最小的 ICC 配置：128 字节的头、标签目录、标签内容。"""
    text = name.encode("utf-16-be")
    tags = {b"desc": b"mluc\0\0\0\0" + struct.pack(">II2s2sII", 1, 12, b"zh", b"CN", len(text), 28) + text,
            b"wtpt": b"XYZ \0\0\0\0" + fixed(*D50), **tags}
    start = 132 + 12 * len(tags)
    index, body = b"", b""
    for sig, data in tags.items():
        index += struct.pack(">4sII", sig, start + len(body), len(data))
        body += data + bytes(-len(data) % 4)
    head = struct.pack(">I4xI4s4s4s12x4s28x", start + len(body), 0x04200000, b"mntr", space, pcs, b"acsp")
    return (head + fixed(*D50)).ljust(128, b"\0") + struct.pack(">I", len(tags)) + index + body


def primaries_xyz(primaries, white):
    """由色品坐标算三原色在参考白 D50 下的 XYZ（Bradford 变换），每列一个原色。"""
    p = np.array([(x / y, 1, (1 - x - y) / y) for x, y in primaries]).T
    w = np.array([white[0] / white[1], 1, (1 - sum(white)) / white[1]])
    cone = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    adapt = np.linalg.inv(cone) @ np.diag((cone @ D50) / (cone @ w)) @ cone
    return adapt @ (p * np.linalg.solve(p, w))


def matrix_profile(name, xyz, curve):
    return make_profile(name, {b"rXYZ": b"XYZ \0\0\0\0" + fixed(*xyz[:, 0]), b"gXYZ": b"XYZ \0\0\0\0" + fixed(*xyz[:, 1]),
                               b"bXYZ": b"XYZ \0\0\0\0" + fixed(*xyz[:, 2]),
                               b"rTRC": curve, b"gTRC": curve, b"bTRC": curve})


# 名称 → (三原色, 白点, 曲线)
MATRIX = {
    "Adobe RGB": (ADOBE, D65, gamma(563 / 256)),
    "Display P3": ([(0.68, 0.32), (0.265, 0.69), (0.15, 0.06)], D65,
                   line_and_power(2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)),
    "ProPhoto RGB": ([(0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)], (0.3457, 0.3585),
                     line_and_power(1.8, 1, 0, 1 / 16, 1 / 32)),
    "伽马 1.8": ([(0.63, 0.34), (0.295, 0.605), (0.155, 0.077)], (0.3457, 0.3585),
              table(np.linspace(0, 1, 1024) ** 1.8)),
}


def to_linear_srgb(xyz):
    """参考白 D50 下的 XYZ → 线性 sRGB，不截断。"""
    return np.linalg.solve(primaries_xyz(SRGB, D65), xyz.T).T


def matrix_case(name):
    primaries, white, (tag, curve) = MATRIX[name]
    xyz = np.round(primaries_xyz(primaries, white) * 65536) / 65536        # 配置里存的就是这个精度
    icc = matrix_profile(name, xyz, tag)
    return icc, lambda v: to_linear_srgb((curve(v) @ xyz.T).reshape(-1, 3)).reshape(v.shape)


def lab_to_xyz(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    return np.where(f > 6 / 29, f ** 3, (f - 4 / 29) * 3 * (6 / 29) ** 2) * D50


def xyz_to_lab(xyz):
    v = xyz / D50
    f = np.where(v > (6 / 29) ** 3, np.cbrt(v), v / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def scanner_profile():
    """仿扫描仪的查找表配置（mft2，输出 Lab，16 级网格），返回 (配置, 网格上的 Lab)。"""
    axis = np.linspace(0, 1, 16)
    rgb = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1) ** 2 * [1, 0.97, 0.9]        # 三个通道不平衡，白不是纯白
    lab = xyz_to_lab(rgb @ primaries_xyz(ADOBE, D65).T)
    code = np.round((lab * [652.8, 256, 256]) + [0, 32768, 32768])                        # mft2 规定的 Lab 写法
    straight = struct.pack(">6H", 0, 65535, 0, 65535, 0, 65535)
    lut = (b"mft2\0\0\0\0" + bytes([3, 3, 16, 0]) + fixed(1, 0, 0, 0, 1, 0, 0, 0, 1) + struct.pack(">HH", 2, 2)
           + straight + code.astype(">u2").tobytes() + straight)
    return make_profile("扫描仪", {b"A2B0": lut}, b"Lab "), (code - [0, 32768, 32768]) / [652.8, 256, 256]


def noise(dtype, shape=(67, 300, 3)):
    return np.random.default_rng(1).integers(0, np.iinfo(dtype).max + 1, shape, dtype)


def gray_ramp16():
    return np.repeat(np.arange(65536, dtype=np.uint16).reshape(256, 256, 1), 3, axis=2)


def pillow_8bit(pixels, icc):
    out = ImageCms.profileToProfile(Image.fromarray(pixels), ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                    ImageCms.createProfile("sRGB"), ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                    flags=ImageCms.Flags.NOOPTIMIZE)
    return np.asarray(out).astype(int)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("name", MATRIX)
def test_matrix_profile_matches_formula(name, dtype):
    icc, formula = matrix_case(name)
    pixels = noise(dtype)
    pixels[0, 0] = np.iinfo(dtype).max
    linear, info = to_srgb(pixels, icc)
    want = formula(pixels / np.iinfo(dtype).max)
    assert linear.dtype == np.float32 and info["名称"] == name and not info["是sRGB"]
    assert np.abs(linear - np.clip(want, 0, 1)).max() < 3e-6
    assert np.abs(linear[0, 0] - 1).max() < 1e-4                          # 白仍是白
    outside = np.mean(((want < -0.002) | (want > 1.002)).any(axis=2))
    assert abs(info["超出比例"] - outside) < 1e-4 and outside > 0.1


@pytest.mark.parametrize("name", MATRIX)
def test_16bit_gradient_keeps_every_level(name):
    icc, formula = matrix_case(name)
    ramp = gray_ramp16()
    linear, _ = to_srgb(ramp, icc)
    assert np.abs(linear - np.clip(formula(ramp / 65535), 0, 1)).max() < 3e-6
    assert len(np.unique(linear[..., 1])) > 65000                         # 若经过 8 位，只会剩 256 级


@pytest.mark.parametrize("kind, values", [(0, [1.8]), (1, [2.2, 0.9, 0.1]), (2, [2.2, 0.9, -0.1, 0.02]),
                                          (4, [2.4, 0.94, 0.05, 0.08, 0.04, 0.005, 0.002])])
def test_other_curve_formulas_agree_with_little_cms(kind, values):
    """用上了自己的算法，就说明和 Little CMS 对过、差别在允许范围内。"""
    curve = b"para\0\0\0\0" + struct.pack(">HH", kind, 0) + fixed(*values)
    _, info = to_srgb(noise(np.uint16), matrix_profile("曲线", primaries_xyz(ADOBE, D65), curve))
    assert info["方式"].startswith("按配置里的曲线")


@pytest.mark.parametrize("name", [*MATRIX, "扫描仪"])
def test_8bit_values_match_pillow(name):
    icc = matrix_case(name)[0] if name in MATRIX else scanner_profile()[0]
    pixels = noise(np.uint8)
    assert np.abs(encode(to_srgb(pixels, icc)[0], 8).astype(int) - pillow_8bit(pixels, icc)).max() <= 1


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_lut_profile_matches_its_own_table(dtype):
    icc, lab = scanner_profile()
    grid = np.stack(np.meshgrid(*[np.arange(16) * (np.iinfo(dtype).max // 15)] * 3, indexing="ij"), -1)
    linear, info = to_srgb(grid.reshape(64, 64, 3).astype(dtype), icc)
    want = to_linear_srgb(lab_to_xyz(lab.reshape(-1, 3)))
    assert np.abs(linear.reshape(-1, 3) - np.clip(want, 0, 1)).max() < 1e-4
    assert info["名称"] == "扫描仪" and "Little CMS" in info["方式"]
    assert abs(info["超出比例"] - np.mean(((want < -0.002) | (want > 1.002)).any(axis=1))) < 0.002


def test_lut_profile_keeps_16bit_precision():
    """灰阶正好走网格的对角线，插值结果就是相邻两格之间的直线，可以独立算出来。"""
    icc, lab = scanner_profile()
    ramp = gray_ramp16()
    diagonal = lab[np.arange(16), np.arange(16), np.arange(16)]
    exact = np.stack([np.interp(np.arange(65536) / 65535, np.linspace(0, 1, 16), diagonal[:, i]) for i in range(3)], -1)
    linear = to_srgb(ramp, icc)[0].reshape(-1, 3)
    assert np.abs(linear - np.clip(to_linear_srgb(lab_to_xyz(exact)), 0, 1)).max() < 1e-4
    assert len(np.unique(linear[:, 1])) > 50000


@pytest.mark.parametrize("bits", [8, 16])
def test_srgb_profile_changes_nothing(bits):
    pixels = noise(np.uint8 if bits == 8 else np.uint16)
    linear, info = to_srgb(pixels, ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    assert info["是sRGB"] and info["超出比例"] == 0
    assert np.array_equal(linear, decode_table(bits)[pixels])
    assert np.array_equal(encode(linear, bits), pixels)


@pytest.mark.parametrize("lut", [False, True])
def test_blocks_do_not_change_the_result(lut):
    """67 行会剩下一个 3 行的块，不能被当成分层排列；倒过来存的数组也要能处理。"""
    icc = scanner_profile()[0] if lut else matrix_case("Adobe RGB")[0]
    pixels = noise(np.uint16)
    linear, _ = to_srgb(pixels, icc)
    assert np.array_equal(linear, to_srgb(pixels[::-1, ::-1], icc)[0][::-1, ::-1])
    assert np.array_equal(linear.swapaxes(0, 1), to_srgb(pixels.swapaxes(0, 1), icc)[0])


@pytest.mark.parametrize("lut", [False, True])
def test_little_extra_memory(lut):
    icc = scanner_profile()[0] if lut else matrix_case("Adobe RGB")[0]
    pixels = noise(np.uint16, (2048, 1024, 3))
    tracemalloc.start()
    try:
        linear, _ = to_srgb(pixels, icc)
        assert tracemalloc.get_traced_memory()[1] < 1.5 * linear.nbytes
    finally:
        tracemalloc.stop()


def test_unusable_profiles_say_why():
    pixels = noise(np.uint8, (4, 4, 3))
    good = matrix_case("Adobe RGB")[0]
    for bad in (b"", b"abc", bytes(200), good[:150], good[:-60], good[:128] + b"\xff" * 400):
        with pytest.raises(ValueError, match="颜色配置已损坏"):
            to_srgb(pixels, bad)
    for space in (b"GRAY", b"CMYK"):
        with pytest.raises(ValueError, match="不是给 RGB 图片用的"):
            to_srgb(pixels, good[:16] + space + good[20:])
