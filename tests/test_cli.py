"""命令行测试：清单、中文文件名、出错的图不影响其他图、验收结果不被覆盖。"""
import csv
import json

import numpy as np
import pytest
from PIL import Image

from seamless import __main__ as cli
from seamless import imageio, synth


def test_folder_run(tmp_path):
    src, out = tmp_path / "照片", tmp_path / "结果"
    src.mkdir()
    imageio.save(src / "皮革 一号.png", synth.random_leather(420, 520), 8)
    (src / "坏图.png").write_bytes(b"not an image")
    text = "文件,材质,路线,每毫米像素\n皮革 一号.png,随机皮革,随机,10\n坏图.png,坏的,随机,\n"
    (src / "样张清单.csv").write_bytes(text.encode("gb18030"))            # Excel 常见的编码
    assert cli.main([str(src), "-o", str(out), "-j", "2"]) == 0
    r = json.loads((out / "皮革 一号" / "皮革 一号_无缝.json").read_text(encoding="utf-8"))
    assert r["毫米"]["宽"] == round(r["像素"]["宽"] / 10, 3)
    assert imageio.load(out / "皮革 一号" / r["贴图"]).bits == 16
    assert (out / "坏图" / "失败原因.txt").exists()
    assert "随机皮革" in (out / "报告.html").read_text(encoding="utf-8")
    path = out / "验收记录.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    rows[0]["等级"] = "A"
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, cli.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    cli.main([str(src), "-o", str(out), "--only", "一号"])
    again = {x["样本编号"]: x for x in csv.DictReader(open(path, encoding="utf-8-sig", newline=""))}
    assert again["皮革 一号"]["等级"] == "A" and "坏图" in again


def test_empty_folder(tmp_path, capsys):
    assert cli.main([str(tmp_path)]) == 2
    assert "没有" in capsys.readouterr().out


def test_list_errors_are_readable(tmp_path):
    src, out = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    Image.fromarray(np.full((300, 300, 3), 80, np.uint8)).save(src / "x.png")
    (src / "样张清单.csv").write_text("文件,可用区域\nx.png,12\n", encoding="utf-8")
    cli.main([str(src), "-o", str(out)])
    assert "要填 4 个数字" in (out / "x" / "失败原因.txt").read_text(encoding="utf-8")


def _photo(path, value=80, size=(300, 300)):
    rng = np.random.default_rng(value)
    Image.fromarray(rng.integers(value - 20, value + 20, (*size, 3), np.uint8)).save(path)


def test_same_name_photos_do_not_overwrite_each_other(tmp_path):
    for n in ("皮革.png", "皮革.tif", "布.jpg"):
        _photo(tmp_path / n)
    (tmp_path / "样张清单.csv").write_text("文件,可用区域\n布.JPG,\"0,0,250,250\"\n布,\"50,50,300,300\"\n", encoding="utf-8")
    rows, notes = cli.read_list(tmp_path)
    names = [r["样本编号"] for r in rows]
    assert len(set(names)) == 4 and {"皮革_png", "皮革_tif"} < set(names)
    assert [r["文件"] for r in rows[:2]] == ["布.jpg"] * 2 and any("文件名相同" in n for n in notes)


def test_lists_from_different_programs_are_understood(tmp_path):
    _photo(tmp_path / "a.png")
    want = {"文件": "a.png", "路线": "随机", "每毫米像素": "10"}
    head, line = "文件,路线,每毫米像素", "a.png,随机,10"
    for text, enc in ((f"{head}\n{line}", "utf-16"), (f"{head}\n{line}".replace(",", ";"), "gb18030"),
                      (f"{head}\n{line}".replace(",", "\t"), "utf-8"), (f"{head}\n{line}".replace(",", "，"), "utf-8-sig"),
                      (" 文件 , 路线, 每毫米像素数 \n a.png , 随机 , 10 ", "utf-8")):
        (tmp_path / "样张清单.csv").write_bytes(text.encode(enc))
        rows, _ = cli.read_list(tmp_path)
        assert len(rows) == 1 and {k: rows[0][k] for k in want} == want
    (tmp_path / "样张清单.csv").write_text("我的清单\n文件,路线\na.png,随机", encoding="utf-8")
    with pytest.raises(ValueError, match="文件"):
        cli.read_list(tmp_path)
    (tmp_path / "样张清单.csv").write_text("文件,尺子\na.png,3", encoding="utf-8")
    assert any("尺子" in n for n in cli.read_list(tmp_path)[1])


@pytest.mark.parametrize("name, value", [("每毫米像素", "-10"), ("每毫米像素", "nan"), ("光照强度", "5"), ("偏色校正", "10"),
                                         ("最短孔距毫米", "0"), ("可用区域", "1,2,3")])
def test_silly_numbers_are_refused(name, value):
    from seamless.job import options_from_row
    with pytest.raises(ValueError, match=name):
        options_from_row({name: value}, ".")


def test_truncated_and_missing_files_say_so_in_chinese(tmp_path):
    good = tmp_path / "好.tif"
    imageio.save(good, synth.random_leather(500, 600), 16)
    data = good.read_bytes()
    (tmp_path / "半截.tif").write_bytes(data[:len(data) * 7 // 10])
    _photo(tmp_path / "x.jpg")
    (tmp_path / "假的.tif").write_bytes((tmp_path / "x.jpg").read_bytes())
    (tmp_path / "半截.jpg").write_bytes((tmp_path / "x.jpg").read_bytes()[:9000])
    (tmp_path / "空的.png").write_bytes(b"")
    for n in ("半截.tif", "假的.tif", "半截.jpg", "空的.png", "没有.png"):
        with pytest.raises(Exception) as e:
            imageio.load(tmp_path / n)
        said = cli.explain(e.value)
        assert "程序内部" not in said and any(w in said for w in ("不完整", "不是有效", "损坏", "找不到")), (n, said)


def test_filled_records_survive_excel(tmp_path):
    """Excel 另存成 GBK 或分号分隔，填好的等级也不能丢；读不懂就留备份。"""
    from seamless.report import write_records
    rows = [{"文件": "a#1.png", "样本编号": "a#1"}]
    path = tmp_path / "验收记录.csv"
    for sep, enc in ((",", "gb18030"), (";", "utf-8-sig")):
        path.write_bytes(sep.join(["样本编号", "等级", "问题"]).encode(enc) + b"\n" + sep.join(["a#1", "B", "接缝"]).encode(enc))
        write_records(tmp_path, rows, cli.COLUMNS)
        assert "a#1" in path.read_text("utf-8-sig") and ",B,接缝" in path.read_text("utf-8-sig")
    path.write_text("乱写的\n1", encoding="utf-8")
    write_records(tmp_path, rows, cli.COLUMNS)
    assert (tmp_path / "验收记录_旧表备份.csv").exists()


def test_grey_profile_becomes_plain_srgb(tmp_path):
    import struct
    curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, 563)
    head = bytearray(128)
    head[16:20] = b"GRAY"
    icc = bytes(head) + struct.pack(">I", 1) + struct.pack(">4sII", b"kTRC", 144, len(curve)) + curve
    Image.fromarray(np.full((300, 300), 128, np.uint8)).save(tmp_path / "g.png", icc_profile=icc)
    p = imageio.load(tmp_path / "g.png")
    assert p.icc is None and abs(p.rgb[0, 0, 0] - (128 / 255) ** 2.2) < 0.002


def test_line_breaks_inside_cells_are_kept(tmp_path):
    (tmp_path / "表.csv").write_text('样本编号,问题\na,"第一处\n第二处"\n', encoding="utf-8")
    assert cli.read_table(tmp_path / "表.csv")[1][0]["问题"] == "第一处\n第二处"


def test_disk_problems_are_named(tmp_path):
    assert "磁盘空间" in cli.explain(OSError(28, "No space left on device"))
    good = tmp_path / "a.tif"
    Image.fromarray(np.zeros((400, 400, 3), np.uint8) + 9).save(good, compression="tiff_lzw")
    good.write_bytes(good.read_bytes()[:-300])
    with pytest.raises(Exception) as e:
        imageio.load(good)
    assert "程序内部" not in cli.explain(e.value)
