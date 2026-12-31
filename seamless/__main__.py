"""命令行入口：python -m seamless 输入文件夹 -o 输出文件夹

输入文件夹里可以放一个“样张清单.csv”，给每张图填路线、可用区域、尺寸等；没有也能运行。
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .imageio import READABLE

LIST_NAME = "样张清单.csv"
COLUMNS = ["样本编号", "分组", "材质", "路线", "采集方式", "输出像素", "输出毫米", "自动耗时秒", "峰值内存GiB",
           "提醒", "接缝与细节", "VRED检查", "人工耗时分钟", "等级", "问题"]


KNOWN = {"文件", "材质", "分组", "路线", "可用区域", "每毫米像素", "标定来源", "最短孔距毫米", "采集方式", "四角", "四角宽高毫米",
         "四角宽高比", "光照强度", "光照范围", "偏色校正", "灰卡照片", "量长度", "量长度毫米", "备注"}
ALIAS = {"每毫米像素数": "每毫米像素", "可用范围": "可用区域", "最短孔距": "最短孔距毫米", "文件名": "文件"}
OTHER = {".heic", ".heif", ".webp", ".bmp", ".gif", ".avif", ".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".psd"}


def read_table(path):
    """读 CSV：编码和分隔符都自动识别，列名和格子去掉多余空格。返回 (列名, 行)。"""
    raw = Path(path).read_bytes()
    text = None
    for enc in (("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "gb18030")):
        try:                                             # Excel 另存的 CSV 常是 GBK 编码
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"“{Path(path).name}”的文字编码认不出来，请用 Excel 另存为“CSV UTF-8（逗号分隔）”")
    first = next((x for x in text.splitlines() if x.strip()), "")
    sep = max(",;\t，；", key=first.count)
    if sep in "，；":                                    # 整个表用了中文标点：只有加了引号的格子里才保留
        text, sep = text.replace(sep, ","), ","
    table = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text, newline=""), delimiter=sep)]
    table = [r for r in table if any(r)]
    if not table:
        return [], []
    names = [ALIAS.get(c, c) for c in table[0]]
    return names, [dict(zip(names, r)) for r in table[1:]]


def read_list(folder):
    """读清单。没有清单时，文件夹里的每张图都用自动设置。返回 (行, 要告诉使用者的话)。"""
    path = Path(folder) / LIST_NAME
    files = sorted(p for p in Path(folder).iterdir() if p.is_file())
    images = [p for p in files if p.suffix.lower() in READABLE]
    notes = []
    skipped = [p.name for p in files if p.suffix.lower() in OTHER]
    if skipped:
        notes.append(f"这些照片的格式还不支持，已跳过，请先另存为 TIFF、PNG 或 JPEG：{'、'.join(skipped[:5])}"
                     + (f" 等 {len(skipped)} 个" if len(skipped) > 5 else ""))
    if not path.exists():
        return _with_names([{"文件": p.name} for p in images], notes), notes
    names, rows = read_table(path)
    if names and "文件" not in names:
        raise ValueError(f"“{LIST_NAME}”第一行要写列名，其中必须有“文件”这一列。现在第一行是：{'、'.join(names)[:80]}")
    strange = [n for n in names if n and n not in KNOWN]
    if strange:
        notes.append(f"清单里有不认识的列，没有用上：{'、'.join(strange)}")
    if any(not r.get("文件") and any(r.values()) for r in rows):
        notes.append("清单里有的行没填“文件”，已跳过")
    rows = [r for r in rows if r.get("文件")]
    exact = {p.name.casefold(): p.name for p in images}
    bare = {}
    for p in images:
        bare.setdefault(p.stem.casefold(), []).append(p.name)
    for r in rows:                                       # 大小写不同、没写扩展名也能对上
        name = r["文件"].replace("\\", "/")
        same = bare.get(name.casefold(), [])
        r["文件"] = exact.get(name.casefold()) or (same[0] if len(same) == 1 else name)
    used = {r["文件"] for r in rows} | {(r.get("灰卡照片") or "") for r in rows}
    if rows:
        cols = [n for n in names if n not in ("文件", "材质", "分组", "备注") and any(r.get(n) for r in rows)]
        notes.append(f"清单读到 {len(rows)} 行，用到的设置：{'、'.join(cols) or '无'}")
    return _with_names(rows + [{"文件": p.name} for p in images if p.name not in used], notes), notes


def _with_names(rows, notes):
    """给每一行定一个不重复的结果文件夹名，存在“样本编号”里。"""
    stems = [Path(r["文件"]).stem.strip().rstrip(". ") or "未命名" for r in rows]
    folded = [s.casefold() for s in stems]
    taken = set()
    for r, s, k in zip(rows, stems, folded):
        name = s if folded.count(k) == 1 else f"{s}_{Path(r['文件']).suffix[1:].lower()}"
        n, final = 2, name
        while final.casefold() in taken:
            final, n = f"{name}_{n}", n + 1
        taken.add(final.casefold())
        r["样本编号"] = final
    if len(set(folded)) < len(folded):
        notes.append("有几行的文件名相同，结果文件夹名后面加了扩展名或序号来区分")
    return rows


def explain(e, window=False):
    """把程序报错翻成看得懂的话。window 表示在界面里显示。"""
    from tifffile import TiffFileError
    from PIL import UnidentifiedImageError
    kind = type(e).__name__
    name = getattr(e, "filename2", None) or getattr(e, "filename", None) or ""
    folder = Path(name).parent if re.search(r"\.tmp(\.\w+)?$", str(name)) else None      # 写到一半的临时文件：问题出在文件夹上
    if folder and isinstance(e, FileNotFoundError):
        return f"找不到这个文件夹：{folder}。它可能被移动、改名，或者移动硬盘拔掉了"
    if folder and isinstance(e, PermissionError):
        return f"这个文件夹不能写入：{folder}。请换一个位置，例如 D 盘或桌面"
    if isinstance(e, FileNotFoundError):
        return f"找不到：{name}。" + ("它可能被移动、改名或删除了" if window else "请检查清单里的文件名")
    if isinstance(e, PermissionError):
        return f"没有权限读写：{name}。如果它正在别的软件里打开，请先关掉"
    if isinstance(e, MemoryError) or "Insufficient memory" in str(e) or "Unable to allocate" in str(e):
        return "内存不够。请关掉别的软件，或把照片裁小一些再试"
    if isinstance(e, (UnidentifiedImageError, TiffFileError)):
        return "这个文件不是有效的图片，可能已损坏、没拷贝完，或扩展名和实际格式不符"
    if kind in ("ValueError", "LatticeNotFound") and any("\u4e00" <= c <= "\u9fff" for c in str(e)):
        return str(e)
    if isinstance(e, OSError) and (e.errno == 28 or "requested and" in str(e)):          # 后一种是 NumPy 写文件写不下
        return "磁盘空间不够，请清理后再试"
    if isinstance(e, OSError) and e.errno:
        return f"文件读写出错：{e.filename or ''}（{e.strerror}）"
    if isinstance(e, (OSError, SyntaxError)) or "decode" in str(e) or "decompress" in str(e):
        return "图片读不出来，可能已损坏或没有拷贝完，请重新复制一份"
    return "程序内部出错，请把" + ("“出错记录.txt”" if window else "这个文件夹里的“失败原因.txt”") + "发给开发者"


def _one(args):
    """子进程：只处理一张图，这样峰值内存互不影响，一张出错也不影响其他。"""
    row = json.loads(args.row)
    try:
        from .job import run
        run(Path(args.input) / row["文件"], args.output, row, args.input)
    except Exception as e:
        said = explain(e)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "失败原因.txt").write_text(f"{said}\n\n{traceback.format_exc()}", encoding="utf-8")
        print(said, file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="seamless", description="把材质照片处理成无缝贴图（第 0 步验证版）")
    ap.add_argument("input", help="放照片的文件夹")
    ap.add_argument("-o", "--output", default="输出", help="结果文件夹")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="同时处理几张；测性能时用 1")
    ap.add_argument("--only", default="", help="只处理文件名里含有这些字的图")
    ap.add_argument("--row", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    if args.row:
        return _one(args)
    folder, out = Path(args.input), Path(args.output)
    if not folder.is_dir():
        print(f"找不到文件夹：{folder}")
        return 2
    try:
        rows, notes = read_list(folder)
    except ValueError as e:
        print(e)
        return 2
    print(*notes, sep="\n")
    rows = [r for r in rows if args.only in r["文件"]]
    if not rows:
        print(f"{folder} 里没有 PNG、TIFF 或 JPEG 图片")
        return 2
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "写入测试.tmp").write_bytes(b"")
        (out / "写入测试.tmp").unlink()
    except OSError:
        print(f"结果文件夹写不进去：{out.resolve()}。请换一个位置，例如把整个工具放到 D 盘")
        return 2
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

    def work(item):
        try:
            return attempt(item)
        except Exception as e:                           # 一张图出任何意外，都不能让整批停下
            print(f"[{item[0] + 1}/{len(rows)}] {item[1]['文件']}  没有做成：{explain(e)}", flush=True)
            return False

    def attempt(item):
        i, row = item
        target = out / row["样本编号"]
        (target / "失败原因.txt").unlink(missing_ok=True)
        t = time.time()
        p = subprocess.run([sys.executable, "-m", "seamless", str(folder), "-o", str(target),
                            "--row", json.dumps(row, ensure_ascii=False)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        last = (p.stderr.strip().splitlines() or ["程序中途被系统关掉了，多半是内存不够。请关掉别的软件，或一次少处理几张"])[-1]
        if p.returncode and not (target / "失败原因.txt").exists():
            target.mkdir(parents=True, exist_ok=True)
            (target / "失败原因.txt").write_text(f"{last}\n\n{p.stderr}", encoding="utf-8")
        state = "完成" if p.returncode == 0 else f"没有做成：{last}"
        print(f"[{i + 1}/{len(rows)}] {row['文件']}  {state}（{time.time() - t:.0f} 秒）", flush=True)
        return p.returncode == 0

    with ThreadPoolExecutor(max(1, args.jobs)) as ex:
        done = list(ex.map(work, enumerate(rows)))
    from .report import write_records, write_report
    write_report(out, rows)
    write_records(out, rows, COLUMNS)
    print(f"\n成功 {sum(done)} 张，没有做成 {len(done) - sum(done)} 张。")
    print(f"打开这个文件看结果：{(out / '报告.html').resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
