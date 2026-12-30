"""界面的后台计算进程：python -m seamless.worker 任务.json

单独开一个进程算，界面不会卡；取消时直接结束这个进程，原图和已有的结果都不受影响。
进度逐行写到标准输出，每行一个 JSON。结果写进任务指定的文件夹，由界面读取。
"""
import json
import sys
import traceback
from pathlib import Path

# 每一步开始时，总进度大约走到哪里
AT = {"读取": 0.02, "光照校正": 0.12, "推荐区域": 0.14, "周期检测": 0.22, "变形测量": 0.30, "选区": 0.38, "重采样": 0.50,
      "保护区域": 0.70, "接缝": 0.74, "检查": 0.86, "整理结果": 0.94}
SAY = {"读取": "读取照片", "光照校正": "调匀光线", "推荐区域": "找均匀的区域", "周期检测": "找重复规律", "变形测量": "测量变形",
       "选区": "挑选位置", "重采样": "拉直取样", "保护区域": "标出孔和砖缝", "接缝": "拼接缝", "检查": "检查结果", "整理结果": "整理结果"}


def tell(**what):
    print(json.dumps(what, ensure_ascii=False), flush=True)


def work(job):
    import numpy as np
    from . import color, imageio, job as jobs, metrics, preview, project, seam
    from .perf import Timer, peak_memory_bytes
    from .pipeline import process

    reached = [0.0]

    def on_step(name):
        reached[0] = max(reached[0], AT.get(name, 0.0))
        tell(步骤=SAY.get(name, name), 进度=reached[0])
    out, path = Path(job["结果文件夹"]), Path(job["照片"])
    timer = Timer(on_step)
    row = job["设置"]
    opt, flat_path = jobs.options_from_row(row, path.parent)
    with timer.step("读取"):
        photo = imageio.load(path)
        if job.get("照片校验值", photo.sha256) != photo.sha256:
            raise ValueError("这张照片打开以后又被改过。请重新打开它，再开始处理")
        flat = imageio.load(flat_path).rgb if flat_path else None
    res = process(photo.rgb, opt, flat, timer)
    record = jobs.make_record(photo, opt, res, f"{path.stem}_无缝.png")
    photo.rgb = None                                         # 原图用完了，先把内存还回去
    with timer.step("整理结果"):
        tile = color.encode(res.tile, 16)
        np.save(out / "贴图.npy", tile)
        np.save(out / "处理前.npy", np.round(preview.display(res.before) * 255).astype(np.uint8))
        np.save(out / "接缝.npy", np.packbits(seam.seam_lines(res.source), axis=1))
        imageio.save_preview(out / "明暗.png", preview.heat(metrics.low_frequency_map(res.tile)[0]))
        np.savez(out / "数据.npz", **project.pack(res.recipe, res.protect))
        sha = project.tile_sha(tile)
    record["性能"] = {"各步耗时秒": {k: round(v, 2) for k, v in timer.steps.items()},
                    "自动处理总耗时秒": round(timer.total, 2), "峰值内存GiB": round(peak_memory_bytes() / 2 ** 30, 2)}
    result = {"记录": record, "贴图校验值": sha, "选区轮廓": np.round(res.polygon, 2).tolist(),
              "推荐区域": res.info.get("推荐区域", {}).get("左上右下像素")}
    (out / "结果.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    tell(进度=1.0, 完成=True)


def main(argv):
    for s in (sys.stdout, sys.stderr):
        if s is not None and hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    try:
        work(json.loads(Path(argv[0]).read_text(encoding="utf-8")))
    except Exception as e:
        from .__main__ import explain
        tell(出错=explain(e, True), 细节=traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
