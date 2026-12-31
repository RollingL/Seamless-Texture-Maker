# Seamless-Texture-Maker：离线无缝贴图工具

把材质照片做成能无缝平铺的颜色贴图，给 VRED 等软件使用。全部在本机计算，不联网，没有使用统计。

第 1 步已经完成（现在是 0.3.0 版，改进了皮革自动选区，加入了内饰膜片）：带界面，能单张处理照片，可以画区域、四角摆正、标定尺寸、预览平铺、保存工程、导出贴图。查过什么、盲测结果和已知的不足见 `第1步验证记录.md`；自动选区的改进和内饰膜片纹理的测试见 `皮革选区和膜片验证记录.md`。
批量处理的界面、多张贴图同步（法线、粗糙度）和安装程序还没有做。

## 运行

```bash
pip install numpy scipy opencv-python-headless tifffile pillow imagecodecs PySide6_Essentials
python -m gui                                   # 界面
python -m seamless 照片文件夹 -o 结果文件夹 -j 2     # 命令行批量处理
```

照片文件夹里可以放 `样张清单.csv`，列名见 `tools/windows/使用说明.txt`。

## 三条路线

| 路线 | 适用 | 做法 |
| --- | --- | --- |
| 规则 | 织物、碳纤维、冲孔板、金属编织、规则的几何纹 | 找出重复向量，拉直变形，取整数个重复，再找看不见的接缝；花纹对齐以后，细节在窄处换、明暗在宽处慢慢换 |
| 混合 | 打孔皮革、砖墙 | 同上；接缝绕开孔，或者沿着砖缝走 |
| 随机 | 皮革、麂皮、石材、木纹、拉丝、磨砂、闪粉 | 在“接起来像不像”和“够不够大”之间权衡，挑一块最合适的区域，再找接缝；有方向的纹路会先摆正；木纹会让两边的纹路逐条对上，一条条错开着接 |

不填路线时由程序自动判断。

## 目录

- `seamless/`：程序。`pipeline.py` 是主流程，`lattice.py` 测重复规律和变形，`align.py` 做接缝处对齐，`seam.py` 找接缝，`lighting.py` 匀光
  `region.py` 推荐区域，`icc.py` 换算颜色配置，`project.py` 存取工程文件，`worker.py` 是界面调用的后台计算进程
- `gui/`：界面。`window.py` 主窗口，`views.py` 照片和平铺预览，`panel.py` 右侧设置，`tasks.py` 后台任务，`flow.py` 会换行的按钮栏
- `tests/`：`python -m pytest -q -n 4`；测试时会禁止一切网络连接
- `tools/`：半真实样张、第一轮清单、Windows 打包、VRED 检查包、结果网页
- `samples/`：样张来源核对表（`sources*.csv` 里有授权和出处）和处理清单。图片本身没有放进仓库
- `results/`：结果。仓库里只有评分表和报告文字，贴图没有放进来。`第一轮`、`盲测` 是自动处理的原始结果；`盲测2_评分.csv` 是第 1 步新旧两版的盲评；`盲测3_评分.csv` 是改进选区、加入膜片之后的盲评；`调整后`、`盲测调整后`（以及带 2 的）是只改区域和参数后的结果；`预评.csv` 是预评等级
- `交付/`：VRED 尺寸检查包、Windows 试用版。只在本机，不在仓库里

这是公开仓库：不要把涉密的材质照片、结果图或工程文件放进来。`.gitignore` 已经挡住了图片、`.seamless` 工程文件和 `工程/` 文件夹。

## 打包

`tools/build_windows.py 下载目录 输出目录`。下载目录里放 `python-3.13.x-embed-amd64.zip`，和 `wheels/` 里各个 `win_amd64` 的 whl：
numpy、scipy、opencv-python-headless、tifffile、pillow、imagecodecs、PySide6_Essentials 6.12.1、shiboken6 6.12.1。
界面用的 Qt 按 LGPL v3 使用，许可全文在 `tools/windows/许可/`。公开发布安装包时，要同时提供 Qt 的源码包。
只在 Linux 的 Wine 里试跑过，还没有在真的 Windows 上验证。
