# 基于视频点追踪与俯视投影的车辆测速和短时轨迹预测

这是我们的计算机图形学大作业。我们想在天桥上拍一段车流，选中一辆车，看看它在路面上开了多快，半秒后会到哪里。答辩时，左边放原片，右边放带比例尺的俯视图。先画出预测点，等车开过去，再看两者差了几米。

**第一次接手，建议先读 [从天桥上看一辆车](docs/how-it-works.md)。** 文中用同一辆车解释 YOLO 怎么找车、点追踪器怎么跟车、相机一晃会发生什么，以及卡尔曼滤波能帮上什么忙。

答辩时可以直接打开 `outputs/aoshanwei_motion16/showcase.html`。在同一段实拍里切换 16 组算法、核对单车预测、导出结果，操作和生成命令见[第 13 步](#13-一边看原片一边比较-16-组预测)。

想直接看整段车流，可以用 [第 7 步的多车模式](#7-自动追踪整段视频里的多辆车)。`multi` 用 YOLOX 自动找车，给每段轨迹分配编号，同时保留手动选车的入口。`calibrate` 标定路面，`track` 手动框选一辆车，`analyze` 用保存的轨迹估速和预测，`replay` 把原片和结果做成可以逐帧查看的网页。匀速、匀加速两种模型都可以配合卡尔曼滤波使用。在天桥上拍的片段已跑通光流、稳像、俯视投影和短时预测。路面尺寸仍待实测，实拍结果里的 km/h 只供演示。`track` 和 `multi` 都支持 `--tracker lk`、`--tracker cotracker3`、`--tracker cotracker3-long` 和 `--tracker tapnext`。四个追踪器的实拍对照见[第 11 步](#11-对比-cotracker3-长时版和原版)，用已有轨迹比较匀速、匀加速和卡尔曼滤波见[第 12 步](#12-用已有轨迹比较-16-组运动估计)。

[快速开始](#快速开始) · [两个人怎么分工](#两个人怎么分工) · [当前架构](#当前架构) · [实拍操作](#实拍操作) · [数据格式](#数据格式) · [跨电脑交接](#跨电脑交接) · [模型接入指南](#模型接入指南) · [图形与运动部分怎么做](#图形与运动部分怎么做) · [联调与实验](#联调与实验) · [常见问题](#常见问题)

## 快速开始

### 先分析仓库里的合成轨迹

使用 Python 3.11 或更高版本，建议先用 3.12。打开项目根目录，确认能看到 [pyproject.toml](pyproject.toml)。以下命令使用 Windows PowerShell，直接调用虚拟环境里的解释器，无需激活环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m track_prediction analyze --scene examples/scene.json --tracks examples/tracks.csv --limit 50 --out outputs/demo
```

macOS 和 Linux 建环境时可用 `python3`，后续把 `.\.venv\Scripts\python.exe` 换为 `./.venv/bin/python`。基础安装只依赖 NumPy。已有 NumPy 的环境也可在项目根目录直接用 `python -m track_prediction` 加上面的 `analyze` 参数。安装项目后也可以使用 `track-prediction` 命令。

输入为 [合成场景](examples/scene.json) 和 [两车像素轨迹](examples/tracks.csv)。场景模拟 1280 × 720 画面中的 10 m × 60 m 平路，每辆车从 0 到 4 秒每隔 0.1 秒采样一次。**示例尺寸仅适用于这组合成数据。**

| 车辆 | 设计的路面轨迹，t 单位为秒 | 看结果时留意什么 |
| --- | --- | --- |
| A | `X = 2.5, Y = 10t` | 车辆远离相机时像素位移变小，稳定后的米制速度仍接近 36 km/h |
| B | `X = 7.5, Y = 16t − t²` | 理论瞬时速度从 57.6 降至 28.8 km/h。历史窗口估计会滞后，匀速外推容易偏远 |

先打开 `outputs/demo/states.csv` 看 A 车的速度，再在 `outputs/demo/forecasts.csv` 按车辆和预测时长比较 `error_m`。程序会在终端打印每个时长的平均终点偏差和可比较的样本数。`analyze` 读取已有轨迹，运行时不弹视频窗口。

### 换一种运动模型试试

B 车一直在减速。想看它刹车时预测点会不会冲到前面，可以对同一份轨迹再跑一遍。

```powershell
.\.venv\Scripts\python.exe -m track_prediction analyze --scene examples/scene.json --tracks examples/tracks.csv --limit 50 --model ca --kalman --out outputs/demo_ca_kalman
```

`--model cv` 假设速度不变，`--model ca` 假设加速度不变，减速也算在内。加上 `--kalman` 就用卡尔曼滤波估计运动状态。两个参数都省略时，程序沿用原来的匀速窗口拟合。带标定文件的 `track` 也能用这两个参数。

想把四种组合放在一起看，在仓库根目录运行下面两条命令。第一条跑[回归测试](tests/test_motion.py)，第二条跑[合成实验](examples/compare_synthetic.py)，只需要基础依赖。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.compare_synthetic
```

打开 `outputs/synthetic_comparison/summary.csv`。每一行对应一种方法、一辆车和一种输入条件。下面摘出几组结果，车速列是平均绝对误差，位置列是预测 1 秒后与理论位置的平均距离。数值越小越好。

| 方法 | B 车测速误差 km/h | B 车预测误差 m | 加噪 A 车测速误差 km/h | 加噪 B 车测速误差 km/h | 加噪 B 车预测误差 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 匀速 | 2.068 | 1.566 | 0.651 | 2.225 | 1.606 |
| 匀速 + 卡尔曼 | 2.542 | 1.719 | **0.562** | 2.446 | 1.704 |
| 匀加速 | **< 0.001** | **< 0.001** | 2.537 | 3.396 | 1.972 |
| 匀加速 + 卡尔曼 | 0.063 | 0.091 | 0.668 | **0.776** | **0.471** |

原始 B 车的运动恰好符合匀加速公式，几乎没有测量误差。给点的位置加一点抖动，单独拟合加速度就容易把抖动也算进去。这时滤波帮了大忙。换成匀速的 A 车，直接用匀速加滤波，车速反而估得更准。

还可以对照看 B 车的 `over_limit` 列。原始 B 车在 1.1 秒时已降到 49.68 km/h，匀速窗口仍在 1.1、1.2、1.3 秒标红。匀加速加滤波在这段里没有误报。加上 1 像素噪声后，同一组合在 4,120 次判断里有 74 次误报、37 次漏报。实拍时要留意阈值附近的波动。

- `source=csv` 用仓库里的原始轨迹。每车从 0.2 秒开始有 39 次测速，0.5、1、2 秒预测各有 34、29、19 个可验证的终点。四个子目录分别保存原始轨迹的逐帧结果。
- `source=30fps` 把两条轨迹的起点沿 Y 方向移到 5 米处，给抖动留出边界。每车按 30 帧/秒采样 4 秒，固定随机种子 2026，重复 40 次。横、纵像素误差独立，标准差取 0、0.5、1 像素。表中加噪列取 1 像素。每组从 0.6 秒开始统计，共 4,120 次测速。不同方法用同一批噪声。
- 汇总表按公式计算真值，演示阈值设为 50 km/h。误报和漏报按观测次数计。普通 `forecasts.csv` 用同一辆车后来观测到的位置作参照，即使开了滤波，也保留原始观测用于比较。

### 按需安装视频依赖

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[video]"
New-Item -ItemType Directory -Force data/bridge01
```

`track` 和 `calibrate` 使用 PyAV 解码并通过 OpenCV 窗口交互，需要可用的图形桌面。运行现有光流版本无需 GPU 或模型权重。只有接手深度模型的同学需要准备[模型环境](#模型接入指南)。

## 两个人怎么分工

还没拍到视频也能开工。A 负责拍摄、图形和运动分析，从[合成轨迹](#快速开始)开始。B 负责模型和视觉追踪，可以先看[模型接入指南](#模型接入指南)，用一段手边的短视频调试。

| 阶段 | A · 图形学与运动学 | B · 视觉感知与模型 |
| --- | --- | --- |
| 还没拍到原片 | 复跑四种组合，核对标定、速度和预测误差 | 配置 PyTorch，保留光流基线，分别在短视频上接通两个点追踪器 |
| 拿到第一段实拍 | 选参考帧、标定路面、检查镜头是否抖动，给出一辆车的起始框 | 复用相同起始框和特征点，分别导出光流、CoTracker3、TAPNext 的轨迹 |
| 单车结果可用后 | 检查是否需要稳像，用实拍轨迹比较滤波效果，完善俯视图 | 用 ByteTrack 和现有的两轮关联做对照，处理遮挡和 ID 变化，改进落地点定位 |
| 准备答辩 | 对比测速和预测误差，制作双视图回放、速度曲线，解释投影几何 | 对比追踪覆盖率、漂移、延迟、处理速度和显存，整理典型失败片段 |

第一次交接用现有的光流就够了。B 给出一辆车的 `tracks.csv`，A 用同一机位的 `scene.json` 在另一台电脑上运行 `analyze`。两人对一下这辆车在同一时刻的位置和速度，结果一致后再各自替换追踪器和预测器。

A 主要维护 `geometry.py`、`motion.py`、`preview.py`、`reports.py`。B 主要维护 `tracking.py`、`cotracker3.py`、`tapnext.py` 和车辆关联。两边都会用到 `cli.py`、`pipeline.py` 和 `video.py`。要改 CSV 字段时，先一起更新[数据格式](#数据格式)和示例。

## 当前架构

可以直接从原片估速，也可以读取已经保存的像素轨迹。两条路径共用 `Observation`、`MotionEstimator` 和 `write_reports()`。

```mermaid
flowchart TD
    V["视频原片"] --> F["PyAV 解码与时间戳"]
    F --> R["框选单车 · LK、CoTracker3 或 TAPNext · RANSAC"]
    F --> Y["YOLOX 检测 · 车辆关联与重连"]
    Y --> Q["分区稳像 · LK、CoTracker3 或 TAPNext 修正框底"]
    Q --> M
    R --> O["Observation · 原图落地点"]
    O --> C["tracks.csv"]
    C -->|analyze| U["可选稳像 · 对齐到标定帧"]
    U --> M["MotionEstimator"]
    U -->|开启稳像| L["tracks_aligned.csv 和 alignment.csv"]
    F --> P["点选路面参照点"]
    G["ground.json · 米制坐标"] --> P
    P --> S["scene.json · 点对与原图尺寸"]
    S --> H["Scene · 求解单应矩阵 H"]
    H --> M
    O -->|track 带标定| U
    M --> A["State · 位置、速度与可选加速度"]
    A --> B["匀速或匀加速外推"]
    A --> E["states.csv"]
    B --> T["对照后续观测 · forecasts.csv"]
    F --> D["视频预览"]
    O --> D
    H --> D
    B --> D
```

### 模块和调用关系

| 源文件 | 入口或类型 | 职责 |
| --- | --- | --- |
| [`__main__.py`](track_prediction/__main__.py) · [cli.py](track_prediction/cli.py) | `main`、`parser`、`run` | 解析五个子命令。视频依赖按需导入，CSV 分析可单独运行 |
| [pipeline.py](track_prediction/pipeline.py) | `calibrate`、`track` | 获取起始帧、创建所选追踪器、串联预览和估计、保存原始轨迹 |
| [trackers.py](track_prediction/trackers.py) | `load_tracker` | 选择追踪器和默认权重，运行 LK 时不加载 PyTorch |
| [cotracker3.py](track_prediction/cotracker3.py) | `CoTracker3`、`LongCoTracker3` | 两版都只看最近 8 帧，长时版在相邻窗口之间传递同一组点的位置和可见性 |
| [tapnext.py](track_prediction/tapnext.py) | `TAPNext`、`PointStream` | 逐帧更新各车的点集、可见性与递推状态 |
| [video.py](track_prediction/video.py) | `Frame`、`frames`、`select_vehicle`、`select_scene` | 解码为 BGR，保留视频时间。按窗口缩放比例把点击和框选换回原图像素 |
| [tracking.py](track_prediction/tracking.py) | `VehicleTracker`、`OpticalFlowTracker`、`LostTrack` | 每帧输出所选车辆的一条落地点观测。可靠点过少时终止本次追踪 |
| [yolox.py](track_prediction/yolox.py) · [association.py](track_prediction/association.py) | `YoloX`、`Associator` | 逐帧检测汽车、客车和卡车，用运动趋势和检测框重叠度做两轮匹配 |
| [multi.py](track_prediction/multi.py) · [traffic_view.py](track_prediction/traffic_view.py) | `run_multi`、`export_traffic` | 用车身点的运动修正落地点，按车辆估计速度，导出全片和交互回放 |
| [stabilization.py](track_prediction/stabilization.py) | `Stabilizer.register`、`align_tracks` | 将原图观测变换到参考帧，记录每帧的矩阵和匹配质量 |
| [geometry.py](track_prediction/geometry.py) | `Scene`、`homography`、`project` | 检查点对、用 NumPy 求单应矩阵，判断像素点是否在标定凸包内 |
| [motion.py](track_prediction/motion.py) | `Observation`、`MotionEstimator.update`、`State.predict` | 按车辆 ID 保存近期观测，分段、估速、匀速或匀加速外推 |
| [kalman.py](track_prediction/kalman.py) | `RoadKalman`、`measurement_covariance` | 用像素位置估计路面测量误差，按实际帧间隔更新滤波状态 |
| [preview.py](track_prediction/preview.py) | `Preview.render`、`_road_view`、`PreviewWriter` | 原图叠加、俯视图反向采样、比例尺、历史轨迹、预测点和速度提示 |
| [replay.py](track_prediction/replay.py) · [player](track_prediction/player/) | `export_replay` | 按时间戳匹配视频帧与预测结果，把双视图、速度曲线和误差放大图打包成离线网页 |
| [reports.py](track_prediction/reports.py) | `save_tracks`、`read_tracks`、`write_reports` | 读写像素轨迹，按车辆和连续段匹配未来观测，输出状态和预测表 |

**处理多辆车时要留意 ID。** `analyze` 可以处理交错排列的多个车辆 ID。`multi` 自动分配编号，`track` 每次只手选一辆车，默认 ID 为 `"1"`。将两段手选结果直接拼接会造成 ID 冲突。

### 从像素到速度

1. **追踪车身，估计地面位置。** 首帧选框的底边中心作为初始落地点。光流模块在框内去掉一圈边缘后选取最多 120 个角点，用金字塔 Lucas–Kanade 光流寻找下一帧的位置。RANSAC 按 3 像素重投影阈值拟合平移、旋转和统一缩放，再用该变换更新落地点。有效点或内点不足 5 个时停止。遮挡、背景混入和视角变化都可能造成漂移。
2. **求解路面单应矩阵。** 标定点在图像和路面各自归一化后，用直接线性变换法（DLT）构建方程组，通过奇异值分解取解，再反归一化。设 `[a,b,w]ᵀ = H [u,v,1]ᵀ`，路面位置为 `(a/w,b/w)`，单位为米。只对图像标定点凸包内的观测计算速度。车顶和车窗偏离路面，会带来系统误差。
3. **绘制俯视图。** 设 `C` 把米制平面映射到画布，横纵方向使用相同的像素每米比例，Y 轴在画面中向上。为每个画布像素预计算 `(C H)⁻¹` 对应的原图位置，用 `cv2.remap` 双线性采样。立体车身在俯视图里可能拉伸，测量依据是落地点。
4. **用过去的观测估速。** 默认用最近 0.6 秒的位置拟合直线。匀加速模式拟合二次曲线，取曲线在当前时刻的斜率作为速度。开启滤波时，按帧更新每辆车的状态。四种方法都要求最近 0.6 秒内至少有 3 次观测、跨度达到 0.2 秒才输出速度。`speed_kmh = 3.6 × √(vx² + vy²)`。间隔超过 0.35 秒或观测越出凸包后重新分段。重新进入时需要重新积累历史。
5. **先预测，再比较。** `State.predict(h)` 从当前估计位置出发，匀速时加上 `v × h`，匀加速时再加上 `a × h² / 2`。报告阶段才查找同车同段的后续位置，目标时刻落在两次观测之间时线性插值。没有后续参照时保留预测，误差留空。程序不跨段补点。

## 实拍操作

### 1. 在桥上先拍一段短片

- 找一段坡度变化小、标线清楚的直路，从高处沿车道斜向下拍。把近处和远处两侧的标线端点都留在画面里，尽量让车身下沿完整可见。
- 优先用三脚架，手持时把前臂靠稳，保持构图和焦距不变。有轻微手抖可以加 `--stabilize`。如果大幅改变构图，分段重新标定。
- 白天先试 4K 30p 或 1080p 60p，快门可从 1/500 秒试起。回放时暂停一帧，看快车轮廓有没有拖影，白线端点是否漂移。
- 先录 15 秒。数一数同一辆车在清晰路段内能看见多久，争取 4～6 秒。以 50 km/h 行驶的车，4 秒就会走约 56 米。只有很短的轨迹时，先做 0.5 秒预测。
- 同一机位建议录三段，每段 60～90 秒。第一段挑车距大的直行车流，第二段留些遮挡和超车，第三段尽量拍到自然减速或变道。保留正常速度的原片和拍摄参数。

记录路段、方向和可核实的距离来源。优先使用带尺寸的道路图纸或能从安全位置量到的地面参照。先拍下清楚的标线也有用，暂时拿不到尺寸就先做到第 2 步。

### 2. 选一辆车，先保存像素轨迹

把原片放到 `data/bridge01/road.mp4`。以下命令假设第 5 秒有一辆完整可见的车，实际用时按视频调整。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video data/bridge01/road.mp4 --start 5 --duration 12 --out outputs/car01
```

1. 在弹出的画面中拖框。左右边缘贴着车身，底边尽量靠近轮胎接地处，少框进路面或车影。
2. 按 Enter 确认，选框时按 C 可取消。预览中看圆点有没有从车底滑到路面或旁车上。按 Esc 可提前结束。
3. 打开 `outputs/car01/tracks.csv`。中途丢失目标时程序保存已有观测。如果一开始就没找到足够的特征点，换一帧再选。

这一步省略了 `--scene`，只保存原图像素位置。`--start` 默认为 0 秒，`--duration` 默认为 15 秒。预览按机器处理速度刷新，计算时间来自原片。

### 3. 给这个机位做一次标定

在 `data/bridge01/ground.json` 里按准备点击的顺序写下各点的实际路面坐标，单位为米。可以沿道路横向取 X、沿行车方向取 Y。至少选 4 个共面点，刚好 4 点时任意 3 点不能共线。尽量用 6～8 个分布在远近两侧的角点，再留一段已知距离单独检查。

下面是 [合成场景的四个点](examples/ground.json) 和点击顺序。实拍时换成自己的坐标，路上四个点也可以不构成矩形。

```text
             远端
    D (0,60) ───── C (10,60)
       │              │
       │     ↑ Y      │
       │     └→ X     │
    A (0,0)  ───── B (10,0)
             近端

    点击顺序 A → B → C → D
```

```json
[[0, 0], [10, 0], [10, 60], [0, 60]]
```

```powershell
.\.venv\Scripts\python.exe -m track_prediction calibrate --video data/bridge01/road.mp4 --start 2 --ground data/bridge01/ground.json --out data/bridge01/scene.json
```

选择标线少被遮挡的时刻。按提示逐点左键点击，U 或退格撤销，全部选完后按 Enter 保存，Esc 取消。窗口缩放由程序换算回原图。换了机位、焦距、裁切或分辨率后，另存一套标定。分辨率相同也可能是不同机位，程序只能自动发现尺寸不符。

### 4. 复用轨迹，或者带标定看双视图

已有第 2 步的轨迹，可以直接算速度和误差。

```powershell
.\.venv\Scripts\python.exe -m track_prediction analyze --tracks outputs/car01/tracks.csv --scene data/bridge01/scene.json --horizons 0.5 1 2 --limit 50 --out outputs/car01
```

想边跟车边看双视图，可以给 `track` 加上标定文件，再框选一次车。已有带标定的追踪结果时，可以直接跳到第 6 步导出交互回放。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video data/bridge01/road.mp4 --scene data/bridge01/scene.json --start 5 --duration 12 --horizons 0.5 1 2 --limit 50 --out outputs/preview01
```

左图黄线圈出标定范围，右图绿线是走过的路，蓝点是从当前位置外推的轨迹。预览只画 `--horizons` 的第一项，CSV 会记录所有时长。`--limit 50` 把演示阈值设为 50 km/h，车速超过阈值且超出数值容差时才标红。省略 `--limit` 就不判断超速。

### 5. 手持视频怎样开启稳像

先按第 3 步选好标定帧，尽量选在要追的车辆出现之前，画面里多留一些静止物。标定和追车可以从不同时间开始。下面的第一条命令会让你框车，预览窗口关闭后，输出目录里会有一段无声的 `preview.mp4`。左侧保留原片视角，右侧显示对齐后的俯视图。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video data/bridge01/road.mp4 --scene data/bridge01/scene.json --start 5 --duration 8 --stabilize --save-preview --out outputs/stable
.\.venv\Scripts\python.exe -m track_prediction analyze --tracks outputs/stable/tracks_aligned.csv --scene data/bridge01/scene.json --model ca --kalman --out outputs/stable_ca
```

复跑同一辆车时可以加 `--box X Y W H --no-preview`，按追踪首帧原始分辨率填写左上角、宽和高。这个组合不弹窗，也可以和 `--save-preview` 一起用。

如果同伴交来的文件只有原始像素轨迹，给 `analyze` 提供同一份原片和 `--stabilize` 即可。程序按时间戳匹配原片，允许 1 毫秒的舍入误差，同帧多辆车共用一个变换。已经对齐的 CSV 直接分析，别再开稳像。

```powershell
.\.venv\Scripts\python.exe -m track_prediction analyze --video data/bridge01/road.mp4 --tracks outputs/car01/tracks.csv --scene data/bridge01/scene.json --stabilize --out outputs/replay
```

默认在全图找背景角点。车流密集时建议增加 `--regions data/bridge01/regions.json`。下面的坐标仅示范格式，按标定参考帧修改。矩形按左、上、右、下排列，不含右边和下边。把分散在两侧的静止区域放进 `background`，把另几处静止标记放进 `check`。检查点不参与拟合。

```json
{
  "background": [[30, 100, 250, 600], [940, 140, 1240, 620]],
  "check": [[400, 430, 530, 540]]
}
```

- `tracks.csv` 保留原像素坐标。`track` 和开启稳像的 `analyze` 都会输出 `tracks_aligned.csv` 和 `alignment.csv`。前一份与原轨迹格式相同，坐标属于标定参考帧。后一份记录原片时刻、参考时刻、状态、匹配与内点数、内点残差、检查点数量和对齐前后的中位偏差，以及按行排列的 3 × 3 矩阵。
- `status` 为 `ok` 的帧才使用。若一直出现 `few_matches` 或 `weak_consensus`，先检查背景纹理、画面重合度和车辆遮挡。`bad_check` 表示至少有 8 个检查点，校正后的中位偏差仍超过 3 像素。检查区域缺失或有效点不足时，不能据此验证稳像效果。
- 丢失的帧不补写位置，后续按有效观测的时间间隔分段。一个参考帧适合处理小幅移动，摇镜、变焦或场景切换后应另选参考帧。每帧独立对齐到同一张参考图，避免逐帧累积漂移。

### 6. 逐帧对照预测和观测

第一次跟车时，在带 `--scene` 的 `track` 命令后加上 `--save-replay`，追踪结束后双击输出目录里的 `replay.html` 就能看。想再留一份无声 MP4，可以同时用 `--save-preview`。

如果已经跑完第 5 步，直接用下面这条命令就行，无需再框车。导出时需要原片、标定文件，以及同一次追踪生成的 `tracks.csv`、`states.csv` 和 `forecasts.csv`。开了稳像还要保留 `alignment.csv`。

```powershell
.\.venv\Scripts\python.exe -m track_prediction replay --video data/bridge01/road.mp4 --scene data/bridge01/scene.json --runs outputs/stable --labels 深色车 --out outputs/replay.html
```

想在同一页切换车辆，就给每辆车单独建一个输出目录，使用同一份原片和标定。把上面的参数改成 `--runs outputs/dark outputs/white --labels 深色车 白色车`。省略 `--labels` 时，按钮上显示目录名。

打开页面时，播放器会停在一个能核对预测的画面上。按 **Home** 回到片段开头，**空格** 或点击画面播放和暂停，**← / →** 各退进一帧，**End** 跳到末帧。点击或拖动速度曲线可以直接定位。横轴从片段开头算起，画面左上角显示原片时间。车速还算不出来时，曲线会留空。

例如在原片 37.200 秒时预测半秒后的位置，等到 37.700 秒才画出误差线。曲线上的橙色虚线标出做预测的时刻，深色竖线指向当前帧。俯视图上，橙色菱形是预测点，绿色圆点是目标时刻的观测点，两点之间的红线表示位置偏差。偏差很小时看右侧放大图，注意每格代表的距离会随偏差变化。

目标时刻落在两帧之间时，页面在下一次有效观测到达后显示同一连续轨迹内的插值结果，并标出“插值”。片段太短或追踪中断导致缺少对照时，偏差显示为横杠。这里的参照来自后续追踪，不能用来验证绝对车速。

网页内嵌了片段画面，可以离线打开。片段越长，文件和内存占用越大，建议一次选几秒。分享文件前留意画面里的车牌和行人。

### 7. 自动追踪整段视频里的多辆车

要看整段车流，用 `multi`。它从原片第一帧一直处理到结尾，不用手动选车。单车实验仍可以用第 6 步的回放。

安装好 `.[video]` 后，把 [OpenCV Zoo 的 YOLOX 模型](https://huggingface.co/opencv/object_detection_yolox/blob/main/object_detection_yolox_2022nov.onnx) 放进 `weights`。在 Windows 上可用下面几行下载并核对文件。只需下载一次，运行时在本机用 OpenCV DNN 做推理。

```powershell
New-Item -ItemType Directory -Force weights | Out-Null
$model = 'weights/object_detection_yolox_2022nov.onnx'
Invoke-WebRequest -Uri 'https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx' -OutFile $model
if ((Get-FileHash -LiteralPath $model).Hash -ne 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063') { throw '请核对模型文件' }
```

准备好带 `reference_s` 的标定文件和第 5 步的背景区域。若没有单独画背景区域，去掉 `--regions`。每段视频使用独立的输出目录。

```powershell
.\.venv\Scripts\python.exe -m track_prediction multi --video data/bridge01/road.mp4 --scene data/bridge01/scene.json --regions data/bridge01/regions.json --out outputs/bridge01_full
```

处理结束后打开输出目录里的 **index.html**。点击“多车同框”会跳到同时有最多速度读数的第一帧。点选车框或俯视图里的落地点就能锁定编号，点“聚焦此车”放大速度曲线。想看下一辆车，可以从右上角的下拉框选编号，也可以切回“自动跟随”。空格暂停，左右方向键逐帧查看。下方进度条始终对应完整原片。

- **浅蓝框**只有追踪编号。车辆太远、车身贴着画面边缘、稳像失败或暂时缺少可靠落地点时，先不测速。
- **绿色框**表示车辆落地点在原标定区。框内的数字以 km/h 为单位。轨迹刚出现时，需要先积累约 0.2 秒的有效观测。
- **橙色框**在第 8 步的双标定模式下表示右侧主路。复现旧版外推实验时，改用 `--extra-zone 7.8 1 20.5 31.6`，此时橙色代表假设两条路共面的外推区。外推和独立标定只能选一种。
- 俯视图实线是近 1.2 秒的轨迹，白色虚线从当前时刻向前预测，时长取 `--horizons` 的第一项。页面右侧可以切换此前做出的不同时间跨度的预测，等到目标时刻再与后续观测对照。两处的预测起点不同。

同一份视频想换运动模型时，在原命令后加 `--reuse --model ca --kalman` 就能跳过检测和稳像。程序会核对原片信息、标定和背景区域。复用时会更新该目录下的报告和回放，要保留旧结果可以先复制目录。换视频或换检测权重时，请换一个输出目录，去掉 `--reuse`。

| 输出 | 怎么看 |
| --- | --- |
| `traffic.mp4`、`preview.jpg` | 无声全片和多车同框预览，MP4 可单独播放 |
| `index.html` | 内嵌视频与逐帧观测的离线回放，可单独打开。含实拍画面，分享前留意车牌和行人 |
| `detections.csv`、`alignment.csv`、`source.json` | 逐帧检测框、稳像矩阵和用于核对缓存的原片信息 |
| `boxes.csv`、`tracks.csv` | 分配编号后的框、置信度、落地点及区域，另存一份兼容旧接口的原图像素轨迹 |
| `tracks_aligned.csv`、`states.csv`、`forecasts.csv` | 通过区域和质量检查的参考帧坐标、运动状态与预测对照 |
| `summary.csv` | 按编号和区域汇总速度及各时长的有效对照数、平均位置偏差。统计行驶车辆时应单独排除停放车辆 |

每个编号代表一段轨迹。遮挡、漏检、重新入画都可能让同一辆车获得新编号。直接数编号会把重复轨迹和停车位里的车都算进去。

### 8. 分别标定两条路，再看遮挡前后的编号

鳌山卫站的第三段原片里，左侧道路在 35.30 秒看得清楚，右侧主路在 20.50 秒能看到较长的实线和前后两对虚线。两边各选自己的参考帧，独立求稳像变换和路面投影。回放里两个俯视窗口的刻度相同，原点各自独立。不能用两个窗口之间的距离来计算车辆间距。

在项目根目录执行下面的命令。把 `$video` 设为第三段原片的实际路径。机位测点、原片、标定和实验结果都放在本机，换电脑时需要一起拷贝 `data/aoshanwei`。

```powershell
$video = 'data/aoshanwei/83092374771070942619c4e17e3d97ce.mp4'
.\.venv\Scripts\python.exe -m examples.lane_calibration --video $video --measurements data/aoshanwei/main/measurements.json --out data/aoshanwei/main
.\.venv\Scripts\python.exe -m track_prediction multi --video $video --scene data/aoshanwei/scene.json --regions data/aoshanwei/regions.json --main-scene data/aoshanwei/main/scene.json --main-regions data/aoshanwei/main/regions.json --out outputs/aoshanwei_dual
```

**怎样检查主路标定**

打开 `data/aoshanwei/main/reference.jpg`，黄色线段是近处两条分道虚线，粉色线段是左右边线，绿色线段留作检查。[标定工具](examples/lane_calibration.py)用四条纵向线估计消失点，再根据近处虚线的四个端点求单应矩阵。这个办法适用于直线、近似平坦且虚线端点横向对齐的路段。换机位时需重选测点。

- `measurements.json` 的 `control_px` 和 `check_px` 都按左远、左近、右远、右近排列。`edge_px` 记录两条边线的端点。`bounds_m` 只限定测速范围，超出原片边缘的部分会被裁掉。
- 主路暂取实段长 `dash_m = 6` 米、相邻分道线中心距 `lane_m = 3.75` 米。左侧试标定中的 6 米指一段实线加空隙的完整周期。两处取值都没有经过实测。
- 用 `check.json` 查看远处另一对虚线的长度和间距。留出检查可以暴露透视偏差。即使近远处完全一致，整体比例仍需用已知尺寸的参照物确认。
- 主路有单独的 `alignment_main.csv` 和 `tracks_main_aligned.csv`。按 `states.csv` 和 `forecasts.csv` 的 `zone` 区分 `calibrated`（左侧）和 `main`（右侧）。某一侧对齐失败时，另一侧仍可测速。跨区域时会重新积累运动状态。

**怎样检查短时遮挡**

在 `index.html` 里点“查看重连”，回放会锁定编号，从失联前半秒开始播放。再点一次看下一处。可以用 0.25 倍速看车经过立杆的过程。重连用到了遮挡后的画面，适用于离线回放。程序把候选框对齐到固定视角，在间隔不超过 0.7 秒时，比较前后两段的运动方向、尺寸和中间时刻的预期位置，双方都能明确选中对方才合并。没有检测的帧不补车框。速度拟合使用当时及之前的有效位置，观测间隔超过 0.35 秒会另起一段。

`association.csv` 里 `join` 记录重连前后的编号和时刻，`weak_static` 记录被筛掉的小型、低置信度、长期停在固定背景上的候选框。该筛选仍可能漏掉远处的停放车辆。加 `--no-reconnect` 可以关闭这两步进行对照。回放框采用五帧局部线性拟合，`boxes.csv` 和测速观测都保留未做显示平滑的数值。

**怎样比较两版结果**

```powershell
.\.venv\Scripts\python.exe -m examples.compare_traffic outputs/aoshanwei_full outputs/aoshanwei_dual
```

[比较脚本](examples/compare_traffic.py)先确认两版的检测记录一致，再按重连后的编号和原片时刻配对，将右侧主路的半秒位置偏差写入 `paired.csv`。不同测量范围会改变有效样本数，比较时应同时报告各版样本数与配对数。误差的参照来自各版自己的后续观测，不能直接据此判断绝对车速精度。

### 9. 用同一段车流比较 LK 和 CoTracker3

第 8 步跑过一次就能复用 `outputs/aoshanwei_dual` 里的检测和稳像。先按 [B1](#模型接入指南) 装好推理包、下载离线权重。以下命令沿用第 8 步的 `$video`，原片仍在原位置。新开 PowerShell 后要先设置这个变量。

```powershell
$common = @(
    '--video', $video,
    '--scene', 'data/aoshanwei/scene.json', '--regions', 'data/aoshanwei/regions.json',
    '--main-scene', 'data/aoshanwei/main/scene.json', '--main-regions', 'data/aoshanwei/main/regions.json',
    '--reuse-from', 'outputs/aoshanwei_dual'
)
.\.venv\Scripts\python.exe -m track_prediction multi @common --tracker lk --out outputs/aoshanwei_lk
.\.venv\Scripts\python.exe -m track_prediction multi @common --tracker cotracker3 --device cuda --out outputs/aoshanwei_cotracker3
.\.venv\Scripts\python.exe -m examples.compare_trackers --lk outputs/aoshanwei_lk --co outputs/aoshanwei_cotracker3 --exclude-id 1 --out outputs/aoshanwei_compare
```

打开 `outputs/aoshanwei_compare/index.html`，可以看两条速度曲线和分路段的预测偏差。页首链接能分别进入两份完整回放。移动文件时保留这三个目录的相对位置。第 36.47 秒同屏有四个速度读数，适合暂停观察。1 号是路边的红色停放车，回放里保留了它。单独统计行驶车辆时排除它，换片后要重新确认编号。

- `--reuse-from` 只读旧目录的检测和稳像，重新计算轨迹、速度和预测。换了原片、标定或稳像区域时，先去掉这个参数重跑检测。若要改用其他检测权重，也请重新检测。旧版的 `boxes.csv` 缺少共同参照列，基线也要用新代码跑一遍。
- 两次运行共用 YOLOX 框、关联和重连、车身角点选择、RANSAC、框底修正、道路标定和匀速模型。标定区外的车只显示框和编号。只有连续有效的车框才会调用点追踪，某帧有多辆车时，CoTracker3 一次接收所有查询点。相同编号来自共用的关联算法，这组实验不能验证哪个模型更擅长维持车辆身份。
- [对比脚本](examples/compare_trackers.py)核对输入后，按编号、路段、预测起点和时长配对。两边在目标帧都要有同一连续段的观测，并且有原始框底投影可查。这里跳过了需要插值的目标帧。实时测量过程中不读取这些未来参照。
- `paired.csv` 的 `lk_m` 和 `co_m` 都对照目标帧的原始 YOLOX 框底投影。带 `_self_m` 的列改为对照各自的后续观测，和回放的定义相同。`summary.csv` 另给出中位数和先按编号取平均、再对编号等权平均的结果。两个追踪器都用框底纠偏，参照也有检测噪声，不能把这些偏差当成车速测量误差。

**鳌山卫站实拍结果**

原片 1,804 帧。两轮都得到 54 段编号轨迹，其中 23 个行驶车辆编号能算出速度。共同的 602 对读数平均相差 1.00 km/h。下表按共同样本取平均，采用同一框底参照。

| 预测时长 | 行驶车辆编号数 | 配对样本 | LK 平均偏差 | CoTracker3 平均偏差 |
| --- | ---: | ---: | ---: | ---: |
| 0.5 秒 | 20 | 284 | 0.314 m | 0.465 m |
| 1 秒 | 3 | 101 | 0.346 m | 0.577 m |
| 2 秒 | 2 | 33 | 0.761 m | 1.462 m |

半秒预测中，20 个编号有 16 个用 LK 时平均偏差更小，另外 4 个用 CoTracker3 更小。可以先看右侧的 25 号和 26 号，两辆车的结果正好相反。1 秒和 2 秒的样本全部来自左侧道路，车辆太少，很难据此判断长时预测表现。

在这台 RTX 5070 Laptop 上，解码、点追踪和运动估计合计耗时约 10.6 秒（LK）和 168.3 秒（CoTracker3）。耗时不含模型加载、检测、稳像、关联和渲染。CoTracker3 进行了 1,272 次批量推理，PyTorch 记录的峰值已分配显存约 914 MiB。这个配置每帧都会重算最近的画面，适合做可重复的对比。日常回放仍默认使用 LK。

### 10. 把 TAPNext 加进同一组实拍对照

先按 [B4](#模型接入指南) 准备模型。复用第 9 步的 `$common`、`outputs/aoshanwei_lk` 和 `outputs/aoshanwei_cotracker3`。如果新开了 PowerShell，先把第 8 步的 `$video` 和第 9 步的 `$common` 重新赋值。三次都使用默认的匀速模型，关闭卡尔曼滤波。

```powershell
.\.venv\Scripts\python.exe -m track_prediction multi @common --tracker tapnext --device cuda --out outputs/aoshanwei_tapnext
.\.venv\Scripts\python.exe -m examples.compare_trackers --lk outputs/aoshanwei_lk --co outputs/aoshanwei_cotracker3 --tap outputs/aoshanwei_tapnext --exclude-id 1 --out outputs/aoshanwei_three
```

打开 `outputs/aoshanwei_three/index.html`。页首能分别进入三份完整回放。表头可以切换按样本平均、按编号平均、样本中位数。往下看能找到同一辆车的三条速度曲线。表格数据分别保存在 `summary.csv`、`paired.csv` 和 `metrics.csv`。

**这段视频里哪种方法更合适？**

实拍共 1,804 帧，最后一帧在 60.1 秒。三组沿用同一份检测、稳像、关联、标定和运动估计设置，得到 54 段轨迹。去掉停放的 1 号车，三种方法都给 23 个编号算出了速度。共同的 602 组读数里，TAPNext 和 LK 平均相差 0.43 km/h，CoTracker3 和 LK 平均相差 1.00 km/h。

| 预测时长 | 编号数 | 共同样本 | LK | CoTracker3 | TAPNext |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 秒 | 20 | 284 | 0.314 m | 0.465 m | 0.336 m |
| 1 秒 | 3 | 101 | 0.346 m | 0.577 m | 0.361 m |
| 2 秒 | 2 | 33 | 0.761 m | 1.462 m | 0.898 m |

这张表按样本取平均。参照是目标时刻的原始检测框底中心投影，配对规则见第 9 步。1 秒及以上的有效样本只来自左侧少数车辆。两侧路面都没有实测尺寸，也缺少独立测速记录，几厘米的差异不足以断言真实测速精度有高低。

半秒预测里，TAPNext 在 10 个编号上的平均偏差最小，LK 有 6 个，CoTracker3 有 4 个。这个计数只看谁更近。比如 57 号车，TAPNext 比 LK 平均近约 0.007 米。换到 18 号车，LK 平均近约 0.277 米。即使每个编号都算一份，LK、CoTracker3、TAPNext 的平均偏差也分别是 0.385、0.559、0.402 米。想看三种方法各自表现好的例子，可以看 13 秒附近的 18 号、23 秒附近的 26 号和 25 秒附近的 29 号。

| 方法 | 测速读数 | 用点追踪修正 | 退回框底 | 处理耗时 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LK 光流 | 604 | 703 | 5 | 10.6 秒 | 无需 GPU |
| CoTracker3 | 602 | 698 | 10 | 168.3 秒 | 914 MiB |
| TAPNext | 604 | 703 | 5 | 151.2 秒 | 1,944 MiB |

耗时包含解码、点追踪、落地点处理及运动估计，沿用前两轮保存的计时，不含检测、稳像、关联、加载权重和渲染。点追踪修正与退回次数按车辆逐帧统计，去掉起步和不可测区域，在最终位置检查前计数。速度要积累足够观测才能算，所以读数比修正次数少。TAPNext 按车辆保留状态，CoTracker3 每帧对同框车辆一起推理。耗时反映这里的实现和这段视频的车流密度。

**如果 TAPNext 也每帧重选角点呢？**

```powershell
.\.venv\Scripts\python.exe -m track_prediction multi @common --tracker tapnext --tapnext-reseed --device cuda --out outputs/aoshanwei_tapnext_reseed
.\.venv\Scripts\python.exe -m examples.compare_trackers --lk outputs/aoshanwei_lk --co outputs/aoshanwei_cotracker3 --tap outputs/aoshanwei_tapnext --tap-reseed outputs/aoshanwei_tapnext_reseed --exclude-id 1 --out outputs/aoshanwei_three_modes
```

这组实验在 `outputs/aoshanwei_three_modes/index.html` 中单列。加入第四组后会重新取共同样本，比较时要看同一张表里的数字。

本次仍有 284 组半秒样本。TAPNext 持续追踪与逐帧重选点的平均偏差分别为 0.336 米和 0.962 米，用时分别为 151.2 秒和 204.2 秒。以右侧主路 29 号车为例，9 组半秒预测的平均偏差从持续追踪的 0.168 米增加到重选点的 1.450 米。两种设置的点集寿命、查询时刻和同批处理的车辆都发生了变化。这里能比较两套配置在这段车流上的效果，无法只凭这组实验分离每个因素的贡献。

### 11. 对比 CoTracker3 长时版和原版

两版使用同一份 `scaled_offline.pth`，每次都只送入截至当前的最近 8 帧。原版的多车模式每帧重选车身角点。长时版保留同一组点，并在窗口滑动时接续这些点。两版都只提交最新一帧的位置，保留已经发出的预测。

先按第 8～10 步准备原片、检测记录和三份基线结果。下面两条命令沿用第 9 步的 `$common`。长时版和四组对照各自写入新目录，不会改写以前的回放。

```powershell
.\.venv\Scripts\python.exe -m track_prediction multi @common --tracker cotracker3-long --device cuda --out outputs/aoshanwei_cotracker3_long
.\.venv\Scripts\python.exe -m examples.compare_trackers --lk outputs/aoshanwei_lk --co outputs/aoshanwei_cotracker3 --co-long outputs/aoshanwei_cotracker3_long --tap outputs/aoshanwei_tapnext --exclude-id 1 --out outputs/aoshanwei_four
```

打开 `outputs/aoshanwei_four/index.html`，从页首切换四份回放。往下看逐车变化图，可以展开 0.5 秒、1 秒、2 秒三组预测。向左的条形表示长时版的平均偏差减小，向右表示增大。对应的 `co_changes.csv` 给出编号、路段、预测起点范围、样本数和新旧差值。

**窗口怎样接续**

假设一辆车在原片第 100 帧进入测速区。第 101 到 107 帧都用第 100 帧的车身点作查询。处理第 108 帧时，模型只能看到第 101 到 108 帧。此时从已经保存的第 104 帧位置接上原来的点。之后每隔 4 帧向前移一次。某个点在第 104 帧不可见时，就在重叠部分找时间最近、能看清这个点的一帧。没有可用位置便跳过这个点。

同帧多辆车的点会合并成一批，按编号、点序和各自的查询帧拆回。一个点重新出现后，必须在相邻两帧都可见，才能用于计算车身运动。车框中断、落地点被拒绝或角点运动不一致时清掉该车的历史，下次从可靠的车框重新选点。这里不跨整段漏检补轨迹。四组仍然共用离线的编号重连，不能用这组结果评价目标身份恢复能力。

查 `tracking.json` 时，`calls` 表示模型批次，`updates` 按车辆逐帧计算，`starts` 是新建点集次数。`multi_frame_updates` 记录至少一个查询点来自上一帧之前的更新次数，`longest_steps` 是一组点连续尝试更新的最长步数。这些运行统计包含停放车辆。

**鳌山卫站第三段实拍**

这次新增的单车短测保留了 76 帧观测。完整多车实验共 1,804 帧，复用第 9、10 步的三份基线。四组的检测框、编号关联、稳像记录、标定和匀速估计设置相同。长时版实际调用模型 1,272 批，共做了 1,764 次车辆点集更新，1,709 次用到了比上一帧更早的查询点。44 号车的点集连续更新 88 次。

下表排除停放的 1 号车，只统计四组都能验证的预测。参照是目标帧中同一原始检测框的底边中心在路面上的投影。表中的数值是平均距离，单位为米。

| 预测时长 | 编号数 | 共同样本 | LK | CoTracker3 原版 | CoTracker3 长时版 | TAPNext |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 秒 | 20 | 284 | 0.314 | 0.465 | 0.466 | 0.336 |
| 1 秒 | 3 | 101 | 0.346 | 0.577 | 0.701 | 0.361 |
| 2 秒 | 2 | 33 | 0.761 | 1.462 | 1.572 | 0.898 |

**为什么有 13 个编号的半秒偏差减小，所有样本的平均值却几乎没变？**

右侧主路有 17 个编号、139 组样本，新版从 0.608 米降到 0.507 米。比如原片 12.2 秒附近的 13 号车，从 0.685 米降到 0.332 米。左侧只有 3 个编号，却贡献了 145 组样本，三个编号的平均偏差都变大了。左侧整体从 0.328 米升到 0.427 米，其中 33.4 秒附近的 40 号车从 0.521 米升到 0.794 米。两边的变化方向相反，样本量接近，所以合计基本持平。若每个编号权重相同，原版为 0.559 米，长时版为 0.494 米，下降约 11.7%。

1 秒和 2 秒的共同样本都来自左侧。这里的预测时长与点集持续追踪了多久是两个概念。靠这几辆车还无法判断其他道路上的表现。检测框也参与落地点纠偏，路面尺寸未实测，表中偏差不能用来证明绝对车速精度。

在本机 RTX 5070 Laptop 上，长时版用时 171.6 秒，原版 168.3 秒，两者的 PyTorch 峰值已分配显存均约 914 MiB。计时口径同第 10 步。排除停放车后，长时版得到 604 条速度读数，原版 602 条。长时版有 11 次退回框底，其中 7 次偏离车框过远，4 次角点运动不一致。原版退回了 10 次。默认仍用 LK。

### 12. 用已有轨迹比较 16 组运动估计

第 11 步的四份追踪结果都在的话，直接在项目根目录运行下面这条命令。只需要项目的 `video` 环境，不用打开原片，也不会重新跑检测或加载追踪模型。

```powershell
.\.venv\Scripts\python.exe -m examples.motion_grid --lk outputs/aoshanwei_lk --co outputs/aoshanwei_cotracker3 --co-long outputs/aoshanwei_cotracker3_long --tap outputs/aoshanwei_tapnext --exclude-id 1 --out outputs/aoshanwei_motion16
```

打开 `outputs/aoshanwei_motion16/index.html`。先选预测时长和路段，再点表格里任意一个数，下面会画出相应追踪器的四条速度曲线。选一辆车，拖动“预测起点”，可以对照同一时刻四种方法估出的速度，以及各自预测的终点偏差。

**这次用的是什么数据？**

鳌山卫站第三段实拍共 1,804 帧。程序核对原片、检测、编号、两套标定和稳像记录，按原始车框顺序读回左右道路各自的稳像轨迹。每次切换路段都重新估计运动。四组不带滤波的匀速结果必须与原来的 `states.csv` 和 `forecasts.csv` 逐字节一致，才能继续比较。

汇总时排除停放的 1 号车。在每个预测时长下，16 组必须能在同一时刻、同一路段、对同一个编号发出预测，且都能在各自的连续轨迹段内找到目标帧。统一用目标帧的原始检测框底边中心投影作参照。0.5 秒这组有 20 个编号、284 次共同预测，下表是终点到参照的平均距离，单位为米。

| 追踪器 | 匀速 | 匀速 + 卡尔曼 | 匀加速 | 匀加速 + 卡尔曼 |
| --- | ---: | ---: | ---: | ---: |
| LK 光流 | **0.3142** | 0.3221 | 0.9723 | 0.4489 |
| CoTracker3 原版 | 0.4652 | 0.4866 | 1.1586 | 0.6087 |
| CoTracker3 长时版 | 0.4662 | 0.4713 | 1.1056 | 0.5952 |
| TAPNext | 0.3357 | 0.3391 | 1.0242 | 0.4598 |

**为什么先保留匀速？**

四个追踪器各自表现最好的都是匀速。加上卡尔曼滤波后，匀加速的平均偏差从 1.065 米降到 0.528 米，但仍高于匀速的 0.395 米。这里取的是四个追踪器的平均值。只比较两种匀速方案，开关滤波的平均差距约 0.009 米，换追踪器的平均极差约 0.158 米。

可以在报告里选 LK 光流、右侧主路、13 号车，把起点拖到 12.233 秒。这段轨迹刚积累了约 0.23 秒的观测，二次拟合估出的加速度大小达到 19.1 m/s²。预测半秒后的位置时，匀加速偏了 3.545 米，带滤波的匀加速偏了 0.111 米，匀速偏了 0.129 米。短时间内的落地点波动容易影响加速度估计，外推时加速度项还会随预测时长的平方放大。这里没有独立测得的车辆加速度。

若看每个编号等权的半秒偏差，LK 匀速和 LK 匀速加滤波分别为 0.3851 和 0.3849 米，几乎持平。1 秒和 2 秒的样本都来自左侧，分别只有 3 个编号的 101 次和 2 个编号的 33 次预测。LK 匀速在这两组的平均偏差分别为 0.346 和 0.761 米。检测框也参与落地点纠偏，路面尺寸没有实测，这些数字不能用来推断真实车速误差。

**想核对结果时看哪些文件？**

- `summary.csv` 按时长和道路汇总均值、中位数、第 90 百分位和每车等权均值。`paired.csv` 保留逐次配对结果，`by_vehicle.csv` 按编号和道路统计。列名含 `self_m` 的值以各组自己的后续观测为参照。
- `speeds.csv` 有 602 条共同速度读数。`stability.csv` 只比较同路段、同编号且轨迹连续的 570 对相邻帧。LK 匀速的平均绝对变化为 0.202 km/h，匀速加滤波为 0.260 km/h。这个量也包括车辆本身的加减速。
- `ranges.csv` 记录分别按行、按列计算的平均极差。比如每行先取最大偏差减最小偏差，再对四行求平均，就能看到固定追踪器时更换运动估计方法的影响。
- 各组原始输出按追踪器和运动模型分目录保存，如 `lk/ca_kf/states.csv` 和 `lk/ca_kf/forecasts.csv`。这里保留所有编号，预测文件里的 `error_m` 来自各组自己的后续轨迹，做横向比较请用上层的 `paired.csv`。

### 13. 一边看原片，一边比较 16 组预测

双击 `outputs/aoshanwei_motion16/showcase.html`，用 Edge 或 Chrome 打开。答辩时把这一个文件拷到另一台电脑就够了。网页内嵌完整的无声视频、速度数据和预测结果，可以断网使用。

**第一次打开可以这样看**

1. 画面停在原片 37.900 秒，左侧道路的 44 号车和右侧主路的 47、48 号车同时进入测速区。点右边表格里的任意一个数，同一帧的车速、轨迹、预测点和偏差会跟着变。选中的格子有亮色描边。奖章旁显示这一批样本下偏差最小的组合。
2. 点“加速度波动”，回到 13 号车的 12.233 秒。右下角能同时看到四种预测的终点，白点是目标帧的共同观测。点“匀加速”和“匀加速+滤波”两行，比较 3.545 米和 0.111 米的偏差。再点“查看目标帧”，原片跳到 12.733 秒。车框里显示当时的速度，验证区保留发出预测时的车速。
3. 点“2 秒预测”。这次只剩左侧道路的两个编号有足够长的共同轨迹。到“实验总览”查看三个时长各自的样本量，点表格里的数值可以回到对应组合的回放。在这里也可以按路段导出 CSV。

空格控制播放，左右方向键逐帧查看，Home 和 End 跳到首尾。点击车框或下拉列表可锁定车辆，点击“自动跟随”恢复自动选车。点速度曲线能回到对应帧。画面标注可以关闭，右上角有全屏按钮。进度条上方的青色短线表示有共同预测的时段，单车验证区的左右箭头逐条浏览这些记录。

**如何重新生成**

准备第 8 步的第三段原片、第 9 步的 LK 输出和第 12 步的实验目录。在项目根目录运行下面两行。原片放在别处时，只需修改第一行。

```powershell
$video = 'data/aoshanwei/83092374771070942619c4e17e3d97ce.mp4'
.\.venv\Scripts\python.exe -m examples.showcase --video $video --lk outputs/aoshanwei_lk --grid outputs/aoshanwei_motion16
```

第一次生成时，程序按两条道路各自的稳像矩阵逐帧做透视变换，把相机画面和俯视图并排写入 `projection.mp4`。后续修改界面时可以复用它。两块俯视图比例相同，坐标原点各自独立。轨迹、车框和预测由浏览器叠加。网页会显示没有后续参照的预测线，只有满足第 12 步配对条件的帧才显示数值偏差。

本次共 418 条共同记录，生成时逐项核对了 6,688 个预测终点与检测框参照的距离。更换轨迹或实验数据后，需要重新生成展示页。原来的统计报告仍在同目录的 `index.html`。

## 数据格式

### 两个 JSON 文件

| 文件 | 谁提供 | 字段和用途 |
| --- | --- | --- |
| [ground.json](examples/ground.json) | A 准备 | `[[X,Y], ...]`，地面坐标，单位 m。数组顺序就是点击顺序 |
| [scene.json](examples/scene.json) | `calibrate` 生成 | `image_size` 为 `[宽,高]`，`image_points` 为原图 `[u,v]`，`ground_m` 为逐一对应的 `[X,Y]`。加载时根据点对重新计算 H |

新标定文件会保存实际参考帧时刻 `reference_s`。旧文件可用 `--reference 2` 指定参考帧位于原片第 2 秒。仅在追踪时使用稳像、还没有标定文件时也需指定参考时刻。请另记原片名。若路面尺寸是估算值，可在场景文件的 `scale_note` 字段写明依据，程序会在终端和预览里提示。

### 轨迹与报告

`tracks.csv` 是两个人约定的交接文件。每行代表某辆车在某一时刻的一个估计落地点。下例截自 [examples/tracks.csv](examples/tracks.csv)。

```csv
time_s,vehicle_id,u_px,v_px
0.0,A,390.00000,660.00000
0.0,B,890.00000,660.00000
0.1,A,401.90476,631.42857
0.1,B,871.58870,615.81288
```

- `time_s` 以原片第一帧的显示时间戳为零点，单位 s。程序按 `PTS × time_base` 计算，再减去首帧时间。`--start 5` 后首条记录通常在 5 秒附近。每个车辆 ID 内时间严格递增，不重复写重叠窗口中的帧。
- `vehicle_id` 是非空字符串。同车保持同一 ID，换车另起 ID。丢失时跳过观测，别用 `(0,0)` 或预测点补行。
- `u_px,v_px` 使用原始分辨率下的浮点像素坐标，原点在左上角，u 向右、v 向下。裁剪、补边和缩放必须先还原。车身上几十个特征点需要先汇总为一个落地点。

| 输出 | 每行对应什么 | 字段 |
| --- | --- | --- |
| `states.csv` | 标定区域内的一次观测 | `time_s, vehicle_id, segment` 标识时间、车和连续段。`x_m, y_m` 是原始投影位置，`vx_mps, vy_mps` 是速度分量，`speed_kmh` 是车速，`over_limit` 取 0 或 1。`ax_mps2, ay_mps2` 仅匀加速时填写，`filtered_x_m, filtered_y_m` 仅滤波时填写 |
| `forecasts.csv` | 某一时刻发出的一次指定时长的预测 | `time_s, vehicle_id, segment, horizon_s, target_s` 标识预测。`pred_x_m, pred_y_m` 是预测坐标，`observed_x_m, observed_y_m` 是随后观测，`error_m` 是二者的欧氏距离 |

速度还算不出来时，对应速度列留空。没有速度或没有给阈值时，`over_limit` 留空。分段时给时间差留出 `1e-9` 秒的浮点容差。超速判断给车速留出 `0.0001 km/h` 的容差，避免示例坐标保留五位小数后把压线的车标红。视频结尾经常缺少未来位置，这些行的误差留空，不计入平均值。对不同算法使用单独的输出目录，已有同名结果会被覆盖。

## 跨电脑交接

### 哪些文件能从 Git 拿到

代码、[依赖清单](pyproject.toml)、文档和 `examples/` 随仓库走。根据 [.gitignore](.gitignore)，`data/` 下除 [说明](data/README.md) 以外的文件、`outputs/`、`weights/`、`.venv/` 都留在本机。新电脑上重新建虚拟环境，模型权重从官方获取。**只克隆仓库拿不到实拍视频和这次拍摄的标定结果。**

### 第一次互传什么

1. A 把原片、标出参照点的截图、选车时刻和初始框发给 B。第一次可以只截一段短片，两边都以这份短片的首帧为时间零点。若已标定，附上 `ground.json`、`scene.json` 和尺寸来源。
2. B 在同一段视频上运行不同追踪器，每种方法单独保存 `tracks.csv`。同时记下原片名、图像尺寸、时间范围、选框 `(x,y,w,h)`、追踪器版本和权重。当前手选框没有自动保存，第一轮可手记，后续把它加入运行记录。
3. A 收到轨迹后先核对画面尺寸、时间零点、车辆 ID 和坐标系。用同一份 `scene.json` 分别执行 `analyze`。想只复算速度和误差时，带上这两个文件即可。想检查漂移、重选点或回放时还要有原片。
4. 两边对照同一辆车开始、中间和结束时的三个位置。若像素位置就偏了，先查裁剪和缩放。若像素位置正确、换成米后才偏，回看标定点和距离来源。

推荐在共享文件夹中按机位、录像和方法分开存放。下面的 `notes.md` 为人工记录，模型目录待对应方法接入后再建。

```text
bridge01/clip01/
├── road.mp4
├── ground.json
├── scene.json
├── notes.md
├── optical_flow/tracks.csv
├── cotracker3/tracks.csv
└── tapnext/tracks.csv
```

例如 A 把这个文件夹放在项目的 `data/bridge01/clip01/` 下，复算光流结果时就用下面这条命令。要换成其他方法，把输入和输出路径里的 `optical_flow` 一起换掉。

```powershell
.\.venv\Scripts\python.exe -m track_prediction analyze --scene data/bridge01/clip01/scene.json --tracks data/bridge01/clip01/optical_flow/tracks.csv --horizons 0.5 1 2 --limit 50 --out outputs/bridge01/clip01/optical_flow
```

可以把下面几行复制到 `notes.md`。后续接入模型时再让程序自动记录。

```text
原片文件名、宽 × 高、首帧时间基准
参考帧时间、点选顺序、距离来源
追踪起止时间、车辆 ID、原图选框 (x, y, w, h)
追踪方法、源码提交号、权重文件名、初始点文件
轨迹坐标属于原片还是已对齐的参考帧
完整运行命令、已知遮挡或跟丢的时间段
```

**稳像只做一次。** 默认由 B 交付原片坐标，A 负责把每一帧的落地点对齐到参考帧。如果双方决定直接追踪一份已经稳定的视频，就用该视频重新标定，在记录中写明，后续不再对轨迹做相同校正。

---

## 模型接入指南

B 负责这一部分。我们直接加载官方训练好的权重，在本机做推理，无需自己标注训练集或重新训练。先用短视频确认特征点跟得上，再用道路视频看落地点是否稳定。

### B1　准备环境和权重

先完成[快速开始](#快速开始)里的视频依赖安装。光流可以单独使用。要跑 CoTracker3，下面是本机验证过的 Windows、Python 3.12 和 CUDA 12.8 组合。换机器时，按 [PyTorch 版本表](https://pytorch.org/get-started/previous-versions/)选择与驱动匹配的安装命令。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install "git+https://github.com/facebookresearch/co-tracker.git@82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
.\.venv\Scripts\python.exe -c "import torch; from cotracker.predictor import CoTrackerPredictor; print(torch.__version__, torch.cuda.is_available())"
New-Item -ItemType Directory -Force weights | Out-Null
$ckpt = 'weights/scaled_offline.pth'
Invoke-WebRequest -Uri 'https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth' -OutFile $ckpt
if ((Get-FileHash -LiteralPath $ckpt).Hash -ne '2670D4562ED69326DDA775A26E54883925CD11B6FC9B24CB7AA9F8078BCE7834') { throw '请核对 CoTracker3 离线权重' }
```

程序从本地读取[离线权重](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth)。文件放到别处时加 `--tracker-weights 路径`。多车模式下 `--weights` 仍指 YOLOX 文件。`--device auto` 优先选 CUDA，没检测到时使用 CPU。显式指定 `--device cuda` 可以避免显卡配置有误时误用 CPU。第一次可用第 2 步的单车命令加 `--tracker cotracker3`，或用下面的命令复跑第三段视频里的深色车。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video $video --scene data/aoshanwei/scene.json --regions data/aoshanwei/regions.json --stabilize --start 37 --duration 2.51 --box 547 156 55 58 --no-preview --tracker cotracker3 --device cuda --out outputs/aoshanwei_co3_single
```

### B2　三种点追踪器如何共用落地点估计

- 手动框选时，三种方法都从第一帧的车身角点出发，逐帧用可见且运动一致的内点更新位置。有效点不足 5 个时停止，保留之前的观测。
- 多车模式在有效车框内选最多 35 个角点。LK 和原版 CoTracker3 每帧重选，LK 用框中心位移作为初值。长时版 CoTracker3 跨窗口沿用点集。TAPNext 默认持续追踪，另有逐帧重选点的开关。各组都用 RANSAC 拟合相似变换，更新上一帧的落地点，再按 88% 追踪估计和 12% 当前框底中心混合。跟丢、漂移过大或车刚进入时使用当前框底中心。没有检测框的帧不造观测。
- 看 `boxes.csv` 的 `point_status` 就能分清哪些位置用了点追踪。正常修正记作 `tracked`，起步为 `start`，角点或可见点不足为 `few_corners`、`few_visible`，拟合失败为 `weak_consensus`，偏离车框过远为 `drift`，不可测为 `outside`。是否进入最终统计还要看 `zone`。`queries` 和 `visible` 是选点数与通过初筛的点数。三种方法对可见性的定义不同。原始框底的路面投影单独记在 `box_zone, box_x_m, box_y_m`。
- `tracking.json` 记录处理帧数、方法、运动模型、滤波开关和计时。CoTracker3 和 TAPNext 另记设备、推理计数和 PyTorch 峰值显存。四列 `tracks.csv` 的格式保持不变。

### B3　CoTracker3 能看到哪些帧

[项目适配代码](track_prediction/cotracker3.py)使用[官方 CoTrackerPredictor](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py)和离线权重。比如原片走到第 100 帧，只送入第 93～100 帧，原版在第 99 帧上指定角点，长时版优先从第 93～99 帧中沿用较早的可见位置，两版都取回第 100 帧的位置和可见性。下一帧窗口向前滑一帧。开头还不满 8 帧时就用已经到达的画面。每次只保留末帧，旧的落地点不会被未来画面改写。

模型收到的是 RGB 浮点张量，亮度范围 0～255，形状为 `[1,T,3,H,W]`。查询点按 `(窗口内帧号,x,y)` 排列。预测器内部负责缩放和还原像素坐标。调用时使用 `eval()` 和 `torch.inference_mode()`，输出按车辆切回各自的点集。

在单车和多车命令中加 `--tracker cotracker3-long` 即可启用长时版，与原版共用权重。跨窗口点集接续的例子见第 11 步。两版都不在整段漏检时凭空补观测。点追踪本身只看当前和过去的帧，整套多车流程仍包含离线编号重连与仅供显示的平滑，运行耗时也要单独考虑。

### B4　安装和运行 TAPNext

我们用 [DeepMind 的 PyTorch 实现](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_torch.py) 和 [BootsTAPNext 权重](https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz)。以下步骤适用于 B1 的 Windows、Python 3.12、PyTorch 2.11.0 和 CUDA 12.8 环境。已经安装过匹配版本的 torch 和 torchvision 时，可以跳过第二条命令。

```powershell
.\.venv\Scripts\python.exe -m pip install "setuptools>=77" einops==0.8.1 pillow==12.2.0
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/google-deepmind/tapnet.git .tmp/tapnet
git -C .tmp/tapnet checkout --detach ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b
.\.venv\Scripts\python.exe -m examples.install_tapnext .tmp/tapnet
.\.venv\Scripts\python.exe -m pip check
New-Item -ItemType Directory -Force weights/tapnext | Out-Null
$tap = 'weights/tapnext/bootstapnext_ckpt.npz'
Invoke-WebRequest -Uri 'https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz' -OutFile $tap
if ((Get-FileHash -LiteralPath $tap).Hash -ne '19DE6B1495555C2AFB4B56E823A3F3C2FD7236EEA05C53D98FEAB3CCCD1B4A28') { throw '请核对 BootsTAPNext 权重' }
```

[安装脚本](examples/install_tapnext.py)只打包官方仓库中推理用到的四个 Python 文件和许可证，装到当前虚拟环境。这里不需要 JAX、训练数据和笔记本环境。已有完整的 TAPNet 环境且能导入上述模块时，直接使用即可，避免安装两份同名模块。换了 torch 版本要选配套的 torchvision。只跑原来的 LK 或 CoTracker3 时不需要安装 TAPNext。

**先试一辆车**

沿用第 8 步的 `$video`。下面这段从原片第 37 秒开始，选中左侧道路的深色车。在本次实拍中得到 76 帧观测。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video $video --scene data/aoshanwei/scene.json --regions data/aoshanwei/regions.json --stabilize --start 37 --duration 2.51 --box 547 156 55 58 --no-preview --tracker tapnext --device cuda --out outputs/aoshanwei_tapnext_single
```

**追踪点怎样传到下一帧**

[适配代码](track_prediction/tapnext.py)把每帧从 BGR 转为 RGB，缩放到 256 × 256，用 `pixel / 127.5 − 1` 归一化。OpenCV 中左上角像素中心是 (0, 0)，模型中是 (0.5, 0.5)。从原片送入模型前先加半个像素，再按宽高分别缩放，返回时按相反顺序还原。查询点是 `(t,y,x)`，测量和投影代码使用 `(x,y)`。

- 单车模式在首帧初始化。多车模式下，每个编号有自己的点集和递推状态。车辆首次连续出现在测速区时，在上一帧选点初始化，随即读当前帧。此后只把当前帧和该车的状态交给模型。输入的最后一帧就是本次测量的时刻。
- 只有相邻两帧都可见、坐标有限且没有出界的点才参与两帧间的变换。模型用 `visible_logits > 0` 判断可见。RANSAC 在当前帧剔除离群点，递推状态里仍保留原有点的顺序，以便重新可见时正确对应。
- 漏检、离开测量范围、稳像或落地点检查失败时丢弃该车的状态。若可用点不足或估计偏离框底太远，记录本次回退，下一次用新角点初始化。编号重连不会让旧的点穿过空白帧。
- 单独做重选点对照时，在 `multi` 加 `--tapnext-reseed`。同一帧的所有车共用一批查询点，每对相邻帧都重新初始化。它改变了点集寿命和批处理方式，耗时差异不能完全归因于历史状态。
- `tracking.json` 里的 `calls` 是追踪更新次数，`starts` 是初始化次数，`forward_passes` 是两者的和。持续追踪按车辆调用，重选点按批次调用。两者都可能与视频帧数不同。

| 容易写反的地方 | CoTracker3 | BootsTAPNext |
| --- | --- | --- |
| RGB 张量顺序 | `B,T,3,H,W` | `B,T,H,W,3` |
| 浮点像素范围 | 0 到 255 | −1 到 1 |
| 查询点 | `t,x,y` | `t,y,x` |
| 何时拿到结果 | 本项目每次只取最近 8 帧中末帧的结果 | 第一帧初始化，之后按帧更新状态 |

### B5　比较多车追踪方法

当前 `multi` 使用 YOLOX 和项目自写的两轮关联。先匹配高置信度检测框，再用低置信度框找回短时失联车辆。最多保留 0.5 秒的匹配机会，漏检时不会凭空补观测。下面是后续可选的 Ultralytics 和 ByteTrack 对照实验，运行当前版本无需安装它们。

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics
```

1. 按 [YOLO 检测用法](https://docs.ultralytics.com/modes/predict/) 选一份带车辆类别的预训练权重。先画框，核对 `boxes.xyxy`、`boxes.cls` 和 `boxes.conf`。按类别名筛选要研究的小汽车、卡车和公交车。
2. 按 [多目标追踪用法](https://docs.ultralytics.com/modes/track/) 指定 `tracker="bytetrack.yaml"`。逐帧传入同一段连续视频时用 `persist=True`，从 `boxes.id` 读取轨迹编号。处理空检测、未分配 ID 和新视频切换。
3. 先单独保存一组“检测框底边中心”的轨迹。新 ID 出现时再给它选点，以车辆 ID 保存初始框、点集、落地点、上次有效时间和追踪状态。
4. 定期用检测框检查点集是否漂到车外。遮挡时保留短时失联状态，重现后核对位置与 ID，再决定是否重选点。无法确认身份时分开记录两段。第一版可以逐车处理已截好的片段，再考虑同时跟踪多辆车。
5. 找一段两车交错的视频，逐帧检查有无 ID 对调、同车重复编号或离场后仍在报速度。给 A 留下发生问题的时间段，方便双视图回看。

## 图形与运动部分怎么做

A 可以先跑一遍[合成实验](#换一种运动模型试试)。拿到原片后先核对标定和落地点，再看静止点有没有漂移，决定是否需要稳像。

### A1　核对标定

1. 按[实拍操作](#实拍操作)保存原片和点对。把点击顺序画在一张原帧上，标注坐标轴方向和已知尺寸。
2. 另选一段没有参与 DLT 求解的已知距离。用 `project(scene.h, uv)` 分别换算两个端点，计算欧氏距离，记录估计值、实测值和绝对误差。近处与远处各做一次。
3. 将米制网格通过 H 的逆矩阵画回原图。检查网格是否沿着车道延伸，远近比例是否合理。发现明显偏差时，先核对点击顺序、镜头畸变、坡度变化和量尺依据。
4. 如课程需要展示采样算法，可自行实现双线性插值，对照当前 `cv2.remap` 的结果和耗时。这是图形学扩展项。

### A2　把像素轨迹接到分析程序

1. 先用示例 A 车解释为什么像素位移越来越小，米制速度仍稳定。用 B 车观察减速时的估计滞后。
2. 收到 B 的轨迹后，抽几帧把落地点画回原片。检查点是否贴近路面、是否出现轴颠倒或固定偏移。手动标注少量帧，留给追踪器对比。
3. 在原图和俯视图同时标出越界、追踪中断及重新进入的时刻。确认新一段的速度在历史不足时留空。

### A3　相机有抖动时做稳像

1. 运行[手持视频稳像](#5-手持视频怎样开启稳像)。以标定用的那一帧为参考，挑分布在不同车道和远近位置的静态路面角点，避开车辆、树木和桥栏。
2. 用光流或特征匹配找出当前帧和参考帧的对应点，用 RANSAC 求从当前帧到参考帧的矩阵 `S_t`。记录内点数量、空间分布和对齐残差。匹配不足或矩阵异常时标记该帧不可用。
3. 将当前帧落地点变换到参考帧，再调用现有 `Scene.contains` 和 `project`。投影关系是 `H × S_t`。如果缓存对齐后的轨迹，另存为 `tracks_aligned.csv`，保留原始文件。
4. 俯视图同样需要按帧更新映射，原图标定边界则用 `S_t` 的逆变换画回当前帧。对比校正前后保留检查点的漂移。若原片本来就稳定，保留不做校正的结果作对照。

### A4　用实拍轨迹检查卡尔曼滤波

1. 先保存一份窗口拟合结果，再加 `--kalman` 跑同一份轨迹。每辆车的每个连续段都有自己的滤波状态。第一帧记录位置，第二帧用两点间的位移初始化速度。匀加速模式还会估计 `ax, ay`。
2. 用相邻时间戳求实际 `Δt`，更新状态转移矩阵和过程噪声。先预测，再用这次测到的米制坐标修正。预测原理和矩阵见[卡尔曼滤波一节](docs/how-it-works.md#卡尔曼滤波怎样估计车速)。
3. 当前假设两个方向的像素误差标准差均为 1 像素。拿到实拍后，先看静止点抖动和手工标注偏差，再用加减速片段检查 [kalman.py](track_prediction/kalman.py) 里的噪声参数。短时缺测时等下一次观测，按实际间隔推进，期间不补写观测。长时中断或出界后重新初始化。
4. 画出逐帧差分、当前窗口拟合和滤波三条速度曲线。匀速段比较波动，刹车段比较响应延迟。有条件时加入独立速度参考。

### A5　比较预测，补充回放

1. 挑一段直行和一段减速的轨迹。分别用 `--model cv` 和 `--model ca` 跑一遍，再各加一次 `--kalman`。重点看减速刚开始时速度跟不跟得上。
2. 对同一预测起点分别输出 0.5、1、2 秒的预测。不同方法分目录保存。按车辆、段号、起点和预测时长配对，检查有效样本数是否相同。
3. 用 `replay` 打开同一辆车的几组结果，按模型起好标签。找一处车速明显下降的位置，暂停后逐帧看预测点落在车前还是车后，结合曲线判断哪种模型反应更快。
4. 用 `multi` 的“多车同框”功能选一辆被遮挡过的车，逐帧检查编号有没有跳变。点选不同车辆，核对曲线和误差连线有没有串到邻车。

## 联调与实验

### 先约好哪一帧可以用来预测

假设在第 5 秒预报第 5.5 秒的位置。哪怕预测函数只用了前 5 秒的轨迹，如果这些轨迹经过了包含第 5.5 秒画面的整段离线追踪，预测已经用到了未来信息。

- TAPNext 和光流按顺序处理到时刻 t 后立即保存预测。CoTracker3 在线版可以先只在每个窗口的末帧发出预测，比较时其他方法也取相同的起点。
- 窗口较早帧的修订结果可用于回放。只允许用截至预测发出时已经看到的帧更新历史。若预测起点为 t，则输入的 `available_s` 必须不晚于 t。四列轨迹表没有这个信息。本项目的 CoTracker3 每次只输出当前帧，若改用会回写旧帧的模型，要另存 `available_s`。
- 离线整段结果单列为轨迹重建实验。后续观测和人工标注只在评分时读取。**现在的 `analyze` 无法判断外部轨迹有没有用到未来帧。**

### 每次只改一个条件

| 想回答的问题 | 控制方法 | 记录什么 |
| --- | --- | --- |
| 透视校正有多大作用 | 同一辆车经过远近两段，比较图像与路面位移 | 像素每秒、米每秒、未参与标定的距离误差 |
| 加入点追踪效果如何 | 同一片段保留框底中心基线。光流、CoTracker3、TAPNext 使用相同车辆、初始点和标定 | 可用帧占比、标注帧位置误差、遮挡后恢复、ID 变化 |
| 稳像与滤波各改善了什么 | 同一条轨迹逐项开关稳像与滤波 | 静态点残差、匀速波动、减速滞后 |
| 未来位置预报得准吗 | 同一批起点，CV 与 CA 使用相同观测历史和评价坐标 | 各时长的终点距离误差、有效样本数、缺失比例 |
| 运行成本如何 | 同一设备、相同分辨率与点数，分开记录预热和正式推理 | 处理 FPS、首个结果等待时间、逐帧或窗口延迟、峰值显存 |

当前 `error_m` 比较的是预测与**同一追踪器的后续观测**。各自的观测都可能有偏差。跨方法排名时尽量统一使用独立人工标注或同一份参考轨迹，并另外报告各方法跟丢了多少帧。没有独立测速真值时，可以报告稳定性和预测偏差。要给出绝对车速误差，需用同步、同路段的独立测速记录，或按 [BrnoCompSpeed](https://github.com/JakubSochor/BrnoCompSpeed) 的标定和评测规则另做实验。

### 准备交作业

- [ ] 换一台电脑，按文档从合成数据开始，确认无需模型也可生成两张报告。
- [ ] 选一段完整实拍，保留原片、标定、初始选点、三种跟踪结果和运行参数。两人用同一份输入复算。
- [ ] 留一段未参与调参的视频做最终展示。至少展示一次直行、一次减速或变道，再解释一个遮挡或漂移案例。
- [ ] 整理双视图演示、实验表和课程报告，注明自写算法、调用的库、模型权重、参考数据来源和适用条件。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 另一台电脑缺 `cv2` 或 `av` | 用运行程序的同一个解释器安装 `".[video]"`。视频交互需要支持窗口的 OpenCV |
| `--tracker` 无法识别 | 确认使用最新代码中的 `track` 或 `multi` 命令，可选 `lk`、`cotracker3`、`cotracker3-long` 和 `tapnext`。`--model` 仍选运动模型 |
| 框选后很快丢失目标 | 改选更清晰的起始帧，收紧车框避开背景，检查车身是否有足够角点 |
| 有 `tracks.csv`，却没有可分析的观测 | 检查标定凸包、原片分辨率、裁剪偏移和坐标顺序。`track` 会先保存像素轨迹 |
| 速度列一直为空 | 检查同一个 ID 是否连续出现，时间单位是否为秒，是否反复出界或间隔超过 0.35 秒 |
| 速度平稳却整体偏大或偏小 | 核对米与厘米、道路尺寸、视频是否变速，以及落地点是否跟到车身高处 |
| 2 秒预测没有误差值 | 查看该车在同一段中是否还有至少 2 秒后续观测，或先比较 0.5 秒预测 |
| 两台电脑的结果对不上 | 先核对同一帧的时间、ID 和像素，再看标定和模型版本。检查是否重复做了稳像 |
