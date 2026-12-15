# 基于视频点追踪与俯视投影的车辆测速和短时轨迹预测

这是我们的计算机图形学大作业。我们想在天桥上拍一段车流，选中一辆车，看看它在路面上开了多快，半秒后会到哪里。答辩时，左边放原片，右边放带比例尺的俯视图。先画出预测点，等车开过去，再看两者差了几米。

**第一次接手，建议先读 [从天桥上看一辆车](docs/how-it-works.md)。** 文中用同一辆车解释 YOLO 怎么找车、点追踪器怎么跟车、相机一晃会发生什么，以及卡尔曼滤波能帮上什么忙。

目前可以从手动框选一辆车开始。三个命令各管一件事，`track` 用光流跟车，`calibrate` 标定路面，`analyze` 用保存的轨迹估速和预测。**CoTracker3、TAPNext、YOLO、自动稳像和卡尔曼滤波都还没接入。** 下面的用法按现有代码整理。合成示例给出了理论值，示例和实拍流程都还没有跑过。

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
| 还没拍到原片 | 用合成轨迹熟悉标定、速度和预测误差，着手实现滤波 | 配置 PyTorch，保留光流基线，分别在短视频上接通两个点追踪器 |
| 拿到第一段实拍 | 选参考帧、标定路面、检查镜头是否抖动，给出一辆车的起始框 | 复用相同起始框和特征点，分别导出光流、CoTracker3、TAPNext 的轨迹 |
| 单车结果可用后 | 实现画面稳像、卡尔曼滤波与匀加速预测，完善俯视图 | 接入 YOLO 和 ByteTrack，处理车辆进出、遮挡和 ID 变化，改进落地点定位 |
| 准备答辩 | 对比测速和预测误差，制作双视图回放、速度曲线，解释投影几何 | 对比追踪覆盖率、漂移、延迟、处理速度和显存，整理典型失败片段 |

第一次交接用现有的光流就够了。B 给出一辆车的 `tracks.csv`，A 用同一机位的 `scene.json` 在另一台电脑上运行 `analyze`。两人对一下这辆车在同一时刻的位置和速度，结果一致后再各自替换追踪器和预测器。

代码也按这个边界分。A 主要改 `geometry.py`、`motion.py`、`preview.py`、`reports.py`。B 主要改 `tracking.py` 并新增模型模块。两边都会用到 `cli.py`、`pipeline.py` 和 `video.py`，建议 B 先提交追踪接口，A 再接多车显示和稳像。要改 CSV 字段时，先一起更新[数据格式](#数据格式)和示例。

## 当前架构

可以直接从原片估速，也可以读取已经保存的像素轨迹。两条路径共用 `Observation`、`MotionEstimator` 和 `write_reports()`。

```mermaid
flowchart TD
    V["视频原片"] --> F["PyAV 解码与时间戳"]
    F --> R["框选单车 · LK 光流 · RANSAC"]
    R --> O["Observation · 原图落地点"]
    O --> C["tracks.csv"]
    C -->|analyze| M["MotionEstimator"]
    F --> P["点选路面参照点"]
    G["ground.json · 米制坐标"] --> P
    P --> S["scene.json · 点对与原图尺寸"]
    S --> H["Scene · 求解单应矩阵 H"]
    H --> M
    O -->|track 带标定| M
    M --> A["State · 位置与速度"]
    A --> B["匀速外推"]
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
| [`__main__.py`](track_prediction/__main__.py) · [cli.py](track_prediction/cli.py) | `main`、`parser`、`run` | 解析三个子命令。视频依赖按需导入，CSV 分析可单独运行 |
| [pipeline.py](track_prediction/pipeline.py) | `calibrate`、`track` | 获取起始帧、创建光流追踪器、串联预览和估计、保存原始轨迹。当前在这里直接构造 `OpticalFlowTracker` |
| [video.py](track_prediction/video.py) | `Frame`、`frames`、`select_vehicle`、`select_scene` | 解码为 BGR，保留视频时间。按窗口缩放比例把点击和框选换回原图像素 |
| [tracking.py](track_prediction/tracking.py) | `VehicleTracker`、`OpticalFlowTracker`、`LostTrack` | 每帧输出所选车辆的一条落地点观测。可靠点过少时终止本次追踪 |
| [geometry.py](track_prediction/geometry.py) | `Scene`、`homography`、`project` | 检查点对、用 NumPy 求单应矩阵，判断像素点是否在标定凸包内 |
| [motion.py](track_prediction/motion.py) | `Observation`、`MotionEstimator.update`、`State.predict` | 按车辆 ID 保存近期观测，分段、估速、匀速外推 |
| [preview.py](track_prediction/preview.py) | `Preview.show`、`_road_view` | 原图叠加、俯视图反向采样、比例尺、历史轨迹、预测点和速度提示 |
| [reports.py](track_prediction/reports.py) | `save_tracks`、`read_tracks`、`write_reports` | 读写像素轨迹，按车辆和连续段匹配未来观测，输出状态和预测表 |

**处理多辆车时要留意 ID。** `analyze` 可以处理交错排列的多个车辆 ID。视频入口每次只手选一辆车，默认 ID 为 `"1"`。当前预览也只维护一条历史轨迹。将两段手选结果直接拼接会造成 ID 冲突。

### 从像素到速度

1. **追踪车身，估计地面位置。** 首帧选框的底边中心作为初始落地点。光流模块在框内去掉一圈边缘后选取最多 120 个角点，用金字塔 Lucas–Kanade 光流寻找下一帧的位置。RANSAC 按 3 像素重投影阈值拟合平移、旋转和统一缩放，再用该变换更新落地点。有效点或内点不足 5 个时停止。遮挡、背景混入和视角变化都可能造成漂移。
2. **求解路面单应矩阵。** 标定点在图像和路面各自归一化后，用直接线性变换法（DLT）构建方程组，通过奇异值分解取解，再反归一化。设 `[a,b,w]ᵀ = H [u,v,1]ᵀ`，路面位置为 `(a/w,b/w)`，单位为米。只对图像标定点凸包内的观测计算速度。车顶和车窗偏离路面，会带来系统误差。
3. **绘制俯视图。** 设 `C` 把米制平面映射到画布，横纵方向使用相同的像素每米比例，Y 轴在画面中向上。为每个画布像素预计算 `(C H)⁻¹` 对应的原图位置，用 `cv2.remap` 双线性采样。立体车身在俯视图里可能拉伸，测量依据是落地点。
4. **用过去的观测估速。** 每辆车分别在最近 0.6 秒内拟合位置随时间变化的直线。至少 3 次观测，跨度达到 0.2 秒后才输出速度。`speed_kmh = 3.6 × √(vx² + vy²)`。间隔超过 0.35 秒或观测越出凸包后重新分段。重新进入时需要重新积累历史。
5. **先预测，再比较。** `State.predict(h)` 使用 `p(t+h) = p(t) + v(t) × h`。报告阶段才查找同车同段的后续位置，目标时刻落在两次观测之间时线性插值。没有后续参照时保留预测，误差留空。程序不跨段补点。

## 实拍操作

### 1. 在桥上先拍一段短片

- 找一段坡度变化小、标线清楚的直路，从高处沿车道斜向下拍。把近处和远处两侧的标线端点都留在画面里，尽量让车身下沿完整可见。
- 优先用三脚架，手持时把前臂靠稳，保持构图和焦距不变。现有程序假设相机固定。桥面振动或手抖明显时，先留一段更稳的素材。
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

要在视频中看效果，给 `track` 提供标定文件，再框选一次车。当前还没有读取已有 CSV 并与原片同步回放的命令。

```powershell
.\.venv\Scripts\python.exe -m track_prediction track --video data/bridge01/road.mp4 --scene data/bridge01/scene.json --start 5 --duration 12 --horizons 0.5 1 2 --limit 50 --out outputs/preview01
```

左图黄线圈出标定范围，右图绿线是走过的路，蓝点是从当前位置外推的轨迹。预览只画 `--horizons` 的第一项，CSV 会记录所有时长。`--limit 50` 表示速度严格大于 50 km/h 时标红，阈值由演示者指定。省略 `--limit` 就不判断超速。

## 数据格式

### 两个 JSON 文件

| 文件 | 谁提供 | 字段和用途 |
| --- | --- | --- |
| [ground.json](examples/ground.json) | A 准备 | `[[X,Y], ...]`，地面坐标，单位 m。数组顺序就是点击顺序 |
| [scene.json](examples/scene.json) | `calibrate` 生成 | `image_size` 为 `[宽,高]`，`image_points` 为原图 `[u,v]`，`ground_m` 为逐一对应的 `[X,Y]`。加载时根据点对重新计算 H |

现有 `scene.json` 没有保存原片名和参考帧时间。请在同目录记下这两项，稳像和复现时要用。

### 三张 CSV 表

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
| `states.csv` | 标定区域内的一次观测 | `time_s, vehicle_id, segment` 标识时间、车和连续段。`x_m, y_m` 是路面位置，`vx_mps, vy_mps` 是速度分量，`speed_kmh` 是车速，`over_limit` 取 0 或 1 |
| `forecasts.csv` | 某一时刻发出的一次指定时长的预测 | `time_s, vehicle_id, segment, horizon_s, target_s` 标识预测。`pred_x_m, pred_y_m` 是预测坐标，`observed_x_m, observed_y_m` 是随后观测，`error_m` 是二者的欧氏距离 |

速度还算不出来时，对应速度列留空。没有速度或没有给阈值时，`over_limit` 留空。视频结尾经常缺少未来位置，这些行的误差留空，不计入平均值。对不同算法使用单独的输出目录，已有同名结果会被覆盖。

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

从这里开始是待开发的内容。下面提到的新文件、参数和记录格式是协作建议，当前 CLI 还不能用 `--tracker` 切换模型。

## 模型接入指南

B 负责这一部分。我们直接加载官方训练好的权重，在本机做推理，无需自己标注训练集或重新训练。先用短视频确认特征点跟得上，再用道路视频看落地点是否稳定。

### B1　准备环境和权重

1. 完成[快速开始](#快速开始)的基础和视频安装。记下 Python 版本、操作系统、显卡型号和驱动。先只装一套 PyTorch，两个点追踪器共用。
2. 在 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 按实际机器选系统和计算平台。下面给出 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/) 中 Windows + CUDA 12.8 的一种组合。另一台电脑按它自己的显卡和驱动选择。
3. 模型源码建议克隆到项目的同级目录，避免把第三方仓库一起提交。下面用可编辑安装，便于核对当前使用的推理代码。若只做一个模型，先装对应仓库即可。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install einops
git clone https://github.com/facebookresearch/co-tracker.git ../co-tracker
git clone https://github.com/google-deepmind/tapnet.git ../tapnet
.\.venv\Scripts\python.exe -m pip install -e ../co-tracker
.\.venv\Scripts\python.exe -m pip install -e "../tapnet[torch]"
New-Item -ItemType Directory -Force weights/cotracker, weights/tapnext, weights/yolo
```

[TAPNet 的安装清单](https://github.com/google-deepmind/tapnet/blob/main/pyproject.toml) 还会引入 JAX 相关依赖。项目计划调用其中的 PyTorch 实现。安装后记录两个仓库的提交号、实际安装的库版本、模型文件名及来源，方便在另一台电脑重建环境。

| 选择 | 权重放置位置 | 什么时候用 |
| --- | --- | --- |
| [CoTracker3 在线权重](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth) | `weights/cotracker/scaled_online.pth` | 按重叠窗口处理，记录窗口结束时刻 |
| [CoTracker3 离线权重](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth) | `weights/cotracker/scaled_offline.pth` | 先看整段轨迹质量，单独报告离线结果 |
| [BootsTAPNext 官方权重](https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz) | `weights/tapnext/bootstapnext_ckpt.npz` | 项目中 TAPNext 的首选配置，逐帧递推 |

上面的目录按手动下载安排。CoTracker3 也可以用 [官方 Torch Hub 入口](https://github.com/facebookresearch/co-tracker/blob/main/hubconf.py) 加载，默认缓存位置与手动下载目录不同。两种方式选一种即可。

### B2　先改追踪器接口

现有 `VehicleTracker.update(frame) -> Observation` 假定一帧进来就有一条结果。接入窗口模型后，刚开始可能没有结果，下一次却返回多帧。加入多车后，同一帧还会有多条观测。

1. 保留 `OpticalFlowTracker` 作为基线。从 `tracking.py` 提取选点和落地点更新函数，让不同方法尽量复用同一组初始点与几何规则。
2. 建议新增 `track_prediction/trackers/`，在 `base.py` 定义公共接口，在 `cotracker.py`、`tapnext.py` 写各自的适配代码。由 `factory.py` 根据配置创建追踪器，按需导入模型依赖。
3. 让 `push(frame)` 返回零到多条带时间的结果，片尾通过 `flush()` 处理最后一个不完整窗口。每条结果保留原帧时间 `time_s`、生成它时看到的最新视频时间 `available_s`、特征点位置和可见性。计算耗时另记，避免与视频时间混用。
4. 过滤不可见点和离群点，沿用基线的相似变换更新初始落地点。可靠点不够时跳过该帧或结束轨迹。把可见性、有效点数和 `available_s` 单独留在诊断记录中，继续导出四列 `tracks.csv`。
5. 在 `cli.py` 增加追踪器、权重路径和设备选项，在 `pipeline.py` 替换写死的光流构造。预览按原帧时间匹配结果，必要时缓存画面。先让光流走通新接口，确保原来的三条命令仍能独立使用。

### B3　接入 CoTracker3

先看 [官方用法](https://github.com/facebookresearch/co-tracker) 和 [预测器源码](https://github.com/facebookresearch/co-tracker/blob/main/cotracker/predictor.py)。选一辆轮廓清楚的车，保存初始框和框内特征点。先用几秒短片，等点和车身对齐后再延长。

1. 从 `Frame.bgr` 取画面，转换成 RGB 浮点张量，保留 0～255 的像素范围。按 `[B,T,3,H,W]` 排列，单段视频 B 为 1。显存紧张时裁出一段能覆盖车辆运动的固定区域，记录裁剪原点和缩放比例。
2. 组装 `[B,N,3]` 查询点，每个点按 `(t,x,y)` 排列。t 是输入片段里的帧序号，例如从原片第 5 秒开始选车，所选首帧的 t 仍是 0。另保留帧序号与视频时间戳的对应表。
3. 用 `CoTrackerPredictor` 配离线权重确认点位和可见性，再用 `CoTrackerOnlinePredictor` 配在线权重。模型设为 `eval()`，在 `torch.inference_mode()` 中运行。单次推理只加载需要的版本。
4. 在线版每段视频先用 `is_first_step=True` 和查询点初始化，这次调用没有轨迹输出。按模型的 `step` 滑动，每次输入最多 `2 × step` 帧。按帧序号去重，片尾只保留真实存在的帧。
5. 把输出点还原到原图，叠回首帧、中间帧和最后一帧。确认点没有整体偏移，转弯、遮挡后没有大批落到背景上。导出独立的像素轨迹和窗口时间记录。

### B4　接入 TAPNext

参考 [DeepMind 的 PyTorch 示例](https://github.com/google-deepmind/tapnet/blob/main/colabs/torch_tapnext_demo.ipynb)、[模型实现](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapnext/tapnext_torch.py) 和 [数据预处理](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/evaluation_datasets.py)。

1. 通过 `tapnet.tapnext.tapnext_torch.TAPNext` 创建 `image_size=(256,256)` 的模型。调用 `tapnext_torch_utils.restore_model_from_jax_checkpoint` 读入 `bootstapnext_ckpt.npz`，再移到所选设备并开启推理模式。
2. 复用 B3 的初始点。先把图像转成 RGB，缩放到模型输入尺寸，按 `pixel / 127.5 − 1` 归一化为浮点数。逐帧输入形状为 `[1,1,256,256,3]`。
3. 查询点按 `(t,y,x)` 排列。首帧传 `query_points`，保存返回的 `tracking_state`。之后每帧把上次的结果传给 `state`，同步更新状态。开始新视频或重新选车时重置。
4. 按官方示例处理可见性，先用 `visible_logits > 0`。交换每个返回点的两个坐标分量，把 `(y,x)` 转回 `(x,y)`，再还原裁剪和缩放。复用 B2 的落地点估计和 CSV 输出。
5. 挑一个横纵坐标差别很大的点检查转换。例如原图点 `(840,210)`，画回原片时应仍在原车身附近。若跑到 `(210,840)` 附近，先检查轴顺序。

| 容易写反的地方 | CoTracker3 | BootsTAPNext |
| --- | --- | --- |
| RGB 张量顺序 | `B,T,3,H,W` | `B,T,H,W,3` |
| 浮点像素范围 | 0 到 255 | −1 到 1 |
| 查询点 | `t,x,y` | `t,y,x` |
| 何时拿到结果 | 离线整段或在线重叠窗口 | 第一帧初始化，之后按帧更新状态 |

### B5　让新车自动加入

先把两种点追踪器在同一辆车上跑通，再接入车辆检测。这样看到漂移时，容易分辨问题出在选框、跟点还是身份关联。

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics
```

1. 按 [YOLO 检测用法](https://docs.ultralytics.com/modes/predict/) 选一份带车辆类别的预训练权重。先画框，核对 `boxes.xyxy`、`boxes.cls` 和 `boxes.conf`。按类别名筛选要研究的小汽车、卡车和公交车。
2. 按 [多目标追踪用法](https://docs.ultralytics.com/modes/track/) 指定 `tracker="bytetrack.yaml"`。逐帧传入同一段连续视频时用 `persist=True`，从 `boxes.id` 读取轨迹编号。处理空检测、未分配 ID 和新视频切换。
3. 先单独保存一组“检测框底边中心”的轨迹。新 ID 出现时再给它选点，以车辆 ID 保存初始框、点集、落地点、上次有效时间和追踪状态。
4. 定期用检测框检查点集是否漂到车外。遮挡时保留短时失联状态，重现后核对位置与 ID，再决定是否重选点。无法确认身份时分开记录两段。第一版可以逐车处理已截好的片段，再考虑同时跟踪多辆车。
5. 找一段两车交错的视频，逐帧检查有无 ID 对调、同车重复编号或离场后仍在报速度。给 A 留下发生问题的时间段，方便双视图回看。

## 图形与运动部分怎么做

A 可以用示例轨迹先做 A2、A4、A5。等实拍视频到了再确定稳像要做到什么程度。每一步保留原有方法，方便在相同输入上对照。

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

1. 以标定用的那一帧为参考，挑分布在不同车道和远近位置的静态路面角点。遮掉车辆、树木和桥栏，保留几处静止点专用于检查。
2. 用光流或特征匹配找出当前帧和参考帧的对应点，用 RANSAC 求从当前帧到参考帧的矩阵 `S_t`。记录内点数量、空间分布和对齐残差。匹配不足或矩阵异常时标记该帧不可用。
3. 将当前帧落地点变换到参考帧，再调用现有 `Scene.contains` 和 `project`。投影关系是 `H × S_t`。如果缓存对齐后的轨迹，另存为 `tracks_aligned.csv`，保留原始文件。
4. 俯视图同样需要按帧更新映射，原图标定边界则用 `S_t` 的逆变换画回当前帧。对比校正前后保留检查点的漂移。若原片本来就稳定，保留不做校正的结果作对照。

### A4　加入卡尔曼滤波

1. 保留当前 0.6 秒窗口拟合。为每个 `(vehicle_id, segment)` 独立维护状态 `[X,Y,Vx,Vy]` 和协方差。位置从第一条观测初始化，速度可由前几次有效观测估计。
2. 用相邻时间戳求实际 `Δt`，更新状态转移矩阵和过程噪声。先预测，再用这次测到的米制坐标修正。预测原理和矩阵见[卡尔曼滤波一节](docs/how-it-works.md#卡尔曼滤波怎样估计车速)。
3. 先用静止点抖动或手工标注偏差估计测量噪声，再看加减速片段，调节过程噪声。短时缺测可只预测并标明来源。长时中断、车辆换 ID 或出界后重置。
4. 画出逐帧差分、当前窗口拟合和滤波三条速度曲线。匀速段比较波动，刹车段比较响应延迟。有条件时加入独立速度参考。

### A5　补充预测和回放

1. 保留匀速模型 CV。给匀加速模型 CA 增加 `ax, ay`，用过去的观测估计加速度。避免直接对有抖动的位置连做两次差分。
2. 对同一预测起点分别输出 0.5、1、2 秒的预测。不同方法分目录保存，或在新报告中增加方法字段。预测时复制当前状态，别让面向未来的计算改写下一帧要用的滤波器。
3. 将 `Preview` 的单条历史改为按车辆和段号索引。先画历史实线与预测虚线，等到目标时间再画对应观测点和误差线。支持暂停、逐帧和选择车辆后，再加速度曲线及演示视频导出。
4. 先完成两栏回放。时间充足再考虑 PySide6 桌面界面、OpenGL 三维车辆回放或转弯模型。当前只实现了 OpenCV 窗口预览。

## 联调与实验

### 先约好哪一帧可以用来预测

假设在第 5 秒预报第 5.5 秒的位置。哪怕预测函数只用了前 5 秒的轨迹，如果这些轨迹经过了包含第 5.5 秒画面的整段离线追踪，预测已经用到了未来信息。

- TAPNext 和光流按顺序处理到时刻 t 后立即保存预测。CoTracker3 在线版可以先只在每个窗口的末帧发出预测，比较时其他方法也取相同的起点。
- 窗口较早帧的修订结果可用于回放。只允许用截至预测发出时已经看到的帧更新历史。若预测起点为 t，则输入的 `available_s` 必须不晚于 t。四列轨迹表没有这个信息，要同时保留 B2 的诊断记录。
- 离线整段结果单列为轨迹重建实验。后续观测和人工标注只在评分时读取。**现在的 `analyze` 无法判断外部轨迹有没有用到未来帧。**

### 每次只改一个条件

| 想回答的问题 | 控制方法 | 记录什么 |
| --- | --- | --- |
| 透视校正有多大作用 | 同一辆车经过远近两段，比较图像与路面位移 | 像素每秒、米每秒、未参与标定的距离误差 |
| 加入点追踪效果如何 | 同一片段保留框底中心基线。光流、CoTracker3、TAPNext 使用相同车辆、初始点和标定 | 可用帧占比、标注帧位置误差、遮挡后恢复、ID 变化 |
| 稳像与滤波各改善了什么 | 同一条轨迹逐项开关稳像与滤波 | 静态点残差、匀速波动、减速滞后 |
| 未来位置预报得准吗 | 同一批起点，CV 与 CA 使用相同观测历史和评价坐标 | 各时长的终点距离误差、有效样本数、缺失比例 |
| 运行成本如何 | 同一设备、相同分辨率与点数，分开记录预热和正式推理 | 处理 FPS、首个结果等待时间、逐帧或窗口延迟、峰值显存 |

当前 `error_m` 比较的是预测与**同一追踪器的后续观测**。两个追踪器都可能有偏差。跨方法排名时尽量统一使用独立人工标注或同一份参考轨迹，并另外报告各方法跟丢了多少帧。没有独立测速真值时，可以报告稳定性和预测偏差。要给出绝对车速误差，需用同步、同路段的独立测速记录，或按 [BrnoCompSpeed](https://github.com/JakubSochor/BrnoCompSpeed) 的标定和评测规则另做实验。

### 准备交作业

- [ ] 换一台电脑，按文档从合成数据开始，确认无需模型也可生成两张报告。
- [ ] 选一段完整实拍，保留原片、标定、初始选点、三种跟踪结果和运行参数。两人用同一份输入复算。
- [ ] 留一段未参与调参的视频做最终展示。至少展示一次直行、一次减速或变道，再解释一个遮挡或漂移案例。
- [ ] 整理双视图演示、实验表和课程报告，注明自写算法、调用的库、模型权重、参考数据来源和适用条件。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 另一台电脑缺 `cv2` 或 `av` | 用运行程序的同一个解释器安装 `".[video]"`。视频交互需要支持窗口的 OpenCV |
| `--tracker` 无法识别 | 当前只支持光流，B2 的模型选择参数仍待实现 |
| 框选后很快丢失目标 | 改选更清晰的起始帧，收紧车框避开背景，检查车身是否有足够角点 |
| 有 `tracks.csv`，却没有可分析的观测 | 检查标定凸包、原片分辨率、裁剪偏移和坐标顺序。`track` 会先保存像素轨迹 |
| 速度列一直为空 | 检查同一个 ID 是否连续出现，时间单位是否为秒，是否反复出界或间隔超过 0.35 秒 |
| 速度平稳却整体偏大或偏小 | 核对米与厘米、道路尺寸、视频是否变速，以及落地点是否跟到车身高处 |
| 2 秒预测没有误差值 | 查看该车在同一段中是否还有至少 2 秒后续观测，或先比较 0.5 秒预测 |
| 两台电脑的结果对不上 | 先核对同一帧的时间、ID 和像素，再看标定和模型版本。检查是否重复做了稳像 |
