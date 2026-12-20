"""Command line entry points for calibration, tracking and offline analysis."""

import argparse
import math
from pathlib import Path

from .geometry import Scene
from .motion import MotionEstimator
from .reports import read_tracks, write_reports


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("请输入非负有限数值。")
    return number


def positive(value):
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("请输入大于零的数值。")
    return number


def parser():
    root = argparse.ArgumentParser(description="车辆测速与短时轨迹预测")
    commands = root.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate", help="按给定路面坐标依次点击标定点")
    cal.add_argument("--ground", type=Path, required=True, help="米制路面点 JSON")
    cal.add_argument("--out", type=Path, required=True, help="输出标定 JSON 路径")
    track = commands.add_parser("track", help="手选车辆，追踪并预览测速与预测结果")
    track.add_argument("--duration", type=positive, default=15, help="处理时长，默认 15 秒")
    track.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                       help="原图首帧的车辆框，省略时手动选择")
    track.add_argument("--no-preview", action="store_true", help="不弹出窗口，需指定 --box")
    track.add_argument("--save-preview", action="store_true", help="输出无声视频 preview.mp4")
    track.add_argument("--save-replay", action="store_true", help="导出交互式回放 replay.html，需标定")
    replay = commands.add_parser("replay", help="从一次或多次单车追踪结果生成离线回放")
    replay.add_argument("--video", type=Path, required=True, help="各片段共用的原片")
    replay.add_argument("--scene", type=Path, required=True, help="标定 JSON")
    replay.add_argument("--runs", type=Path, required=True, nargs="+", help="各辆车的 track 输出目录")
    replay.add_argument("--labels", nargs="+", help="与各目录一一对应的标签")
    replay.add_argument("--title", default="车辆轨迹回放", help="回放页面标题")
    replay.add_argument("--out", type=Path, required=True, help="输出 HTML 文件")
    multi = commands.add_parser("multi", help="用 YOLOX 自动追踪整段视频中的多辆车")
    multi.add_argument("--video", type=Path, required=True, help="原始视频")
    multi.add_argument("--scene", type=Path, required=True, help="标定 JSON，需提供参考时间")
    multi.add_argument("--weights", type=Path, default=Path("weights/object_detection_yolox_2022nov.onnx"),
                       help="OpenCV Zoo YOLOX 模型文件")
    area = multi.add_mutually_exclusive_group()
    area.add_argument("--main-scene", type=Path, help="右侧主路的独立标定，须包含 reference_s")
    multi.add_argument("--main-regions", type=Path, help="右侧参考帧的静态背景与检查区")
    multi.add_argument("--no-reconnect", action="store_true", help="对照实验，关闭离线轨迹重连与弱静态框过滤")
    area.add_argument("--extra-zone", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                       help="额外外推区的米制范围，默认关闭，要求与标定区共面")
    cache = multi.add_mutually_exclusive_group()
    cache.add_argument("--reuse", action="store_true", help="复用同一原片与标定的检测和稳像 CSV")
    cache.add_argument("--reuse-from", type=Path, help="从另一份 multi 输出复用检测和稳像，保留原结果")
    multi.add_argument("--tapnext-reseed", action="store_true",
                       help="TAPNext 对照实验，每帧与 LK 同样重选角点，默认按车辆保留状态")
    for cmd in (track, multi):
        cmd.add_argument("--tracker", choices=("lk", "cotracker3", "cotracker3-long", "tapnext"), default="lk",
                         help="默认 LK 光流，cotracker3-long 跨窗口保留同一组车身点")
        cmd.add_argument("--tracker-weights", type=Path,
                         help="点追踪权重，默认按所选模型查找，与 YOLOX 的 --weights 分开")
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                         help="点追踪模型的推理设备，默认优先使用 CUDA")
    analyze = commands.add_parser("analyze", help="从像素轨迹 CSV 计算速度和预测误差")
    analyze.add_argument("--video", type=Path, help="对已有原图轨迹做稳像时提供原片")
    analyze.add_argument("--tracks", type=Path, required=True, help="输入像素轨迹 CSV")
    analyze.add_argument("--scene", type=Path, required=True, help="标定 JSON")
    track.add_argument("--scene", type=Path, help="标定 JSON，省略时仅保存像素轨迹")
    for cmd in (cal, track):
        cmd.add_argument("--video", type=Path, required=True, help="原始视频")
        cmd.add_argument("--start", type=nonnegative, default=0, help="起始秒数")
    for cmd in (track, analyze):
        cmd.add_argument("--stabilize", action="store_true", help="将原图观测对齐到标定帧")
    for cmd in (track, analyze, multi):
        cmd.add_argument("--reference", type=nonnegative, help="旧标定文件的参考帧秒数")
        cmd.add_argument("--regions", type=Path, help="可选的固定背景和独立检查区域 JSON")
        cmd.add_argument("--out", type=Path, required=True, help="输出目录")
        cmd.add_argument("--limit", type=positive, help="演示阈值，单位 km/h")
        cmd.add_argument("--model", choices=("cv", "ca"), default="cv",
                         help="运动模型，cv 匀速（默认），ca 匀加速")
        cmd.add_argument("--kalman", action="store_true", help="用卡尔曼滤波估计路面运动状态")
        cmd.add_argument("--horizons", type=positive, nargs="+", default=[0.5, 1.0, 2.0],
                         help="预测时长，单位秒。预览显示第一项")
    return root


def run(args):
    if args.command == "calibrate":
        from .pipeline import calibrate

        calibrate(args.video, args.start, args.ground, args.out)
        return

    scene = Scene.load(args.scene) if args.scene else None
    if scene is not None and scene.scale_note:
        print(f"标定说明　{scene.scale_note}")
    if args.command == "multi":
        from .multi import run_multi

        run_multi(args, scene)
        return
    if args.command == "replay":
        from .replay import export_replay

        export_replay(args.video, scene, args.runs, args.out, args.labels, title=args.title)
        return
    if args.command == "track" and args.save_replay and scene is None:
        raise ValueError("--save-replay 需要 --scene 标定文件。")
    if not args.stabilize and (args.reference is not None or args.regions is not None):
        raise ValueError("--reference 和 --regions 需与 --stabilize 一起使用。")
    stabilizer = None
    if args.stabilize:
        if args.video is None:
            raise ValueError("对原始轨迹稳像需要 --video 原片。")
        if args.command == "analyze" and args.tracks.name == "tracks_aligned.csv":
            raise ValueError("输入已经对齐，请去掉 --stabilize 或使用原始 tracks.csv。")
        from .stabilization import make_stabilizer

        stabilizer = make_stabilizer(args.video, scene, args.reference, args.regions)
    if args.command == "track":
        from .pipeline import track

        states = track(args.video, args.start, args.duration, scene, args.out,
                       args.horizons[0], args.limit, model=args.model, kalman=args.kalman,
                       stabilizer=stabilizer, box=args.box, display=not args.no_preview,
                       save_preview=args.save_preview, tracker_name=args.tracker,
                       tracker_weights=args.tracker_weights, device=args.device)
        if scene is None:
            return
    else:
        estimator = MotionEstimator(scene, model=args.model, kalman=args.kalman)
        states = []
        observations = read_tracks(args.tracks)
        if stabilizer is not None:
            from .stabilization import align_tracks, save_results

            observations, diagnostics = align_tracks(args.video, observations, stabilizer)
            save_results(args.out, observations, diagnostics)
        for obs in observations:
            state = estimator.update(obs)
            if state is not None:
                states.append(state)
    write_reports(args.out, states, args.horizons, args.limit)
    if args.command == "track" and args.save_replay:
        from .replay import export_replay

        export_replay(args.video, scene, [args.out], args.out / "replay.html",
                      stabilized=args.stabilize)


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except ModuleNotFoundError as exc:
        if exc.name not in {"av", "cv2"}:
            raise
        cli.error('视频功能需要额外依赖，请执行 python -m pip install -e ".[video]"')
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    return 0
