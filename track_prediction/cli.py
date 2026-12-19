"""Command line entry points for calibration, tracking and offline analysis."""

import argparse
import math
from pathlib import Path

from .geometry import Scene
from .motion import MotionEstimator
from .reports import read_tracks, write_reports
from .trackers.factory import TRACKERS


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
    track = commands.add_parser("track", help="追踪车辆并预览测速与预测结果")
    track.add_argument("--duration", type=positive, default=15, help="处理时长，默认 15 秒")
    track.add_argument(
        "--tracker", choices=TRACKERS, default="optical_flow",
        help="追踪器：光流基线、CoTracker3 在线/离线、TAPNext，或 YOLO+ByteTrack 检测基线",
    )
    track.add_argument(
        "--weights", type=Path,
        help="模型权重路径；省略时使用项目 weights/ 下的默认权重",
    )
    track.add_argument(
        "--device", default="auto",
        help="推理设备，例如 auto、cpu、cuda:0；光流基线忽略此项",
    )
    analyze = commands.add_parser("analyze", help="从像素轨迹 CSV 计算速度和预测误差")
    analyze.add_argument("--tracks", type=Path, required=True, help="输入像素轨迹 CSV")
    analyze.add_argument("--scene", type=Path, required=True, help="标定 JSON")
    track.add_argument("--scene", type=Path, help="标定 JSON，省略时仅保存像素轨迹")
    for cmd in (cal, track):
        cmd.add_argument("--video", type=Path, required=True, help="原始视频")
        cmd.add_argument("--start", type=nonnegative, default=0, help="起始秒数")
    for cmd in (track, analyze):
        cmd.add_argument("--out", type=Path, required=True, help="输出目录")
        cmd.add_argument("--limit", type=positive, help="演示阈值，单位 km/h")
        cmd.add_argument("--horizons", type=positive, nargs="+", default=[0.5, 1.0, 2.0],
                         help="预测时长，单位秒。预览显示第一项")
    return root


def run(args):
    if args.command == "calibrate":
        from .pipeline import calibrate

        calibrate(args.video, args.start, args.ground, args.out)
        return

    scene = Scene.load(args.scene) if args.scene else None
    if args.command == "track":
        from .pipeline import track

        states = track(args.video, args.start, args.duration, scene, args.out,
                       args.horizons[0], args.limit, tracker_name=args.tracker,
                       weights=args.weights, device=args.device)
        if scene is None:
            return
    else:
        estimator = MotionEstimator(scene)
        states = []
        for obs in read_tracks(args.tracks):
            state = estimator.update(obs)
            if state is not None:
                states.append(state)
    write_reports(args.out, states, args.horizons, args.limit)


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except ModuleNotFoundError as exc:
        if exc.name in {"av", "cv2"}:
            cli.error('视频功能需要额外依赖，请执行 python -m pip install -e ".[video]"')
        if exc.name in {"torch", "torchvision", "einops", "ultralytics",
                        "cotracker", "tapnet"}:
            cli.error('模型追踪需要额外依赖，请按 README 的“模型接入指南”配置环境')
        raise
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    return 0
