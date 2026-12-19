"""Create a tracker by name and resolve project-local model weights."""

from pathlib import Path

TRACKERS = ("optical_flow", "cotracker_online", "cotracker_offline", "tapnext", "yolo")

_WEIGHTS = {
    "cotracker_online": Path("weights/cotracker/scaled_online.pth"),
    "cotracker_offline": Path("weights/cotracker/scaled_offline.pth"),
    "tapnext": Path("weights/tapnext/bootstapnext_ckpt.npz"),
    "yolo": Path("weights/yolo/yolo11n.pt"),
}


def needs_box(name) -> bool:
    return name != "yolo"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_weights(name):
    relative = _WEIGHTS.get(name)
    return None if relative is None else project_root() / relative


def create_tracker(name, first_frame, *, box=None, weights=None, device="auto",
                   vehicle_id="1"):
    if name not in TRACKERS:
        raise ValueError(f"未知追踪器 {name!r}，可选：{', '.join(TRACKERS)}")
    if needs_box(name) and box is None:
        raise ValueError("该追踪器需要车辆选框。")
    if name == "optical_flow":
        from .optical_flow import OpticalFlowTracker
        return OpticalFlowTracker(box, vehicle_id)
    path = Path(weights) if weights is not None else default_weights(name)
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"找不到权重文件 {path}。请按 README 的模型接入指南下载，或用 --weights 指定路径。"
        )
    if name in {"cotracker_online", "cotracker_offline"}:
        from .cotracker import CoTrackerTracker
        return CoTrackerTracker(
            box, path, mode=name.split("_", 1)[1], device=device,
            vehicle_id=vehicle_id,
        )
    if name == "tapnext":
        from .tapnext import TapNextTracker
        return TapNextTracker(box, path, device=device, vehicle_id=vehicle_id)
    from .yolo import YoloByteTrackTracker
    return YoloByteTrackTracker(path, device=device)
