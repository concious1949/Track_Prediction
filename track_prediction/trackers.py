"""Optional neural backends for the shared contact-point estimators."""

from pathlib import Path


def load_tracker(name, weights, device, *, reseed=False):
    if reseed and name != "tapnext":
        raise ValueError("--tapnext-reseed 只能和 --tracker tapnext 一起使用。")
    if name == "lk":
        return None
    if name in ("cotracker3", "cotracker3-long"):
        from .cotracker3 import CoTracker3, LongCoTracker3

        cls = LongCoTracker3 if name == "cotracker3-long" else CoTracker3
        return cls(weights or Path("weights/scaled_offline.pth"), device)
    if name == "tapnext":
        from .tapnext import TAPNext

        return TAPNext(weights or Path("weights/tapnext/bootstapnext_ckpt.npz"), device, reseed=reseed)
    raise ValueError(f"未知追踪器 {name}")
