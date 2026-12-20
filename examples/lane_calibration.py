"""Calibrate one roadway from two parallel, level dashes. Fit near, check far."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from track_prediction.geometry import Scene, homography, project
from track_prediction.video import frames


def fit_with_edges(anchors, target, edges):
    """Fit a finite longitudinal vanishing point, then a constrained road homography."""
    segments = np.concatenate([edges, anchors.reshape(2, 2, 2)])
    line = np.cross(np.column_stack([segments[:, 0], np.ones(len(segments))]),
                    np.column_stack([segments[:, 1], np.ones(len(segments))]))
    lengths = np.linalg.norm(line[:, :2], axis=1)
    if np.min(lengths) < 1:
        raise ValueError("车道线的两个端点重合。")
    line /= lengths[:, None]
    vp, _, rank, _ = np.linalg.lstsq(line[:, :2], -line[:, 2], rcond=None)
    if rank < 2:
        raise ValueError("无法确定行车方向的消失点。")

    # H_ground_to_image = [a, gain * (u_vp,v_vp,1), (cx,cy,1)].
    # Eliminate homogeneous division for each of the four image correspondences.
    design = np.zeros((8, 6))
    for i, (pixel, (x, y)) in enumerate(zip(anchors, target)):
        block = design[2*i:2*i+2]
        block[:, :2] = np.eye(2)*x
        block[:, 2] = -x*pixel
        block[:, 3] = y*(vp-pixel)
        block[:, 4:] = np.eye(2)
    params, _, rank, _ = np.linalg.lstsq(design, anchors.ravel(), rcond=None)
    if rank != 6:
        raise ValueError("车道线和虚线测点不足以确定投影。")
    camera = np.column_stack([params[:3], np.r_[vp, 1]*params[3], np.r_[params[4:], 1.]])
    return np.linalg.inv(camera), vp


def calibrate(config):
    w, h = config["image_size"]
    length, gap = config["dash_m"], config["lane_m"]
    if not (0 < length < 100 and 0 < gap < 100):
        raise ValueError("请给出虚线实段长度和两条分道线的中心距。")
    anchors = np.array(config["control_px"], float)
    test = np.array(config["check_px"], float)
    for group in (anchors, test):
        if group.shape != (4, 2) or not np.isfinite(group).all() or np.any(group < 0) or np.any(group >= [w, h]):
            raise ValueError("每组需给出四个画面内的端点，按左远、左近、右远、右近排列。")
    if any(np.min(np.linalg.norm(anchors-p, axis=1)) < 1 for p in test):
        raise ValueError("请保留另一对虚线作独立检查。")
    target = np.array([[0, length], [0, 0], [gap, length], [gap, 0]])
    baseline = homography(anchors, target)
    edges = np.array(config["edge_px"], float)
    if (edges.shape != (2, 2, 2) or not np.isfinite(edges).all()
            or np.any(edges < 0) or np.any(edges >= [w, h])):
        raise ValueError("请给出原图两条实线各自的首尾像素坐标。")
    transform, vp = fit_with_edges(anchors, target, edges)
    left, bottom, right, top = config["bounds_m"]
    if not (left <= 0 < gap <= right and bottom <= 0 < length <= top):
        raise ValueError("路面范围应包含标定点。")
    bounds = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    inverse = np.linalg.inv(transform)
    z = bounds @ inverse[2, :2] + inverse[2, 2]
    if z.min() <= 0 <= z.max():
        raise ValueError("范围跨过消失线。")
    # Materialize the clipped measurement polygon in Scene format. Only the four
    # near endpoints and the axial lines determine the fit, never the check set.
    rect = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    _, hull = cv2.intersectConvexConvex(np.float32(project(inverse, bounds)), rect)
    pixels = np.clip(hull.reshape(-1, 2), [0, 0], [w-1, h-1])
    note = f"右侧主路单独试标定。假设虚线实段长 {length:g} 米、两条线中心距 {gap:g} 米，未实测。"
    scene = Scene((w, h), pixels, project(transform, pixels), config["reference_s"], note)
    residual = np.linalg.norm(project(inverse, target)-anchors, axis=1)
    if residual.max() > 3:
        raise ValueError("实线方向与虚线标定不一致，请检查参考帧和端点顺序。")
    check = project(scene.h, test)
    lengths = np.linalg.norm(check[::2]-check[1::2], axis=1)
    widths = np.linalg.norm(check[:2]-check[2:], axis=1)
    metrics = {"edge_px": edges.tolist(), "vanishing_px": vp.tolist(),
               "reprojection_px": residual.tolist(),
               "edge_lateral_change_before_m": np.abs(np.diff(project(baseline, edges)[:, :, 0], axis=1)).ravel().tolist(),
               "edge_lateral_change_after_m": np.abs(np.diff(project(scene.h, edges)[:, :, 0], axis=1)).ravel().tolist(),
               "control_px": anchors.tolist(), "control_m": target.tolist(),
               "check_px": test.tolist(), "check_m": check.tolist(),
               "check_length_m": lengths.tolist(), "check_spacing_m": widths.tolist(),
               "length_assumed_m": length, "spacing_assumed_m": gap,
               "reference_s": scene.reference_s, "pixel_to_road": scene.h.tolist()}
    return scene, metrics


def main():
    parser = argparse.ArgumentParser(description="用两条等长且端点对齐的平行虚线做试标定")
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
    scene, metrics = calibrate(config)
    ref = next(frames(args.video, scene.reference_s))
    if abs(ref.time_s - scene.reference_s) > .001 or ref.size != scene.image_size:
        raise ValueError("标定帧或原片分辨率不一致。")
    args.out.mkdir(parents=True, exist_ok=True)
    scene.save(args.out / "scene.json")
    (args.out / "check.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    image = ref.bgr.copy()
    cv2.polylines(image, [np.rint(scene.hull).astype(np.int32)], True, (255, 200, 80), 2, cv2.LINE_AA)
    for a, b in np.rint(config["edge_px"]).astype(int):
        cv2.line(image, a, b, (246, 181, 244), 2, cv2.LINE_AA)
    for key, color, label in [("control_px", (55, 215, 255), "FIT"),
                              ("check_px", (170, 255, 41), "CHECK")]:
        pts = np.rint(config[key]).astype(int)
        for i in (0, 2):
            cv2.line(image, pts[i], pts[i+1], color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(image, p, 5, (25, 34, 42), -1, cv2.LINE_AA)
            cv2.circle(image, p, 4, color, -1, cv2.LINE_AA)
        for width, ink in [(4, (12, 16, 20)), (1, color)]:
            cv2.putText(image, label, pts[0]+[-59, 6], 0, .55, ink, width, cv2.LINE_AA)
    (args.out / "reference.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
    print("远处虚线实段长度估计", metrics["check_length_m"])
    print("两端间距估计", metrics["check_spacing_m"])


if __name__ == "__main__":
    main()
