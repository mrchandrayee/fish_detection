"""Bounding-box geometry helpers."""
from typing import Iterable
import numpy as np


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def merge_overlapping_boxes(detections, merge_iou=0.75):
    """
    Merge near-identical boxes. Each detection is a dict with xyxy, conf,
    cls and optional track_id. Detections are grouped greedily by IoU.
    The highest-confidence box supplies class and track ID; coordinates
    are confidence-weighted.
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: float(d["conf"]), reverse=True)
    groups = []
    for det in ordered:
        target = None
        for group in groups:
            if box_iou(det["xyxy"], group[0]["xyxy"]) >= merge_iou:
                target = group
                break
        if target is None:
            groups.append([det])
        else:
            target.append(det)

    merged = []
    for group in groups:
        weights = np.array([max(float(x["conf"]), 1e-4) for x in group])
        boxes = np.array([x["xyxy"] for x in group], dtype=float)
        box = np.average(boxes, axis=0, weights=weights).tolist()
        best = max(group, key=lambda x: float(x["conf"]))
        item = dict(best)
        item["xyxy"] = box
        merged.append(item)
    return merged


def valid_box(box, width, height, max_box_ratio=0.80):
    x1, y1, x2, y2 = map(float, box)
    w, h = max(0, x2 - x1), max(0, y2 - y1)
    if w < 2 or h < 2:
        return False
    return (w * h) / max(1, width * height) <= max_box_ratio
