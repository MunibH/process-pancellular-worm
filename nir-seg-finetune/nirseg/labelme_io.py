"""Binary masks <-> labelme polygon JSON."""
import json
import os
from pathlib import Path

import cv2
import numpy as np


def masks_to_labelme(masks, image_path, image_shape, output_json_path, labels=None,
                     epsilon_ratio=0.0007):
    """Write a labelme JSON with one polygon per external contour of each mask.

    epsilon_ratio controls polygon simplification (smaller = more vertices).
    `imageData` is None so labelme loads the PNG sitting next to the JSON.
    """
    h, w = image_shape[:2]
    labels = labels or [f"object_{i}" for i in range(len(masks))]
    shapes = []
    for mask, lab in zip(masks, labels):
        contours, _ = cv2.findContours(np.asarray(mask, np.uint8) * 255,
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if len(c) < 3:
                continue
            approx = cv2.approxPolyDP(c, epsilon_ratio * cv2.arcLength(c, True), True)
            if len(approx) < 3:
                continue
            shapes.append({"label": lab, "points": approx.reshape(-1, 2).tolist(),
                           "group_id": None, "description": "", "shape_type": "polygon",
                           "flags": {}, "mask": None})
    data = {"version": "5.0.1", "flags": {}, "shapes": shapes,
            "imagePath": os.path.basename(str(image_path)), "imageData": None,
            "imageHeight": int(h), "imageWidth": int(w)}
    Path(output_json_path).write_text(json.dumps(data, indent=2))
    return data


def labelme_to_mask(json_path, shape=None):
    """Rasterize every polygon in a labelme JSON into one uint8 {0,1} mask.

    Returns (mask, info) where info has n_polygons, n_skipped (non-polygon shapes),
    labels and the (H, W) recorded in the JSON.
    """
    ann = json.loads(Path(json_path).read_text())
    h, w = int(ann["imageHeight"]), int(ann["imageWidth"])
    if shape is not None:
        h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    n_poly = n_skip = 0
    labels = set()
    for s in ann.get("shapes", []):
        if s.get("shape_type", "polygon") != "polygon" or len(s["points"]) < 3:
            n_skip += 1
            continue
        pts = np.round(np.asarray(s["points"], dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        n_poly += 1
        labels.add(s.get("label", ""))
    info = {"n_polygons": n_poly, "n_skipped_shapes": n_skip, "labels": sorted(labels),
            "json_hw": (int(ann["imageHeight"]), int(ann["imageWidth"]))}
    return mask, info
