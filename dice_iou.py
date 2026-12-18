"""
Step 4 - Dice coefficient and IoU on the validation images.

Compares the predicted masks of the trained model with the CVAT polygons.
Run after train.py:   python dice_iou.py
Output: a table per image + the mean Dice and IoU (screenshot this for the report)
"""
import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(ROOT, "runs", "segment", "train", "weights", "best.pt")
VAL_IMG = os.path.join(ROOT, "MRI", "images", "val")
VAL_LBL = os.path.join(ROOT, "MRI", "labels", "val")
NAMES = ["glioma", "meningioma", "pituitary"]
CONF = 0.25


def gt_mask(label_path, h, w):
    """Draw the CVAT polygon(s) of one image into a binary mask; return mask and class id."""
    mask = np.zeros((h, w), np.uint8)
    cls = None
    for line in open(label_path).read().splitlines():
        v = line.split()
        if not v:
            continue
        cls = int(v[0])
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool), cls


def dice_iou(pred, true):
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    total = pred.sum() + true.sum()
    dice = 2 * inter / total if total else 1.0
    iou = inter / union if union else 1.0
    return dice, iou


def main():
    model = YOLO(WEIGHTS)
    rows = []
    print(f"{'image':16s}{'true class':>12s}{'top prediction':>16s}{'Dice':>8s}{'IoU':>8s}")
    for img_path in sorted(glob.glob(os.path.join(VAL_IMG, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        h, w = cv2.imread(img_path).shape[:2]
        true, cls = gt_mask(os.path.join(VAL_LBL, stem + ".txt"), h, w)

        r = model.predict(img_path, imgsz=640, conf=CONF, retina_masks=True, verbose=False)[0]
        pred = np.zeros((h, w), bool)
        top = "none"
        if r.masks is not None:
            m = r.masks.data.cpu().numpy() > 0.5          # one mask per predicted object
            m = np.array([cv2.resize(x.astype(np.uint8), (w, h)) > 0 for x in m])
            pred = m.any(axis=0)                          # region found, whatever the label
            top = NAMES[int(r.boxes.cls[r.boxes.conf.argmax()])]

        d, i = dice_iou(pred, true)
        rows.append((d, i))
        print(f"{stem:16s}{NAMES[cls]:>12s}{top:>16s}{d:8.3f}{i:8.3f}")

    d, i = np.mean(rows, axis=0)
    print(f"\nMean Dice: {d:.3f}")
    print(f"Mean IoU : {i:.3f}")
    print(f"(confidence threshold {CONF}, {len(rows)} validation images)")


if __name__ == "__main__":
    main()
