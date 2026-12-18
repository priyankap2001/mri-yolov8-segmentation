import os

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs", "segment")
DATA = os.path.join(ROOT, "data.yaml")


def main():
    model = YOLO(os.path.join(RUNS, "train", "weights", "best.pt"))

    metrics = model.val(data=DATA, imgsz=640, batch=4, device="cpu",
                        project=RUNS, name="val", exist_ok=True)
    print("\n===== Validation results (masks) =====")
    print(f"Mask precision : {metrics.seg.mp:.3f}")
    print(f"Mask recall    : {metrics.seg.mr:.3f}")
    print(f"Mask mAP50     : {metrics.seg.map50:.3f}")
    print(f"Mask mAP50-95  : {metrics.seg.map:.3f}")
    print(f"Speed (ms/img) : {metrics.speed}")

    # draw predicted masks on the validation images
    model.predict(source=os.path.join(ROOT, "MRI", "images", "val"), imgsz=640, conf=0.25, save=True,
                  project=RUNS, name="predict", exist_ok=True)
    print("Prediction images saved in runs/segment/predict/")


if __name__ == "__main__":
    main()
