import os
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs", "segment")
DATA = os.path.join(ROOT, "data.yaml")
def main():
    model = YOLO("yolov8n-seg.pt")
    model.info()
    model.train(
        data=DATA,
        epochs=50,
        imgsz=640,
        batch=4,
        device="cpu",
        seed=42,
        project=RUNS,
        name="train",
        exist_ok=True,
    )
if __name__ == "__main__":
    main()
