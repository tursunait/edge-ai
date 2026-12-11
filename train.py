"""Fine-tune YOLOv9-tiny on the squirrel/rabbit dataset (CPU stand-in for the original YOLOv9c best.pt)."""
import sys
from ultralytics import YOLO
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
model = YOLO("yolov9t.pt")
model.train(data="data/data_abs.yaml", epochs=epochs, imgsz=416, batch=16, workers=2,
            device="cpu", seed=0, deterministic=True, project="runs", name="sq_v9t",
            exist_ok=True, plots=False, patience=50, verbose=False)
