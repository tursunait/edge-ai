"""Continue fine-tuning YOLOv9-tiny on the squirrel/rabbit dataset from the epoch-6 checkpoint."""
from ultralytics import YOLO
model = YOLO("runs/detect/runs/sq_v9t/weights/last.pt")
model.train(data="data/data_abs.yaml", epochs=8, imgsz=416, batch=16, workers=2, device="cpu",
            seed=0, deterministic=True, project="runs", name="sq_v9t_ft", exist_ok=True,
            plots=False, lr0=0.002, warmup_epochs=0, verbose=False)
