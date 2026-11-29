"""Candidate baseline: Ultralytics YOLO26-P2 built from YAML, trained from random init (pretrained=False, no weight download).
Local comparison only. Usage: python train_yolo_scratch.py --epochs 1 --fraction 0.1"""
import argparse
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--imgsz", type=int, default=1024)
ap.add_argument("--name", default="yolo26p2_scratch")
a = ap.parse_args()
model = YOLO("yolo26-p2.yaml")  # architecture only; no .pt weights are loaded
model.train(data="data/yolo/set_a.yaml", epochs=a.epochs, fraction=a.fraction, imgsz=a.imgsz, batch=a.batch,
            pretrained=False, amp=False, plots=False, workers=0, device=0, seed=42, deterministic=True,
            project="outputs/yolo", name=a.name, exist_ok=True, val=True)
