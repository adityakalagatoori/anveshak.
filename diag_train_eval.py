"""Diagnostic (read-only): score the Set A checkpoint on a few TRAINING tiles (no augmentation).
If training tiles also score ~0, the problem is decoding/evaluation, not generalisation."""
import torch
from torch.utils.data import DataLoader
from dataset import Round1RemoteSensingDataset, is_val_id
from engine import build_model, conformal_unknown_threshold, evaluate, load_merged_config, DEFAULT_TH
from pathlib import Path
cfg = load_merged_config("round1_set_a.yaml")
dev = torch.device("cuda")
classes = [l.strip() for l in open("data/prepared/classes_A.txt", encoding="utf-8") if l.strip()]
ck = torch.load("outputs/checkpoints/r1_ckpt_after_set_a.pt", map_location=dev, weights_only=False)
m = build_model(cfg, ck["num_active"]).to(dev); m.load_state_dict(ck["model_state_dict"]); m.eval()
ds = Round1RemoteSensingDataset("data/round1/round1/dataset_A/images", classes, "data/prepared/dataset_A.csv",
                                image_size=512, native=True, cache_npy="data/cache/A.npy",
                                id_filter=lambda i: not is_val_id(i, 0.1))
ds.ids = ds.ids[:60]
th = dict(DEFAULT_TH, unknown=0.5)
r = evaluate(m, ds, classes, th, 1024, dev, batch_size=2)
print("TRAIN-tile sanity (60 tiles):", {k: v for k, v in r.items() if k != "per_class_AP"}, flush=True)
print("per-class:", {k: round(v, 3) for k, v in r["per_class_AP"].items()}, flush=True)
