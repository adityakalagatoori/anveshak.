"""Diagnostic (read-only): do the top predictions overlap the ground truth, and is their class right?"""
import torch, numpy as np
from torchvision.ops import box_iou
from dataset import Round1RemoteSensingDataset, is_val_id
from engine import build_model, load_merged_config
cfg = load_merged_config("round1_set_a.yaml"); dev = torch.device("cuda")
classes = [l.strip() for l in open("data/prepared/classes_A.txt", encoding="utf-8") if l.strip()]
ck = torch.load("outputs/checkpoints/r1_ckpt_after_set_a.pt", map_location=dev, weights_only=False)
m = build_model(cfg, ck["num_active"]).to(dev); m.load_state_dict(ck["model_state_dict"]); m.eval()
ds = Round1RemoteSensingDataset("data/round1/round1/dataset_A/images", classes, "data/prepared/dataset_A.csv",
                                image_size=512, native=True, cache_npy="data/cache/A.npy", id_filter=lambda i: not is_val_id(i, 0.1))
best_iou, cls_ok, n = [], [], 0
with torch.no_grad():
    for iid in ds.ids[:20]:
        arr, gb, gl, _ = ds.eval_item(iid)
        if len(gb) == 0: continue
        x = torch.from_numpy(arr.astype(np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
        out = m(x)
        cp = torch.sigmoid(out["cls"][0]); boxes = out["boxes"][0]
        sc, cl = cp.max(1)
        top = sc.topk(200).indices
        ious = box_iou(boxes[top], torch.tensor(gb, device=dev))
        mx, arg = ious.max(1)
        best_iou += mx.tolist()
        gl_t = torch.tensor(gl, device=dev)
        cls_ok += (cl[top] == gl_t[arg]).float().tolist()
        n += 1
b = np.array(best_iou); c = np.array(cls_ok)
print(f"tiles={n} top200 preds: median best-IoU={np.median(b):.3f}, frac IoU>=0.5={np.mean(b>=0.5):.3f}", flush=True)
print(f"class agrees with best-overlapping GT (IoU>=0.5 only): {np.mean(c[b>=0.5]) if (b>=0.5).any() else float('nan'):.3f}", flush=True)
print("pred score range (top200 max):", float(torch.sigmoid(out['cls'][0]).max()), flush=True)
