"""Shared helpers: config, model IO, EMA, evaluation, teacher pseudo-labelling, conformal unknown calibration."""
import copy
import math
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from dataset import collate_fn
from metrics_oe_score import compute_oe_score
from model_owod import AnveshakDetector

DEFAULT_TH = {"known_min": 0.005, "unknown": 0.25, "max_known": 300, "max_unknown": 20,
              "nms_known": 0.6, "nms_unknown": 0.5, "protect": 0.1}


def load_merged_config(cfg_path: str) -> dict:
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    if cfg.get("inherits"):
        base = load_merged_config(str((Path(cfg_path).parent / cfg["inherits"]).resolve()))
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k].update(v)
            else:
                base[k] = v
        cfg = base
    return cfg


def build_model(cfg: dict, num_active: int) -> AnveshakDetector:
    d = cfg["detector"]
    return AnveshakDetector(num_active=num_active, max_slots=int(d["max_slots"]), width=int(d["width"]),
                            neck_ch=int(d["neck_ch"]), emb_dim=int(d["emb_dim"]))


def load_checkpoint(path: str, cfg: dict, device) -> (AnveshakDetector, dict):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(cfg, ck["num_active"]).to(device)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval(), ck


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999, ramp: float = 200.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.ramp, self.updates = decay, ramp, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.ramp))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def predict(model, loader, class_list, th, img_size, tta=False, device="cpu"):
    model.eval()
    preds: Dict[str, List[dict]] = {}
    for batch in loader:
        x = batch["images"].to(device)
        out = model(x)
        if tta:
            out = model.flip_tta(out, model(torch.flip(x, dims=[3])), img_size)
        res = model.decode(out, img_size, batch["orig_sizes"], class_list, th)
        for iid, r in zip(batch["image_ids"], res):
            preds[iid] = r
    return preds


def gt_dict(dataset, class_list) -> Dict[str, List[dict]]:
    gts = {}
    for iid in dataset.ids:
        g = dataset.ann.get(iid)
        gts[iid] = [] if g is None else [
            {"class_name": r.class_name, "xmin": r.xmin, "ymin": r.ymin, "xmax": r.xmax, "ymax": r.ymax}
            for r in g.itertuples()]
    return gts


def evaluate(model, dataset, class_list, th, img_size, device="cpu", batch_size=2, tta=False, eval_classes=None):
    """Evaluate on a labelled split.
    class_list: the FULL class list (label IDs index into it). eval_classes: subset of known classes to score
    (e.g. base classes for retention); defaults to all active classes. GT rows are scaled to the img_size square."""
    loader = DataLoader(_AsTest(dataset), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    preds = predict(model, loader, class_list, th, img_size, tta, device)
    gts = {}
    for iid in dataset.ids:
        _, b, l, _ = dataset.eval_item(iid)
        gts[iid] = [{"class_name": class_list[int(c)], "xmin": float(x[0]), "ymin": float(x[1]),
                     "xmax": float(x[2]), "ymax": float(x[3])} for x, c in zip(b, l)]
    scored = eval_classes if eval_classes is not None else class_list[: model.num_active]
    return compute_oe_score(preds, gts, scored)


class _AsTest(torch.utils.data.Dataset):
    """Wraps a labelled dataset so it yields (image, orig_size=S) only."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        iid = self.ds.ids[i]
        arr, _, _, sz = self.ds.eval_item(iid)
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)
        return {"image_id": iid, "image": t, "orig_size": sz}


@torch.no_grad()
def teacher_pseudo_labels(teacher, out_t, targets, class_list, img_size, thr=0.5, nms_iou=0.5):
    """ERD/SID-style: confident frozen-teacher detections of OLD classes become targets in new-round images
    (their annotations are absent), skipping boxes that overlap a new GT."""
    th = dict(DEFAULT_TH, known_min=thr, max_known=100)
    rows = teacher.decode(out_t, img_size, [(img_size, img_size)] * out_t["boxes"].shape[0], class_list, th)
    c2i = {c: i for i, c in enumerate(class_list)}
    new_t = []
    for r, t in zip(rows, targets):
        pb = [[x["xmin"], x["ymin"], x["xmax"], x["ymax"]] for x in r if x["class_name"] != "unknown" and x["score"] >= thr]
        pl = [c2i[x["class_name"]] for x in r if x["class_name"] != "unknown" and x["score"] >= thr]
        gb, gl = t["boxes"], t["labels"]
        if pb:
            pb_t = torch.tensor(pb, dtype=torch.float32)
            if len(gb):
                keep = box_iou(pb_t, gb).max(1).values < nms_iou
                pb_t, pl_t = pb_t[keep], torch.tensor(pl)[keep]
            else:
                pl_t = torch.tensor(pl)
            gb, gl = torch.cat([gb, pb_t]), torch.cat([gl, pl_t.long()])
        new_t.append({"boxes": gb, "labels": gl})
    return new_t


@torch.no_grad()
def conformal_unknown_threshold(model, dataset, img_size, device="cpu", alpha=0.10, floor=0.05, ceil=0.6, batch_size=2):
    """Split-conformal calibration of the unknown threshold, label-free for unknowns.
    Nonconformity score of a KNOWN object = unknown-score u = obj*(1-max_known) of the prediction that detects it.
    Threshold = ceil((n+1)(1-alpha))/n quantile  =>  <= alpha of known objects are flagged unknown (finite-sample guarantee)."""
    model.eval()
    scores = []
    loader = DataLoader(_AsTest(dataset), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    gt_by_id = {iid: dataset.eval_item(iid)[1:3] for iid in dataset.ids}
    for batch in loader:
        out = model(batch["images"].to(device))
        for j, iid in enumerate(batch["image_ids"]):
            gb, gl = gt_by_id[iid]
            if len(gb) == 0:
                continue
            cp = torch.sigmoid(out["cls"][j])
            u = torch.sigmoid(out["obj"][j]) * (1 - cp.max(1).values)
            ious = box_iou(out["boxes"][j], torch.from_numpy(gb).to(device))
            for g in range(len(gb)):
                cand = ious[:, g] >= 0.5
                if cand.any():
                    best = (cp[:, int(gl[g])] * cand).argmax()
                    scores.append(float(u[best]))
    if len(scores) < 30:  # too few known-object samples for a meaningful conformal quantile -> keep the prior default
        return {"unknown": 0.25, "n_cal": len(scores), "alpha": alpha}
    s = np.sort(np.array(scores))
    k = min(int(math.ceil((len(s) + 1) * (1 - alpha))), len(s)) - 1
    t = float(np.clip(s[k], floor, ceil))
    return {"unknown": t, "n_cal": len(s), "alpha": alpha, "empirical_known_flag_rate": float((s > t).mean())}


def sweep_unknown_threshold(model, dataset, class_list, base_th, img_size, device="cpu", grid=None):
    """If a validation split DOES contain unknown ground truth (e.g. simulated by hiding classes), pick the unknown
    threshold maximising the true OE-Score instead of using the conformal quantile."""
    best = (-1.0, base_th["unknown"])
    for t in grid or [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
        r = evaluate(model, dataset, class_list, dict(base_th, unknown=t), img_size, device)
        best = max(best, (r["OE_Score"], t))
    return best[1]
