"""One training script for every stage of the single model lineage (Set A -> Set B -> Round 2).

  Stage A : python train_round1.py --config round1_set_a.yaml --classes-file classes_40.txt ...
  Stage B : python train_round1.py --config round1_set_b.yaml --classes-file classes_50.txt ...   (resumes A)
  Round 2 : python train_round1.py --config round2_template.yaml --classes-file classes_60.txt ... (resumes R1 ckpt)

Classes file lists ALL classes known at that stage, in a stable order (slot index = line number). The architecture
never changes between stages: new classes just activate reserved ETF slots.
"""
import argparse
import copy
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from dataset import Round1RemoteSensingDataset, collate_fn, is_val_id, worker_init
from engine import (DEFAULT_TH, EMA, build_model, conformal_unknown_threshold, evaluate, load_merged_config,
                    teacher_pseudo_labels)
from losses_owod_fscil import OWODLoss
from seed_utils import seed_everything


def prefetch(iterable, depth=4):
    """Load the next batches in a background thread so the GPU does not wait for data (no extra processes)."""
    import queue, threading
    q, end = queue.Queue(maxsize=depth), object()
    def run():
        try:
            for item in iterable:
                q.put(item)
            q.put(end)
        except BaseException as e:  # re-raised in the consumer
            q.put(("__error__", e))
    threading.Thread(target=run, daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__error__":
            raise item[1]
        yield item


def _to_float(d):
    """Cast every tensor in a model-output dict to fp32 (lists of feature maps included)."""
    return {k: ([t.float() for t in v] if isinstance(v, list) else v.float()) for k, v in d.items()}


def read_classes(path):
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def thresholds_from_cfg(cfg):
    ow = cfg["open_world"]
    return dict(DEFAULT_TH, **{k: ow[k] for k in ("known_min", "max_known", "max_unknown", "nms_known", "nms_unknown", "protect")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--classes-file", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--annotations-csv", required=True)
    ap.add_argument("--replay-images-dir")
    ap.add_argument("--replay-annotations-csv")
    ap.add_argument("--cache-npy", help="pre-decoded uint8 cache for --images-dir (build_cache.py)")
    ap.add_argument("--replay-cache-npy")
    ap.add_argument("--max-iters", type=int, default=0, help="debug: stop after N iterations")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    cfg = load_merged_config(a.config)
    assert cfg["project"]["allow_pretrained_weights"] is False and cfg["project"]["allow_open_vocabulary"] is False
    seed_everything(cfg["project"]["seed"], cfg["project"]["deterministic"])
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    S, tr = int(cfg["train"]["image_size"]), cfg["train"]
    classes = read_classes(a.classes_file)
    n_cls = len(classes)

    # ---- model lineage: fresh (stage A) or resumed (+ frozen teacher) ---------------------------------
    teacher, n_old, old_classes = None, 0, []
    if cfg.get("resume_checkpoint"):
        ck = torch.load(cfg["resume_checkpoint"], map_location=dev, weights_only=False)
        n_old, old_classes = ck["num_active"], ck["class_list"]
        assert classes[:n_old] == old_classes, "class file must extend the previous class list in the same order"
        model = build_model(cfg, n_old).to(dev)
        model.load_state_dict(ck["model_state_dict"])
        model.activate_slots(n_cls)                      # reserved ETF slots -> no architecture change
        teacher = copy.deepcopy(model).eval()
        teacher.activate_slots(n_old)
        for p in teacher.parameters():
            p.requires_grad_(False)
        prev_state = copy.deepcopy(model.state_dict())
    else:
        model = build_model(cfg, n_cls).to(dev)
    print(f"[{cfg['stage']}] classes={n_cls} (old={n_old}) params={sum(p.numel() for p in model.parameters())/1e6:.2f}M dev={dev}")

    # ---- data ------------------------------------------------------------------------------------------
    vf = float(tr["val_frac"])
    native = bool(tr.get("native", False))
    tile_side = int(tr.get("tile_side", 1024))
    mk = lambda **kw: Round1RemoteSensingDataset(a.images_dir, classes, a.annotations_csv, image_size=S,
                                                 mosaic_p=tr["mosaic_p"], copy_paste_p=tr["copy_paste_p"],
                                                 seed=cfg["project"]["seed"], native=native, tile_side=tile_side,
                                                 min_vis=float(tr.get("min_vis", 0.4)), cache_npy=a.cache_npy,
                                                 scale_jitter=tuple(tr.get("scale_jitter", [1.0, 1.0])), **kw)
    train_ds = mk(augment=True, id_filter=lambda i: not is_val_id(i, vf))
    val_ds = mk(augment=False, id_filter=lambda i: is_val_id(i, vf))
    parts, weights = [train_ds], [train_ds.repeat_factors(tr["rfs_t"])]
    rpc = int(cfg["incremental"]["replay_per_class"])
    if teacher is not None and rpc > 0 and a.replay_images_dir:
        rep = Round1RemoteSensingDataset(a.replay_images_dir, classes, a.replay_annotations_csv, image_size=S,
                                         augment=True, keep_classes=old_classes, mosaic_p=0.0,
                                         copy_paste_p=0.0, seed=cfg["project"]["seed"] + 1, native=native,
                                         tile_side=tile_side, min_vis=float(tr.get("min_vis", 0.4)),
                                         cache_npy=a.replay_cache_npy)
        chosen, seen = [], {}
        for iid in rep.ids:  # first-K images per old class (deterministic); held-out tiles are never replayed
            if is_val_id(iid, vf):
                continue
            cs = rep.img_classes.get(iid, set())
            if any(seen.get(c, 0) < rpc for c in cs):
                chosen.append(iid)
                for c in cs:
                    seen[c] = seen.get(c, 0) + 1
        keep = set(chosen)
        rep.ids = [i for i in rep.ids if i in keep]
        if rep.ids:
            parts.append(rep); weights.append(np.ones(len(rep.ids)))
        print(f"replay buffer: {len(rep.ids)} images")
    ds = ConcatDataset(parts) if len(parts) > 1 else train_ds
    w = torch.from_numpy(np.concatenate(weights)).double()
    g = torch.Generator().manual_seed(cfg["project"]["seed"])
    loader = DataLoader(ds, batch_size=int(cfg["batch_size"]), sampler=WeightedRandomSampler(w, len(ds), True, g),
                        collate_fn=collate_fn, num_workers=int(tr["num_workers"]), drop_last=len(ds) > cfg["batch_size"], pin_memory=dev.type == "cuda",
                        worker_init_fn=worker_init if int(tr["num_workers"]) > 0 else None,
                        persistent_workers=int(tr["num_workers"]) > 0)

    # ---- optimisation ----------------------------------------------------------------------------------
    lr = float(cfg["lr"])
    mult = float(cfg["incremental"]["backbone_lr_mult"]) if teacher is not None else 1.0
    opt = torch.optim.AdamW([{"params": model.backbone_params(), "lr": lr * mult},
                             {"params": model.other_params(), "lr": lr}], weight_decay=tr["weight_decay"])
    base_lrs = [lr * mult, lr]
    epochs = int(cfg["epochs"])
    total = epochs * len(loader)
    model = model.to(memory_format=torch.channels_last)
    crit = OWODLoss(cfg["loss"])
    ema = EMA(model, tr["ema_decay"])
    it = 0  # optimiser steps (after gradient accumulation)
    t0 = time.time()
    accum = max(int(tr.get("grad_accum", 1)), 1)
    use_amp = bool(tr.get("amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total = max(epochs * len(loader) // accum, 1)
    for ep in range(epochs):
        model.train()
        if epochs - ep <= int(tr["mosaic_off_last_epochs"]):
            for p in parts:
                p.mosaic_p, p.cp_p = 0.0, 0.0
        crit.mine_unknown = (it / max(total, 1)) >= float(cfg["loss"]["mine_unknown_after_frac"])
        run, micro = {}, 0
        opt.zero_grad(set_to_none=True)
        for batch in prefetch(loader):
            f = min(1.0, (it + 1) / max(int(tr["warmup_iters"]), 1)) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(it, total) / max(total, 1))))
            for gi, grp in enumerate(opt.param_groups):
                grp["lr"] = base_lrs[gi] * f
            x = batch["images"].to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
            targets = [{"boxes": b, "labels": l} for b, l in zip(batch["boxes"], batch["labels"])]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                t_out = None
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
            out = _to_float(out)
            if t_out is not None:
                t_out = _to_float(t_out)
                targets = teacher_pseudo_labels(teacher, t_out, targets, classes[:n_old], S,
                                                thr=cfg["incremental"]["pseudo_label_thr"])
            ld = crit(out, targets, t_out, n_old)
            scaler.scale(ld["loss"] / accum).backward()
            micro += 1
            for k, v in ld.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
            if micro % accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            it += 1
            if a.max_iters and it >= a.max_iters:
                break
        nb = max(micro, 1)
        print(f"[{cfg['stage']}] ep {ep+1}/{epochs} {time.time()-t0:.0f}s it={it} " + " ".join(f"{k}={v/nb:.3f}" for k, v in run.items()), flush=True)
        last = Path(cfg["save_checkpoint"]).with_name(Path(cfg["save_checkpoint"]).stem + "_last.pt")
        last.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": ep + 1, "model_state_dict": ema.ema.state_dict(), "num_active": n_cls, "class_list": classes,
                    "image_size": S}, last)  # per-epoch safety checkpoint (crash recovery)
        if a.max_iters and it >= a.max_iters:
            break

    final = ema.ema
    if teacher is not None and float(cfg["incremental"]["merge_alpha"]) > 0:  # optional weight-space interpolation
        al = float(cfg["incremental"]["merge_alpha"])
        sd = final.state_dict()
        for k, v in sd.items():
            if v.dtype.is_floating_point and k in prev_state:
                v.copy_((1 - al) * prev_state[k] + al * v)

    # free training memory before evaluation (fragmentation caused OOM during calibration)
    del opt, scaler
    torch.cuda.empty_cache() if dev.type == "cuda" else None

    # ---- calibration + validation ----------------------------------------------------------------------
    th = thresholds_from_cfg(cfg)
    eval_side = val_ds.eval_side
    if len(val_ds) > 0:
        cal = conformal_unknown_threshold(final, val_ds, eval_side, dev, alpha=cfg["open_world"]["conformal_alpha"])
        th["unknown"] = cal["unknown"]
        res = evaluate(final, val_ds, classes, th, eval_side, dev)
        print(f"conformal unknown threshold={cal} | val mAP_K={res['mAP_K']} U-F1={res['U_F1']} OE={res['OE_Score']}")
    else:
        cal, res = {}, {}
    retention = None
    if n_old and a.replay_images_dir:
        # Retention = old-class mAP on HELD-OUT Set A tiles (labelled for old classes; never used for replay)
        ret_ds = Round1RemoteSensingDataset(a.replay_images_dir, classes, a.replay_annotations_csv, image_size=S,
                                            id_filter=lambda i: is_val_id(i, vf), native=native, tile_side=tile_side,
                                            cache_npy=a.replay_cache_npy)
        r_old = evaluate(final, ret_ds, classes, th, ret_ds.eval_side, dev, eval_classes=classes[:n_old])
        retention = r_old["mAP_K"]
        print(f"retention: mAP_K on held-out old classes = {retention}  (n_tiles={len(ret_ds)})")
    out = Path(cfg["save_checkpoint"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stage": cfg["stage"], "num_active": n_cls, "class_list": classes, "seed": cfg["project"]["seed"],
                "model_state_dict": final.state_dict(), "thresholds": th, "calibration": cal,
                "val_mAP_K": res.get("mAP_K"), "retention_mAP_old": retention,
                "image_size": eval_side, "native": native, "train_crop": S, "detector_cfg": cfg["detector"],
                "class_table": [{"slot": i, "name": c, "round": cfg["stage"] if i >= n_old else "earlier"}
                                for i, c in enumerate(classes)]}, out)
    print("saved", out)


if __name__ == "__main__":
    main()
