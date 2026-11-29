"""Finalize a stage from its last per-epoch checkpoint (used after a crash in the final epochs).

Does exactly what the end of train_round1.py does: conformal unknown-threshold calibration on held-out tiles,
held-out validation metrics, and writing the stage checkpoint in the format infer_and_verify.py expects.

usage: python finalize_stage.py --config round1_set_a.yaml --last outputs/checkpoints/r1_ckpt_after_set_a_last.pt \
           --classes-file data/prepared/classes_A.txt --images-dir data/round1/round1/dataset_A/images \
           --annotations-csv data/prepared/dataset_A.csv --cache-npy data/cache/A.npy --out outputs/checkpoints/r1_ckpt_after_set_a.pt
"""
import argparse
from pathlib import Path
import torch

from dataset import Round1RemoteSensingDataset, is_val_id
from engine import DEFAULT_TH, build_model, conformal_unknown_threshold, evaluate, load_merged_config


def read_classes(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--last", required=True)
    ap.add_argument("--classes-file", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--annotations-csv", required=True)
    ap.add_argument("--cache-npy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_merged_config(a.config)
    tr = cfg["train"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = read_classes(a.classes_file)
    ck = torch.load(a.last, map_location=dev, weights_only=False)
    model = build_model(cfg, ck["num_active"]).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"loaded epoch {ck['epoch']} weights, {ck['num_active']} classes", flush=True)

    vf = float(tr["val_frac"])
    val_ds = Round1RemoteSensingDataset(a.images_dir, classes, a.annotations_csv, image_size=int(tr["image_size"]),
                                        id_filter=lambda i: is_val_id(i, vf), native=bool(tr.get("native", False)),
                                        tile_side=int(tr.get("tile_side", 1024)), cache_npy=a.cache_npy)
    S = val_ds.eval_side
    print(f"held-out tiles: {len(val_ds)}", flush=True)

    cal = conformal_unknown_threshold(model, val_ds, S, dev, alpha=cfg["open_world"]["conformal_alpha"], batch_size=2)
    th = dict(DEFAULT_TH, **{k: cfg["open_world"][k] for k in
                             ("known_min", "max_known", "max_unknown", "nms_known", "nms_unknown", "protect")})
    th["unknown"] = cal["unknown"]
    print(f"calibration: {cal}", flush=True)

    res = evaluate(model, val_ds, classes, th, S, dev, batch_size=2)
    print("HELD-OUT Set A:", {k: v for k, v in res.items() if k != "per_class_AP"}, flush=True)
    print("per-class AP:", {k: round(v, 3) for k, v in res["per_class_AP"].items()}, flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stage": cfg["stage"], "num_active": ck["num_active"], "class_list": classes,
                "seed": cfg["project"]["seed"], "model_state_dict": model.state_dict(), "thresholds": th,
                "calibration": cal, "val_mAP_K": res["mAP_K"], "retention_mAP_old": None,
                "image_size": S, "native": bool(tr.get("native", False)), "train_crop": int(tr["image_size"]),
                "detector_cfg": cfg["detector"], "finalized_from_epoch": ck["epoch"],
                "class_table": [{"slot": i, "name": c, "round": "set_a"} for i, c in enumerate(classes)]}, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
