"""Deterministic inference (CPU fp32 by default) + checkpoint reproduction check against a submitted CSV."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import Round1RemoteSensingDataset, collate_fn
from engine import load_checkpoint, load_merged_config, predict
from seed_utils import seed_everything

COLS = ["image_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax"]


def run_inference(cfg: dict, checkpoint_path: str, images_dir: str, out_csv: str, device: str = "cpu") -> pd.DataFrame:
    seed_everything(cfg["project"]["seed"], True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device(device)
    model, ck = load_checkpoint(checkpoint_path, cfg, dev)
    th = dict(ck["thresholds"])
    ds = Round1RemoteSensingDataset(images_dir, ck["class_list"], is_test=True, image_size=ck.get("train_crop", ck["image_size"]),
                                    native=bool(ck.get("native", False)), tile_side=int(cfg["train"].get("tile_side", 1024)))
    S = ds.eval_side  # prediction frame: full native tile (native mode) or the resize target
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=0)
    preds = predict(model, loader, ck["class_list"], th, S, tta=bool(cfg["open_world"]["tta_flip"]), device=dev)
    rows = [{"image_id": iid, **r} for iid in ds.ids for r in preds.get(iid, [])]
    df = pd.DataFrame(rows, columns=COLS)
    df = df.drop_duplicates().reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"wrote {len(df)} rows for {len(ds)} images -> {out_csv}")
    return df


def verify(df_new: pd.DataFrame, ref_csv: str, score_tol=1e-4, box_tol=0.5) -> bool:
    ref = pd.read_csv(ref_csv, dtype={"image_id": str})
    if len(ref) != len(df_new):
        print(f"MISMATCH row count {len(ref)} vs {len(df_new)}")
        return False
    k = ["image_id", "class_name", "score", "xmin", "ymin"]
    a = ref.sort_values(k).reset_index(drop=True)
    b = df_new.sort_values(k).reset_index(drop=True)
    ok = (a["image_id"] == b["image_id"]).all() and (a["class_name"] == b["class_name"]).all()
    ds = (a["score"] - b["score"]).abs().max() if len(a) else 0.0
    db = (a[["xmin", "ymin", "xmax", "ymax"]] - b[["xmin", "ymin", "xmax", "ymax"]]).abs().max().max() if len(a) else 0.0
    ok = bool(ok and ds <= score_tol and db <= box_tol)
    print(f"reproduction {'PASS' if ok else 'FAIL'}: max|dscore|={ds:.2e} max|dbox|={db:.3f}px")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--verify-against-csv")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    df = run_inference(load_merged_config(a.config), a.checkpoint, a.images_dir, a.out_csv, a.device)
    if a.verify_against_csv:
        raise SystemExit(0 if verify(df, a.verify_against_csv) else 1)


if __name__ == "__main__":
    main()
