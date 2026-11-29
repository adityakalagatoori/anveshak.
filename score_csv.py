"""Score a predictions CSV against a ground-truth CSV (image_id,class_name,xmin,ymin,xmax,ymax) with the faithful scorer.
Local use only (synthetic hidden_gt.csv or your own held-out split). Optional --subset restricts known classes (retention)."""
import argparse
from collections import defaultdict
from pathlib import Path
import pandas as pd
from metrics_oe_score import compute_oe_score


def score(pred_csv, gt_csv, classes, subset=None):
    p = pd.read_csv(pred_csv, dtype={"image_id": str})
    g = pd.read_csv(gt_csv, dtype={"image_id": str})
    pb, gb = defaultdict(list), defaultdict(list)
    for r in p.itertuples():
        pb[r.image_id].append(dict(class_name=r.class_name, score=r.score, xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax))
    for r in g.itertuples():
        gb[r.image_id].append(dict(class_name=r.class_name, xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax))
    for i in set(g.image_id):
        pb.setdefault(i, [])
    return compute_oe_score(pb, gb, subset or classes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True); ap.add_argument("--gt", required=True)
    ap.add_argument("--classes-file", required=True); ap.add_argument("--first-n", type=int, default=0)
    a = ap.parse_args()
    cl = [l.strip() for l in Path(a.classes_file).read_text().splitlines() if l.strip()]
    r = score(a.predictions, a.gt, cl, cl[: a.first_n] if a.first_n else None)
    r.pop("per_class_AP")
    print(r)
