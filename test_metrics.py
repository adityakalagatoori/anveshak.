"""Unit tests for the scorer: python test_metrics.py"""
from metrics_oe_score import compute_oe_score, apply_conflict_rule, voc_ap
import numpy as np


def box(c, s, x1=0, y1=0, x2=10, y2=10):
    return {"class_name": c, "score": s, "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2}


def test_perfect():
    gt = {"i": [box("a", 1), box("unknown", 1, 50, 50, 60, 60)]}
    pr = {"i": [box("a", 0.9), box("unknown", 0.8, 50, 50, 60, 60)]}
    r = compute_oe_score(pr, gt, ["a", "b"])
    assert r["mAP_K"] == 1.0 and r["U_F1"] == 1.0 and abs(r["OE_Score"] - 100) < 1e-6


def test_conflict_and_ties():
    out = apply_conflict_rule([box("a", 0.5), box("unknown", 0.5)])
    assert [p["class_name"] for p in out] == ["a"]  # tie -> earlier row wins
    out = apply_conflict_rule([box("a", 0.4), box("unknown", 0.6)])
    assert [p["class_name"] for p in out] == ["unknown"]
    out = apply_conflict_rule([box("a", 0.4), box("b", 0.3), box("unknown", 0.1, 0, 0, 10, 9)])
    assert len(out) == 2  # known-known never conflict, low unknown loses


def test_flood_kills_known():
    gt = {"i": [box("a", 1)]}
    pr = {"i": [box("a", 0.5), box("unknown", 0.9)]}
    assert compute_oe_score(pr, gt, ["a"])["mAP_K"] == 0.0


def test_ap_envelope_and_fp_on_unknown():
    assert abs(voc_ap(np.array([0.5, 1.0]), np.array([1.0, 0.5])) - 0.75) < 1e-9
    gt = {"i": [box("unknown", 1)]}
    pr = {"i": [box("a", 0.9)]}
    assert compute_oe_score(pr, gt, ["a"])["mAP_K"] == 0.0  # 'a' has no GT -> excluded -> 0


def test_duplicate_is_fp():
    gt = {"i": [box("a", 1)]}
    pr = {"i": [box("a", 0.9), box("a", 0.8, 0, 0, 10, 9)]}
    assert abs(compute_oe_score(pr, gt, ["a"])["mAP_K"] - 1.0) < 1e-9  # FP after the TP doesn't reduce AP


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
