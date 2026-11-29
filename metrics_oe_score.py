"""Faithful OE-Score scorer (VOC all-point AP, unknown P/R/F1, conflict rule) per the problem statement."""
from typing import Dict, List
import numpy as np

UNK = "unknown"


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def _arr(rows: List[dict]) -> np.ndarray:
    return np.array([[r["xmin"], r["ymin"], r["xmax"], r["ymax"]] for r in rows], dtype=np.float64).reshape(-1, 4)


def apply_conflict_rule(preds: List[dict], iou_thresh: float = 0.5) -> List[dict]:
    """Known-vs-unknown overlap >= iou_thresh: only the higher score survives; ties go to the earlier row."""
    if not preds:
        return preds
    idx_known = [i for i, p in enumerate(preds) if p["class_name"] != UNK]
    idx_unk = [i for i, p in enumerate(preds) if p["class_name"] == UNK]
    if not idx_known or not idx_unk:
        return preds
    iou = _iou_matrix(_arr([preds[i] for i in idx_known]), _arr([preds[i] for i in idx_unk]))
    pairs = [(a, b) for a in range(len(idx_known)) for b in range(len(idx_unk)) if iou[a, b] >= iou_thresh]
    # process pairs by descending max score so a removed box cannot knock out others
    pairs.sort(key=lambda ab: -max(preds[idx_known[ab[0]]]["score"], preds[idx_unk[ab[1]]]["score"]))
    removed = set()
    for a, b in pairs:
        i, j = idx_known[a], idx_unk[b]
        if i in removed or j in removed:
            continue
        si, sj = preds[i]["score"], preds[j]["score"]
        loser = j if (si > sj or (si == sj and i < j)) else i
        removed.add(loser)
    return [p for k, p in enumerate(preds) if k not in removed]


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _match(preds: List[dict], gts: List[dict], iou_thresh: float):
    """Descending-score greedy matching; each GT matched at most once. Returns (scores, tp flags)."""
    order = sorted(range(len(preds)), key=lambda k: -preds[k]["score"])  # stable: ties keep earlier row
    tps = np.zeros(len(order))
    scores = np.array([preds[k]["score"] for k in order])
    by_img_gt: Dict[str, List[int]] = {}
    for gi, g in enumerate(gts):
        by_img_gt.setdefault(g["image_id"], []).append(gi)
    used = np.zeros(len(gts), dtype=bool)
    gt_boxes = _arr(gts)
    for rank, k in enumerate(order):
        p = preds[k]
        cands = by_img_gt.get(p["image_id"], [])
        if not cands:
            continue
        ious = _iou_matrix(_arr([p]), gt_boxes[cands])[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thresh and not used[cands[j]]:
            used[cands[j]] = True
            tps[rank] = 1
    return scores, tps


def compute_oe_score(
    predictions_by_image: Dict[str, List[Dict]],
    ground_truth_by_image: Dict[str, List[Dict]],
    known_classes: List[str],
    iou_thresh: float = 0.5,
) -> Dict[str, float]:
    preds_all: List[dict] = []
    for img_id in set(predictions_by_image) | set(ground_truth_by_image):
        kept = apply_conflict_rule(list(predictions_by_image.get(img_id, [])), iou_thresh)
        preds_all.extend({"image_id": img_id, **p} for p in kept)
    gts_all = [{"image_id": i, **g} for i, gl in ground_truth_by_image.items() for g in gl]

    aps, per_class = [], {}
    for c in known_classes:
        gts = [g for g in gts_all if g["class_name"] == c]
        if not gts:
            continue  # classes without ground truth are left out
        preds = [p for p in preds_all if p["class_name"] == c]
        if not preds:
            per_class[c] = 0.0
            aps.append(0.0)
            continue
        _, tp = _match(preds, gts, iou_thresh)  # preds on unknown GT can't match -> FP
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        ap = voc_ap(ctp / len(gts), ctp / np.maximum(ctp + cfp, 1e-12))
        per_class[c] = ap
        aps.append(ap)
    map_k = float(np.mean(aps)) if aps else 0.0

    ugt = [g for g in gts_all if g["class_name"] == UNK]
    upr = [p for p in preds_all if p["class_name"] == UNK]
    if upr and ugt:
        _, tp = _match(upr, ugt, iou_thresh)
        u_rec, u_prec = tp.sum() / len(ugt), tp.sum() / len(upr)
    else:
        u_rec = u_prec = 0.0
    u_f1 = 0.0 if (u_rec + u_prec) == 0 else 2 * u_rec * u_prec / (u_rec + u_prec)
    oe = 0.0 if (map_k + u_f1) == 0 else 100.0 * 2 * map_k * u_f1 / (map_k + u_f1)
    return {
        "mAP_K": round(map_k, 6), "U_Rec": round(float(u_rec), 6), "U_Prec": round(float(u_prec), 6),
        "U_F1": round(float(u_f1), 6), "OE_Score": round(oe, 6), "per_class_AP": per_class,
    }


def forgetting(base_map_before: float, base_map_after: float) -> float:
    """Retention gap: how much base-class mAP_K is lost after later-stage training (>=0 is bad)."""
    return base_map_before - base_map_after
