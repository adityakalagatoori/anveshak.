"""Losses: TAL-style assignment, quality-focal cls, GIoU box, objectness with pseudo-unknown mining + ignore band,
and ERD-style response/feature distillation against a frozen previous-stage teacher."""
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, generalized_box_iou_loss, nms


def qfl(logits: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor] = None, beta: float = 2.0):
    p = torch.sigmoid(logits)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (target - p).abs().pow(beta)
    if weight is not None:
        loss = loss * weight
    return loss.sum()


class OWODLoss(nn.Module):
    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        self.topk = int(cfg.get("tal_topk", 10))
        self.w_cls, self.w_box = float(cfg.get("w_cls", 1.0)), float(cfg.get("w_box", 2.0))
        self.w_obj = float(cfg.get("w_obj", 1.0))
        self.mine_cap = int(cfg.get("mine_cap", 3))
        self.mine_obj_thr = float(cfg.get("mine_obj_thr", 0.5))
        self.mine_cls_thr = float(cfg.get("mine_cls_thr", 0.3))
        self.ignore_w = float(cfg.get("ignore_negative_weight", 0.2))
        self.w_feat = float(cfg.get("distill_feat", 0.5))
        self.w_resp = float(cfg.get("distill_resp", 1.0))
        self.mine_unknown = False  # switched on after warm-up by the trainer

    @torch.no_grad()
    def assign(self, boxes, cls_logits, strides, pts, gtb, gtl):
        n, g = boxes.shape[0], gtb.shape[0]
        ious = box_iou(boxes, gtb)                                   # N,G
        pc = torch.sigmoid(cls_logits)[:, gtl]                       # N,G
        cx, cy = (gtb[:, 0] + gtb[:, 2]) / 2, (gtb[:, 1] + gtb[:, 3]) / 2
        hw = torch.maximum((gtb[:, 2] - gtb[:, 0]) / 2, 1.5 * strides[:, None])
        hh = torch.maximum((gtb[:, 3] - gtb[:, 1]) / 2, 1.5 * strides[:, None])
        inside = ((pts[:, 0:1] - cx).abs() <= hw) & ((pts[:, 1:2] - cy).abs() <= hh)
        align = (pc + 1e-6).sqrt() * (ious + 1e-6) ** 6 * inside
        k = min(self.topk, n)
        vals, idx = align.topk(k, dim=0)
        pos_mask = torch.zeros(n, g, dtype=torch.bool, device=boxes.device)
        pos_mask.scatter_(0, idx, vals > 0)
        best_g = (ious * pos_mask).argmax(1)
        pos = pos_mask.any(1)
        # normalised quality target: align/max_align_per_gt * max_iou_per_gt
        a_norm = align / align.max(0, keepdim=True).values.clamp(min=1e-12)
        iou_max = (ious * pos_mask).max(0, keepdim=True).values
        tq = (a_norm * iou_max)[torch.arange(n), best_g].clamp(0.01, 1.0)
        return pos, best_g, tq

    def forward(self, out: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]],
                teacher_out: Optional[Dict[str, torch.Tensor]] = None, n_old: int = 0) -> Dict[str, torch.Tensor]:
        boxes_all, cls_all, obj_all = out["boxes"], out["cls"], out["obj"]
        pts, strides = out["points"], out["strides"]
        dev = boxes_all.device
        b, n, c = cls_all.shape
        l_cls = l_box = l_obj = torch.zeros((), device=dev)
        npos = 0.0
        for i in range(b):
            gtb, gtl = targets[i]["boxes"].to(dev), targets[i]["labels"].to(dev)
            cls_t = torch.zeros(n, c, device=dev)
            obj_t = torch.zeros(n, device=dev)
            obj_w = torch.ones(n, device=dev)
            with torch.no_grad():
                p_obj = torch.sigmoid(obj_all[i])
                obj_w = torch.where(p_obj > 0.5, torch.full_like(obj_w, self.ignore_w), obj_w) if self.mine_unknown else obj_w
            if len(gtb) > 0:
                pos, bg, tq = self.assign(boxes_all[i].detach(), cls_all[i].detach(), strides, pts, gtb, gtl)
                pi = pos.nonzero().flatten()
                if len(pi):
                    cls_t[pi, gtl[bg[pi]]] = tq[pi]
                    obj_t[pi] = 1.0
                    obj_w[pi] = 1.0
                    w = tq[pi]
                    gl = generalized_box_iou_loss(boxes_all[i][pi], gtb[bg[pi]], reduction="none")
                    l_box = l_box + (gl * w).sum()
                    npos += float(w.sum())
            if self.mine_unknown:
                with torch.no_grad():
                    mk = torch.sigmoid(cls_all[i]).max(1).values
                    cand = (p_obj > self.mine_obj_thr) & (mk < self.mine_cls_thr) & (obj_t == 0)
                    if len(gtb) > 0 and cand.any():  # drop candidates whose box overlaps a labelled object
                        ci = cand.nonzero().flatten()
                        ov = box_iou(boxes_all[i][ci].detach(), gtb).max(1).values
                        cand[ci[ov > 0.3]] = False
                    if cand.any():
                        ci = cand.nonzero().flatten()
                        keep = nms(boxes_all[i][ci].detach(), p_obj[ci], 0.5)[: self.mine_cap]
                        obj_t[ci[keep]] = 1.0
                        obj_w[ci[keep]] = 0.5
            l_cls = l_cls + qfl(cls_all[i], cls_t)
            l_obj = l_obj + qfl(obj_all[i], obj_t, obj_w)
        norm = max(npos, 1.0)
        l_cls, l_box, l_obj = l_cls / norm, l_box / norm, l_obj / norm
        total = self.w_cls * l_cls + self.w_box * l_box + self.w_obj * l_obj

        l_feat = l_resp = torch.zeros((), device=dev)
        if teacher_out is not None:
            l_feat = sum(F.mse_loss(s, t) for s, t in zip(out["feats"], teacher_out["feats"])) / len(out["feats"])
            if n_old > 0:
                tp = torch.sigmoid(teacher_out["cls"][..., :n_old])
                m = tp.max(-1).values > 0.3
                if m.any():
                    l_resp = F.binary_cross_entropy_with_logits(cls_all[..., :n_old][m], tp[m])
            total = total + self.w_feat * l_feat + self.w_resp * l_resp
        return {"loss": total, "cls": l_cls.detach(), "box": l_box.detach(), "obj": l_obj.detach(),
                "feat": l_feat.detach(), "resp": l_resp.detach()}
