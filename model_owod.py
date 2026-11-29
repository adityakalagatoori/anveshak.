"""Anveshak detector: scratch-friendly C2f/GroupNorm backbone + PAN-FPN (P2-P5) + anchor-free decoupled head.

Novelty:
  * Fixed simplex-ETF cosine classifier with RESERVED class slots: slots for Set B / Round 2 classes already exist and are
    maximally separated from base classes, so the architecture never changes and old class vectors never move.
  * Class-agnostic objectness branch (trained on known GT + mined pseudo-unknowns) -> unknown score = obj * (1 - max known).
  * Conformal calibration of the unknown threshold (see calibrate.py).
"""
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou, nms

UNKNOWN = "unknown"


def gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


def cbs(c1: int, c2: int, k: int = 1, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c1, c2, k, s, k // 2, bias=False), gn(c2), nn.SiLU(inplace=True))


class Bottleneck(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a, self.b = cbs(c, c, 3), cbs(c, c, 3)

    def forward(self, x):
        return x + self.b(self.a(x))


class C2f(nn.Module):
    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = cbs(c1, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c) for _ in range(n))
        self.cv2 = cbs((2 + n) * self.c, c2, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.cv1, self.cv2 = cbs(c, c // 2), cbs(c * 2, c)
        self.p = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        x = self.cv1(x)
        a = self.p(x)
        b = self.p(a)
        return self.cv2(torch.cat([x, a, b, self.p(b)], 1))


def make_etf(num_slots: int, dim: int, seed: int = 0) -> torch.Tensor:
    """Simplex equiangular tight frame: num_slots unit vectors with pairwise cosine -1/(N-1)."""
    assert num_slots <= dim, "ETF needs dim >= num_slots"
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    u = q[:, :num_slots]
    eye, ones = torch.eye(num_slots), torch.ones(num_slots, num_slots)
    m = math.sqrt(num_slots / (num_slots - 1)) * u @ (eye - ones / num_slots)
    return F.normalize(m.t().contiguous(), dim=1)  # [slots, dim]


class AnveshakDetector(nn.Module):
    def __init__(self, num_active: int, max_slots: int = 64, width: int = 32, neck_ch: int = 96,
                 emb_dim: int = 128, strides: Tuple[int, ...] = (4, 8, 16, 32)) -> None:
        super().__init__()
        w = width
        self.strides = strides
        self.max_slots, self.emb_dim = max_slots, emb_dim
        self.register_buffer("num_active_buf", torch.tensor(num_active))
        self.stem = nn.Sequential(cbs(3, w, 3, 2), cbs(w, 2 * w, 3, 2), C2f(2 * w, 2 * w, 1))            # P2 s4
        self.s3 = nn.Sequential(cbs(2 * w, 4 * w, 3, 2), C2f(4 * w, 4 * w, 2))                          # P3 s8
        self.s4 = nn.Sequential(cbs(4 * w, 6 * w, 3, 2), C2f(6 * w, 6 * w, 2))                          # P4 s16
        self.s5 = nn.Sequential(cbs(6 * w, 8 * w, 3, 2), C2f(8 * w, 8 * w, 1), SPPF(8 * w))             # P5 s32
        chs = [2 * w, 4 * w, 6 * w, 8 * w]
        self.lat = nn.ModuleList(cbs(c, neck_ch, 1) for c in chs)
        self.td = nn.ModuleList(C2f(neck_ch, neck_ch, 1) for _ in range(3))      # for P4,P3,P2
        self.down = nn.ModuleList(cbs(neck_ch, neck_ch, 3, 2) for _ in range(3))
        self.bu = nn.ModuleList(C2f(neck_ch, neck_ch, 1) for _ in range(3))      # for P3,P4,P5
        c = neck_ch
        self.box_tower = nn.Sequential(cbs(c, c, 3), cbs(c, c, 3))
        self.cls_tower = nn.Sequential(cbs(c, c, 3), cbs(c, c, 3))
        self.box_out = nn.Conv2d(c, 4, 1)
        self.obj_out = nn.Conv2d(c, 1, 1)
        self.emb_out = nn.Conv2d(c, emb_dim, 1)
        self.level_scale = nn.Parameter(torch.ones(len(strides)))
        self.logit_scale = nn.Parameter(torch.tensor(16.0))
        self.logit_bias = nn.Parameter(torch.tensor(-math.log(99.0)))
        self.register_buffer("etf", make_etf(max_slots, emb_dim))
        self._init()
        self._grid_cache: Dict[Tuple[int, int, int, str], torch.Tensor] = {}

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.box_out.weight, std=0.01)
        nn.init.constant_(self.box_out.bias, 0.0)
        nn.init.normal_(self.obj_out.weight, std=0.01)
        nn.init.constant_(self.obj_out.bias, -math.log(99.0))

    # ---- incremental interface -------------------------------------------------------------
    @property
    def num_active(self) -> int:
        return int(self.num_active_buf.item())

    def activate_slots(self, n: int) -> None:
        assert n <= self.max_slots, f"{n} classes exceed {self.max_slots} reserved slots"
        self.num_active_buf.fill_(n)

    def backbone_params(self):
        return [p for m in (self.stem, self.s3, self.s4, self.s5) for p in m.parameters()]

    def other_params(self):
        bb = {id(p) for p in self.backbone_params()}
        return [p for p in self.parameters() if id(p) not in bb]

    # ---- forward ---------------------------------------------------------------------------
    def _grid(self, h: int, w: int, s: int, device) -> torch.Tensor:
        key = (h, w, s, str(device))
        if key not in self._grid_cache:
            ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            self._grid_cache[key] = torch.stack([(xs.reshape(-1) + 0.5) * s, (ys.reshape(-1) + 0.5) * s], 1).float()
        return self._grid_cache[key]

    def neck(self, x: torch.Tensor) -> List[torch.Tensor]:
        p2 = self.stem(x)
        p3 = self.s3(p2)
        p4 = self.s4(p3)
        p5 = self.s5(p4)
        t5 = self.lat[3](p5)
        t4 = self.td[0](self.lat[2](p4) + F.interpolate(t5, size=p4.shape[-2:], mode="nearest"))
        t3 = self.td[1](self.lat[1](p3) + F.interpolate(t4, size=p3.shape[-2:], mode="nearest"))
        t2 = self.td[2](self.lat[0](p2) + F.interpolate(t3, size=p2.shape[-2:], mode="nearest"))
        o3 = self.bu[0](t3 + self.down[0](t2))
        o4 = self.bu[1](t4 + self.down[1](o3))
        o5 = self.bu[2](t5 + self.down[2](o4))
        return [t2, o3, o4, o5]

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.neck((images - 0.45) / 0.25)
        pts, strd, boxes, objs, clss, embs = [], [], [], [], [], []
        n_act = self.num_active
        for lvl, (f, s) in enumerate(zip(feats, self.strides)):
            b, _, h, w = f.shape
            bt, ct = self.box_tower(f), self.cls_tower(f)
            ltrb = F.softplus(self.box_out(bt) * self.level_scale[lvl]).flatten(2).transpose(1, 2) * s  # B,N,4
            obj = self.obj_out(ct).flatten(2).transpose(1, 2).squeeze(-1)
            emb = F.normalize(self.emb_out(ct).flatten(2).transpose(1, 2), dim=-1)
            p = self._grid(h, w, s, f.device)
            box = torch.stack([p[:, 0] - ltrb[..., 0], p[:, 1] - ltrb[..., 1],
                               p[:, 0] + ltrb[..., 2], p[:, 1] + ltrb[..., 3]], -1)
            pts.append(p); strd.append(torch.full((p.shape[0],), float(s), device=f.device))
            boxes.append(box); objs.append(obj); embs.append(emb)
        emb = torch.cat(embs, 1)
        cls = self.logit_scale * (emb @ self.etf[:n_act].t()) + self.logit_bias   # active slots only
        return {"points": torch.cat(pts), "strides": torch.cat(strd), "boxes": torch.cat(boxes, 1),
                "obj": torch.cat(objs, 1), "cls": cls, "emb": emb, "feats": feats}

    # ---- decoding --------------------------------------------------------------------------
    @torch.no_grad()
    def decode(self, out: Dict[str, torch.Tensor], img_size: int, orig_sizes: List[Tuple[int, int]],
               class_list: List[str], th: Dict[str, float]) -> List[List[Dict[str, object]]]:
        """Deterministic decode. th keys: known_min, unknown, max_known, max_unknown, nms_known, nms_unknown, protect."""
        results = []
        for i in range(out["boxes"].shape[0]):
            boxes = out["boxes"][i]
            cp = torch.sigmoid(out["cls"][i])
            ob = torch.sigmoid(out["obj"][i])
            n, c = cp.shape
            # known: top (point,class) pairs
            flat = cp.reshape(-1)
            k = min(int(th["max_known"]) * 4, flat.numel())
            sc, ix = flat.topk(k, sorted=True)
            keep = sc >= th["known_min"]
            sc, ix = sc[keep], ix[keep]
            kb, kl = boxes[ix // c], ix % c
            kk = batched_nms(kb, sc, kl, th["nms_known"])[: int(th["max_known"])]
            kb, sc, kl = kb[kk], sc[kk], kl[kk]
            # unknown: objectness not explained by any known class
            u = ob * (1.0 - cp.max(1).values)
            um = u >= th["unknown"]
            ub, us = boxes[um], u[um]
            if len(ub):
                uk = nms(ub, us, th["nms_unknown"])[: int(th["max_unknown"])]
                ub, us = ub[uk], us[uk]
            if len(ub) and len(kb):  # protect confident known boxes from unknown flooding (conflict rule)
                strong = sc >= th["protect"]
                if strong.any():
                    iou = box_iou(ub, kb[strong])
                    mx, arg = iou.max(1)
                    us = torch.where(mx >= 0.5, us * (1 - sc[strong][arg]), us)
                    keepu = us >= th["unknown"]
                    ub, us = ub[keepu], us[keepu]
            ow, oh = orig_sizes[i]
            sx, sy = ow / float(img_size), oh / float(img_size)
            rows: List[Dict[str, object]] = []
            for bx, s, l in zip(kb.tolist(), sc.tolist(), kl.tolist()):
                rows.append(self._row(class_list[l], s, bx, sx, sy, ow, oh))
            for bx, s in zip(ub.tolist(), us.tolist()):
                rows.append(self._row(UNKNOWN, s, bx, sx, sy, ow, oh))
            rows = [r for r in rows if r is not None]
            rows.sort(key=lambda r: (-r["score"], r["class_name"], r["xmin"], r["ymin"]))
            results.append(rows[:1000])
        return results

    @staticmethod
    def _row(name, score, b, sx, sy, ow, oh):
        x1, x2 = min(max(b[0] * sx, 0.0), ow), min(max(b[2] * sx, 0.0), ow)
        y1, y2 = min(max(b[1] * sy, 0.0), oh), min(max(b[3] * sy, 0.0), oh)
        if x2 - x1 < 1e-2 or y2 - y1 < 1e-2:
            return None
        return {"class_name": name, "score": round(float(min(max(score, 0.0), 1.0)), 6),
                "xmin": round(x1, 2), "ymin": round(y1, 2), "xmax": round(x2, 2), "ymax": round(y2, 2)}

    @staticmethod
    def flip_tta(out: Dict[str, torch.Tensor], out_flip: Dict[str, torch.Tensor], img_size: int) -> Dict[str, torch.Tensor]:
        """Merge original and h-flipped predictions into one candidate pool (NMS dedups afterwards)."""
        b = out_flip["boxes"].clone()
        b[..., [0, 2]] = img_size - out_flip["boxes"][..., [2, 0]]
        return {"boxes": torch.cat([out["boxes"], b], 1), "cls": torch.cat([out["cls"], out_flip["cls"]], 1),
                "obj": torch.cat([out["obj"], out_flip["obj"]], 1)}


# backwards-compatible alias for older scripts
Round1OWODDetector = AnveshakDetector
