"""Remote-sensing detection dataset.

Two modes:
  native=True  (competition data, 1024x1024 tiles): training samples are S x S crops (or mosaics / rescaled crops) at
               NATIVE scale, so small objects keep their pixel size. Evaluation and inference use the full native tile.
               Predicted boxes are already in tile pixels.
  native=False (resize mode, synthetic smoke test only): whole image resized to S x S, mosaic + copy-paste.

Label-incomplete-safe: classes outside `class_list` are treated as unlabelled, and a box clipped by a crop is dropped
unless at least `min_vis` of it remains (no half-boxes that teach 'background').
"""
import zlib
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, get_worker_info

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def is_val_id(image_id: str, val_frac: float) -> bool:
    """Deterministic hash split by tile id (stable across runs and machines)."""
    return (zlib.crc32(image_id.encode()) % 1000) < int(val_frac * 1000)


def collate_fn(batch):
    res = {"image_ids": [b["image_id"] for b in batch], "images": torch.stack([b["image"] for b in batch]),
           "orig_sizes": [b["orig_size"] for b in batch]}
    if "boxes" in batch[0]:
        res["boxes"], res["labels"] = [b["boxes"] for b in batch], [b["labels"] for b in batch]
    return res


def worker_init(worker_id: int) -> None:
    """Give every DataLoader worker its own RNG stream (otherwise all workers repeat the same augmentations)."""
    info = get_worker_info()
    ds = info.dataset
    base_seed = int(getattr(ds, "seed", 0))
    for d in (ds.datasets if hasattr(ds, "datasets") else [ds]):
        d.rng = np.random.default_rng(base_seed * 1000 + worker_id)


class Round1RemoteSensingDataset(Dataset):
    def __init__(self, images_dir: str, class_list: List[str], annotations_csv: Optional[str] = None,
                 is_test: bool = False, image_size: int = 512, augment: bool = False, id_filter=None,
                 keep_classes: Optional[List[str]] = None, mosaic_p: float = 0.0, copy_paste_p: float = 0.0,
                 seed: int = 0, native: bool = False, min_vis: float = 0.4, tile_side: int = 1024,
                 cache_npy: Optional[str] = None, scale_jitter: tuple = (1.0, 1.0)) -> None:
        self.dir, self.S = Path(images_dir), image_size
        self.class_list = class_list
        self.c2i = {c: i for i, c in enumerate(class_list)}
        self.is_test, self.augment = is_test, augment and not is_test
        self.mosaic_p, self.cp_p = mosaic_p, copy_paste_p
        self.native, self.min_vis = native, min_vis
        self.scale_jitter = scale_jitter
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.eval_side = tile_side if native else image_size
        self.tile_side = tile_side
        files = sorted(p for p in self.dir.iterdir() if p.suffix.lower() in EXTS)
        if id_filter is not None:
            files = [p for p in files if id_filter(p.stem)]
        self.ids = [p.stem for p in files]
        self.paths = {p.stem: p for p in files}
        # optional pre-decoded uint8 cache (build_cache.py); row index only, memmap opened lazily per process
        self.cache_npy, self._cache, self.cache_row = cache_npy, None, {}
        if cache_npy:
            cache_ids = Path(cache_npy).with_suffix(".ids.txt").read_text(encoding="utf-8").split("\n")
            self.cache_row = {iid: i for i, iid in enumerate(cache_ids)}
        self.ann: Dict[str, pd.DataFrame] = {}
        if annotations_csv and not is_test:
            df = pd.read_csv(annotations_csv, dtype={"image_id": str})
            df = df[df["class_name"].isin(self.c2i)]  # classes outside this stage's list are unlabelled here
            if keep_classes is not None:
                df = df[df["class_name"].isin(keep_classes)]
            for k, g in df.groupby("image_id"):
                self.ann[str(k)] = g
        self.class_counts = np.zeros(len(class_list))
        self.img_classes: Dict[str, set] = {}
        self.inst: Dict[int, list] = {}  # class id -> [(image_id, box)] for copy-paste sources
        for k, g in self.ann.items():
            self.img_classes[k] = set(g["class_name"])
            for c, x1, y1, x2, y2 in zip(g["class_name"], g["xmin"], g["ymin"], g["xmax"], g["ymax"]):
                ci = self.c2i[c]
                self.class_counts[ci] += 1
                self.inst.setdefault(ci, []).append((k, (float(x1), float(y1), float(x2), float(y2))))

    def __len__(self):
        return len(self.ids)

    @property
    def cache(self):
        if self.cache_npy and self._cache is None:
            self._cache = np.load(self.cache_npy, mmap_mode="r")
        return self._cache

    # ---- loading --------------------------------------------------------------------------------
    def _gt(self, iid: str):
        g = self.ann.get(iid)
        if g is None or len(g) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        b = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(np.float32).copy()
        return b, np.array([self.c2i[c] for c in g["class_name"]], np.int64)

    def _read_region(self, iid: str, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Read only the pixels of one region (cache: touches just those rows; file: decodes the tile once)."""
        if self.cache_npy:
            return np.array(self.cache[self.cache_row[iid], y0:y1, x0:x1])
        with Image.open(self.paths[iid]) as im:
            return np.asarray(im.convert("RGB"))[y0:y1, x0:x1].copy()

    def eval_item(self, iid: str):
        """Image + GT in the EVALUATION frame: (uint8 HxWx3, boxes Nx4, label ids, (orig_w, orig_h))."""
        if self.native:
            arr = self._read_region(iid, 0, 0, self.tile_side, self.tile_side)
            ow = oh = self.tile_side
            b, l = self._gt(iid)
            return arr, b, l, (ow, oh)
        with Image.open(self.paths[iid]) as im:
            im = im.convert("RGB")
            ow, oh = im.size
            arr = np.asarray(im.resize((self.S, self.S), Image.BILINEAR))
        b, l = self._gt(iid)
        if len(b):
            b[:, [0, 2]] *= self.S / ow
            b[:, [1, 3]] *= self.S / oh
        return arr, b, l, (ow, oh)

    def _load(self, image_id: str):  # resize-mode helper
        return self.eval_item(image_id)

    @staticmethod
    def _filter(b, l, orig_area, W, H, min_vis=0.3):
        if len(b) == 0:
            return b, l
        b = b.copy()
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        keep = (area >= min_vis * orig_area) & ((b[:, 2] - b[:, 0]) >= 2) & ((b[:, 3] - b[:, 1]) >= 2)
        return b[keep], l[keep]

    def repeat_factors(self, t: float = 0.3) -> np.ndarray:
        """LVIS repeat-factor sampling: boosts images that contain rare (few-shot) classes."""
        n = max(len(self.ids), 1)
        f = {c: sum(c in s for s in self.img_classes.values()) / n for c in self.class_list}
        out = []
        for i in self.ids:
            cs = self.img_classes.get(i, set())
            out.append(max([1.0] + [max(1.0, (t / max(f[c], 1e-6)) ** 0.5) for c in cs]))
        return np.array(out)

    # ---- native-scale training samples --------------------------------------------------------
    def _native_crop(self, iid: str, cs: int):
        """cs x cs crop at native scale; boxes clipped and kept only if >= min_vis of them is inside."""
        H = W = self.tile_side
        cs = min(cs, H)
        x0 = int(self.rng.integers(0, W - cs + 1))
        y0 = int(self.rng.integers(0, H - cs + 1))
        crop = self._read_region(iid, x0, y0, x0 + cs, y0 + cs)
        b, l = self._gt(iid)
        if len(b):
            orig_area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            b = b - np.array([x0, y0, x0, y0], np.float32)
            b, l = self._filter(b, l, orig_area, cs, cs, min_vis=self.min_vis)
        return crop, b.astype(np.float32), l

    def _scaled_crop(self, iid: str):
        """Scale jitter: crop a region of side S/s then resize it to S, so objects are rescaled by s."""
        lo, hi = self.scale_jitter
        s = float(self.rng.uniform(lo, hi))
        cs = int(min(self.tile_side, round(self.S / s)))
        crop, b, l = self._native_crop(iid, cs)
        if cs != self.S:
            crop = np.asarray(Image.fromarray(crop).resize((self.S, self.S), Image.BILINEAR))
            if len(b):
                b = b * (self.S / cs)
        return crop, b.astype(np.float32), l

    def _native_mosaic(self, iid: str):
        """Four native crops of side S/2 from random tiles, tiled into one S x S sample (object scale unchanged)."""
        S, h = self.S, self.S // 2
        canvas = np.zeros((S, S, 3), np.uint8)
        bs, ls = [], []
        ids = [iid] + [self.ids[int(j)] for j in self.rng.integers(0, len(self.ids), 3)]
        for q, tid in enumerate(ids):
            crop, b, l = self._native_crop(tid, h)
            ox, oy = (q % 2) * h, (q // 2) * h
            canvas[oy:oy + h, ox:ox + h] = crop
            if len(b):
                bs.append(b + np.array([ox, oy, ox, oy], np.float32)); ls.append(l)
        if not bs:
            return canvas, np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        return canvas, np.concatenate(bs), np.concatenate(ls)

    def _paste_rare(self, img: np.ndarray, b: np.ndarray, l: np.ndarray):
        """Copy-paste: paste one instance of a rare class (sampled by inverse frequency) into a free area."""
        present = [c for c in range(len(self.class_list)) if self.class_counts[c] > 0 and c in self.inst]
        if not present:
            return img, b, l
        w = np.array([1.0 / self.class_counts[c] for c in present]); w /= w.sum()
        c = present[int(self.rng.choice(len(present), p=w))]
        src_iid, (x1, y1, x2, y2) = self.inst[c][int(self.rng.integers(0, len(self.inst[c])))]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        pw, ph = x2 - x1, y2 - y1
        S = img.shape[0]
        if pw < 4 or ph < 4 or pw >= S - 2 or ph >= S - 2:
            return img, b, l
        patch = self._read_region(src_iid, x1, y1, x2, y2)
        for _ in range(8):
            px, py = int(self.rng.integers(0, S - pw)), int(self.rng.integers(0, S - ph))
            nb = np.array([[px, py, px + pw, py + ph]], np.float32)
            if len(b) == 0 or _iou_max(nb, b) < 0.05:
                img = img.copy()
                img[py:py + ph, px:px + pw] = patch
                return img, np.concatenate([b, nb]), np.concatenate([l, np.array([c], np.int64)])
        return img, b, l

    # ---- resize-mode augmentation (synthetic smoke test only) ----------------------------------
    def _mosaic_or_crop(self, idx: int):
        S, r = self.S, self.rng
        if r.random() < self.mosaic_p:
            ids = [self.ids[idx]] + [self.ids[int(j)] for j in r.integers(0, len(self.ids), 3)]
            canvas = np.zeros((2 * S, 2 * S, 3), np.uint8)
            bs, ls = [], []
            for q, iid in enumerate(ids):
                a, b, l, _ = self._load(iid)
                ox, oy = (q % 2) * S, (q // 2) * S
                canvas[oy:oy + S, ox:ox + S] = a
                if len(b):
                    b = b + np.array([ox, oy, ox, oy], np.float32)
                bs.append(b); ls.append(l)
            img, b, l = canvas, np.concatenate(bs), np.concatenate(ls)
            W = H = 2 * S
            cw = int(S * r.uniform(1.0, 1.6))
        else:
            img, b, l, _ = self._load(self.ids[idx])
            W = H = S
            cw = int(S * r.uniform(0.6, 1.0))
        x0, y0 = int(r.integers(0, W - cw + 1)), int(r.integers(0, H - cw + 1))
        area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) if len(b) else np.zeros(0)
        if len(b):
            b = b - np.array([x0, y0, x0, y0], np.float32)
        b, l = self._filter(b, l, area0, cw, cw) if len(b) else (b, l)
        crop = img[y0:y0 + cw, x0:x0 + cw]
        crop = np.asarray(Image.fromarray(crop).resize((S, S), Image.BILINEAR))
        if len(b):
            b = b * (S / cw)
        return crop, b.astype(np.float32), l

    def _aug(self, img, b, l):
        r, S = self.rng, img.shape[0]
        if r.random() < 0.5:  # transpose + flips = dihedral group (aerial imagery is rotation-invariant)
            img = img.transpose(1, 0, 2)
            if len(b):
                b = b[:, [1, 0, 3, 2]]
        if r.random() < 0.5:
            img = img[:, ::-1]
            if len(b):
                b = np.stack([S - b[:, 2], b[:, 1], S - b[:, 0], b[:, 3]], 1)
        if r.random() < 0.5:
            img = img[::-1]
            if len(b):
                b = np.stack([b[:, 0], S - b[:, 3], b[:, 2], S - b[:, 1]], 1)
        img = img.astype(np.float32)
        img = img * r.uniform(0.85, 1.15, size=(1, 1, 3)) + r.uniform(-12, 12)
        return np.clip(img, 0, 255).astype(np.uint8), b.astype(np.float32), l

    def __getitem__(self, idx: int):
        iid = self.ids[idx]
        if self.is_test:
            arr, _, _, (ow, oh) = self.eval_item(iid)
            t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)
            return {"image_id": iid, "image": t, "orig_size": (ow, oh)}
        if self.augment and self.native:
            if self.rng.random() < self.mosaic_p:
                img, b, l = self._native_mosaic(iid)
            else:
                img, b, l = self._scaled_crop(iid)
            if self.rng.random() < self.cp_p:
                img, b, l = self._paste_rare(np.ascontiguousarray(img), b, l)
            img, b, l = self._aug(np.ascontiguousarray(img), b, l)
            orig = (img.shape[1], img.shape[0])
        elif self.augment:
            img, b, l = self._mosaic_or_crop(idx)
            img, b, l = self._aug(np.ascontiguousarray(img), b, l)
            orig = (self.S, self.S)
        else:
            img, b, l, orig = self.eval_item(iid)
        t = torch.from_numpy(np.ascontiguousarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
        return {"image_id": iid, "image": t, "boxes": torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)),
                "labels": torch.from_numpy(np.asarray(l, dtype=np.int64)), "orig_size": orig}


def _iou_max(a, bs):
    ix1, iy1 = np.maximum(a[0, 0], bs[:, 0]), np.maximum(a[0, 1], bs[:, 1])
    ix2, iy2 = np.minimum(a[0, 2], bs[:, 2]), np.minimum(a[0, 3], bs[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[0, 2] - a[0, 0]) * (a[0, 3] - a[0, 1])
    ab = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return float((inter / np.maximum(aa + ab - inter, 1e-9)).max())
