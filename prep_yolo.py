"""Build a YOLO-format view of the official Set A data (hard links for images, no copies).
data/yolo/images/{train,val}/*.tif  (hard links to the official tiles)
data/yolo/labels/{train,val}/*.txt  (class cx cy w h, normalised, class = index in classes_A.txt)
"""
import json, os
from pathlib import Path
from dataset import is_val_id
SRC = Path("data/round1/round1/dataset_A")
OUT = Path("data/yolo")
classes = [l.strip() for l in open("data/prepared/classes_A.txt", encoding="utf-8") if l.strip()]
c2i = {c: i for i, c in enumerate(classes)}
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
counts = {"train": 0, "val": 0}
for jf in sorted((SRC / "labels").glob("*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    tid, W, H = d["tile_id"], float(d["width"]), float(d["height"])
    split = "val" if is_val_id(tid, 0.1) else "train"
    lines = []
    for a in d["annotations"]:
        if a["label"] not in c2i:
            continue
        x1, y1, x2, y2 = a["bbox"]
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{c2i[a['label']]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    (OUT / "labels" / split / f"{tid}.txt").write_text("\n".join(lines), encoding="utf-8")
    dst = OUT / "images" / split / f"{tid}.tif"
    if not dst.exists():
        os.link(SRC / "images" / f"{tid}.tif", dst)
    counts[split] += 1
names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
(OUT / "set_a.yaml").write_text(f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")
print(counts, "classes", len(classes))
