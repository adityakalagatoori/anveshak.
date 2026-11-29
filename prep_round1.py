"""Convert the official Round 1 release (data/round1/round1/...) into the CSV/class-file layout used by train_round1.py.

Official layout:
  round1/class_list.csv                     class_id,label  (label 'unknown' may be present)
  round1/dataset_A/{images/*.tif,labels/*.json,tiles.csv}
  round1/dataset_B/{images/*.tif,labels/*.json,tiles.csv}
  round1/test/{images/*.tif,tiles.csv}
  label json: {"tile_id","width","height","bbox_format":"xyxy","annotations":[{"label","class_id","obj_id","bbox":[x1,y1,x2,y2]}]}

Output (data/prepared/):
  set_a.csv, set_b.csv                      image_id,class_name,xmin,ymin,xmax,ymax  (class_name = opaque label)
  classes_A.txt, classes_B.txt              the labels present in each set's annotations, in class_id order
  classes_R1.txt                            full Round 1 list (from class_list.csv, 'unknown' removed)
  set_a_images/ set_b_images/ test_images/ symlink-free paths are referenced via the --root arguments
Also prints statistics to decide the few-shot / base split.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import argparse

ROOT = Path("data/round1/round1")
OUT = Path("data/prepared")


def read_classes():
    rows = list(csv.DictReader(open(ROOT / "class_list.csv", encoding="utf-8")))
    out = [(int(r["class_id"]), r["label"]) for r in rows if r["label"] != "unknown"]
    return sorted(out)


def convert(split: str):
    labels_dir = ROOT / split / "labels"
    out_rows, label_count, img_count, empty = [], Counter(), 0, 0
    id2label = {}
    for jf in sorted(labels_dir.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        img_count += 1
        if not d["annotations"]:
            empty += 1
        for a in d["annotations"]:
            x1, y1, x2, y2 = a["bbox"]
            if not (x2 > x1 and y2 > y1):
                continue
            out_rows.append([d["tile_id"], a["label"], x1, y1, x2, y2])
            label_count[a["label"]] += 1
            id2label[a["label"]] = a["class_id"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
        w.writerows(out_rows)
    return img_count, empty, label_count, id2label


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    classes = read_classes()
    print(f"class_list.csv: {len(classes)} known labels (unknown excluded)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classes_R1.txt").write_text("\n".join(l for _, l in classes), encoding="utf-8")
    stats = {}
    for split in ("dataset_A", "dataset_B"):
        n, empty, lc, id2 = convert(split)
        stats[split] = (n, empty, lc, id2)
        print(f"{split}: {n} tiles, {empty} with no annotations, {sum(lc.values())} boxes, {len(lc)} labels")
        print("  label -> class_id present:", sorted(id2.items(), key=lambda kv: kv[1])[:5], "...")
    a_labels = set(stats["dataset_A"][2])
    b_labels = set(stats["dataset_B"][2])
    all_labels = [l for _, l in classes]
    print(f"labels in A: {len(a_labels)}  in B: {len(b_labels)}  overlap: {len(a_labels & b_labels)}")
    print(f"labels only in B: {len(b_labels - a_labels)}; in class list but in neither set: "
          f"{len(set(all_labels) - a_labels - b_labels)}")
    # Set-A classes and Set-B classes, with the class_id order the official list uses
    id_of = {l: i for i, l in classes}
    a_sorted = sorted(a_labels, key=lambda l: id_of.get(l, 10**6))
    b_only = sorted(b_labels - a_labels, key=lambda l: id_of.get(l, 10**6))
    (OUT / "classes_A.txt").write_text("\n".join(a_sorted), encoding="utf-8")
    (OUT / "classes_B_new.txt").write_text("\n".join(b_only), encoding="utf-8")
    (OUT / "classes_AB.txt").write_text("\n".join(a_sorted + b_only), encoding="utf-8")
    print("wrote classes_A.txt, classes_B_new.txt, classes_AB.txt, classes_R1.txt")


if __name__ == "__main__":
    main()
