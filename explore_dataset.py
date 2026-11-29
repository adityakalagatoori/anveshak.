import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def explore(images_dir: str, annotations_csv: str, classes_file: str) -> None:
    img_dir = Path(images_dir)
    img_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}]
    )
    class_list = [
        line.strip() for line in Path(classes_file).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    df = pd.read_csv(annotations_csv)

    print(f"Total image files: {len(img_files)}")
    print(f"Known classes in list: {len(class_list)}")
    print(f"Total annotation rows: {len(df)}")
    print(f"Unique annotated image_ids: {df['image_id'].nunique()}")

    sizes = []
    for p in img_files[: min(len(img_files), 200)]:
        with Image.open(p) as im:
            sizes.append(im.size)
    if sizes:
        ws, hs = zip(*sizes)
        print(
            f"Image width min/med/max: {min(ws)}/{int(np.median(ws))}/{max(ws)} | "
            f"height min/med/max: {min(hs)}/{int(np.median(hs))}/{max(hs)}"
        )

    counts = Counter(df["class_name"].astype(str))
    unlisted = {k: v for k, v in counts.items() if k not in set(class_list) and k != "unknown"}
    missing = [c for c in class_list if counts.get(c, 0) == 0]
    print(f"'unknown' rows in CSV: {counts.get('unknown', 0)}")
    print(f"Unlisted classes in CSV (excluding 'unknown'): {unlisted}")
    print(f"Classes in list with 0 annotations: {missing}")

    if {"xmin", "ymin", "xmax", "ymax"}.issubset(df.columns) and len(df) > 0:
        bw = (df["xmax"] - df["xmin"]).clip(lower=0)
        bh = (df["ymax"] - df["ymin"]).clip(lower=0)
        area = bw * bh
        print(f"BBox width min/med/max: {bw.min():.1f}/{bw.median():.1f}/{bw.max():.1f}")
        print(f"BBox height min/med/max: {bh.min():.1f}/{bh.median():.1f}/{bh.max():.1f}")
        print(f"BBox area min/med/max: {area.min():.1f}/{area.median():.1f}/{area.max():.1f}")

    print("Top 15 class counts:", counts.most_common(15))


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore Anveshak Round 1 dataset")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--annotations-csv", required=True)
    parser.add_argument("--classes-file", required=True)
    args = parser.parse_args()
    explore(args.images_dir, args.annotations_csv, args.classes_file)


if __name__ == "__main__":
    main()
