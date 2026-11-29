"""One-time decode of the 1024x1024 RGB tiles into a uint8 memmap (removes per-epoch TIFF decoding, the data bottleneck).
Output: data/cache/<split>.u8 (N,1024,1024,3) + <split>.ids.txt (row order)."""
import sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

SIDE = 1024
CACHE = Path("data/cache")


def _decode(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def build(split_dir: str, name: str, workers: int = 4):
    CACHE.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(split_dir).iterdir() if p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"})
    ids = [p.stem for p in files]
    mm = np.lib.format.open_memmap(CACHE / f"{name}.npy", mode="w+", dtype=np.uint8, shape=(len(files), SIDE, SIDE, 3))
    t = time.time()
    with Pool(workers) as pool:
        for i, arr in enumerate(pool.imap(_decode, files, chunksize=8)):
            mm[i] = arr
            if i % 1000 == 0:
                print(f"{name}: {i}/{len(files)} {time.time()-t:.0f}s", flush=True)
    mm.flush()
    (CACHE / f"{name}.ids.txt").write_text("\n".join(ids), encoding="utf-8")
    print(f"{name}: done {len(files)} in {time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    R = "data/round1/round1"
    for split, name in [("dataset_A/images", "A"), ("dataset_B/images", "B"), ("test/images", "test")]:
        build(f"{R}/{split}", name)
