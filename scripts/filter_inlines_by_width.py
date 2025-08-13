import argparse, shutil
from pathlib import Path
import cv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help=r"path\to\...\inlines")
    ap.add_argument("--dst", required=True, help=r"output folder for filtered inlines")
    ap.add_argument("--min_width", type=int, default=200, help="keep only images with width >= this")
    args = ap.parse_args()

    src = Path(args.src); dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    kept = skipped = 0
    for p in src.glob("iline_*.png"):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            skipped += 1
            continue
        h, w = im.shape
        if w >= args.min_width:
            shutil.copy2(p, dst / p.name)
            kept += 1
        else:
            skipped += 1
    print(f"✅ kept={kept}  skipped={skipped}  → {dst}")

if __name__ == "__main__":
    main()
