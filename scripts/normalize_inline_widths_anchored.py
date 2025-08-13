import argparse
from pathlib import Path
import cv2, numpy as np, shutil

def write(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--target", type=int, default=274, help="final width")
    ap.add_argument("--anchor", choices=["left","right"], default="left",
                    help="keep this edge fixed; crop/pad on the other edge")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    kept = 0; skipped = 0
    for p in sorted(src.glob("iline_*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            skipped += 1
            continue
        h, w = im.shape
        if w == args.target:
            shutil.copy2(p, dst/p.name); kept += 1; continue

        if w > args.target:
            # crop from the opposite edge to respect the anchor
            if args.anchor == "left":
                im2 = im[:, :args.target]          # keep left side, cut right
            else:
                im2 = im[:, w-args.target:]         # keep right side, cut left
        else:
            # pad on the opposite edge
            pad = args.target - w
            if args.anchor == "left":
                im2 = np.pad(im, ((0,0),(0,pad)), mode="edge")   # pad right
            else:
                im2 = np.pad(im, ((0,0),(pad,0)), mode="edge")   # pad left
        write(im2, dst/p.name); kept += 1

    print(f"✅ wrote {kept} files to {dst}  (skipped={skipped})")

if __name__ == "__main__":
    main()
