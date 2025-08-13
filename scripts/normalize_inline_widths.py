import argparse
from pathlib import Path
import cv2, numpy as np, shutil

def norm_width(src, dst, target=274):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    kept = 0
    for p in sorted(src.glob("iline_*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        h, w = im.shape
        if w == target:
            shutil.copy2(p, dst/p.name); kept += 1; continue
        if w > target:  # center-crop
            off = (w - target)//2
            im = im[:, off:off+target]
        else:          # pad equally on both sides
            pad_l = (target - w)//2
            pad_r = target - w - pad_l
            im = np.pad(im, ((0,0),(pad_l,pad_r)), mode="edge")
        cv2.imwrite(str(dst/p.name), im); kept += 1
    print(f"✅ wrote {kept} files to {dst}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--target", type=int, default=274)
    args = ap.parse_args()
    norm_width(args.src, args.dst, args.target)
