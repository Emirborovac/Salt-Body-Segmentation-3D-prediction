import argparse, os
from pathlib import Path
import numpy as np, cv2, segyio

def robust01(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    x = (x - lo) / max(hi - lo, 1e-6)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)

def export_inlines_from_cube(segy_path: Path, out_dir: Path, scale="robust"):
    out_inl = out_dir / "inlines"
    out_inl.mkdir(parents=True, exist_ok=True)
    with segyio.open(segy_path.as_posix(), strict=False, ignore_geometry=True) as f:
        cube = segyio.tools.cube(f)  # shape: (n_ilines, n_xlines, n_samples)
        # We want image as [samples, xlines] so depth is vertical
        n_il, n_xl, n_samp = cube.shape
        print(f"[{segy_path.name}] cube shape = (ilines={n_il}, xlines={n_xl}, samples={n_samp})")
        # Inline indices: if real numbers are unknown, just enumerate 0..n_il-1
        for i in range(n_il):
            img = cube[i].T  # (samples, xlines)
            if scale == "robust": img = robust01(img)
            elif scale == "minmax":
                mn, mx = img.min(), img.max()
                img = ((img - mn) / (mx - mn + 1e-6) * 255).clip(0,255).astype(np.uint8)
            else:  # zscore
                m, s = img.mean(), img.std() + 1e-6
                z = (img - m) / s
                z = (z - (-3)) / (3 - (-3))
                img = (np.clip(z, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(str(out_inl / f"iline_{i}.png"), img)
    print("✅ export done →", out_inl)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True, help=r"path\to\salt-a2.segy (or a1/b1)")
    ap.add_argument("--out", required=True, help=r"output root for this volume")
    ap.add_argument("--scale", choices=["robust","minmax","zscore"], default="robust")
    args = ap.parse_args()
    export_inlines_from_cube(Path(args.segy), Path(args.out), args.scale)

if __name__ == "__main__":
    main()
