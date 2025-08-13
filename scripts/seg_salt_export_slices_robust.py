import argparse
from pathlib import Path
import numpy as np, segyio, cv2
from tqdm import tqdm

def norm(img, mode="robust"):
    img = img.astype(np.float32)
    if mode == "robust":
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    elif mode == "minmax":
        mn, mx = img.min(), img.max()
        img = (img - mn) / (mx - mn + 1e-6)
    else:
        m, s = img.mean(), img.std() + 1e-6
        img = (img - m) / s
        img = (img - (-3)) / (3 - (-3))
        img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)

def export_one(path: Path, out_root: Path, what="both", all_slices=False, max_slices=30, skip=10, scale="robust"):
    out_inl = out_root / "inlines"
    out_xln = out_root / "xlines"
    if what in ("both","inlines"): out_inl.mkdir(parents=True, exist_ok=True)
    if what in ("both","xlines"):  out_xln.mkdir(parents=True, exist_ok=True)

    # ignore segy geometry; read headers directly
    with segyio.open(path.as_posix(), "r", ignore_geometry=True) as f:
        nsamp = len(f.samples)
        inl = np.array(f.attributes(segyio.TraceField.INLINE_3D)[:], dtype=np.int64)
        xln = np.array(f.attributes(segyio.TraceField.CROSSLINE_3D)[:], dtype=np.int64)

        u_il = np.unique(inl)
        u_xl = np.unique(xln)

        if not all_slices:
            u_il = u_il[::skip][:max_slices]
            u_xl = u_xl[::skip][:max_slices]

        # Inlines
        if what in ("both","inlines"):
            for il in tqdm(u_il, desc=f"inlines {path.name}"):
                idx = np.where(inl == il)[0]
                if idx.size == 0: continue
                order = np.argsort(xln[idx])
                t_idx = idx[order]
                nx = t_idx.size
                img = np.empty((nsamp, nx), dtype=np.float32)
                for j, tr in enumerate(t_idx):
                    img[:, j] = f.trace[tr]
                cv2.imwrite(str(out_inl / f"iline_{il}.png"), norm(img, scale))

        # Xlines
        if what in ("both","xlines"):
            for xl in tqdm(u_xl, desc=f"xlines {path.name}"):
                idx = np.where(xln == xl)[0]
                if idx.size == 0: continue
                order = np.argsort(inl[idx])
                t_idx = idx[order]
                ni = t_idx.size
                img = np.empty((nsamp, ni), dtype=np.float32)
                for j, tr in enumerate(t_idx):
                    img[:, j] = f.trace[tr]
                cv2.imwrite(str(out_xln / f"xline_{xl}.png"), norm(img, scale))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--what", choices=["both","inlines","xlines"], default="both")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max_slices", type=int, default=30)
    ap.add_argument("--skip", type=int, default=10)
    ap.add_argument("--scale", choices=["robust","minmax","zscore"], default="robust")
    args = ap.parse_args()

    root = Path(args.root)
    out  = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    segys = list(root.rglob("*.segy")) + list(root.rglob("*.sgy"))
    assert segys, f"No SEGY files under {root}"

    print("Found SEGY files:")
    for s in segys: print(" -", s)

    for s in segys:
        rel = s.relative_to(root)
        sub = out / rel.parent / rel.stem
        export_one(s, sub, what=args.what, all_slices=args.all,
                   max_slices=args.max_slices, skip=args.skip, scale=args.scale)

    print("✅ export done →", out)

if __name__ == "__main__":
    main()
