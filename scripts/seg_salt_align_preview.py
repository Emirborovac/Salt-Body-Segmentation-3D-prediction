# seg_salt_align_preview.py — robust per-image resize so shapes always match
import argparse, re
from pathlib import Path
import numpy as np, cv2
from tqdm import tqdm

def parse_inline_num(name: str):
    m = re.search(r"iline_(\d+)\.png$", name, re.I)
    return int(m.group(1)) if m else None

def list_inline_pngs(segy_dir: Path):
    inl_dir = segy_dir / "inlines"
    pairs = []
    for p in inl_dir.glob("iline_*.png"):
        n = parse_inline_num(p.name)
        if n is not None:
            pairs.append((p, n))
    pairs.sort(key=lambda t: t[1])   # sort by inline number
    files = [p for p,_ in pairs]
    nums  = [n for _,n in pairs]
    return files, nums

def resize3d_xyz_nn(vol, I, X, Z, swap_xy=False, zflip=False):
    """vol: [nx,ny,nz] -> [I,X,Z] using nearest-neighbor; coarse reference grid."""
    if swap_xy: vol = vol.transpose(1,0,2)
    nx, ny, nz = vol.shape
    tmp = np.empty((I, X, nz), dtype=np.uint8)
    for k in range(nz):
        tmp[:,:,k] = cv2.resize(vol[:,:,k].astype(np.uint8), (X, I), interpolation=cv2.INTER_NEAREST)
    # keep Z as-is here; we will resize depth per-image later
    if zflip: tmp = np.flip(tmp, 2)
    return tmp  # [I,X,nz]

def overlay(img_u8, mask_u8):
    # draw mask edges on top of seismic
    edge = cv2.Canny(mask_u8, 0, 1)
    color = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    color[edge > 0] = (0,255,255)
    return np.concatenate([cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR), color], axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--png_root",  required=True)
    ap.add_argument("--out",       default="data/processed/seg_salt_mask_slices")
    ap.add_argument("--samples",   type=int, default=1)
    args = ap.parse_args()

    mask3d = np.load(args.mask_npy)  # [nx,ny,nz], 0/1
    png_root = Path(args.png_root); out_root = Path(args.out)

    # find inline folders per volume
    inl_dirs = sorted({p.parent for p in png_root.rglob("inlines")})
    assert inl_dirs, f"No inline folders under {png_root}"

    for vol_dir in inl_dirs:
        files, nums = list_inline_pngs(vol_dir)
        if not files:
            print(f"skip {vol_dir} (no iline_*.png)")
            continue

        # choose a few positions (middle by default)
        mid_idx = len(files)//2
        picks = [mid_idx]
        if args.samples > 1:
            picks = sorted(set([len(files)//4, mid_idx, 3*len(files)//4]))[:args.samples]

        # reference XY size for building candidate cubes
        # (per-image we still resize to that file's exact HxW)
        widths  = []
        heights = []
        for p in files:
            h,w = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).shape
            heights.append(h); widths.append(w)
        I = len(files); Xref = max(widths); Zref = max(heights)

        # candidates (two XY swaps × optional Z flip)
        cand = {
            "A":   resize3d_xyz_nn(mask3d, I, Xref, Zref, swap_xy=False, zflip=False),
            "A_Z": resize3d_xyz_nn(mask3d, I, Xref, Zref, swap_xy=False, zflip=True),
            "B":   resize3d_xyz_nn(mask3d, I, Xref, Zref, swap_xy=True,  zflip=False),
            "B_Z": resize3d_xyz_nn(mask3d, I, Xref, Zref, swap_xy=True,  zflip=True),
        }

        prev_dir = out_root / vol_dir.name / "_previews_inline"
        prev_dir.mkdir(parents=True, exist_ok=True)

        for i_idx in picks:
            img = cv2.imread(str(files[i_idx]), cv2.IMREAD_GRAYSCALE)
            H,W = img.shape
            for tag, cube in cand.items():
                for flipI in [False, True]:
                    for flipX in [False, True]:
                        ii = (I-1 - i_idx) if flipI else i_idx
                        m = cube[ii,:,:]                  # [Xref, Zref] in our convention
                        # resize mask slice to this image's exact (W,H)
                        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                        if flipX: m = np.fliplr(m)
                        ov = overlay(img, (m>0).astype(np.uint8)*255)
                        name = f"inline_{nums[ii]}_{tag}{'_flipI' if flipI else ''}{'_flipX' if flipX else ''}.png"
                        cv2.imwrite(str(prev_dir / name), ov)
        print(f"wrote previews → {prev_dir}")

if __name__ == "__main__":
    main()
