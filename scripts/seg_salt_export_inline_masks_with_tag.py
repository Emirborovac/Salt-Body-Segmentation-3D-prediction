import argparse, re
from pathlib import Path
import numpy as np, cv2

def parse_inline_num(name: str):
    m = re.search(r"iline_(\d+)\.png$", name, re.I)
    return int(m.group(1)) if m else None

def list_inline_pngs(inl_dir: Path):
    pairs=[]
    for p in inl_dir.glob("iline_*.png"):
        n = parse_inline_num(p.name)
        if n is not None: pairs.append((p,n))
    pairs.sort(key=lambda t:t[1])
    return [p for p,_ in pairs]

def resize_cube_xy(mask3d, I, X, swap_xy=False, zflip=False):
    """mask3d [nx,ny,nz] -> cube [I,X,nz] with nearest-neighbor (XY only)."""
    vol = mask3d.transpose(1,0,2) if swap_xy else mask3d
    nx,ny,nz = vol.shape
    cube = np.empty((I, X, nz), dtype=np.uint8)
    for k in range(nz):
        cube[:,:,k] = cv2.resize(vol[:,:,k].astype(np.uint8), (X, I), interpolation=cv2.INTER_NEAREST)
    if zflip: cube = np.flip(cube, 2)
    return cube

def parse_tag(tag: str):
    tag = tag.upper()
    return (
        tag.startswith("B"),           # swap_xy
        ("_Z" in tag),                 # zflip
        ("FLIPI" in tag),              # flipI
        ("FLIPX" in tag),              # flipX
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--png_root", required=True)   # data/processed/seg_salt_full
    ap.add_argument("--out", default="data/processed/seg_salt_mask_slices")
    ap.add_argument("--tags", required=True, help='e.g. "salt-a1=B_flipI;salt-a2=B_flipX;salt-b1=B_Z_flipI"')
    args = ap.parse_args()

    mask3d = np.load(args.mask_npy)  # [nx,ny,nz], 0/1
    png_root = Path(args.png_root)
    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)

    # volume -> tag map
    tagmap={}
    for part in args.tags.split(";"):
        if not part.strip(): continue
        k,v = part.split("=")
        tagmap[k.strip()] = v.strip()

    # find inline dirs for all volumes under images root
    inl_dirs = sorted({p.parent for p in png_root.rglob("inlines")})
    assert inl_dirs, f"No inline folders under {png_root}"

    for vol_dir in inl_dirs:
        vol = vol_dir.name                      # e.g., salt-a1
        tag = tagmap.get(vol, "A")              # default 'A' if missing
        swap_xy, zflip, flipI, flipX = parse_tag(tag)

        img_inl = vol_dir / "inlines"
        files = list_inline_pngs(img_inl)
        if not files:
            print(f"skip {vol} (no iline_*.png)")
            continue

        # Build cube [I, Xref, nz] once; resize per-image to (W,H)
        I = len(files)
        # Xref = max width across images
        widths = []
        for p in files:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert im is not None, f"cannot read {p}"
            widths.append(im.shape[1])
        Xref = max(widths)
        cube = resize_cube_xy(mask3d, I, Xref, swap_xy=swap_xy, zflip=zflip)  # [I,Xref,nz]

        out_inl = out_root / vol / "inlines"
        out_inl.mkdir(parents=True, exist_ok=True)

        for i_idx, p in enumerate(files):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape
            ii = (I-1 - i_idx) if flipI else i_idx
            m = cube[ii,:,:]                             # [Xref, nz]  (X horizontal, nz depth)
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)  # -> [H,W]
            if flipX: m = np.fliplr(m)
            cv2.imwrite(str(out_inl / p.name), ((m>0).astype(np.uint8)*255))
        print(f"✅ wrote {len(files)} inline masks for {vol} using tag={tag} → {out_inl}")

if __name__ == "__main__":
    main()
