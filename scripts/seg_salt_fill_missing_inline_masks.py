import argparse, re
from pathlib import Path
import numpy as np, cv2

ILINE_RE = re.compile(r"(?i)^iline_(\d+)\.png$")  # case-insensitive

def parse_tag(tag: str):
    t = tag.upper()
    return t.startswith("B"), ("_Z" in t), ("FLIPI" in t), ("FLIPX" in t)  # swap_xy, zflip, flipI, flipX

def list_inline_images(inl_dir: Path):
    files = []
    for p in inl_dir.iterdir():
        if p.is_file() and p.suffix.lower()==".png" and ILINE_RE.match(p.name):
            n = int(ILINE_RE.match(p.name).group(1))
            files.append((n, p))
    files.sort(key=lambda t: t[0])
    return [p for _,p in files]

def resize_cube_xy(mask3d, I, X, swap_xy=False, zflip=False):
    vol = mask3d.transpose(1,0,2) if swap_xy else mask3d   # [nx,ny,nz]
    nx,ny,nz = vol.shape
    cube = np.empty((I, X, nz), dtype=np.uint8)
    for k in range(nz):
        cube[:,:,k] = cv2.resize(vol[:,:,k].astype(np.uint8), (X, I), interpolation=cv2.INTER_NEAREST)
    if zflip: cube = np.flip(cube, 2)
    return cube  # [I,X,nz]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--images_root", required=True)   # data/processed/seg_salt_full
    ap.add_argument("--masks_root",  required=True)   # data/processed/seg_salt_mask_slices
    ap.add_argument("--tags", required=True, help='e.g. "salt-a1=B_flipI;salt-a2=B_flipX;salt-b1=B_Z_flipI"')
    args = ap.parse_args()

    mask3d = np.load(args.mask_npy)
    img_root = Path(args.images_root)
    msk_root = Path(args.masks_root); msk_root.mkdir(parents=True, exist_ok=True)

    # build tag map
    tagmap = {}
    for part in args.tags.split(";"):
        if not part.strip(): continue
        k,v = part.split("="); tagmap[k.strip()] = v.strip()

    # iterate all inline dirs under images_root
    inl_dirs = sorted({p.parent for p in img_root.rglob("inlines")})
    assert inl_dirs, f"No 'inlines' folders under {img_root}"

    for vol_dir in inl_dirs:
        vol = vol_dir.name
        tag = tagmap.get(vol, "A")
        swap_xy, zflip, flipI, flipX = parse_tag(tag)

        img_inl = vol_dir / "inlines"
        files = list_inline_images(img_inl)
        I = len(files)
        if I == 0:
            print(f"skip {vol} (no iline_*.png)"); continue

        # mask inline output dir
        out_inl = msk_root / vol / "inlines"
        out_inl.mkdir(parents=True, exist_ok=True)

        # build cube once (use max width as ref)
        Wref = max(cv2.imread(str(p), 0).shape[1] for p in files)
        cube = resize_cube_xy(mask3d, I, Wref, swap_xy=swap_xy, zflip=zflip)

        created = 0
        for i_idx, p in enumerate(files):
            out_p = out_inl / p.name
            if out_p.exists():
                continue  # keep existing; only fill missing
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape
            ii = (I-1 - i_idx) if flipI else i_idx
            m = cube[ii,:,:]                         # [Xref, nz]
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)  # -> [H,W]
            if flipX: m = np.fliplr(m)
            cv2.imwrite(str(out_p), ((m>0).astype(np.uint8)*255))
            created += 1
        print(f"{vol}: filled {created} missing masks (tag={tag}) → {out_inl}")

if __name__ == "__main__":
    main()
