import argparse, re
from pathlib import Path
import numpy as np, cv2

ILINE_RE = re.compile(r"(?i)^iline_(-?\d+)\.png$")

def parse_tag(tag: str):
    t = tag.upper()
    return t.startswith("B"), ("_Z" in t), ("FLIPI" in t), ("FLIPX" in t)  # swap_xy, zflip, flipI, flipX

def list_inline_images(inl_dir: Path):
    files = []
    for p in inl_dir.glob("*.png"):
        m = ILINE_RE.match(p.name)
        if m:
            n = int(m.group(1))
            files.append((n, p))
    files.sort(key=lambda t: t[0])
    names = [p.name for _,p in files]
    files  = [p for _,p in files]
    index_of = {p.name:i for i,p in enumerate(files)}
    return files, names, index_of

def resize_cube_xy(mask3d, I, X, swap_xy=False, zflip=False):
    vol = mask3d.transpose(1,0,2) if swap_xy else mask3d  # [nx,ny,nz]
    nx,ny,nz = vol.shape
    cube = np.empty((I, X, nz), dtype=np.uint8)
    for k in range(nz):
        cube[:,:,k] = cv2.resize(vol[:,:,k].astype(np.uint8), (X, I), interpolation=cv2.INTER_NEAREST)
    if zflip: cube = np.flip(cube, 2)
    return cube  # [I,X,nz]

def write_mask_for_index(cube, i_idx, img_path, out_path, flipI=False, flipX=False):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"cannot read {img_path}"
    H,W = img.shape
    I = cube.shape[0]
    ii = (I-1 - i_idx) if flipI else i_idx
    m = cube[ii,:,:]                               # [X, nz]
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    if flipX: m = np.fliplr(m)
    cv2.imwrite(str(out_path), ((m>0).astype(np.uint8)*255))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--images_root", required=True)   # data/processed/seg_salt_full
    ap.add_argument("--masks_root",  required=True)   # data/processed/seg_salt_mask_slices
    ap.add_argument("--tags", required=True, help='e.g. "salt-a1=B_flipI;salt-a2=B_flipX;salt-b1=B_Z_flipI"')
    ap.add_argument("--fix", action="store_true", help="also generate any missing masks")
    args = ap.parse_args()

    mask3d = np.load(args.mask_npy)
    img_root = Path(args.images_root)
    msk_root = Path(args.masks_root); msk_root.mkdir(parents=True, exist_ok=True)

    # tag map
    tagmap = {}
    for part in args.tags.split(";"):
        part = part.strip()
        if not part: continue
        k,v = part.split("="); tagmap[k.strip()] = v.strip()

    # iterate volumes (parents of 'inlines')
    vols = sorted({p.parent for p in img_root.rglob("inlines")})
    assert vols, f"No inline folders under {img_root}"

    for vol_dir in vols:
        vol = vol_dir.name
        tag = tagmap.get(vol, "A")
        swap_xy, zflip, flipI, flipX = parse_tag(tag)

        img_inl = vol_dir / "inlines"
        msk_inl = msk_root / vol / "inlines"
        msk_inl.mkdir(parents=True, exist_ok=True)

        files, img_names, idx_of = list_inline_images(img_inl)
        msk_names = sorted([p.name for p in msk_inl.glob("iline_*.png")])
        img_set, msk_set = set(img_names), set(msk_names)
        missing = sorted(img_set - msk_set)

        print(f"{vol}: images={len(img_names)} masks={len(msk_names)} missing={len(missing)}")

        if missing and args.fix:
            # build cube once
            I = len(files)
            Wref = max(cv2.imread(str(p), 0).shape[1] for p in files)
            cube = resize_cube_xy(mask3d, I, Wref, swap_xy=swap_xy, zflip=zflip)
            fixed = 0
            for name in missing:
                i_idx = idx_of.get(name, None)
                if i_idx is None:
                    print(f"  ! skip {name}: cannot find index")
                    continue
                write_mask_for_index(cube, i_idx, img_inl/name, msk_inl/name, flipI=flipI, flipX=flipX)
                fixed += 1
            print(f"  -> fixed {fixed} files for {vol}")

if __name__ == "__main__":
    main()
