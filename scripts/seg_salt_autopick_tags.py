import argparse, re
from pathlib import Path
import numpy as np, cv2
from tqdm import tqdm

TAGS = [
    "A","A_flipI","A_flipX","A_flipI_flipX",
    "A_Z","A_Z_flipI","A_Z_flipX","A_Z_flipI_flipX",
    "B","B_flipI","B_flipX","B_flipI_flipX",
    "B_Z","B_Z_flipI","B_Z_flipX","B_Z_flipI_flipX",
]

def parse_inline_num(name: str):
    m = re.search(r"iline_(\d+)\.png$", name, re.I)
    return int(m.group(1)) if m else None

def list_inline_pngs(segy_dir: Path):
    inl_dir = segy_dir / "inlines"
    pairs = []
    for p in inl_dir.glob("iline_*.png"):
        n = parse_inline_num(p.name)
        if n is not None: pairs.append((p,n))
    pairs.sort(key=lambda t: t[1])
    files = [p for p,_ in pairs]
    return files

def resize_cube_xy(mask3d, I, X, swap_xy=False, zflip=False):
    vol = mask3d.transpose(1,0,2) if swap_xy else mask3d  # [nx,ny,nz]
    nx,ny,nz = vol.shape
    cube = np.empty((I, X, nz), dtype=np.uint8)
    for k in range(nz):
        cube[:,:,k] = cv2.resize(vol[:,:,k].astype(np.uint8), (X, I), interpolation=cv2.INTER_NEAREST)
    if zflip: cube = np.flip(cube, 2)
    return cube  # [I,X,nz]

def parse_tag(tag: str):
    tag = tag.upper()
    swap_xy = tag.startswith("B")
    zflip   = "_Z" in tag
    flipI   = "FLIPI" in tag
    flipX   = "FLIPX" in tag
    return swap_xy, zflip, flipI, flipX

def mask_for_inline(cube, i_idx, H, W, flipI=False, flipX=False):
    I,X,nz = cube.shape
    ii = (I-1 - i_idx) if flipI else i_idx
    m = cube[ii,:,:]                      # [X,nz]
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)  # to image size
    if flipX: m = np.fliplr(m)
    return (m > 0).astype(np.uint8)*255

def edge_score(img_u8, mask_u8):
    e_img = cv2.Canny(img_u8, 50, 150)     # seismic edges
    e_msk = cv2.Canny(mask_u8, 0, 1)       # mask edges
    overlap = (e_img>0) & (e_msk>0)
    return overlap.sum() / (e_msk>0).sum().clip(min=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--png_root",  required=True)
    ap.add_argument("--samples", type=int, default=3, help="inline samples per volume")
    args = ap.parse_args()

    mask3d = np.load(args.mask_npy)  # [nx,ny,nz]
    png_root = Path(args.png_root)

    vols = sorted({p.parent for p in png_root.rglob("inlines")})
    assert vols, f"No inline folders under {png_root}"

    for vol_dir in vols:
        files = list_inline_pngs(vol_dir)
        if not files:
            print(f"skip {vol_dir.name} (no iline_*.png)")
            continue

        # pick positions: quarter, mid, three-quarters (bounded)
        idxs = sorted(set([len(files)//4, len(files)//2, 3*len(files)//4]))[:max(1,args.samples)]

        # reference XY for building cubes (we'll still resize per-image)
        Wref = max(cv2.imread(str(p), 0).shape[1] for p in files)
        I = len(files)

        scores = {}
        for tag in TAGS:
            swap_xy, zflip, flipI, flipX = parse_tag(tag)
            cube = resize_cube_xy(mask3d, I, Wref, swap_xy=swap_xy, zflip=zflip)
            s_acc = 0.0
            for i_idx in idxs:
                img = cv2.imread(str(files[i_idx]), cv2.IMREAD_GRAYSCALE)
                H,W = img.shape
                m = mask_for_inline(cube, i_idx, H, W, flipI=flipI, flipX=flipX)
                s_acc += edge_score(img, m)
            scores[tag] = s_acc / len(idxs)

        best = max(scores, key=scores.get)
        print(f"{vol_dir.name}: {best}  (scores: {sorted([(k,round(v,4)) for k,v in scores.items()], key=lambda x:-x[1])[:3]})")

if __name__ == "__main__":
    main()
