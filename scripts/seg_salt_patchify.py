import argparse, random
from pathlib import Path
import numpy as np, cv2
from tqdm import tqdm

def norm01_robust(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

def patch_iter(img, msk, ps, stride):
    H, W = img.shape
    for y in range(0, H-ps+1, stride):
        for x in range(0, W-ps+1, stride):
            yield y, x, img[y:y+ps, x:x+ps], msk[y:y+ps, x:x+ps]

def collect_pairs(images_root: Path, masks_root: Path):
    pairs = []
    # find every inline folder under images, and join with masks/<vol_name>/inlines
    for inl_dir in images_root.rglob("inlines"):
        if not inl_dir.is_dir(): continue
        vol_name = inl_dir.parent.name  # e.g., salt-a1
        m_inl = masks_root / vol_name / "inlines"
        if not m_inl.exists(): 
            continue
        for ip in sorted(inl_dir.glob("iline_*.png")):
            mp = m_inl / ip.name
            if mp.exists():
                pairs.append((ip, mp, vol_name))
    return pairs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True)  # data/processed/seg_salt_full
    ap.add_argument("--masks_root",  required=True)  # data/processed/seg_salt_mask_slices
    ap.add_argument("--out_root",    required=True)  # data/processed/seg_salt
    ap.add_argument("--ps", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--val_split", type=float, default=0.15)
    args = ap.parse_args()

    images_root = Path(args.images_root)
    masks_root  = Path(args.masks_root)

    out = Path(args.out_root)
    tr_i = out/"patches"/"train"/"images"; tr_i.mkdir(parents=True, exist_ok=True)
    tr_m = out/"patches"/"train"/"masks";  tr_m.mkdir(parents=True, exist_ok=True)
    va_i = out/"patches"/"val"/"images";   va_i.mkdir(parents=True, exist_ok=True)
    va_m = out/"patches"/"val"/"masks";    va_m.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(images_root, masks_root)
    assert pairs, f"No matched image/mask pairs under {images_root} / {masks_root}"
    idxs = list(range(len(pairs))); random.shuffle(idxs)
    n_val = max(1, int(len(idxs)*args.val_split))
    valset = set(idxs[:n_val])

    tr=va=0
    for k,i in enumerate(tqdm(idxs, desc="seg-salt-patchify")):
        ip, mp, vol = pairs[i]
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        assert img is not None and msk is not None
        assert img.shape == msk.shape, f"shape mismatch: {ip} vs {mp} {img.shape}!={msk.shape}"

        img = norm01_robust(img)
        msk = (msk > 127).astype(np.float32)

        for y,x,pi,pm in patch_iter(img, msk, args.ps, args.stride):
            name = f"{vol}_{ip.stem}_y{y}_x{x}.png"
            if i in valset:
                cv2.imwrite(str(va_i/name), (pi*255).astype(np.uint8))
                cv2.imwrite(str(va_m/name), (pm*255).astype(np.uint8)); va+=1
            else:
                cv2.imwrite(str(tr_i/name), (pi*255).astype(np.uint8))
                cv2.imwrite(str(tr_m/name), (pm*255).astype(np.uint8)); tr+=1
    print(f"✅ seg-salt patches: train={tr} val={va} out={out}")

if __name__ == "__main__":
    main()
