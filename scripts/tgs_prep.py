import argparse, random
from pathlib import Path
import cv2, numpy as np
from tqdm import tqdm

def find_roots(root: Path):
    # try Kaggle-style layout
    cand = [
        root/"tgs-salt-identification-challenge"/"train",
        root/"tgs-salt-identification-challenge"/"train"/"images",  # some zips nest differently
    ]
    for c in cand:
        if c.exists(): return c
    raise SystemExit(f"Could not find TGS train folder under {root}")

def pairs_from(train_root: Path):
    if (train_root/"images").exists():
        img_dir = train_root/"images"; msk_dir = train_root/"masks"
        ids = [p.stem for p in img_dir.glob("*.png")]
        return [(img_dir/f"{i}.png", msk_dir/f"{i}.png") for i in ids if (msk_dir/f"{i}.png").exists()]
    else:
        # flat layout: train/<id>/images.png, train/<id>/masks.png (rare)
        out = []
        for iddir in train_root.iterdir():
            if not iddir.is_dir(): continue
            img = iddir/"images.png"; msk = iddir/"masks.png"
            if img.exists() and msk.exists(): out.append((img, msk))
        return out

def prep(in_root: Path, out_root: Path, size=256, val_split=0.15):
    out_tr_i = out_root/"patches"/"train"/"images"
    out_tr_m = out_root/"patches"/"train"/"masks"
    out_va_i = out_root/"patches"/"val"/"images"
    out_va_m = out_root/"patches"/"val"/"masks"
    for d in [out_tr_i, out_tr_m, out_va_i, out_va_m]: d.mkdir(parents=True, exist_ok=True)

    train_root = find_roots(in_root)
    pairs = pairs_from(train_root)
    assert pairs, f"No TGS pairs found under {train_root}"
    ids = list(range(len(pairs))); random.shuffle(ids)
    n_val = max(1, int(len(ids)*val_split))
    valset = set(ids[:n_val])

    tr=va=0
    for k,i in enumerate(tqdm(ids, desc="tgs-prep")):
        img_p, msk_p = pairs[i]
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        assert img is not None and msk is not None
        img = cv2.resize(img, (size,size), interpolation=cv2.INTER_CUBIC)
        msk = cv2.resize(msk, (size,size), interpolation=cv2.INTER_NEAREST)
        name = f"{Path(img_p).stem}.png"
        if i in valset:
            cv2.imwrite(str(out_va_i/name), img)
            cv2.imwrite(str(out_va_m/name), msk)
            va+=1
        else:
            cv2.imwrite(str(out_tr_i/name), img)
            cv2.imwrite(str(out_tr_m/name), msk)
            tr+=1
    print(f"✅ TGS ready: train={tr} val={va} out={out_root}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root",  default="data/raw/tgs")
    ap.add_argument("--out_root", default="data/processed/tgs")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--val_split", type=float, default=0.15)
    args = ap.parse_args()
    prep(Path(args.in_root), Path(args.out_root), args.size, args.val_split)
