# scripts/train_unet_25d_from_inlines.py
import argparse, os, re, random, platform
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- utils ----------------
INLINE_RX = re.compile(r"iline_(\-?\d+)\.png$", re.IGNORECASE)

def robust01(x: np.ndarray):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if not np.isfinite(lo): lo = 0.0
    if not np.isfinite(hi): hi = 1.0
    x = (x - lo) / max(hi - lo, 1e-6)
    return np.clip(x, 0, 1)

def inflate_first_conv(state_dict, in_ch_new: int, key="e1.0.weight"):
    """Inflate 1-ch first conv weights to in_ch_new by repeating and averaging."""
    if key not in state_dict: return state_dict
    w = state_dict[key]  # [Cout, Cin, k, k]
    Cout, Cin, k1, k2 = w.shape
    if Cin == in_ch_new: return state_dict
    base = w
    if Cin != 1:
        # average across existing Cin to 1, then tile
        base = w.mean(dim=1, keepdim=True)
    w_new = base.repeat(1, in_ch_new, 1, 1) / in_ch_new
    state_dict[key] = w_new
    return state_dict

# ---------------- dataset ----------------
class Inline25D(Dataset):
    """
    Builds 2.5D tiles from inline PNGs:
    - images_root: scans **/*/inlines/iline_*.png (SEG Salt exports)
    - masks_root:  expects <volume>/inlines/iline_*.png (our aligned masks)
    """
    def __init__(self, images_root, masks_root, split="train",
                 ps=256, stride=256, k=2, neg_ratio=1.0, aug=False, seed=1337):
        super().__init__()
        self.images_root = Path(images_root)
        self.masks_root  = Path(masks_root)
        self.ps, self.stride, self.k = ps, stride, k
        self.aug = (aug and split=="train")
        self.split = split
        self.rng = random.Random(seed)

        # discover volumes (match by last folder name containing 'salt-')
        vols = []
        for p in self.images_root.rglob("inlines"):
            vol_name = p.parent.name  # e.g., salt-a1
            if not vol_name.lower().startswith("salt-"): continue
            img_inlines = sorted([q for q in p.glob("iline_*.png")], key=self._num)
            if not img_inlines: continue
            mask_dir = self.masks_root / vol_name / "inlines"
            if not mask_dir.exists(): continue
            msk_inlines = {self._num(q): q for q in mask_dir.glob("iline_*.png")}
            # pair only those with masks
            pairs = [(ip, msk_inlines.get(self._num(ip))) for ip in img_inlines]
            pairs = [(ip, mp) for ip, mp in pairs if mp is not None]
            if pairs: vols.append((vol_name, pairs))

        assert vols, f"No inline volumes found under {images_root}"
        self.vols = vols

        # build tile index (inline-level tiling)
        pos_tiles, neg_tiles = [], []
        for vol_name, pairs in self.vols:
            # list all available inline indices for neighbor stacking
            idxs = sorted([self._num(ip) for ip, _ in pairs])
            idx_to_img = {self._num(ip): ip for ip, _ in pairs}
            idx_to_msk = {self._num(mp): mp for _, mp in pairs}
            for idx in idxs:
                ip = idx_to_img[idx]; mp = idx_to_msk[idx]
                img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE); h, w = img.shape
                msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                # tile grid
                for y in range(0, h - ps + 1, stride):
                    for x in range(0, w - ps + 1, stride):
                        m = msk[y:y+ps, x:x+ps]
                        entry = (vol_name, idx, x, y)
                        if m.sum() > 0:
                            pos_tiles.append(entry)
                        else:
                            neg_tiles.append(entry)

        if split == "train":
            self.rng.shuffle(neg_tiles)
            keep_neg = int(len(pos_tiles) * neg_ratio)
            self.tiles = pos_tiles + neg_tiles[:keep_neg]
            self.rng.shuffle(self.tiles)
            print(f"[{split}] tiles -> pos={len(pos_tiles)} neg_kept={min(len(neg_tiles), keep_neg)} total={len(self.tiles)}")
        else:
            # use full set (pos + neg) for val
            self.tiles = pos_tiles + neg_tiles
            print(f"[{split}] tiles -> total={len(self.tiles)} (pos={len(pos_tiles)}, neg={len(neg_tiles)})")

        # cache lookups per volume
        self.vol_to_idx = {}
        for vol_name, pairs in self.vols:
            idxs = sorted([self._num(ip) for ip, _ in pairs])
            self.vol_to_idx[vol_name] = idxs
            # per-index path maps
            self.vol_to_img = getattr(self, "vol_to_img", {})
            self.vol_to_msk = getattr(self, "vol_to_msk", {})
            for ip, mp in pairs:
                n = self._num(ip)
                self.vol_to_img[(vol_name, n)] = ip
                self.vol_to_msk[(vol_name, n)] = mp

    def _num(self, p: Path):
        m = INLINE_RX.search(p.name)
        return int(m.group(1)) if m else None

    def __len__(self): return len(self.tiles)

    def _stack_neighbors(self, vol_name, idx_center):
        idxs_available = self.vol_to_idx[vol_name]
        # nearest available neighbor indices for ±k (replicate edges)
        def nearest(existing, target):
            # find closest number in existing
            return min(existing, key=lambda v: abs(v - target))
        chans = []
        for d in range(-self.k, self.k+1):
            tgt = idx_center + d
            if tgt not in idxs_available:
                tgt = nearest(idxs_available, tgt)
            ip = self.vol_to_img[(vol_name, tgt)]
            img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            img = robust01(img)
            chans.append(img)
        arr = np.stack(chans, axis=0)  # [C,H,W]
        return arr

    def _augment(self, imgC, msk):
        # imgC: [C,H,W] in 0..1
        if random.random()<0.5:
            imgC = imgC[..., ::-1].copy()
            msk  = msk[..., ::-1].copy()
        if random.random()<0.5:
            alpha = 1.0 + (random.random()*0.4 - 0.2)
            beta  = (random.random()*0.2 - 0.1)
            imgC = np.clip(imgC*alpha + beta, 0, 1)
        return imgC, msk

    def __getitem__(self, i):
        vol, idx, x, y = self.tiles[i]
        imgC = self._stack_neighbors(vol, idx)                   # [C,H,W]
        mp   = self.vol_to_msk[(vol, idx)]
        msk  = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE).astype(np.float32)

        ps = self.ps
        patchC = imgC[:, y:y+ps, x:x+ps]                         # [C,ps,ps]
        patchM = (msk[y:y+ps, x:x+ps] > 127).astype(np.float32)  # [ps,ps]

        if self.aug and self.split=="train":
            patchC, patchM = self._augment(patchC, patchM)

        patchC = np.nan_to_num(patchC, nan=0.0, posinf=1.0, neginf=0.0)
        patchM = np.nan_to_num(patchM, nan=0.0, posinf=0.0, neginf=0.0)

        img_t = torch.from_numpy(patchC.copy())                  # [C,H,W]
        msk_t = torch.from_numpy(patchM[None, ...].copy())       # [1,H,W]
        return img_t.float(), msk_t.float()

# ---------------- model ----------------
def conv_block(i,o):
    return nn.Sequential(
        nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self,in_ch=5,out_ch=1,base=32):
        super().__init__()
        self.e1=conv_block(in_ch,base);      self.p1=nn.MaxPool2d(2)
        self.e2=conv_block(base,base*2);     self.p2=nn.MaxPool2d(2)
        self.e3=conv_block(base*2,base*4);   self.p3=nn.MaxPool2d(2)
        self.e4=conv_block(base*4,base*8);   self.p4=nn.MaxPool2d(2)
        self.b =conv_block(base*8,base*16)
        self.u4=nn.ConvTranspose2d(base*16,base*8,2,2); self.d4=conv_block(base*16,base*8)
        self.u3=nn.ConvTranspose2d(base*8, base*4,2,2); self.d3=conv_block(base*8, base*4)
        self.u2=nn.ConvTranspose2d(base*4, base*2,2,2); self.d2=conv_block(base*4, base*2)
        self.u1=nn.ConvTranspose2d(base*2, base,  2,2); self.d1=conv_block(base*2, base)
        self.head=nn.Conv2d(base,out_ch,1)
    def forward(self,x):
        e1=self.e1(x); p1=self.p1(e1)
        e2=self.e2(p1); p2=self.p2(e2)
        e3=self.e3(p2); p3=self.p3(e3)
        e4=self.e4(p3); p4=self.p4(e4)
        b=self.b(p4)
        d4=self.u4(b);  d4=self.d4(torch.cat([d4,e4],1))
        d3=self.u3(d4); d3=self.d3(torch.cat([d3,e3],1))
        d2=self.u2(d3); d2=self.d2(torch.cat([d2,e2],1))
        d1=self.u1(d2); d1=self.d1(torch.cat([d1,e1],1))
        return self.head(d1)

# ---------------- losses & eval ----------------
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits).clamp(1e-4, 1-1e-4)
        t = targets.clamp(0,1)
        num = 2*(p*t).sum(dim=(2,3)) + self.eps
        den = (p*p).sum(dim=(2,3)) + t.sum(dim=(2,3)) + self.eps
        return 1 - (num/den).mean()

class BCEDice(nn.Module):
    def __init__(self): super().__init__(); self.bce=nn.BCEWithLogitsLoss(); self.dice=DiceLoss()
    def forward(self,logits,targets): return 0.5*self.bce(logits,targets)+0.5*self.dice(logits,targets)

@torch.no_grad()
def eval_epoch(net, loader, loss_fn, device):
    net.eval()
    tot, n = 0.0, 0
    tp=fp=fn=0.0
    for img,msk in tqdm(loader, desc="val", leave=False):
        img, msk = img.to(device), msk.to(device)
        logits = net(img); loss = loss_fn(logits, msk)
        if torch.isnan(loss): loss = torch.zeros((), device=device)
        tot += float(loss.item())*img.size(0); n += img.size(0)
        pred = (torch.sigmoid(logits)>0.5).float()
        tp += (pred*msk).sum().item()
        fp += (pred*(1-msk)).sum().item()
        fn += ((1-pred)*msk).sum().item()
    iou = tp/(tp+fp+fn+1e-6)
    return tot/max(1,n), iou

# ---------------- train ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True, help=r".\data\processed\seg_salt_full\3-D_Salt_Model")
    ap.add_argument("--masks_root",  required=True, help=r".\data\processed\seg_salt_mask_slices")
    ap.add_argument("--ps", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--k", type=int, default=2, help="neighbors on each side -> C=2k+1")
    ap.add_argument("--neg_ratio", type=float, default=1.0)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch",  type=int, default=8)
    ap.add_argument("--lr",     type=float, default=1e-4)
    ap.add_argument("--workers",type=int, default=(0 if platform.system()=="Windows" else 4))
    ap.add_argument("--out",    default="runs/seg_salt_25d")
    ap.add_argument("--init_ckpt", required=True, help="e.g., runs/tgs_unet/best.pt (1-ch)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tr_ds = Inline25D(args.images_root, args.masks_root, split="train",
                      ps=args.ps, stride=args.stride, k=args.k,
                      neg_ratio=args.neg_ratio, aug=args.aug)
    va_ds = Inline25D(args.images_root, args.masks_root, split="val",
                      ps=args.ps, stride=args.stride, k=args.k,
                      neg_ratio=1.0, aug=False)

    tr = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True)
    va = DataLoader(va_ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    in_ch = 2*args.k + 1
    net = UNet(in_ch=in_ch, out_ch=1, base=32).to(device)

    # load 1-ch weights and inflate first conv to in_ch
    print("loading init checkpoint:", args.init_ckpt)
    sd = torch.load(args.init_ckpt, map_location=device)
    sd = inflate_first_conv(sd, in_ch, key="e1.0.weight")
    net.load_state_dict(sd, strict=False)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = BCEDice()
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)

    best_iou = -1.0
    best_path = Path(args.out) / "best.pt"

    for ep in range(1, args.epochs+1):
        net.train()
        tl, n = 0.0, 0
        pbar = tqdm(tr, desc=f"train ep{ep:03d}")
        for img, msk in pbar:
            img, msk = img.to(device), msk.to(device)
            opt.zero_grad()
            logits = net(img)
            loss = loss_fn(logits, msk)
            if torch.isnan(loss): 
                print("! NaN loss skipped"); continue
            loss.backward(); opt.step()
            tl += float(loss.item())*img.size(0); n += img.size(0)
            pbar.set_postfix(loss=f"{(tl/max(1,n)):.4f}")

        va_loss, va_iou = eval_epoch(net, va, loss_fn, device)
        sched.step(va_iou)
        print(f"epoch {ep:03d} train_loss={(tl/max(1,n)):.4f} val_loss={va_loss:.4f} val_iou={va_iou:.4f} lr={opt.param_groups[0]['lr']:.2e}")

        if va_iou > best_iou and np.isfinite(va_iou):
            best_iou = va_iou
            torch.save(net.state_dict(), best_path.as_posix())

    print(f"✅ done. best_iou={best_iou:.4f} ckpt={best_path}")

if __name__ == "__main__":
    main()
