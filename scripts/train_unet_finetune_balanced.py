# scripts/train_unet_finetune_balanced.py
import argparse, os, random, platform
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- Utils ----------------
def robust01(x: np.ndarray):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if not np.isfinite(lo): lo = 0.0
    if not np.isfinite(hi): hi = 1.0
    x = (x - lo) / (max(hi - lo, 1e-6))
    return np.clip(x, 0, 1)

# ---------------- Dataset (balanced) ----------------
class SegFolderBalanced(Dataset):
    def __init__(self, images_dir, masks_dir, mode="train",
                 neg_ratio=1.0, norm="robust", aug=False, seed=1337):
        self.mode = mode
        self.norm = norm
        self.aug  = aug and (mode=="train")
        imgs = sorted(Path(images_dir).glob("*.png"))
        msks = sorted(Path(masks_dir).glob("*.png"))
        assert len(imgs)==len(msks) and len(imgs)>0, f"Found {len(imgs)} images vs {len(msks)} masks"
        pairs = list(zip(imgs, msks))

        if mode=="train":
            pos, neg = [], []
            for ip, mp in pairs:
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None: continue
                (pos if m.sum()>0 else neg).append((ip, mp))
            random.Random(seed).shuffle(neg)
            keep_neg = int(len(pos) * neg_ratio)
            sel = pos + neg[:keep_neg]
            random.Random(seed).shuffle(sel)
            self.pairs = sel
            print(f"train sampling -> pos={len(pos)}  neg_kept={min(len(neg), keep_neg)}  total={len(self.pairs)}")
        else:
            self.pairs = pairs

    def __len__(self): return len(self.pairs)

    def _normalize(self, img):
        if self.norm=="robust": return robust01(img)
        mn, mx = float(img.min()), float(img.max())
        return (img - mn) / (max(mx - mn, 1e-6))

    def _augment(self, img, msk):
        # safe aug: flip-x, mild brightness/contrast
        if random.random()<0.5:
            img = np.fliplr(img).copy()
            msk = np.fliplr(msk).copy()
        if random.random()<0.5:
            alpha = 1.0 + (random.random()*0.4 - 0.2)  # 0.8..1.2
            beta  = (random.random()*0.2 - 0.1)        # -0.1..0.1
            img = np.clip(img*alpha + beta, 0, 1)
        return img, msk

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        assert img is not None and msk is not None, f"bad read: {ip} / {mp}"
        img = img.astype(np.float32); msk = msk.astype(np.float32)

        img = self._normalize(img)
        msk = (msk > 127).astype(np.float32)

        if self.aug:
            img, msk = self._augment(img, msk)

        # final clamps to kill any NaNs/Infs from upstream
        img = np.nan_to_num(img, nan=0.0, neginf=0.0, posinf=1.0)
        msk = np.nan_to_num(msk, nan=0.0, neginf=0.0, posinf=1.0)

        img = torch.from_numpy(img[None, ...])  # [1,H,W]
        msk = torch.from_numpy(msk[None, ...])  # [1,H,W]
        return img, msk

# ---------------- Model ----------------
def conv_block(i,o):
    return nn.Sequential(
        nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self,in_ch=1,out_ch=1,base=32):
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

# ---------------- Losses (stable) ----------------
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits).clamp(1e-4, 1-1e-4)
        targets = targets.clamp(0,1)
        num = 2*(p*targets).sum(dim=(2,3)) + self.eps
        den = (p*p).sum(dim=(2,3)) + targets.sum(dim=(2,3)) + self.eps
        return 1 - (num/den).mean()

class TverskyIndex(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, eps=1e-6):
        super().__init__(); self.a=alpha; self.b=beta; self.eps=eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits).clamp(1e-4, 1-1e-4)
        t = targets.clamp(0,1)
        tp = (p*t).sum(dim=(2,3))
        fp = (p*(1-t)).sum(dim=(2,3))
        fn = ((1-p)*t).sum(dim=(2,3))
        den = tp + self.a*fp + self.b*fn + self.eps
        ti  = tp / den
        return ti

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, eps=1e-6):
        super().__init__(); self.ti=TverskyIndex(alpha,beta,eps); self.g=gamma
    def forward(self, logits, targets):
        ti = self.ti(logits, targets).clamp(1e-6, 1-1e-6)  # (0,1)
        loss = (1.0 - ti) ** self.g
        return loss.mean()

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
        if torch.isnan(loss):
            loss = torch.zeros((), device=device)
        tot += float(loss.item())*img.size(0); n += img.size(0)
        pred = (torch.sigmoid(logits)>0.5).float()
        tp += (pred*msk).sum().item()
        fp += (pred*(1-msk)).sum().item()
        fn += ((1-pred)*msk).sum().item()
    iou = tp/(tp+fp+fn+1e-6)
    return tot/max(1,n), iou

# ---------------- Train ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_images", required=True)
    ap.add_argument("--train_masks",  required=True)
    ap.add_argument("--val_images",   required=True)
    ap.add_argument("--val_masks",    required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch",  type=int, default=16)
    ap.add_argument("--lr",     type=float, default=1e-4)
    ap.add_argument("--workers",type=int, default=(0 if platform.system()=="Windows" else 4))
    ap.add_argument("--out",    default="runs/seg_salt_finetune_balanced")
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--neg_ratio", type=float, default=1.0)
    ap.add_argument("--loss", choices=["bcedice","tversky","focal_tversky"], default="focal_tversky")
    ap.add_argument("--norm", choices=["robust","minmax"], default="robust")
    ap.add_argument("--aug", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tr_ds = SegFolderBalanced(args.train_images, args.train_masks, mode="train",
                              neg_ratio=args.neg_ratio, norm=args.norm, aug=args.aug)
    va_ds = SegFolderBalanced(args.val_images,   args.val_masks,   mode="val",
                              neg_ratio=1.0, norm=args.norm, aug=False)

    tr = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True)
    va = DataLoader(va_ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    net = UNet(1,1,32).to(device)
    print("loading init checkpoint:", args.init_ckpt)
    sd = torch.load(args.init_ckpt, map_location=device)
    net.load_state_dict(sd, strict=False)

    if args.loss=="bcedice":       loss_fn = BCEDice()
    elif args.loss=="tversky":     loss_fn = FocalTverskyLoss(alpha=0.7,beta=0.3,gamma=1.0)  # == plain Tversky index loss
    else:                          loss_fn = FocalTverskyLoss(alpha=0.7,beta=0.3,gamma=0.75)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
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
                print("! NaN loss encountered — skipping batch")
                continue
            loss.backward(); opt.step()
            tl += float(loss.item())*img.size(0); n += img.size(0)
            pbar.set_postfix(loss=f"{(tl/max(1,n)):.4f}")

        va_loss, va_iou = eval_epoch(net, va, loss_fn, device)
        sched.step(va_iou)
        lr_now = opt.param_groups[0]['lr']
        print(f"epoch {ep:03d} train_loss={(tl/max(1,n)):.4f} val_loss={va_loss:.4f} val_iou={va_iou:.4f} lr={lr_now:.2e}")

        if va_iou > best_iou and np.isfinite(va_iou):
            best_iou = va_iou
            torch.save(net.state_dict(), best_path.as_posix())

    print(f"✅ done. best_iou={best_iou:.4f} ckpt={best_path}")

if __name__ == "__main__":
    main()
