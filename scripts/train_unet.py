# train_unet.py — U-Net trainer with progress bars & startup info
import argparse, os, platform
from pathlib import Path
import numpy as np, cv2, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ----- dataset -----
class SegFolder(Dataset):
    def __init__(self, images_dir, masks_dir):
        self.imgs = sorted([p for p in Path(images_dir).glob("*.*")])
        self.msks = sorted([p for p in Path(masks_dir).glob("*.*")])
        assert len(self.imgs) == len(self.msks) and len(self.imgs) > 0, f"Found {len(self.imgs)} images vs {len(self.msks)} masks"
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        img = cv2.imread(str(self.imgs[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        msk = cv2.imread(str(self.msks[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        mn, mx = img.min(), img.max()
        img = (img - mn) / (mx - mn + 1e-6)
        msk = (msk > 127).astype(np.float32)
        img = img[None, ...]; msk = msk[None, ...]
        return torch.from_numpy(img), torch.from_numpy(msk)

# ----- model -----
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.e1 = conv_block(in_ch, base);      self.p1 = nn.MaxPool2d(2)
        self.e2 = conv_block(base, base*2);     self.p2 = nn.MaxPool2d(2)
        self.e3 = conv_block(base*2, base*4);   self.p3 = nn.MaxPool2d(2)
        self.e4 = conv_block(base*4, base*8);   self.p4 = nn.MaxPool2d(2)
        self.b  = conv_block(base*8, base*16)
        self.u4 = nn.ConvTranspose2d(base*16, base*8, 2, 2); self.d4 = conv_block(base*16, base*8)
        self.u3 = nn.ConvTranspose2d(base*8,  base*4, 2, 2); self.d3 = conv_block(base*8,  base*4)
        self.u2 = nn.ConvTranspose2d(base*4,  base*2, 2, 2); self.d2 = conv_block(base*4,  base*2)
        self.u1 = nn.ConvTranspose2d(base*2,  base,   2, 2); self.d1 = conv_block(base*2,  base)
        self.head = nn.Conv2d(base, out_ch, 1)
    def forward(self, x):
        e1 = self.e1(x); p1 = self.p1(e1)
        e2 = self.e2(p1); p2 = self.p2(e2)
        e3 = self.e3(p2); p3 = self.p3(e3)
        e4 = self.e4(p3); p4 = self.p4(e4)
        b = self.b(p4)
        d4 = self.u4(b); d4 = torch.cat([d4, e4], 1); d4 = self.d4(d4)
        d3 = self.u3(d4); d3 = torch.cat([d3, e3], 1); d3 = self.d3(d3)
        d2 = self.u2(d3); d2 = torch.cat([d2, e2], 1); d2 = self.d2(d2)
        d1 = self.u1(d2); d1 = torch.cat([d1, e1], 1); d1 = self.d1(d1)
        return self.head(d1)

# ----- losses & metrics -----
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        num = 2*(probs*targets).sum((2,3)) + self.eps
        den = probs.sum((2,3)) + targets.sum((2,3)) + self.eps
        return 1 - (num/den).mean()

class BCEDice(nn.Module):
    def __init__(self): super().__init__(); self.bce=nn.BCEWithLogitsLoss(); self.dice=DiceLoss()
    def forward(self, logits, targets): return 0.5*self.bce(logits, targets)+0.5*self.dice(logits, targets)

@torch.no_grad()
def eval_epoch(net, loader, loss_fn, device):
    net.eval(); tl, n = 0.0, 0; tp=fp=fn=0
    for img, msk in tqdm(loader, desc="val", leave=False):
        img, msk = img.to(device), msk.to(device)
        logits = net(img); loss = loss_fn(logits, msk)
        tl += float(loss.item())*img.size(0); n += img.size(0)
        pred = (torch.sigmoid(logits)>0.5).float()
        tp += (pred*msk).sum().item(); fp += (pred*(1-msk)).sum().item(); fn += ((1-pred)*msk).sum().item()
    iou = tp / (tp+fp+fn+1e-6)
    return tl/max(1,n), iou

def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_images", required=True); ap.add_argument("--train_masks", required=True)
    ap.add_argument("--val_images", required=True);   ap.add_argument("--val_masks", required=True)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", default="runs/penobscot_unet")
    ap.add_argument("--workers", type=int, default=(0 if platform.system()=="Windows" else 4))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    print(f"train: {args.train_images} / {args.train_masks}", flush=True)
    print(f"val:   {args.val_images} / {args.val_masks}", flush=True)

    os.makedirs(args.out, exist_ok=True)

    tr_ds = SegFolder(args.train_images, args.train_masks)
    va_ds = SegFolder(args.val_images,   args.val_masks)
    tr = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,  num_workers=args.workers, pin_memory=True)
    va = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    print(f"samples: train={len(tr_ds)}  val={len(va_ds)}  batches/train~{(len(tr_ds)+args.batch-1)//args.batch}", flush=True)

    net = UNet(in_ch=1, out_ch=1, base=32).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = BCEDice()

    best_iou, best_path = -1.0, None
    for ep in range(1, args.epochs+1):
        net.train(); tl, n = 0.0, 0
        pbar = tqdm(tr, desc=f"train ep{ep:03d}")
        for img, msk in pbar:
            img, msk = img.to(device), msk.to(device)
            opt.zero_grad(); logits = net(img); loss = loss_fn(logits, msk)
            loss.backward(); opt.step()
            tl += float(loss.item())*img.size(0); n += img.size(0)
            pbar.set_postfix(loss=f"{(tl/max(1,n)):.4f}")
        va_loss, va_iou = eval_epoch(net, va, loss_fn, device)
        print(f"epoch {ep:03d}  train_loss={tl/max(1,n):.4f}  val_loss={va_loss:.4f}  val_iou={va_iou:.4f}", flush=True)
        if va_iou > best_iou:
            best_iou = va_iou; best_path = Path(args.out)/"best.pt"; torch.save(net.state_dict(), best_path.as_posix())
    print(f"✅ done. best_iou={best_iou:.4f}  ckpt={best_path}", flush=True)

if __name__ == "__main__":
    train()
