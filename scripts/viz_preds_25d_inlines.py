import argparse, re, os, math
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from tqdm import tqdm

INLINE_RX = re.compile(r"iline_(\-?\d+)\.png$", re.IGNORECASE)

def robust01(x: np.ndarray):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if not np.isfinite(lo): lo = 0.0
    if not np.isfinite(hi): hi = 1.0
    x = (x - lo) / max(hi - lo, 1e-6)
    return np.clip(x, 0, 1)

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

def parse_num(p: Path):
    m = INLINE_RX.search(p.name)
    return int(m.group(1)) if m else None

def stack_neighbors(img_dir: Path, idx_center: int, k: int):
    # find available inline indices
    all_files = list(img_dir.glob("iline_*.png"))
    idxs = sorted([n for n in [parse_num(f) for f in all_files] if n is not None])
    # nearest available index fallback
    def nearest(existing, target): return min(existing, key=lambda v: abs(v-target))
    chans = []
    for d in range(-k, k+1):
        tgt = idx_center + d
        if tgt not in idxs: tgt = nearest(idxs, tgt)
        fp = img_dir / f"iline_{tgt}.png"
        img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        img = robust01(img)
        chans.append(img)
    return np.stack(chans, axis=0)  # [C,H,W]

def tile_predict_full(net, imgC: np.ndarray, ps=256, stride=128, device="cuda"):
    """ imgC: [C,H,W] in 0..1, returns prob map [H,W] via sliding window avg """
    C,H,W = imgC.shape
    prob = np.zeros((H,W), np.float32)
    wmap = np.zeros((H,W), np.float32)
    # pad to cover borders cleanly
    pad_y = (math.ceil((H-ps)/stride)*stride + ps) - H if H>ps else (ps - H)
    pad_x = (math.ceil((W-ps)/stride)*stride + ps) - W if W>ps else (ps - W)
    imgP = np.pad(imgC, ((0,0),(0,pad_y),(0,pad_x)), mode="edge")
    PH, PW = imgP.shape[1:]

    with torch.no_grad():
        net.eval()
        for y in range(0, PH-ps+1, stride):
            for x in range(0, PW-ps+1, stride):
                patch = imgP[:, y:y+ps, x:x+ps]        # [C,ps,ps]
                t = torch.from_numpy(patch[None, ...]).float().to(device)
                p = torch.sigmoid(net(t))[0,0].cpu().numpy()  # [ps,ps]
                y2 = min(y+ps, H); x2 = min(x+ps, W)
                h = y2 - y; w = x2 - x
                prob[y:y2, x:x2] += p[:h,:w]
                wmap[y:y2, x:x2] += 1.0
    wmap[wmap==0] = 1.0
    prob /= wmap
    return prob

def color_overlay(gray: np.ndarray, mask01: np.ndarray, color=(0,255,255), alpha=0.35):
    """ gray: 0..1, mask01: 0..1 """
    g = (np.clip(gray,0,1)*255).astype(np.uint8)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    m = (mask01>0.5).astype(np.uint8)*255
    edge = cv2.Canny(m, 50, 150)
    over = rgb.copy()
    over[edge>0] = color
    return cv2.addWeighted(over, alpha, rgb, 1-alpha, 0.0)

def iou_bin(pred01, gt01):
    p = (pred01>0.5).astype(np.uint8); g = (gt01>0.5).astype(np.uint8)
    inter = (p & g).sum()
    union = (p | g).sum()
    return (inter / (union + 1e-6)) if union>0 else 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images_root", required=True, help=r".\data\processed\seg_salt_full\3-D_Salt_Model")
    ap.add_argument("--masks_root",  required=True, help=r".\data\processed\seg_salt_mask_slices")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--ps", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--n", type=int, default=12, help="how many inlines to sample per volume")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # build model with correct input channels
    in_ch = 2*args.k + 1
    net = UNet(in_ch=in_ch, out_ch=1, base=32).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(sd, strict=False)

    # iterate volumes under images_root/**/inlines
    vols = []
    for inl in Path(args.images_root).rglob("inlines"):
        vol = inl.parent.name  # salt-a1 / salt-a2 / salt-b1
        if not vol.lower().startswith("salt-"): continue
        mask_dir = Path(args.masks_root) / vol / "inlines"
        if not mask_dir.exists(): continue
        vols.append((vol, inl, mask_dir))
    assert vols, f"No volumes found under {args.images_root}"

    for vol, inl_dir, msk_dir in vols:
        out_dir = Path(args.out) / vol
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in inl_dir.glob("iline_*.png")], key=parse_num)
        if args.n>0: files = files[::max(1, len(files)//args.n)]
        for f in tqdm(files, desc=f"{vol}"):
            idx = parse_num(f)
            imgC = stack_neighbors(inl_dir, idx, args.k)    # [C,H,W]
            prob = tile_predict_full(net, imgC, ps=args.ps, stride=args.stride, device=device)
            gt = cv2.imread(str(msk_dir/f"iline_{idx}.png"), cv2.IMREAD_GRAYSCALE)
            gt01 = (gt.astype(np.float32)/255.0) if gt is not None else np.zeros_like(prob, np.float32)
            center = robust01(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32))

            iou = iou_bin((prob>0.5).astype(np.float32), gt01)
            vis_pred = color_overlay(center, prob, (0,255,255), 0.35)
            vis_gt   = color_overlay(center, gt01, (0,128,255), 0.35)
            cv2.imwrite(str(out_dir/f"iline_{idx}_pred_iou{iou:.3f}.png"), vis_pred)
            cv2.imwrite(str(out_dir/f"iline_{idx}_gt.png"), vis_gt)
    print(f"✅ wrote 2.5D previews to {args.out}")

if __name__ == "__main__":
    main()
