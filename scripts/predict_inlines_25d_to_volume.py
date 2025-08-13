import argparse, re, os
from pathlib import Path
from collections import Counter
import numpy as np, cv2, torch
from torch import nn
from tqdm import tqdm

INLINE_RX = re.compile(r"iline_(\-?\d+)\.png$", re.IGNORECASE)

def parse_num(p: Path):
    m = INLINE_RX.search(p.name)
    return int(m.group(1)) if m else None

def robust01(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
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

def stack_neighbors(img_dir: Path, idx_center: int, k: int, idxs_sorted):
    def nearest(existing, target): return min(existing, key=lambda v: abs(v-target))
    chans = []
    for d in range(-k, k+1):
        tgt = idx_center + d
        if tgt not in idxs_sorted: tgt = nearest(idxs_sorted, tgt)
        img = cv2.imread(str(img_dir/f"iline_{tgt}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        chans.append(robust01(img))
    return np.stack(chans, axis=0)   # [C,H,W]

def tile_predict_full(net, imgC: np.ndarray, ps=256, stride=128, device="cuda"):
    C,H,W = imgC.shape
    prob = np.zeros((H,W), np.float32)
    wmap = np.zeros((H,W), np.float32)
    PH = ((H-ps+stride)//stride)*stride + ps
    PW = ((W-ps+stride)//stride)*stride + ps
    padY, padX = max(0,PH-H), max(0,PW-W)
    imgP = np.pad(imgC, ((0,0),(0,padY),(0,padX)), mode="edge")
    with torch.no_grad():
        net.eval()
        for y in range(0, imgP.shape[1]-ps+1, stride):
            for x in range(0, imgP.shape[2]-ps+1, stride):
                t = torch.from_numpy(imgP[:,y:y+ps,x:x+ps][None,...]).float().to(device)
                p = torch.sigmoid(net(t))[0,0].detach().cpu().numpy()
                y2, x2 = min(y+ps,H), min(x+ps,W)
                h, w   = y2-y, x2-x
                prob[y:y2,x:x2] += p[:h,:w]; wmap[y:y2,x:x2] += 1.0
    wmap[wmap==0] = 1.0
    return prob / wmap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--inlines_dir", required=True, help=r"path\to\...\inlines")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--ps", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--th", type=float, default=0.5)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load net
    in_ch = 2*args.k + 1
    net = UNet(in_ch=in_ch, out_ch=1, base=32).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(sd, strict=False)

    # gather files + shapes
    inl_dir = Path(args.inlines_dir)
    all_files = sorted([p for p in inl_dir.glob("iline_*.png")], key=lambda p: (parse_num(p) is None, parse_num(p) or 0))
    shapes = {}
    kept = []
    bad = []
    for p in all_files:
        idx = parse_num(p)
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if idx is None or img is None:
            bad.append((p, "unreadable_or_no_index"))
            continue
        shapes[p] = img.shape
        kept.append((p, idx, img.shape))
    assert kept, f"No readable iline_*.png in {inl_dir}"

    # choose the most common shape
    mode_shape = Counter([s for _,_,s in kept]).most_common(1)[0][0]
    files = [(p,idx) for (p,idx,s) in kept if s == mode_shape]
    dropped = [(p,idx,s) for (p,idx,s) in kept if s != mode_shape]
    if bad or dropped:
        print("⚠️ skipping malformed slices:")
        for p,reason in bad: print(" -", p, "->", reason)
        for p,idx,s in dropped: print(" -", p, "-> shape", s, "(expected", mode_shape, ")")

    files.sort(key=lambda t: t[1])
    idxs  = [idx for _,idx in files]
    assert files, "No valid files after filtering"

    # allocate volume
    h, w = mode_shape
    vol = np.zeros((len(files), h, w), np.uint8)

    out_png = Path(args.out)/"slices"; out_png.mkdir(parents=True, exist_ok=True)
    for i, (p, idx) in enumerate(tqdm(files, desc="predict")):
        imgC = stack_neighbors(inl_dir, idx, args.k, idxs)
        prob = tile_predict_full(net, imgC, ps=args.ps, stride=args.stride, device=device)
        m = (prob >= args.th).astype(np.uint8)*255
        vol[i] = m
        cv2.imwrite(str(out_png/f"iline_{idx}_pred.png"), m)

    np.save(Path(args.out)/"salt_mask_3d.npy", vol)
    print(f"✅ wrote volume: {vol.shape} -> {Path(args.out)/'salt_mask_3d.npy'}; PNGs -> {out_png}")

if __name__ == "__main__":
    main()
