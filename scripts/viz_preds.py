import argparse, random
from pathlib import Path
import numpy as np, cv2, torch

from train_unet import UNet  # reuse

def load_gray(p):
    x = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-6)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default="runs/penobscot_unet/preview")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(Path(args.images).glob("*.png"))
    msks = sorted(Path(args.masks).glob("*.png"))
    assert len(imgs) == len(msks) > 0

    net = UNet(1,1,32)
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    net.eval()

    idxs = random.sample(range(len(imgs)), min(args.n, len(imgs)))
    for i in idxs:
        img = load_gray(imgs[i])[None, None, ...]
        with torch.no_grad():
            pred = torch.sigmoid(net(torch.from_numpy(img))).squeeze().numpy()
        pr = (pred > 0.5).astype(np.uint8)*255

        vis = np.zeros((img.shape[-2], img.shape[-1]*3), dtype=np.uint8)
        vis[:, 0:img.shape[-1]] = (img.squeeze()*255).astype(np.uint8)
        vis[:, img.shape[-1]:img.shape[-1]*2] = cv2.imread(str(msks[i]), cv2.IMREAD_GRAYSCALE)
        vis[:, img.shape[-1]*2:] = pr
        cv2.imwrite(str(out / f"viz_{i}.png"), vis)
    print("✅ wrote previews to", out)

if __name__ == "__main__":
    main()
