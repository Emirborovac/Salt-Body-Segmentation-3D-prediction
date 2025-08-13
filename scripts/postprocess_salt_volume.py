import argparse, numpy as np
from skimage.morphology import ball, binary_closing
from skimage.measure import label

def largest_component(vol):
    lab, n = label(vol, return_num=True, connectivity=1)
    if n <= 1: return vol
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    return (lab == cnt.argmax()).astype(vol.dtype)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_npy",  required=True)
    ap.add_argument("--out_npy", required=True)
    ap.add_argument("--close_rad", type=int, default=2)
    args = ap.parse_args()

    vol = (np.load(args.in_npy) > 0)
    vol = largest_component(vol)
    if args.close_rad > 0:
        vol = binary_closing(vol, ball(args.close_rad))
    np.save(args.out_npy, (vol.astype(np.uint8)*255))
    print("✅ saved", args.out_npy, "shape=", vol.shape)
