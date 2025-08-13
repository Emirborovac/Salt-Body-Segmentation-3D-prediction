import argparse, zipfile
from pathlib import Path
import numpy as np, cv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saltf_zip", required=True)   # ...\VEL_GRIDS\SALTF.ZIP
    ap.add_argument("--out", default="data/processed/seg_salt_masks")
    ap.add_argument("--vp_thresh", type=float, default=4000.0)  # m/s
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.saltf_zip, 'r') as zf:
        with zf.open('Saltf@@') as f:
            v = np.frombuffer(f.read(), dtype=np.dtype('>f4'))  # big-endian float32

    nx=ny=676; nz=210
    v = v.reshape((nx, ny, nz), order='F')   # per SEG docs
    v = np.flip(v, 2)                        # z axis to conventional orientation

    mask = (v >= args.vp_thresh).astype(np.uint8)  # 1=salt
    np.save(out/"salt_mask_3d.npy", mask)

    # quick previews
    cv2.imwrite(str(out/"preview_z_mid.png"),  (mask[:,:,mask.shape[2]//2]*255))
    cv2.imwrite(str(out/"preview_x_mid.png"),  (np.flipud(mask[mask.shape[0]//2,:,:])*255))
    cv2.imwrite(str(out/"preview_y_mid.png"),  (np.flipud(mask[:,mask.shape[1]//2,:])*255))
    print("✅ mask:", mask.shape, "->", out/"salt_mask_3d.npy")

if __name__ == "__main__":
    main()
