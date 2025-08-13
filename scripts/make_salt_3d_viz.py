# scripts/make_salt_3d_viz.py
import argparse
from pathlib import Path
import numpy as np
from skimage import measure
import plotly.graph_objects as go

def to_ply(verts, faces, colors, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\n".encode())
        f.write(f"element vertex {len(verts)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        verts32 = verts.astype(np.float32)
        cols8 = colors.astype(np.uint8)
        vrec = np.zeros(len(verts32), dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
                                             ("r","u1"),("g","u1"),("b","u1")])
        vrec["x"], vrec["y"], vrec["z"] = verts32[:,0], verts32[:,1], verts32[:,2]
        vrec["r"], vrec["g"], vrec["b"] = cols8[:,0], cols8[:,1], cols8[:,2]
        vrec.tofile(f)
        cnt = np.full((len(faces),1), 3, dtype=np.uint8); cnt.tofile(f)
        faces.astype(np.int32).tofile(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--iso", type=float, default=0.5)
    ap.add_argument("--down", type=int, default=1)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    vol = np.load(args.mask_npy)  # [Z,Y,X] uint8 0/255
    vol01 = (vol.astype(np.float32)/255.0)

    if args.down > 1:
        Z,Y,X = vol01.shape
        z = (Z//args.down)*args.down
        y = (Y//args.down)*args.down
        x = (X//args.down)*args.down
        vol01 = vol01[:z,:y,:x]
        vol01 = vol01.reshape(z//args.down, args.down,
                              y//args.down, args.down,
                              x//args.down, args.down).mean(axis=(1,3,5))

    verts, faces, norms, vals = measure.marching_cubes(vol01, level=args.iso, spacing=(1.0,1.0,1.0))

    z = verts[:,0]
    z01 = (z - z.min()) / max(z.ptp(), 1e-6)
    r = (z01*255).clip(0,255); g = (255*np.sqrt(z01)).clip(0,255); b = (255*(1.0-z01)).clip(0,255)
    colors = np.stack([r,g,b], axis=1)

    ply_path = out / "salt_mesh.ply"
    # reorder to X,Y,Z for nicer axes
    to_ply(verts[:,[2,1,0]], faces, colors, ply_path)

    mesh = go.Mesh3d(
        x=verts[:,2], y=verts[:,1], z=verts[:,0],
        i=faces[:,0], j=faces[:,1], k=faces[:,2],
        intensity=z01, colorscale="Viridis", showscale=True, opacity=1.0,
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.3, roughness=0.5),
        lightposition=dict(x=100, y=200, z=100)
    )
    fig = go.Figure(data=[mesh])
    fig.update_layout(
        title="SEG Salt — Predicted 3D Salt Body",
        scene=dict(
            xaxis_title="Xline",
            yaxis_title="Depth / Time",
            zaxis_title="Inline",
            aspectmode="data",
            camera=dict(eye=dict(x=1.7,y=1.5,z=1.2))
        ),
        margin=dict(l=0,r=0,t=40,b=0),
    )
    html_path = out / "salt_3d.html"
    fig.write_html(html_path.as_posix(), include_plotlyjs="cdn")
    print(f"✅ HTML: {html_path}\n✅ PLY:  {ply_path}\nvertices={len(verts)} faces={len(faces)}")

if __name__ == "__main__":
    main()
