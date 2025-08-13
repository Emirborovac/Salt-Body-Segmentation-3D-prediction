import argparse, os
from pathlib import Path
import numpy as np

# smoothing / morphology
from scipy.ndimage import binary_closing, binary_opening, zoom
from skimage.measure import marching_cubes

import plotly.graph_objects as go
import plotly.io as pio

# ------------------------ utils ------------------------
PALETTES = {
    # readable, presentation-friendly discrete sets
    "set2": ["#1b9e77", "#d95f02", "#7570b3", "#66a61e", "#e6ab02", "#e7298a"],
    "bold": ["#00A6FF", "#FF6B00", "#8E44AD", "#27AE60", "#E74C3C", "#2C3E50"],
    "mono:teal": ["#004d40", "#00796b", "#26a69a"],
    "mono:gold": ["#8D6E00", "#CDA434", "#FFCF4A"],
}

def ensure_float01(v):
    v = v.astype(np.float32)
    if v.max() > 1.01:  # 0/255 -> 0/1
        v /= 255.0
    return np.clip(v, 0.0, 1.0)

def parse_isos(s: str):
    vals = []
    for t in s.split(","):
        t = t.strip()
        if not t: continue
        vals.append(float(t))
    return vals

def parse_spacing(s: str):
    parts = [float(x) for x in s.split(",")]
    assert len(parts) == 3, "--spacing must be 'dz,dy,dx'"
    return tuple(parts)

def get_colors(palette_name: str, n: int):
    if palette_name in PALETTES:
        base = PALETTES[palette_name]
    elif palette_name.lower() == "viridis":
        # fallback: sample viridis
        import matplotlib.cm as cm
        base = [f"#{''.join(f'{int(c*255):02x}' for c in cm.get_cmap('viridis')(i/(n-1))[:3])}" for i in range(n)]
    else:
        base = PALETTES["set2"]
    if n <= len(base): return base[:n]
    # repeat if needed
    out = []
    while len(out) < n: out += base
    return out[:n]

def nice_camera(vol_shape):
    nz, ny, nx = vol_shape
    # Pull back and slightly top-right view
    return dict(eye=dict(x=1.3, y=1.8, z=1.1),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1))

# ------------------------ main ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True, help="3D mask volume (uint8 0/255 or float 0..1)")
    ap.add_argument("--out_dir",  required=True)
    ap.add_argument("--title", default="Predicted 3D Salt")
    ap.add_argument("--isos", default="0.55", help="comma values, e.g. '0.45,0.55,0.65'")
    ap.add_argument("--spacing", default="1,1,1", help="dz,dy,dx voxel spacing")
    ap.add_argument("--down", type=int, default=1, help="downsample factor (integer)")
    ap.add_argument("--close", type=int, default=1, help="binary closing iterations")
    ap.add_argument("--open",  type=int, default=0, help="binary opening iterations")
    ap.add_argument("--palette", default="set2", help="set2|bold|mono:teal|mono:gold|viridis")
    ap.add_argument("--theme", choices=["light","dark"], default="light")
    ap.add_argument("--png", action="store_true", help="also export PNG via kaleido")
    ap.add_argument("--png_w", type=int, default=1920)
    ap.add_argument("--png_h", type=int, default=1080)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir/"salt_3d_styled.html"
    png_path  = out_dir/"salt_3d_styled.png"

    vol = np.load(args.mask_npy)
    # expected orientation: (inline, depth/time, xline)
    if vol.ndim != 3:
        raise SystemExit(f"mask has shape {vol.shape}, expected 3D")

    vol = ensure_float01(vol)

    # optional downsample (smooth zoom keeps shape ratios)
    if args.down > 1:
        dz = dy = dx = 1.0 / args.down
        vol = zoom(vol, (dz, dy, dx), order=1)

    # morphology on probability then threshold later
    v = vol.copy()
    if args.close > 0: v = binary_closing(v > 0.5, iterations=args.close).astype(np.float32)
    if args.open  > 0: v = binary_opening(v > 0.5, iterations=args.open).astype(np.float32)

    isos = parse_isos(args.isos)
    colors = get_colors(args.palette, len(isos))
    spacing = parse_spacing(args.spacing)

    # build Plotly figure with one Mesh per iso (gives a proper legend)
    traces = []
    ply_written = False
    import trimesh

    for iso, color in zip(isos, colors):
        verts, faces, normals, values = marching_cubes(v, level=iso, spacing=spacing)
        if len(verts) == 0 or len(faces) == 0:
            # skip empty surfaces
            continue

        # Mesh3d wants i/j/k index arrays
        i, j, k = faces.T

        traces.append(go.Mesh3d(
            x=verts[:,2], y=verts[:,1], z=verts[:,0],  # map xline, depth/time, inline
            i=i, j=j, k=k,
            color=color,
            opacity=0.9,
            flatshading=False,
            lighting=dict(ambient=0.35, diffuse=0.7, specular=0.3, roughness=0.7, fresnel=0.05),
            lightposition=dict(x=200, y=-100, z=300),
            name=f"iso={iso:.2f}",
            showlegend=True
        ))

        # write one PLY (highest iso) for sharing
        if not ply_written and iso == max(isos):
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            mesh.export(out_dir/"salt_mesh.ply")
            ply_written = True

    # styling
    bg = "#FFFFFF" if args.theme == "light" else "#0F172A"
    grid = "#E5E7EB" if args.theme == "light" else "#334155"
    fontc = "#0F172A" if args.theme == "light" else "#E5E7EB"

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=args.title, x=0.02, xanchor="left", y=0.98,
                   font=dict(size=20, color=fontc)),
        scene=dict(
            xaxis=dict(
                title=dict(text="Xline", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, showspikes=False,
                tickfont=dict(color=fontc)
            ),
            yaxis=dict(
                title=dict(text="Depth / Time", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, showspikes=False,
                tickfont=dict(color=fontc)
            ),
            zaxis=dict(
                title=dict(text="Inline", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, showspikes=False,
                tickfont=dict(color=fontc)
            ),
            camera=nice_camera(vol.shape),
            aspectmode="data",
        ))


    pio.write_html(fig, str(html_path), auto_open=False, include_plotlyjs="cdn")
    print(f"✅ HTML: {html_path}")

    if args.png:
        try:
            fig.write_image(str(png_path), width=args.png_w, height=args.png_h, scale=2)
            print(f"✅ PNG:  {png_path}")
        except Exception as e:
            print("ℹ️ PNG export failed (install/align plotly+kaleido):", e)

if __name__ == "__main__":
    main()
