import argparse, os
from pathlib import Path
import numpy as np

from skimage import measure
from skimage.morphology import ball, binary_opening, binary_closing
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

try:
    import imageio.v2 as iio
except:
    iio = None

def load_volume(path):
    v = np.load(path)
    v = v.astype(np.float32)
    if v.max() > 1.0:  # 0/255 -> 0..1
        v /= 255.0
    return v  # shape (Ninline, Depth, Xline)

def clean_volume(v, close=2, open_=1):
    """Light denoise to remove speckles & smooth jaggies."""
    if close > 0:
        v = binary_closing(v > 0.5, ball(close)).astype(np.float32)
    if open_ > 0:
        v = binary_opening(v > 0.5, ball(open_)).astype(np.float32)
    return v

def downsample(v, step):
    if step <= 1: return v
    return v[::step, ::step, ::step]

def marching_mesh(v, iso=0.5, spacing=(1.0,1.0,1.0)):
    verts, faces, norms, vals = measure.marching_cubes(v, level=iso, spacing=spacing)
    return verts, faces, norms

def to_mesh3d(verts, faces, intensity=None, name="", showscale=True):
    if intensity is None:
        intensity = verts[:,1]  # color by Depth/Time axis
    mesh = go.Mesh3d(
        x=verts[:,2], y=verts[:,1], z=verts[:,0],  # map: Xline, Depth, Inline
        i=faces[:,0], j=faces[:,1], k=faces[:,2],
        intensity=intensity,
        colorscale="Viridis",
        colorbar=dict(title="Depth / Time", len=0.8),
        showscale=showscale,
        lighting=dict(ambient=0.35, diffuse=0.85, specular=0.5, roughness=0.9, fresnel=0.2),
        flatshading=False,
        name=name,
        opacity=1.0
    )
    return mesh

def add_slice_plane(fig, img2d, inline_idx=None, xline_idx=None):
    """Add an inline (z const) or xline (x const) plotly Surface for context."""
    h, w = img2d.shape  # depth, width
    if inline_idx is not None:
        # inline plane at given inline index (z = inline)
        yy = np.arange(h)[:,None] * 1.0          # Depth/Time
        xx = np.arange(w)[None,:] * 1.0          # Xline
        zz = np.ones((h,w))* inline_idx*1.0      # Inline
        fig.add_surface(
            x=xx, y=yy, z=zz,
            surfacecolor=img2d.astype(np.float32),
            colorscale="Gray", showscale=False, opacity=0.45, name=f"Inline {inline_idx}"
        )
    elif xline_idx is not None:
        # xline plane at given xline index (x = const)
        yy = np.arange(h)[:,None] * 1.0          # Depth/Time
        zz = np.arange(img2d.shape[1])[None,:]*1.0 if False else np.arange(w)[None,:]*1.0
        # For xline, surface grid is (inline, depth). We’ll transpose to match:
        # Build inline axis length from a reasonable guess; we’ll map to Y/Z order:
        inlines = img2d.shape[0]  # user may feed (inline, depth)
        raise NotImplementedError("Use inline slice planes; xline planes vary with layout.")

def nice_layout(fig, title):
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="Xline",
            yaxis_title="Depth / Time",
            zaxis_title="Inline",
            xaxis=dict(showgrid=True, zeroline=False, gridcolor="rgba(0,0,0,0.1)",
                       tickfont=dict(size=12)),
            yaxis=dict(showgrid=True, zeroline=False, gridcolor="rgba(0,0,0,0.1)",
                       tickfont=dict(size=12)),
            zaxis=dict(showgrid=True, zeroline=False, gridcolor="rgba(0,0,0,0.1)",
                       tickfont=dict(size=12)),
            aspectmode="data",
            camera=dict(eye=dict(x=1.5, y=1.2, z=0.8))
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        template="plotly_white"
    )

def write_ply(verts, faces, out_path):
    verts = verts.astype(np.float32)
    faces = faces.astype(np.int32)
    with open(out_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for v in verts:
            # write as (xline, depth, inline) to match figure
            f.write(f"{v[2]} {v[1]} {v[0]}\n")
        for tri in faces:
            f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--out_dir",  required=True)
    ap.add_argument("--iso_list", default="0.45,0.55,0.65")
    ap.add_argument("--down", type=int, default=1, help="1=no downsample, 2=half, etc.")
    ap.add_argument("--close", type=int, default=1, help="morphological closing radius")
    ap.add_argument("--open",  type=int, default=0, help="morphological opening radius")
    ap.add_argument("--inline_png", default="", help="optional inline PNG for context")
    ap.add_argument("--title", default="SEG Salt — Predicted 3D Salt Body")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    vol = load_volume(args.mask_npy)        # (Ninline, Depth, Xline)
    base_shape = vol.shape

    # Clean (very light default) to fix speckles; operate on 0/1 binary
    vol_bin = (vol > 0.5).astype(np.float32)
    if args.close > 0 or args.open > 0:
        vol_bin = clean_volume(vol_bin, close=args.close, open_=args.open)

    # Downsample for visual speed (keeps indices proportional)
    vol_show = downsample(vol_bin, args.down)

    # Build multiple iso meshes for a slider
    iso_vals = [float(s) for s in args.iso_list.split(",")]
    meshes = []
    frames = []
    first_mesh = None
    first_name = None
    for idx, iso in enumerate(iso_vals):
        verts, faces, norms = marching_mesh(vol_show, iso=iso)
        m = to_mesh3d(verts, faces, intensity=verts[:,1], name=f"Iso {iso}", showscale=(idx==0))
        if idx == 0:
            first_mesh, first_name = m, f"Iso {iso}"
        frames.append(go.Frame(name=f"Iso {iso}", data=[m]))
        meshes.append((iso, verts, faces))

        # also write a PLY for the middle iso as the “presentation mesh”
        if abs(iso - np.median(iso_vals)) < 1e-6:
            write_ply(verts, faces, out / "salt_mesh.ply")

    # Figure
    fig = go.Figure(data=[first_mesh], frames=frames)
    nice_layout(fig, args.title)

    # Optional inline context plane
    if args.inline_png and Path(args.inline_png).exists() and iio is not None:
        gray = iio.imread(args.inline_png)
        if gray.ndim == 3: gray = gray[...,0]
        # Normalize to 0..1
        g = (gray.astype(np.float32) - gray.min()) / (gray.ptp() + 1e-6)
        inline_idx = base_shape[0]//2 if args.down==1 else (base_shape[0]//2)//args.down
        # Build a surface
        H, W = g.shape
        xx = np.arange(W)[None,:].repeat(H, axis=0)    # Xline
        yy = np.arange(H)[:,None].repeat(W, axis=1)    # Depth/Time
        zz = np.ones((H,W)) * inline_idx               # Inline
        fig.add_surface(x=xx, y=yy, z=zz, surfacecolor=g,
                        colorscale="Gray", showscale=False, opacity=0.35,
                        name=f"Inline {inline_idx}")

    # Slider UI
    steps = []
    for iso in iso_vals:
        steps.append(dict(method="animate",
                          label=f"{iso:.2f}",
                          args=[[f"Iso {iso}"],
                                {"frame": {"duration": 0, "redraw": True},
                                 "mode": "immediate"}]))
    fig.update_layout(
        updatemenus=[dict(type="buttons",
                          showactive=False,
                          y=1.05,
                          buttons=[dict(label="Play",
                                        method="animate",
                                        args=[None, {"fromcurrent": True,
                                                     "frame": {"duration": 0, "redraw": True},
                                                     "mode": "immediate"}])])],
        sliders=[dict(active=1, currentvalue={"prefix": "Iso: "},
                      pad={"t": 50}, steps=steps)]
    )

    html_path = out / "salt_3d_pro.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print(f"✅ HTML: {html_path}")

    # Try to also dump a PNG if kaleido is available
    try:
        import plotly.io as pio
        pio.write_image(fig, out / "salt_3d_pro.png", width=2000, height=1400, scale=2)
        print(f"✅ PNG:  {out / 'salt_3d_pro.png'}")
    except Exception as e:
        print("ℹ️ PNG export skipped (install 'kaleido' to enable):", e)

    print(f"✅ PLY:  {out / 'salt_mesh.ply'}")

if __name__ == "__main__":
    main()
