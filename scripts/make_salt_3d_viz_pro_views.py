import argparse, os
from pathlib import Path
import numpy as np
from skimage import measure
import plotly.graph_objects as go

# optional: gentle morphology to clean noise (uses scipy via skimage dependency)
try:
    from scipy.ndimage import binary_closing, binary_opening, generate_binary_structure
except Exception:
    binary_closing = binary_opening = None

def load_volume(p, down=1, close=0, open_=0):
    v = np.load(p)
    v = v.astype(np.float32)
    if v.max() > 1.0:  # 0/255 -> 0..1
        v /= 255.0
    if down and down > 1:
        v = v[::down, ::down, ::down]
    if (close or open_) and binary_closing is not None:
        st = generate_binary_structure(3, 1)
        b = v > 0.5
        for _ in range(int(close)): b = binary_closing(b, structure=st)
        for _ in range(int(open_)):  b = binary_opening(b, structure=st)
        v = b.astype(np.float32)
    return v

def camera_presets(shape):
    # plotly scene uses a normalized camera; these are good-looking defaults
    base = dict(up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0))
    cams = {
        "iso":  dict(eye=dict(x=1.6, y=1.6, z=1.0), **base),
        "ne":   dict(eye=dict(x=1.9, y=-1.4, z=0.9), **base),
        "nw":   dict(eye=dict(x=-1.9, y=-1.4, z=0.9), **base),
        "se":   dict(eye=dict(x=1.9, y=1.4,  z=0.9), **base),
        "sw":   dict(eye=dict(x=-1.9, y=1.4, z=0.9), **base),
        "top":  dict(eye=dict(x=0.0, y=0.0, z=2.5), **base),
        "side": dict(eye=dict(x=2.3, y=0.0, z=0.35), **base),
        "front":dict(eye=dict(x=0.0, y=2.3, z=0.35), **base),
    }
    return cams

def make_fig(verts, faces, title, theme="realistic_light"):
    # “Realistic” look: neutral background, subtle grid, matte material & soft light
    if theme == "realistic_dark":
        bg, grid, fontc = "rgb(17,24,39)", "rgba(255,255,255,0.08)", "white"
    else:
        bg, grid, fontc = "rgb(247,248,250)", "rgba(0,0,0,0.08)", "rgb(31,41,55)"

    mesh = go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="rgb(205,210,216)",  # light metallic
        flatshading=True,
        lighting=dict(ambient=0.35, diffuse=0.65, specular=0.22, roughness=0.85, fresnel=0.05),
        lightposition=dict(x=0.7, y=-1.1, z=1.6),
        showscale=False,
    )

    fig = go.Figure(mesh)
    fig.update_layout(
        title=title,
        paper_bgcolor=bg, plot_bgcolor=bg, showlegend=False,
        margin=dict(l=0, r=0, t=60, b=0),
        scene=dict(
            xaxis=dict(
                title=dict(text="Xline", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, tickfont=dict(color=fontc)
            ),
            yaxis=dict(
                title=dict(text="Depth / Time", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, tickfont=dict(color=fontc)
            ),
            zaxis=dict(
                title=dict(text="Inline", font=dict(color=fontc)),
                backgroundcolor=bg, gridcolor=grid, showbackground=True,
                zeroline=False, tickfont=dict(color=fontc)
            ),
            aspectmode="data",
        ),
    )
    return fig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask_npy", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--iso", type=float, default=0.55)
    ap.add_argument("--down", type=int, default=1)
    ap.add_argument("--close", type=int, default=1)
    ap.add_argument("--open",  type=int, default=0)
    ap.add_argument("--title", default="SEG Salt — Predicted 3D")
    ap.add_argument("--theme", choices=["realistic_light","realistic_dark"], default="realistic_light")
    ap.add_argument("--views", default="iso,ne,top,side")
    ap.add_argument("--png_w", type=int, default=2560)
    ap.add_argument("--png_h", type=int, default=1440)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    vol = load_volume(args.mask_npy, args.down, args.close, args.open)
    verts, faces, *_ = measure.marching_cubes(vol, level=args.iso, spacing=(1.0, 1.0, 1.0))

    fig = make_fig(verts, faces, args.title, args.theme)
    # default camera for HTML
    cams = camera_presets(vol.shape)
    fig.update_layout(scene_camera=cams["iso"])
    html_p = out / "salt_3d_pro_views.html"
    fig.write_html(str(html_p), include_plotlyjs="cdn")
    print(f"✅ HTML: {html_p}")

    # snapshot several angles
    for name in [v.strip() for v in args.views.split(",") if v.strip()]:
        if name not in cams: 
            print(f"⚠️  unknown view '{name}', skipping"); 
            continue
        fig.update_layout(scene_camera=cams[name])
        png_p = out / f"salt_3d_{name}.png"
        try:
            fig.write_image(str(png_p), width=args.png_w, height=args.png_h, scale=1)
            print(f"✅ PNG:  {png_p}")
        except Exception as e:
            print("ℹ️ PNG export failed (kaleido/plotly mismatch?).", e)
            break

if __name__ == "__main__":
    main()
