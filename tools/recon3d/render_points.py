"""Turntable of a point cloud made from casual photos (export_views.py recon3d.photos=true -> build_cloud.py): RGBA frames.

The renderer of the paper's in-the-wild figure and video. Every point is a square dot of d x d pixels; the nearest point wins
(z-buffer of the dots' centre pixels, then a d x d minimum-depth pooling); the picture is drawn at ss times the output size and
box-filtered down, alpha = share of covered sub-pixels. Only torch, numpy and Pillow are needed (CPU or GPU, same pictures).

Scene, from the export: centre and radius r of the object, up vector, the estimated input cameras and their focal length.
  camera     circles the centre at the mean distance of the input cameras, at their mean elevation (clipped to 10..55 degrees),
             azimuth 0 = input camera 1, one turn = --frames frames
  framing    the focal length makes a sphere of --fit x r fill 1 / 1.15 of the half frame; points farther than --crop x r from the
             centre are not drawn (the table and the room around the object); with autoframe (default) the picture is shifted
             vertically so that the drawn points' vertical extent over the whole turn is centred, and the focal length is reduced
             if an extent would pass 96% of the frame (0.2%..99.8% of the points, 24 azimuths)
  dot size   d = clip(round(1.6 x f320 x footprint), 2, 9) pixels on a 320-pixel frame (f320 = the focal length of that frame,
             footprint = input camera distance / input focal length), scaled with the output size
Output: <out>/f_<k>.png (RGBA, transparent background), in_<j>.png (the input photos at 256), meta.json; with --mp4 also
<out>/turntable.mp4 (frames on white, 30 fps, needs ffmpeg).
usage: render_points.py --export <export dir>/<name>.npz --cloud <cloud dir>/<name>/pcx.npz --out <dir> [--frames 180] [--res 492]
       [--ss 3] [--fit 1.25] [--crop 1.4] [--no-autoframe] [--device auto|cpu|cuda] [--mp4]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--export", required=True)
ap.add_argument("--cloud", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=180)
ap.add_argument("--res", type=int, default=492)
ap.add_argument("--ss", type=int, default=3)
ap.add_argument("--fit", type=float, default=1.25)
ap.add_argument("--crop", type=float, default=1.4)
ap.add_argument("--no-autoframe", action="store_true")
ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
ap.add_argument("--mp4", action="store_true")
a = ap.parse_args()
dev = torch.device("cuda" if a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available()) else "cpu")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))


def tt(x, dt=torch.float64):
    return torch.as_tensor(np.asarray(x), device=dev, dtype=dt)


def splat(pw, col, c2w, f, cx, cy, w, h, d, near=1e-4):
    """Square dots of d x d pixels (offsets -(d // 2) .. d - d // 2 - 1), nearest point wins: z-buffer of the centre pixels on a
    canvas padded by d, then a d x d minimum-depth pooling (two 1-D passes) whose winner's colour is taken.
    Returns (uint8 H x W x 3 with 255 where empty, bool H x W covered)."""
    w2c = torch.linalg.inv(c2w)
    xc = pw @ w2c[:3, :3].T + w2c[:3, 3]
    z = xc[:, 2]
    zc = z.clamp(min=1e-4)
    u = torch.round(f * xc[:, 0] / zc + cx).long()
    v = torch.round(f * xc[:, 1] / zc + cy).long()
    p = d
    wp, hp = w + 2 * p, h + 2 * p
    m = (z > near) & (u >= -p) & (u < w + p) & (v >= -p) & (v < h + p)
    ii = (v[m] + p) * wp + (u[m] + p)
    zm = z[m]
    zb = torch.full((hp * wp,), float("inf"), device=dev, dtype=torch.float64)
    zb.scatter_reduce_(0, ii, zm, reduce="amin", include_self=True)
    out = torch.full((hp * wp, 3), 255, device=dev, dtype=torch.uint8)
    hit = zm <= zb[ii]
    out[ii[hit]] = col[m][hit]
    neg = (-zb).view(1, 1, hp, wp)
    p1, i1 = F.max_pool2d(neg, kernel_size=(1, d), stride=1, return_indices=True)      # minimum over a square = minimum over rows of the minimum over columns
    pooled, i2 = F.max_pool2d(p1, kernel_size=(d, 1), stride=1, return_indices=True)
    idx = i1.reshape(-1)[i2]
    o0 = p - (d - d // 2 - 1)
    pooled = pooled[0, 0, o0:o0 + h, o0:o0 + w]
    idx = idx[0, 0, o0:o0 + h, o0:o0 + w]
    cover = torch.isfinite(pooled)
    img = out[idx.reshape(-1)].view(h, w, 3).clone()
    img[~cover] = 255
    return img, cover


def down_rgba(img, cov, res, ss):
    """ss x ss box filter of a (res * ss)^2 picture -> uint8 RGBA res x res: colour = mean over the covered sub-pixels, alpha = their share."""
    c = cov.view(res, ss, res, ss).to(torch.float32)
    x = img.view(res, ss, res, ss, 3).to(torch.float32)
    n = c.sum((1, 3))
    rgb = (x * c[..., None]).sum((1, 3)) / n.clamp(min=1)[..., None]
    rgb[n == 0] = 255.0
    return torch.cat([rgb.round(), (n / (ss * ss) * 255.0).round()[..., None]], -1).clamp(0, 255).to(torch.uint8).cpu().numpy()


def cam_at(sc, az, rad, elev_deg, ctr):
    e = math.radians(elev_deg)
    pos = ctr + rad * (math.cos(e) * (math.cos(az) * sc["d0"] + math.sin(az) * sc["side"]) + math.sin(e) * sc["up"])
    zc = ctr - pos
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, sc["up"])
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = xc, yc, zc, pos
    return out


# ---- scene (from the export) and cloud (from build_cloud.py, back to the model frame)
ex, cl = np.load(a.export), np.load(a.cloud)
assert "novel_centre" in ex.files, f"{a.export}: not a photo export (export_views.py recon3d.photos=true)"
n_in = len(ex["ctx"])
g = ex["c2w_pred"].astype(np.float64)
c_obj, r_obj = ex["novel_centre"].astype(np.float64), float(ex["obj_radius"])
up = ex["novel_up"].astype(np.float64)
up = up / np.linalg.norm(up)
cc = g[:, :3, 3] - c_obj
dist = float(np.mean(np.linalg.norm(cc, axis=1)))
elev = float(np.clip(np.degrees(np.mean(np.arcsin(np.clip(cc @ up / np.linalg.norm(cc, axis=1), -1, 1)))), 10.0, 55.0))
d0 = cc[0] - (cc[0] @ up) * up
d0 /= max(np.linalg.norm(d0), 1e-9)
sc = dict(up=up, d0=d0, side=np.cross(up, d0))
f_in = float(ex["K"][0, 0])
foot = dist / f_in
# display frame -> model frame (build_cloud.py header), stored as float32 like the cloud
pts = ((cl["P_fus"].astype(np.float64) * float(cl["frame_diag"])) @ cl["frame_rot"].astype(np.float64) + cl["frame_ctr"].astype(np.float64)).astype(np.float32).astype(np.float64)
cols = cl["C_fus"]

# ---- framing
res, ss = a.res, a.ss
fit_r, crop_r, rad = a.fit * r_obj, a.crop * r_obj, dist
f = (res / 2) * rad / (1.15 * fit_r)
f320 = 160.0 * dist / (1.15 * fit_r)
d320 = int(np.clip(round(1.6 * f320 * foot / dist), 2, 9))
d_ss = max(1, int(round(d320 / 320.0 * res * ss)))
keep = np.linalg.norm(pts - c_obj, axis=1) < crop_r
assert keep.sum() >= 100, (f"only {int(keep.sum())} of {len(pts)} points lie within {a.crop} x the object radius of the object centre: "
                           "the centre / radius in the export look wrong (or raise --crop)")
P, C = tt(pts[keep]), torch.as_tensor(np.ascontiguousarray(cols[keep]), device=dev)
cy_off, af = 0.0, None
if not a.no_autoframe:
    p0 = P if len(P) <= 300000 else P[torch.randperm(len(P), generator=torch.Generator().manual_seed(0))[:300000].to(P.device)]
    x0 = y0 = 1e9
    x1 = y1 = -1e9
    for k in range(24):
        w2c = torch.linalg.inv(tt(cam_at(sc, 2 * math.pi * k / 24, rad, elev, c_obj)))
        xc = p0 @ w2c[:3, :3].T + w2c[:3, 3]
        zc = xc[:, 2].clamp(min=1e-6)
        u, v = xc[:, 0] / zc, xc[:, 1] / zc
        q = torch.tensor([0.002, 0.998], dtype=u.dtype, device=u.device)
        (a_, b_), (c_, d_) = torch.quantile(u, q).tolist(), torch.quantile(v, q).tolist()
        x0, x1, y0, y1 = min(x0, a_), max(x1, b_), min(y0, c_), max(y1, d_)
    f0 = f
    half = max(abs(x0), abs(x1), (y1 - y0) / 2.0) * f
    if half > 0.96 * res / 2:
        f = f * 0.96 * (res / 2) / half
    cy_off = -f * (y0 + y1) / 2.0
    af = {"picture_shift_px": cy_off, "focal_scale": f / f0}

# ---- frames
os.makedirs(a.out, exist_ok=True)
for j in range(n_in):
    Image.fromarray(np.ascontiguousarray(ex["image"][j].transpose(1, 2, 0))).save(f"{a.out}/in_{j + 1}.png")
t0 = time.time()
big = res * ss
c0 = (res / 2) * ss + (ss - 1) / 2
for k in range(a.frames):
    c2w = tt(cam_at(sc, 2 * math.pi * k / a.frames, rad, elev, c_obj))
    tile = down_rgba(*splat(P, C, c2w, f * ss, c0, c0 + cy_off * ss, big, big, d_ss), res, ss)
    Image.fromarray(tile, "RGBA").save(f"{a.out}/f_{k:03d}.png", compress_level=1)
meta = {"export": os.path.abspath(a.export), "cloud": os.path.abspath(a.cloud), "points": int(len(pts)), "points_drawn": int(keep.sum()), "r_obj": r_obj,
        "camera_distance": dist, "elevation_deg": elev, "focal_px": f, "dot_px": d_ss / ss, "res": res, "ss": ss, "frames": a.frames, "fit": a.fit,
        "crop": a.crop, "autoframe": af, "device": str(dev), "seconds": round(time.time() - t0, 1)}
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
print(f"RENDER {a.out}: {a.frames} frames at {res} px (drawn at x{ss}) on {dev}, {meta['points_drawn']} of {meta['points']} points drawn "
      f"(crop {a.crop} x object radius), dot {d_ss / ss:.2f} px, elevation {elev:.1f} deg; {meta['seconds']} s", flush=True)
if a.mp4:
    if shutil.which("ffmpeg") is None:
        print("RENDER no ffmpeg on PATH: turntable.mp4 not written (the PNG frames are complete)", flush=True)
    else:
        tmp = f"{a.out}/_white"
        os.makedirs(tmp, exist_ok=True)
        for k in range(a.frames):
            x = np.asarray(Image.open(f"{a.out}/f_{k:03d}.png")).astype(np.float32)
            al = x[..., 3:4] / 255.0
            Image.fromarray((x[..., :3] * al + 255.0 * (1 - al)).round().astype(np.uint8)).save(f"{tmp}/w_{k:03d}.png")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", "30", "-i", f"{tmp}/w_%03d.png", "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", f"{a.out}/turntable.mp4"], check=True)
        shutil.rmtree(tmp)
        print(f"RENDER wrote {a.out}/turntable.mp4", flush=True)
