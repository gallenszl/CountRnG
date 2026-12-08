"""Step 1 (GPU): N unposed input images -> the model estimates their poses -> every view is queried -> predicted points /
confidence / rendered image / camera of every view.

How (one query per view, as in the interactive demo of RnG):
  1. the camera head estimates the poses from the N input images alone (model.forward_pose_only; this also caches the
     features of the input images);
  2. every view is then queried once (model.forward_rendering_using_kv_cache): input views with the cameras the model
     estimated itself (no ground-truth poses), other views with the given cameras (novel-view cameras have to be given
     anyway). The intrinsics of a query are fixed by the model code to a 40-degree field of view
     (forward_target_view_without_input in utils/data_utils.py). Modes A and B query one view per call; mode C (photos)
     queries recon3d.query_batch views per call (below).
The network outputs 448x448. For every object <out_dir>/<object>.npz is written at the working resolution 256 (points and
confidence: nearest pixel; rendered image: bilinear + antialiasing; layout in the header of recon_lib.py), plus c2w_pred
(the N estimated input cameras), fov_pred_deg (the field of view estimated by the camera head; recorded, not used) and
image (the N input images at 256 as the model saw them; build_cloud.py takes the input views' colours from them).

Run from the repository root with the arguments of inference.py (--config plus key=value overrides); the options of this
script are under recon3d.*:
  recon3d.out_dir=<dir>          output directory (required)
  recon3d.save_native=true       also write the native 448 output to <out_dir>/native/<object>.npz (needed by the native
                                 route; off by default)
  recon3d.native_slim=false      by default the native file zeroes the points and the confidence of pixels rendered as
                                 white background (more than 4 pixels outside the non-white region) before compressing
                                 (about 22 MB instead of 95 MB for 25 views); false keeps them
  recon3d.objects=a,b,c          only these objects; recon3d.max_objects=K only the first K; recon3d.overwrite=true redoes
                                 existing ones (by default they are skipped, so an interrupted run can be resumed)

Three kinds of input:
  A. Dataset (default): objects and views come from training.val_dataset_cfgs.* and the view table
     inference.view_idx_file_path ({object: {"context": [input views], "target": [views to query]}}; written by
     tools/recon3d/make_views.py). Input views are always exported.
     recon3d.save_gt=true  also writes <out_dir>/gt/<object>.npz: c2w_gt, gt_depth, gt_pts, gt_alpha (all at 256). Only
                           needed to define the display frame from the ground truth (build_cloud.py --frame gt);
                           requires inference.eval_resolution=256.
     image = the loader's image_eval (the 256 step of the 256 protocol), so it needs inference.eval_resolution=256 (the
     default of configs/countrng_256.yaml); recon3d.save_images=false leaves it out (then use build_cloud.py
     --photo-colour render).
  B. Any images: recon3d.images=<directory, or comma-separated image paths> (the first image defines the frame; square;
     RGBA, or RGB on white), recon3d.name=<object name>. There are no given novel-view cameras, so the script places
     recon3d.novel_n cameras on a sphere around the origin, looking at the origin (default 21, elevations
     recon3d.novel_elev_min..novel_elev_max = -60..75 degrees, radius recon3d.novel_radius = 1 = distance of the first
     input camera to the origin). image = every input composited on white and LANCZOS-resampled to 256 (the 256 step of
     the 256 protocol).
  C. Casual photos, with the model fine-tuned on real captures (countrng_256_real weights): recon3d.photos=true together with
     recon3d.images and recon3d.name (any number of photos, 4 as in the paper and in the fine-tuning; any size or aspect, real
     backgrounds). As for the paper's in-the-wild results:
       - every photo: EXIF orientation applied, the centred square of the short side cut (principal point assumed at the centre),
         LANCZOS to 256 and BICUBIC to 448, as the data loader of the real-data training;
       - the camera head estimates the input cameras AND their fields of view; every input view is queried at its own estimated
         camera and intrinsics (not the fixed 40 degrees: phone photos have other focal lengths);
       - the object centre: a support plane fitted by RANSAC (seed 0) to the input views' points, the object = points near
         the meeting point of the optical axes and above the plane; without a plane, the meeting point of the optical axes
         (one photo: instead of that meeting point, the point on its optical axis at the median depth of the centre of the
         photo; the circle then stands on the support plane);
       - recon3d.novel_n cameras (default 32) on a horizontal circle around that centre: the mean distance and elevation of
         the input cameras (elevation clipped to 5..70 degrees), up = perpendicular to the input cameras' right vectors,
         azimuth 0 = input 1, intrinsics = the mean estimated focal length;
       - the views are queried recon3d.query_batch at a time (default 16; lower it on a GPU with little memory): one cached
         call for a batch of views, one view per batch element, all reading the same cached inputs. Against one view per call
         (recon3d.query_batch=1) the input views differ only by float rounding; the object centre computed from them then
         moves slightly (at most 2e-4 of the object radius on the 8 example cases), and with it the circle of novel views.
     The model frame of these weights: input camera 1 at the origin, unit = 1.35 x its largest distance to the other inputs,
     so the sphere of mode B (around the origin) would orbit the first camera. Written in addition: K (intrinsics of every
     query at 256), depth (V,256,256: the z coordinate of every pixel's point in the camera of its view, in the units of the
     model frame), image (= the photos at 256), novel_centre, obj_radius, novel_up, novel_dist, novel_elev_deg, centre_rule.
     recon3d.cameras=<file.npz>: also query the cameras of this file, c2w (M,4,4: camera to world in the model frame, OpenCV
     axes; input photo 1 has the identity) and optionally K (M,4: fx fy cx cy at 256; default the circle's intrinsics); their
     c2w, K, render, depth, pts, conf go to <out_dir>/<name>_cameras.npz (the point cloud does not use them).

Example (dataset mode):
  python tools/recon3d/export_views.py --config configs/countrng_256.yaml inference.weights=$WEIGHTS \
      training.val_dataset_cfgs.root_dir=$GSO_DIR inference.view_idx_file_path=$OUT/views/all25_in4.json \
      recon3d.out_dir=$OUT/export recon3d.objects=BIRD_RATTLE
"""
import importlib
import math
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from easydict import EasyDict as edict  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from model.vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from setup import init_config  # noqa: E402

AMP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "tf32": torch.float32}
WORK = 256                      # working resolution of the point selection

config = init_config(strict=True, extra_keys=("recon3d.", "training.checkpoint_dir"))   # unknown keys are rejected
OPT = dict(config.get("recon3d", {}))
assert OPT.get("out_dir"), "give recon3d.out_dir=<output directory>"
OUT = str(OPT["out_dir"])
SAVE_NATIVE, SLIM, SAVE_GT = bool(OPT.get("save_native", False)), bool(OPT.get("native_slim", True)), bool(OPT.get("save_gt", False))
SAVE_IMAGES = bool(OPT.get("save_images", True))
QUERY_BATCH = int(OPT.get("query_batch", 16))  # photo mode: views per cached query
assert QUERY_BATCH >= 1, "recon3d.query_batch must be at least 1"
ONLY = [str(s) for s in OPT["objects"]] if isinstance(OPT.get("objects"), (list, tuple)) else [s for s in str(OPT.get("objects", "")).split(",") if s]
MAX_OBJ, OVERWRITE = int(OPT.get("max_objects", 0)), bool(OPT.get("overwrite", False))
IMAGES = str(OPT.get("images", ""))
PHOTOS = bool(OPT.get("photos", False))
assert not PHOTOS or IMAGES, "recon3d.photos=true needs recon3d.images=<directory, or comma-separated photo paths>"
CAMS = str(OPT.get("cameras", ""))             # photo mode: cameras of the user (npz with c2w [M,4,4], optional K [M,4])
assert not CAMS or (PHOTOS and os.path.isfile(CAMS)), f"recon3d.cameras={CAMS!r}: needs recon3d.photos=true and an existing .npz file"
os.makedirs(OUT, exist_ok=True)
for sub, on in (("native", SAVE_NATIVE), ("gt", SAVE_GT)):
    if on:
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = config.training.use_tf32
torch.backends.cudnn.allow_tf32 = config.training.use_tf32
SIZE = int(config.model.image_tokenizer.image_size)

# Build the model as inference.py does, but with the backbone that caches the keys / values of the input views
module, class_name = config.model.class_name.rsplit(".", 1)
model = importlib.import_module(module).__dict__[class_name](config, use_kv_cache=True).cuda()
if config.training.get("use_bf16", False):
    model = model.to(AMP["bf16"])
    for m in (model.camera_head, model.point_head, model.rgb_head):
        m.to(torch.float32)
# load_ckpt is strict: it raises if the file is missing or does not match the model
WEIGHTS = config.inference.get("weights", None) or config.training.get("checkpoint_dir", None)
assert WEIGHTS, "give inference.weights=<weights file>"
model.load_ckpt(WEIGHTS)
model.eval()


def u8(x):
    return (x.float().cpu().numpy() * 255.0).clip(0.0, 255.0).astype(np.uint8)


def one_view(c2w, K=None):
    """Query one view. Returns (pts [3,256,256], conf [256,256], render u8 [3,256,256]) at the working resolution, and the same three at the native resolution.
    K (optional, [4] = fx fy cx cy at the model size): the rays of this camera and these intrinsics are given to the cached query
    instead of the fixed 40-degree field of view (photos)."""
    if K is None:
        r = model.forward_rendering_using_kv_cache(c2w.view(1, 1, 4, 4))
    else:
        c, k = c2w.view(1, 1, 4, 4), K.view(1, 1, 4)
        ray_o, ray_d = model.process_data.compute_rays(c, k, SIZE, SIZE, device=c.device)
        r = model.forward_rendering_using_kv_cache(target=edict(c2w=c, fxfycxcy=k, image_h_w=(SIZE, SIZE), ray_o=ray_o, ray_d=ray_d))
    return view_outputs(r.points[0].float(), r.points_conf[0].float(), r.render[0].float())


def view_outputs(pts, cf, ren):
    """Outputs of one view, pts [1,3,S,S], cf [1,1,S,S], ren [1,3,S,S] (float) -> (pts, conf, render u8) at the working
    resolution, and the same three at the native resolution (None unless recon3d.save_native)."""
    nat = (pts[0].cpu().numpy().astype(np.float32), cf[0, 0].cpu().numpy().astype(np.float32), u8(ren[0])) if SAVE_NATIVE else None
    if pts.shape[-1] != WORK:
        pts = F.interpolate(pts, size=(WORK, WORK), mode="nearest-exact")
        cf = F.interpolate(cf, size=(WORK, WORK), mode="nearest-exact")
        ren = F.interpolate(ren, size=(WORK, WORK), mode="bilinear", align_corners=False, antialias=True)
    return (pts[0].cpu().numpy().astype(np.float32), cf[0, 0].cpu().numpy().astype(np.float32), u8(ren[0])), nat


def query_views(c2w, K, batch):
    """Photo mode: query the views c2w [n,4,4] with intrinsics K [n,4] (fx fy cx cy at the model size), `batch` views per
    cached call. The views are the batch dimension, one view per batch element, so each still sees only the cached input
    views and itself (Attention_with_kv_cache.forward_read_cache shares the cache over the batch). Every view's outputs are
    resampled one by one as in one_view (batch 1 gives one_view's numbers). Returns the working-resolution triples."""
    outs = []
    for s in range(0, len(c2w), batch):
        c, k = c2w[s:s + batch].reshape(-1, 1, 4, 4), K[s:s + batch].reshape(-1, 1, 4)
        ray_o, ray_d = model.process_data.compute_rays(c, k, SIZE, SIZE, device=c.device)
        r = model.forward_rendering_using_kv_cache(target=edict(c2w=c, fxfycxcy=k, image_h_w=(SIZE, SIZE), ray_o=ray_o, ray_d=ray_d))
        outs += [view_outputs(r.points[b].float(), r.points_conf[b].float(), r.render[b].float())[0] for b in range(c.shape[0])]
    return outs


def depth_of(pts, c2w):
    """Depth of every pixel: the z coordinate of its predicted point in the camera of its view. pts [V,3,S,S], c2w [V,4,4] -> [V,S,S] float32."""
    w2c = np.linalg.inv(c2w.astype(np.float64))
    return (np.einsum("vj,vjhw->vhw", w2c[:, 2, :3], pts.astype(np.float64)) + w2c[:, 2, 3][:, None, None]).astype(np.float32)


def save(path, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def run_object(name, img, ctx, views, given, extra=None):
    """img [N,3,S,S] (0-1; input images only, no cameras); ctx = the N input view indices; views = the view indices to export (ascending); given = {view index: given c2w} (not needed for input views); extra = more arrays for the npz."""
    assert name and "/" not in name and "\\" not in name and name not in (".", ".."), f"invalid object name: {name!r}"   # the name becomes part of the output path
    n = len(ctx)
    img = img.unsqueeze(0).cuda()
    with torch.no_grad(), torch.autocast(enabled=config.training.use_amp, device_type="cuda", dtype=AMP[config.training.amp_dtype]):
        pose_enc = model.forward_pose_only(img)                              # [1,N,9]: translation 3 + quaternion 4 + field of view 2
        ext, _ = pose_encoding_to_extri_intri(pose_enc.float(), img.shape[-2:])
        e = torch.eye(4, device=img.device).repeat(n, 1, 1)
        e[:, :3, :] = ext[0].float()
        c2w_pred = torch.linalg.inv(e)                                       # the N input cameras in the model frame (OpenCV convention: x right, y down, z forward)
        cams, outs, nats = [], [], []
        for v in views:
            c = c2w_pred[ctx.index(v)] if v in ctx else given[v].to(img.device).float()
            o, nat = one_view(c)
            cams.append(c.cpu().numpy().astype(np.float32))
            outs.append(o)
            nats.append(nat)
    rec = dict(views=np.array(views), ctx=np.array(ctx), c2w=np.stack(cams), c2w_pred=c2w_pred.cpu().numpy().astype(np.float32),
               fov_pred_deg=np.degrees(pose_enc[0, :, 7:9].float().cpu().numpy()), **(extra or {}))
    save(f"{OUT}/{name}.npz", pts=np.stack([o[0] for o in outs]), conf=np.stack([o[1] for o in outs]), render=np.stack([o[2] for o in outs]), **rec)
    if SAVE_NATIVE:
        p, cf, r8 = np.stack([o[0] for o in nats]), np.stack([o[1] for o in nats]), np.stack([o[2] for o in nats])
        if SLIM:
            nw = torch.from_numpy((np.abs(r8.astype(np.int64) - 255).sum(1) > 12).astype(np.float32))[:, None]
            keep = (F.max_pool2d(nw, 9, 1, 4)[:, 0] > 0).numpy()
            p[np.broadcast_to(~keep[:, None], p.shape)] = 0
            cf[~keep] = 0
        save(f"{OUT}/native/{name}.npz", pts=p, conf=cf, render=r8, slim=np.int64(SLIM), **rec)
    return rec


def gt_fields(b, name, views, idx, root):
    """Ground truth in dataset mode (at 256; only used by build_cloud.py --frame gt for the display frame and the length unit). The back-projection uses the pixel convention of the data loader (pinhole_z_depth_to_xyz)."""
    assert "depth_eval" in b and b["depth_eval"].shape[-1] == WORK, "recon3d.save_gt needs inference.eval_resolution=256"
    pos = [idx.index(v) for v in views]
    depth, c2w = b["depth_eval"][pos].numpy().astype(np.float32), b["c2w"][pos].numpy().astype(np.float32)
    f = (b["fxfycxcy"][pos, 0].numpy().astype(np.float64) * WORK / SIZE)[:, None, None]
    i, j = np.mgrid[:WORK, :WORK]
    z = depth.astype(np.float64)
    pc = np.stack([(j - WORK // 2) / f * z, (i - WORK // 2) / f * z, z, np.ones_like(z)], -1)
    pts = np.einsum("vij,vhwj->vhwi", c2w.astype(np.float64), pc)[..., :3] * (z > 0)[..., None]
    alpha = []
    for v in views:
        path = next(p for p in (os.path.join(root, name, f"{v:03d}.{e}") for e in ("webp", "png")) if os.path.exists(p))
        a = np.array(Image.open(path).convert("RGBA"))[..., 3]
        alpha.append(np.array(Image.fromarray(a).resize((WORK, WORK), resample=Image.LANCZOS)))
    return dict(views=np.array(views), c2w_gt=c2w, gt_depth=depth, gt_pts=np.moveaxis(pts, -1, 1).astype(np.float32), gt_alpha=np.stack(alpha))


def load_image(path, lowres):
    """One input image -> ([3,S,S] model input 0-1, [W,W,3] uint8 image at the working resolution W = 256). Same processing as
    the data loader: transparent pixels are composited on white; with lowres > 0 (256 protocol) the image is first downsampled
    to lowres with LANCZOS and then resized to S with BICUBIC. The 256 image is that LANCZOS step (an image of another size is
    LANCZOS-resampled to 256)."""
    a = np.array(Image.open(path).convert("RGBA"))
    assert a.shape[0] == a.shape[1], f"{path}: input images must be square"
    al = (a[..., 3].astype(np.float32) / 255.0)[..., None]
    pil = Image.fromarray((a[..., :3].astype(np.float32) * al + 255.0 * (1.0 - al)).astype(np.uint8))
    if lowres > 0:
        if a.shape[0] > lowres:
            pil = pil.resize((lowres, lowres), resample=Image.LANCZOS)
        small = pil if pil.size == (WORK, WORK) else pil.resize((WORK, WORK), resample=Image.LANCZOS)
        pil = pil.resize((SIZE, SIZE), resample=Image.BICUBIC)
    else:
        small = pil if pil.size == (WORK, WORK) else pil.resize((WORK, WORK), resample=Image.LANCZOS)
        pil = pil.resize((SIZE, SIZE), resample=Image.LANCZOS)
    return torch.from_numpy(np.array(pil) / 255.0).permute(2, 0, 1).float(), np.asarray(small)


def load_photo(path):
    """One casual photo -> ([3,S,S] model input 0-1, [W,W,3] uint8 photo at the working resolution W = 256). EXIF orientation applied;
    the centred square of side min(width, height) is cut (principal point assumed at the centre) and LANCZOS-resampled to 256 in
    one step, then BICUBIC to the model size: the processing of the data loader of the real-data training."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    small = im.resize((WORK, WORK), Image.LANCZOS, box=((w - s) / 2.0, (h - s) / 2.0, (w + s) / 2.0, (h + s) / 2.0))
    big = small.resize((SIZE, SIZE), Image.BICUBIC)
    return torch.from_numpy(np.array(big) / 255.0).permute(2, 0, 1).float(), np.asarray(small)


def axes_meeting_point(c2w):
    """Least-squares point nearest to the optical axes of the cameras c2w [N,4,4] (float64)."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for k in range(len(c2w)):
        u = c2w[k, :3, 2] / np.linalg.norm(c2w[k, :3, 2])
        m = np.eye(3) - np.outer(u, u)
        a += m
        b += m @ c2w[k, :3, 3]
    return np.linalg.solve(a, b)


def look_point(c2w_in, p_in):
    """Where the input cameras look. Two or more cameras: the meeting point of their optical axes (axes_meeting_point). One
    camera: the point on its optical axis at the median depth of the points in the central part of its view (the middle half
    of the width and of the height; the object is expected in the centre of the photo). p_in [N,S,S,3] float64."""
    if len(c2w_in) >= 2:
        return axes_meeting_point(c2w_in)
    s = p_in.shape[1]
    q = p_in[0, s // 4: 3 * s // 4, s // 4: 3 * s // 4].reshape(-1, 3)
    w2c = np.linalg.inv(c2w_in[0])
    z = (q @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    assert (z > 0).any(), "no point in front of the camera in the centre of the photo"
    ax = c2w_in[0, :3, 2] / np.linalg.norm(c2w_in[0, :3, 2])
    return c2w_in[0, :3, 3] + float(np.median(z[z > 0])) * ax


def object_centre(p_in, c2w_in, p_ax=None):
    """Centre and radius of the photographed object, from the input views' points p_in [N,S,S,3] (model frame, float64) and
    the estimated input cameras c2w_in [N,4,4] (float64). A support plane is fitted by RANSAC (60000 points drawn with seed 0,
    3000 trials, inlier distance 0.4% of the scene extent) and refined by PCA on its inliers; it must hold > 15% of the points
    and have every camera on one side. The object = points within 0.5 x the mean camera distance of p_ax (where the cameras
    look, see look_point; default: the meeting point of the optical axes) and higher than 15% of the local height H (99.5th
    percentile above the plane); centre = their mean position on the plane, lifted to H / 2; radius = 95th percentile distance
    of the object's points from the centre.
    Raises AssertionError when no such plane / object is found. Returns (centre, radius, plane normal, plane point, info)."""
    rng = np.random.default_rng(0)
    p = p_in.reshape(-1, 3)
    ctr = c2w_in[:, :3, 3]
    sub = p[rng.choice(len(p), 60000, replace=False)]
    extent = float(np.linalg.norm(np.percentile(sub, 99, axis=0) - np.percentile(sub, 1, axis=0)))
    best, bn = None, -1
    for _ in range(3000):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        k = int((np.abs((sub - a) @ n) < 0.004 * extent).sum())
        if k > bn:
            bn, best = k, (n, a)
    n, a0 = best
    inl = np.abs((sub - a0) @ n) < 0.004 * extent
    c0 = sub[inl].mean(0)
    n = np.linalg.svd(sub[inl] - c0, full_matrices=False)[2][2]
    if np.mean((ctr - c0) @ n) < 0:
        n = -n
    cam_h = (ctr - c0) @ n
    assert (cam_h > 0).all(), f"cameras on both sides of the plane: {cam_h}"
    assert inl.mean() > 0.15, f"plane holds only {inl.mean():.2f} of the points"
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    p_ax = axes_meeting_point(c2w_in) if p_ax is None else p_ax
    dmean0 = float(np.mean(np.linalg.norm(ctr - p_ax, axis=1)))
    h = (p - c0) @ n
    ball = np.linalg.norm(p - p_ax, axis=1) < 0.5 * dmean0
    assert ball.sum() > 500, "no points near the optical axes' meeting point"
    hloc = float(np.percentile(h[ball], 99.5))
    obj = ball & (h > 0.15 * hloc)
    assert hloc > 0 and obj.sum() > 300, f"no object above the plane (height {hloc:.4f}, {int(obj.sum())} points)"
    uvc = np.stack([(p[obj] - c0) @ e1, (p[obj] - c0) @ e2], 1).mean(0)
    target = c0 + e1 * uvc[0] + e2 * uvc[1] + n * (0.5 * hloc)
    r_obj = float(np.percentile(np.linalg.norm(p[obj] - target, axis=1), 95))
    return target, r_obj, n, c0, {"plane_inlier_share": float(inl.mean()), "height": hloc, "object_points": int(obj.sum())}


def ring_cameras(c2w_in, n, centre=None, up=None):
    """n cameras on a horizontal circle around centre (default: the meeting point of the input cameras' optical axes), looking
    at it: distance = mean distance of the input cameras, elevation = their mean elevation clipped to 5..70 degrees, azimuth 0 =
    input camera 1, up = the direction most perpendicular to the input cameras' right vectors (when they are nearly parallel:
    the mean -y without its part along the common right vector), with the sign of the mean -y; a given up (one input photo:
    the normal of the support plane) is used instead. c2w_in [N,4,4] float64. Returns (cameras [n,4,4] float64, info)."""
    f = axes_meeting_point(c2w_in) if centre is None else np.asarray(centre, np.float64)
    xr = c2w_in[:, :3, 0]
    ew, ev = np.linalg.eigh(xr.T @ xr)
    upm = -np.mean(c2w_in[:, :3, 1], 0)
    if up is not None:
        up, rule = np.asarray(up, np.float64), "normal of the support plane"
    elif ew[1] > 0.02 * ew[2]:
        up, rule = ev[:, 0], "perpendicular to the right vectors"
    else:
        up, rule = upm - (upm @ ev[:, 2]) * ev[:, 2], "mean -y without its part along the common right vector"
    up = up / np.linalg.norm(up)
    if up @ upm < 0:
        up = -up
    cc = c2w_in[:, :3, 3] - f
    dist = float(np.mean(np.linalg.norm(cc, axis=1)))
    elev = float(np.clip(np.mean(np.arcsin(np.clip(cc @ up / np.linalg.norm(cc, axis=1), -1, 1))), math.radians(5.0), math.radians(70.0)))
    d0 = cc[0] - (cc[0] @ up) * up
    d0 /= max(np.linalg.norm(d0), 1e-9)
    side = np.cross(up, d0)
    out = np.zeros((n, 4, 4))
    for k in range(n):
        az = 2 * math.pi * k / n
        pos = f + dist * (math.cos(elev) * (math.cos(az) * d0 + math.sin(az) * side) + math.sin(elev) * up)
        zc = f - pos
        zc /= np.linalg.norm(zc)
        xc = np.cross(zc, up)
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        out[k, :3, 0], out[k, :3, 1], out[k, :3, 2], out[k, :3, 3], out[k, 3, 3] = xc, yc, zc, pos, 1.0
    return out, {"centre": f, "up": up, "dist": dist, "elev_deg": math.degrees(elev), "up_rule": rule}


def orbit_cameras(c2w_in, n, el_min, el_max, radius):
    """Novel-view cameras when none are given: n cameras without roll on a sphere around the origin of the model frame, looking at the origin, spread evenly over the elevation band el_min..el_max along a golden-angle spiral.
    Up = the direction most perpendicular to the x axes of the estimated input cameras (with a single input image, or when these x axes are almost parallel: the mean -y of the input cameras)."""
    c = c2w_in.astype(np.float64)
    x, yd, z = c[:, :3, 0], c[:, :3, 1], c[:, :3, 2]
    w, v = np.linalg.eigh(x.T @ x)
    up = v[:, 0] if len(c) >= 2 and w[1] > 1e-3 * w[2] else -yd.mean(0) / np.linalg.norm(yd.mean(0))
    if (-yd @ up).mean() < 0:
        up = -up
    b = -z[0]
    zh = b - (b @ up) * up
    zh /= np.linalg.norm(zh)
    xh = np.cross(up, zh)
    s0, s1 = math.sin(math.radians(el_min)), math.sin(math.radians(el_max))
    out = []
    for k in range(n):
        el, az = math.asin(s0 + (k + 0.5) / n * (s1 - s0)), k * math.pi * (3.0 - math.sqrt(5.0))
        d = math.cos(el) * (math.sin(az) * xh + math.cos(az) * zh) + math.sin(el) * up
        zc = -d
        xc = np.cross(zc, up)
        xc /= np.linalg.norm(xc)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = xc, np.cross(zc, xc), zc, radius * d
        out.append(m)
    return np.stack(out)


t0, done = time.time(), 0
print(f"EXPORT_START class {class_name} size {SIZE} use_bf16 {config.training.get('use_bf16', False)} amp {config.training.use_amp} {config.training.amp_dtype} "
      f"lowres_px {int(config.training.get('lowres_px', 0))} native {SAVE_NATIVE} gt {SAVE_GT} out {OUT}", flush=True)
if PHOTOS:
    # ---- C. casual photos (weights fine-tuned on real captures) ----
    assert SIZE == 448 and int(config.training.get("lowres_px", 0)) == WORK, "photo mode follows the 256 protocol (training.lowres_px=256, model size 448)"
    assert not SAVE_GT and not SAVE_NATIVE, "photo mode has no ground truth and no native route (that route selects points by the white background)"
    files = sorted(os.path.join(IMAGES, f) for f in os.listdir(IMAGES) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))) if os.path.isdir(IMAGES) \
        else [s for s in IMAGES.split(",") if s]
    name = str(OPT.get("name", os.path.basename(os.path.normpath(IMAGES)) if os.path.isdir(IMAGES) else "object"))
    assert files and name and "/" not in name and "\\" not in name and name not in (".", ".."), f"photo mode: photos {files}, name {name!r}"
    n, m = len(files), int(OPT.get("novel_n", 32))
    loaded = [load_photo(f) for f in files]
    img = torch.stack([x[0] for x in loaded])                                     # [N,3,S,S] model input
    photo = np.stack([x[1] for x in loaded])                                      # [N,256,256,3] uint8, the photos at the working resolution
    t1 = time.time()
    with torch.no_grad(), torch.autocast(enabled=config.training.use_amp, device_type="cuda", dtype=AMP[config.training.amp_dtype]):
        # 1. the camera head estimates the N input cameras and their fields of view (features of the inputs are cached)
        pe = model.forward_pose_only(img.unsqueeze(0).cuda())[0].float().cpu()   # [N,9]: translation 3 + quaternion 4 + field of view 2
        ext, intr = pose_encoding_to_extri_intri(pe[None], (SIZE, SIZE))
        e = torch.eye(4).repeat(n, 1, 1)
        e[:, :3, :] = ext[0].float()
        c2w_in = torch.linalg.inv(e)                                             # model frame, OpenCV convention
        k_in = torch.stack([intr[0, :, 0, 0], intr[0, :, 1, 1], intr[0, :, 0, 2], intr[0, :, 1, 2]], -1).float()   # fx fy cx cy at the model size
        # 2. every input view at its own estimated camera and intrinsics
        outs = query_views(c2w_in.cuda(), k_in.cuda(), QUERY_BATCH)
        t2 = time.time()
        # 3. the object centre and the circle of novel-view cameras around it
        pts_in = np.stack([o[0] for o in outs])
        cc_in = c2w_in.double().numpy()
        p4 = np.moveaxis(pts_in, 1, -1).astype(np.float64)
        p_look = look_point(cc_in, p4)                                       # 2+ photos: meeting point of the optical axes
        try:
            centre, r_obj, pn, pc0, gi = object_centre(p4, cc_in, p_look)
            rule = "support plane + points above it"
        except AssertionError as ex:
            centre, r_obj, pn, pc0, gi = None, None, None, None, {"error": str(ex)[:200]}
            rule = ("meeting point of the optical axes" if n >= 2 else "optical axis at the median depth of the centre of the photo") + " (no plane: " + str(ex)[:80] + ")"
        # one photo: its own image axes give no world up, so the circle stands on the support plane when there is one
        ring, ri = ring_cameras(cc_in, m, p_look if centre is None else centre, up=pn if (n == 1 and pn is not None) else None)
        if r_obj is None:
            dd = np.linalg.norm(p4.reshape(-1, 3) - ri["centre"], axis=1)
            near = dd < 0.5 * ri["dist"]
            r_obj = float(np.percentile(dd[near], 80)) if near.any() else 0.3 * ri["dist"]
        fm = float(k_in[:, :2].mean())
        k_ring = torch.tensor([[fm, fm, SIZE / 2.0, SIZE / 2.0]]).repeat(m, 1)
        tr = time.time()
        # 4. the novel views
        outs += query_views(torch.from_numpy(ring).float().cuda(), k_ring.cuda(), QUERY_BATCH)
        # 5. (optional) the cameras of the user, written to a file of their own (the point cloud does not use them)
        if CAMS:
            zc = np.load(CAMS)
            c_user = torch.from_numpy(np.asarray(zc["c2w"], np.float32))
            assert c_user.ndim == 3 and c_user.shape[1:] == (4, 4), f"recon3d.cameras: c2w must be [M,4,4], got {tuple(c_user.shape)}"
            k_user = torch.from_numpy(np.asarray(zc["K"], np.float32) * (SIZE / WORK)) if "K" in zc.files else k_ring[:1].repeat(len(c_user), 1)
            assert tuple(k_user.shape) == (len(c_user), 4), "recon3d.cameras: K must be [M,4] (fx fy cx cy at 256)"
            outs_user = query_views(c_user.cuda(), k_user.cuda(), QUERY_BATCH)
    t3 = time.time()
    rec = dict(views=np.arange(n + m), ctx=np.arange(n), c2w=np.concatenate([c2w_in.numpy().astype(np.float32), ring.astype(np.float32)]),
               c2w_pred=c2w_in.numpy().astype(np.float32), fov_pred_deg=np.degrees(pe[:, 7:9].numpy()),
               K=np.concatenate([(k_in * (WORK / SIZE)).numpy().astype(np.float32), (k_ring * (WORK / SIZE)).numpy().astype(np.float32)]),
               image=photo.transpose(0, 3, 1, 2), photos=np.array([os.path.basename(f) for f in files]), novel_centre=ri["centre"], obj_radius=np.float64(r_obj),
               novel_up=ri["up"], novel_dist=np.float64(ri["dist"]), novel_elev_deg=np.float64(ri["elev_deg"]), novel_up_rule=np.array(ri["up_rule"]),
               centre_rule=np.array(rule))
    if pn is not None:
        rec.update(plane_n=pn, plane_c0=pc0)
    pts_all = np.stack([o[0] for o in outs])
    save(f"{OUT}/{name}.npz", pts=pts_all, conf=np.stack([o[1] for o in outs]), render=np.stack([o[2] for o in outs]), depth=depth_of(pts_all, rec["c2w"]), **rec)
    if CAMS:
        pu = np.stack([o[0] for o in outs_user])
        cu = c_user.numpy()
        save(f"{OUT}/{name}_cameras.npz", c2w=cu, K=(k_user * (WORK / SIZE)).numpy().astype(np.float32), render=np.stack([o[2] for o in outs_user]),
             depth=depth_of(pu, cu), pts=pu, conf=np.stack([o[1] for o in outs_user]))
        print(f"EXPORT {name}: {len(cu)} cameras of {CAMS} -> {OUT}/{name}_cameras.npz", flush=True)
    done = 1
    print(f"EXPORT {name}: {n} photos + {m} novel views; estimated field of view (deg) {np.round(np.degrees(pe[:, 7].numpy()), 1).tolist()}; centre: {rule}; "
          f"circle distance {ri['dist']:.3f}, elevation {ri['elev_deg']:.1f} deg, object radius {r_obj / ri['dist']:.3f} of the distance; "
          f"time: cameras + {n} input views {t2 - t1:.2f} s, centre and circle {tr - t2:.2f} s, {m} novel views {t3 - tr:.2f} s ({QUERY_BATCH} views per query)", flush=True)
elif IMAGES:
    # ---- B. any images ----
    files = sorted(os.path.join(IMAGES, f) for f in os.listdir(IMAGES) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))) if os.path.isdir(IMAGES) \
        else [s for s in IMAGES.split(",") if s]
    name = str(OPT.get("name", os.path.basename(os.path.normpath(IMAGES)) if os.path.isdir(IMAGES) else "object"))
    assert files and not SAVE_GT, "image mode needs at least 1 image and has no ground truth to save"
    loaded = [load_image(f, int(config.training.get("lowres_px", 0))) for f in files]
    img = torch.stack([x[0] for x in loaded])
    n, m = len(files), int(OPT.get("novel_n", 21))
    ctx = list(range(n))
    # estimate the poses once to get the input cameras, place the novel-view cameras accordingly, then export everything
    with torch.no_grad(), torch.autocast(enabled=config.training.use_amp, device_type="cuda", dtype=AMP[config.training.amp_dtype]):
        ext, _ = pose_encoding_to_extri_intri(model.forward_pose_only(img.unsqueeze(0).cuda()).float(), img.shape[-2:])
    e = np.tile(np.eye(4), (n, 1, 1))
    e[:, :3, :] = ext[0].float().cpu().numpy()
    orbit = orbit_cameras(np.linalg.inv(e), m, float(OPT.get("novel_elev_min", -60.0)), float(OPT.get("novel_elev_max", 75.0)), float(OPT.get("novel_radius", 1.0)))
    extra = {"image": np.stack([x[1] for x in loaded]).transpose(0, 3, 1, 2)} if SAVE_IMAGES else None
    rec = run_object(name, img, ctx, list(range(n + m)), {n + k: torch.from_numpy(orbit[k]) for k in range(m)}, extra)
    done = 1
    print(f"EXPORT {name}: {n} input images + {m} novel views placed by the script; estimated field of view (deg) {np.round(rec['fov_pred_deg'][:, 0], 1).tolist()} {time.time() - t0:.0f}s", flush=True)
else:
    # ---- A. dataset ----
    module, ds_class = config.training.get("val_dataset_name").rsplit(".", 1)
    dataset = importlib.import_module(module).__dict__[ds_class](config, check_view_counts=False)
    assert getattr(dataset, "view_idx_list", None) is not None, "dataset mode needs inference.view_idx_file_path (the view table)"
    missing = [s for s in ONLY if s not in dataset.all_object_list]
    assert not missing, f"objects that are neither in the view table nor in the object list: {missing}"
    for i in range(len(dataset)):
        name = dataset.all_object_list[i]
        if ONLY and name not in ONLY:
            continue
        if MAX_OBJ and done >= MAX_OBJ:
            break
        want = [f"{OUT}/{name}.npz"] + ([f"{OUT}/native/{name}.npz"] if SAVE_NATIVE else []) + ([f"{OUT}/gt/{name}.npz"] if SAVE_GT else [])
        if not OVERWRITE and all(os.path.exists(p) for p in want):
            done += 1
            continue
        b = dataset[i]
        idx = b["index"][:, 0].tolist()
        n = len(dataset.view_idx_list[name]["context"])
        ctx = idx[:n]
        views = sorted(set(idx))
        given = {v: b["c2w"][n + k] for k, v in enumerate(idx[n:])}          # the given query cameras (model frame; the first input image defines the frame)
        extra = None
        if SAVE_IMAGES:
            assert "image_eval" in b and b["image_eval"].shape[-1] == WORK, \
                "the input images at 256 (image, for the colours of build_cloud.py) need inference.eval_resolution=256; or set recon3d.save_images=false"
            extra = {"image": np.rint(b["image_eval"][:n].numpy() * 255.0).clip(0, 255).astype(np.uint8)}
        rec = run_object(name, b["image"][:n], ctx, views, given, extra)
        if SAVE_GT:
            save(f"{OUT}/gt/{name}.npz", **gt_fields(b, name, views, idx, dataset.root_path))
        done += 1
        if done <= 3 or done % 50 == 0 or 0 < len(ONLY) <= 60:
            cg, cp = b["c2w"][:n].numpy().astype(np.float64), rec["c2w_pred"].astype(np.float64)
            rel = lambda c, k: np.linalg.inv(c[0]) @ c[k]  # noqa: E731
            rot = [float(np.degrees(np.arccos(np.clip((np.trace(rel(cg, k)[:3, :3].T @ rel(cp, k)[:3, :3]) - 1) / 2, -1, 1)))) for k in range(1, n)]
            print(f"EXPORT {done} {name} inputs {ctx}, {len(views)} views exported; estimated vs dataset cameras: relative rotation difference from the 2nd input on (deg) {' '.join(f'{x:.2f}' for x in rot)}, "
                  f"largest position difference {float(np.linalg.norm(cp[:, :3, 3] - cg[:, :3, 3], axis=1).max()):.3f}; estimated field of view (deg) {np.round(rec['fov_pred_deg'][:, 0], 1).tolist()} "
                  f"{time.time() - t0:.0f}s", flush=True)
print(f"EXPORT_DONE {done} {time.time() - t0:.0f}s", flush=True)
