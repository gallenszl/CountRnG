"""Shared functions of the 3D reconstruction tools (point cloud / mesh): point selection, cross-view cleaning,
display frame, fusion, PLY output.

Only numpy, scipy and opencv are needed, no model code; everything runs on the CPU. The method is described in the
supplementary material of the paper (3D Reconstruction Details); every rule is documented at its function below.

Data layout (written by export_views.py, read here; one npz per object, views sorted by `views`):
  views   (V,)            view indices
  ctx     (N,)            which of them are input views (indices; the first one defines the model frame)
  pts     (V,3,S,S) f32   predicted point of every pixel (model frame: the camera of the first input view is at
                          (0,0,-1) and looks along +z)
  conf    (V,S,S)   f32   confidence of every pixel (positive, larger = more certain, unbounded)
  render  (V,3,S,S) u8    the image the model renders for this view (white background)
  c2w     (V,4,4)   f32   the camera used to query this view (input views: estimated by the model; others: given)
  image   (N,3,S,S) u8    the input images at S, as the model saw them (the 256 step of the 256 protocol; photos: centre square,
                          LANCZOS to S); used for the colours (build_cloud.py --photo-colour). Absent in exports made with
                          recon3d.save_images=false
The working resolution is S = 256; the native route has a second file of the same layout with S = 448.
Photo exports (export_views.py recon3d.photos=true, model fine-tuned on real captures) also hold
  K       (V,4)     f32   intrinsics fx fy cx cy of every query at S (the field of view is the camera head's estimate, not 40 degrees)
and their model frame differs: the first input camera is at the origin, and the unit is 1.35 x the largest distance from it to the
other input cameras (the convention of the real-data training).
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

FOV = 0.6981317007977318      # field of view of the query cameras (radians, = 40 degrees); fixed in the model code (forward_target_view_without_input in utils/data_utils.py)

# All differences between the two routes in the fusion step (formulas and thresholds are otherwise the same). The entries are
# explained in fuse(); trim = how many length units a mesh vertex may be away from the points before it is removed (build_mesh.py).
ROUTES = {
    "256": dict(k=24, sor=4.0, graze_n=6, color_k=12, raw_normals="gauss", chunk=None, trim=3.0),
    "native": dict(k=48, sor=None, graze_n=12, color_k=24, raw_normals="sum12", chunk=150000, trim=5.25),
}


def hw3(a):
    """[V, 3, H, W] -> [V, H, W, 3]"""
    return np.moveaxis(a, 1, -1)


def safe_name(name):
    """The object name becomes part of output paths: no path separators (nothing may be written outside the output directory)."""
    assert name and "/" not in name and "\\" not in name and name not in (".", ".."), f"invalid object name: {name!r}"
    return name


def quant(c, m, q):
    return np.quantile(c[m], q) if m.any() else np.inf


def dist_to(z):
    """[V,H,W] boolean maps -> chessboard distance (pixels) of every pixel to the nearest True pixel (0 at True pixels; outside the image does not count as True)."""
    return np.stack([cv2.distanceTransform((~z[v]).astype(np.uint8), cv2.DIST_C, 3) for v in range(z.shape[0])]).astype(np.int32)


def load_export(path):
    """Read one export file, check its layout and return a dict (plus ci = positions of the input views in the arrays)."""
    z = np.load(path)
    d = {k: z[k] for k in ("views", "ctx", "pts", "conf", "render", "c2w")}
    d.update({k: z[k] for k in ("K", "image") if k in z.files})     # K: photo exports only; image: unless recon3d.save_images=false (see the header)
    views = [int(v) for v in d["views"]]
    assert views == sorted(set(views)), f"{path}: views must be ascending and unique"
    assert d["pts"].dtype == np.float32 and d["conf"].dtype == np.float32 and d["render"].dtype == np.uint8, path
    d["ci"] = [views.index(int(v)) for v in d["ctx"]]
    return d


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: point selection (which pixels of each view are kept)
# ---------------------------------------------------------------------------------------------------------------------
class Views:
    """Model outputs of all views of one object (working resolution, 256). All attributes are [V, S, S(, 3)].

    l1     |point|_1 > 0.01: the points of background pixels collapse near the origin and are dropped first
    w12    rendered non-white: sum over the three channels of |pixel - 255| > 12 (all pixels with whole=True)
    mconf  confidence > the 3% quantile of the confidence over this view's non-white region, and l1
    zc     depth of the predicted point in this view's camera (used by the cross-view cleaning)

    K      optional [V,4] intrinsics fx fy cx cy at S of every view (photo exports). None: every view has the fixed field of
           view fov with the principal point at the centre (the GSO renders and the queries of the base model).
    whole  whole scene (photos: real backgrounds, nothing is rendered white): every pixel counts as "object", so the
           confidence quantile is taken over the whole view and the per-view rule keeps the confident pixels without trimming.
    """

    def __init__(self, pts, conf, render, c2w, fov=FOV, K=None, whole=False):
        assert pts.ndim == 4 and pts.shape[1] == 3 and pts.shape[-1] == pts.shape[-2], pts.shape
        self.n, self.size = pts.shape[0], pts.shape[-1]
        self.pts = hw3(pts).astype(np.float64)
        self.conf = conf.astype(np.float64)
        self.ren = hw3(render).astype(np.float64)
        self.c2w = c2w.astype(np.float64)
        self.w2c = np.linalg.inv(self.c2w)
        self.focal, self.c0 = (self.size / 2) / math.tan(fov / 2), self.size / 2
        self.K = None if K is None else np.asarray(K).astype(np.float64)
        assert self.K is None or self.K.shape == (self.n, 4), "K must be [V, 4] (fx, fy, cx, cy at the working resolution)"
        self.whole = bool(whole)
        # The next three quantities must be computed from the original float32 / uint8 arrays: after a conversion to float64,
        # pixels that sit exactly on a threshold would end up on the other side of the quantile
        self.l1 = np.abs(hw3(pts)).sum(-1) > 1e-2
        if self.whole:
            self.w12 = np.ones((self.n, self.size, self.size), bool)
        else:
            self.w12 = np.abs(hw3(render).astype(np.int64) - 255).sum(-1) > 12
        self.mconf = np.stack([(conf[v] > quant(conf[v], self.w12[v], 0.03)) & self.l1[v] for v in range(self.n)])
        r, t = self.w2c[:, :3, :3], self.w2c[:, :3, 3]
        self.zc = np.einsum("vij,vhwj->vhwi", r, self.pts)[..., 2] + t[:, None, None, 2]

    def lookup(self, x, u, mask):
        """Project points x [n,3] into view u: returns (inside the image and inside mask[u], row, column, depth in the camera of view u).
        Pinhole projection with the pixel convention of the data loader (column = f * x / z + S/2, rounded to the nearest pixel;
        with K: column = fx * x / z + cx, row = fy * y / z + cy)."""
        xc = x @ self.w2c[u, :3, :3].T + self.w2c[u, :3, 3]
        z = xc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        if self.K is None:
            cx, cy = self.focal * xc[:, 0] / zs + self.c0, self.focal * xc[:, 1] / zs + self.c0
        else:
            fx, fy, px, py = self.K[u]
            cx, cy = fx * xc[:, 0] / zs + px, fy * xc[:, 1] / zs + py
        j, i = np.rint(cx).astype(np.int64), np.rint(cy).astype(np.int64)
        ok = (z > 0) & (i >= 0) & (i < self.size) & (j >= 0) & (j < self.size)
        i, j = np.clip(i, 0, self.size - 1), np.clip(j, 0, self.size - 1)
        ok &= mask[u][i, j]
        return ok, i, j, z

    def keep_per_view(self):
        """Selection rule that only looks at the view's own output ("drop white, trim 1 pixel"):
          1. keep pixels with mconf that are rendered non-white (pixels the model paints white are never used);
          2. trim 2 pixels off the outer silhouette: at least 3 pixels away from "background or the white ring next to it".
             Background = not mconf and rendered white; white ring = rendered white with mconf true and at most 2 pixels
             from the background;
          3. trim 1 pixel around white spots inside the object: at least 2 pixels away from any rendered-white pixel.
        With whole=True (photos): the confident pixels (mconf), nothing trimmed."""
        if self.whole:
            return self.mconf.copy()
        bg = ~self.mconf & ~self.w12
        halo = ~self.w12 & self.mconf & (dist_to(bg) <= 2)
        keep = self.mconf & self.w12 & (dist_to(bg | halo) >= 3)
        return keep & (dist_to(~self.w12) >= 2)

    def clean_cross_view(self, base, wit, exclude=(), tol=0.001, protect=()):
        """Cross-view cleaning, following clean_pointcloud of DUSt3R (dust3r/cloud_opt/base_opt.py; also used by MASt3R):
        for every pair of views (i, j), the points kept in i are projected into j; a point that is closer to camera j than
        the surface j sees at that pixel (depth < (1 - tol) * depth of j) and has a lower confidence than that pixel of j
        is removed. Pairs are updated in place, in the same order as the original implementation.
        One change with respect to the original: the depth of j is only taken at the "witness" pixels wit of j (we use
        mconf and rendered non-white), because the points of this model's background pixels collapse near the origin,
        whereas the output of DUSt3R has no background.
        Views in exclude are not used at all (they keep no points and are not witnesses).
        protect (optional, the rows of the input views; build_cloud.py passes them by default): a view that is not protected (a novel view) does not
        judge the points of a protected view. Everything else is unchanged (input views still clean each other, every view
        still cleans the novel views, same order, same in-place updates), so the kept input pixels are exactly those of this
        cleaning run on the input views alone. Reason: with many novel views, their point maps misplace or miss thin
        structures and "see through" them, which deleted input-view points of thin parts."""
        use = np.ones(self.n, bool)
        use[list(exclude)] = False
        prot = np.zeros(self.n, bool)
        prot[list(protect)] = True
        base = base & use[:, None, None]
        res = self.conf.copy()
        bad_all = np.zeros_like(base)
        views = [v for v in range(self.n) if use[v]]
        for i in views:
            if not base[i].any():
                continue
            idx = np.flatnonzero(base[i])
            x = self.pts[i].reshape(-1, 3)[idx]
            ri, bi = res[i].reshape(-1), bad_all[i].reshape(-1)
            for j in views:
                if j == i:
                    continue
                if prot[i] and not prot[j]:
                    continue
                ok, iu, ju, z = self.lookup(x, j, wit)
                bad = ok & (z < (1 - tol) * self.zc[j][iu, ju]) & (ri[idx] < res[j][iu, ju])
                if bad.any():
                    ri[idx[bad]] = np.minimum(ri[idx[bad]], 0.0)
                    bi[idx[bad]] = True
        return base & ~bad_all

    def keep_clean(self, exclude=(), protect=()):
        """Final per-pixel keep map [V,S,S]: the per-view rule plus the cross-view cleaning."""
        return self.clean_cross_view(self.keep_per_view(), self.mconf & self.w12, exclude, protect=protect)


# ---------------------------------------------------------------------------------------------------------------------
# How the novel views add to the input views (rules nd and v), and the input images' colours; developed for the photos, the
# defaults of build_cloud.py for GSO objects and photos alike
# ---------------------------------------------------------------------------------------------------------------------
def merge_novel_sparse(V, keep, inputs, share=0.5, radius=3.0, nthreads=4):
    """Rule nd: every kept pixel of the input views stays; a kept pixel of a novel view is added only where the input
    views are sparse, i.e. fewer than share x pi x radius^2 input points lie within radius x sp of its point (sp = the input
    views' pixel footprint: median distance between neighbouring kept input points, from 20000 of them drawn with seed 0).
    share 0.5 = rule nd05. keep [V,S,S] = the keep map after the cross-view cleaning; inputs = rows of the input views.
    Returns (keep map, sp)."""
    keep_in = np.zeros_like(keep)
    keep_in[inputs] = keep[inputs]
    p_in = V.pts[keep_in]
    rng = np.random.default_rng(0)
    sub = p_in[rng.choice(len(p_in), min(len(p_in), 20000), replace=False)]
    tree = cKDTree(p_in)
    sp = float(np.median(tree.query(sub, k=2)[0][:, 1]))
    n_grid = math.pi * radius ** 2
    acc = keep_in.copy()
    for j in (v for v in range(V.n) if v not in inputs):
        idx = np.flatnonzero(keep[j])
        if not idx.size:
            continue
        x = V.pts[j].reshape(-1, 3)[idx]
        ok = np.asarray(tree.query_ball_point(x, radius * sp, workers=nthreads, return_length=True)) < share * n_grid
        acc[j].reshape(-1)[idx[ok]] = True
    return acc, sp


def drop_seen_through(V, keep_m, keep, inputs, need=2, ratio=0.95):
    """Rule v: a novel-view pixel of keep_m is dropped when at least `need` other views see past it: projected into
    view i it lands on a pixel kept in keep[i] (the keep map after the cleaning) and is closer to camera i than ratio x the depth
    view i predicts there. Only views with kept pixels are asked. need 2 = rule v2."""
    out = keep_m.copy()
    act = [v for v in range(V.n) if keep[v].any()]
    for j in (v for v in range(V.n) if v not in inputs):
        idx = np.flatnonzero(keep_m[j])
        if not idx.size:
            continue
        x = V.pts[j].reshape(-1, 3)[idx]
        cnt = np.zeros(len(idx), np.int32)
        for i in act:
            if i != j:
                ok, iu, ju, zz = V.lookup(x, i, keep)
                cnt += ok & (zz < ratio * np.maximum(V.zc[i][iu, ju], 1e-12))
        out[j].reshape(-1)[idx[cnt >= need]] = False
    return out


def photo_colours(V, photo, inputs, affine=True):
    """Colours from the input images ("photos"; for GSO objects the input renderings) instead of the model's renders. The input
    views are queried at the model's own estimate of their cameras (photos: and of their intrinsics), so pixel (i, j) of an input
    image shows the point of pixel (i, j): the input views take the image's pixels. With affine=True the novel views (which have no photo) are brought to the photos' colours by one 3 x 4
    affine colour map, fitted by least squares on the input views where the render and the photo show the same pixels.
    Changes V.ren in place (geometry untouched). photo [N,3,S,S] uint8 in the order of inputs. Returns the 3 x 4 map or None."""
    ph = photo.astype(np.float64)
    rn = V.ren[inputs].copy()
    V.ren[inputs] = np.moveaxis(ph, 1, -1)
    if not affine:
        return None
    s = V.size
    x = np.concatenate([rn.reshape(-1, 3), np.ones((len(inputs) * s * s, 1))], 1)
    y = ph.transpose(0, 2, 3, 1).reshape(-1, 3)
    m = np.linalg.lstsq(x, y, rcond=None)[0]
    nov = [v for v in range(V.n) if v not in inputs]
    nv = V.ren[nov].reshape(-1, 3)
    V.ren[nov] = np.clip(np.concatenate([nv, np.ones((len(nv), 1))], 1) @ m, 0, 255).reshape(V.ren[nov].shape)
    return m


def native_keep(keep_work, pts_n, conf_n, ren_n, exclude=()):
    """Point selection of the native route: the 256 keep map is upsampled (nearest) to the native resolution and intersected
    with the same three rules evaluated at the native resolution (rendered non-white, confidence > 3% quantile over this
    view's non-white region, |point|_1 > 0.01), then eroded 3x3 (trims 1 native pixel).
    pts_n [V,S,S,3] float64, conf_n [V,S,S] float32, ren_n [V,S,S,3] uint8. Views with fewer than 50 non-white pixels are skipped."""
    size = conf_n.shape[-1]
    keep = np.zeros(conf_n.shape, bool)
    for v in range(conf_n.shape[0]):
        if v in exclude:
            continue
        w12 = np.abs(ren_n[v].astype(np.int64) - 255).sum(-1) > 12
        if w12.sum() < 50:
            continue
        up = cv2.resize(np.asarray(keep_work[v]).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
        mk = up & w12 & (conf_n[v] > np.quantile(conf_n[v][w12], 0.03)) & (np.abs(pts_n[v]).sum(-1) > 1e-2)
        keep[v] = cv2.erode(mk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return keep


# ---------------------------------------------------------------------------------------------------------------------
# Display frame and length unit
# ---------------------------------------------------------------------------------------------------------------------
def frame_axes(c2w, i0):
    """The three axes of the display frame (rows: x, y = up, z). Up = the direction most perpendicular to the x axes of all
    cameras (the vertical of the world when the cameras have no roll), with the sign of the mean -y of the cameras;
    z = the horizontal direction towards camera i0 (the first input view). c2w [V,4,4] float64."""
    x, yd, z = c2w[:, :3, 0], c2w[:, :3, 1], c2w[:, :3, 2]
    w, v = np.linalg.eigh(x.T @ x)
    up = v[:, 0]
    if (-yd @ up).mean() < 0:
        up = -up
    b = -z[i0]
    zh = b - (b @ up) * up
    zh /= np.linalg.norm(zh)
    return np.stack([np.cross(up, zh), up, zh])


class Frame:
    """Display frame: Y = (X - ctr) @ rot.T / diag. X are points in the model frame; in Y the diagonal of the object's bounding box is about 1 and y points up."""

    def __init__(self, ctr, rot, diag, src):
        self.ctr, self.rot, self.diag, self.src = np.asarray(ctr, np.float64), np.asarray(rot, np.float64), float(diag), src

    def __call__(self, x):
        return (np.asarray(x, np.float64) - self.ctr) @ self.rot.T / self.diag

    def back(self, y):
        """display frame -> model frame"""
        return (np.asarray(y, np.float64) * self.diag) @ self.rot + self.ctr


def frame_from_gt(gt_pts, gt_depth, c2w_gt, i0):
    """Display frame from the ground truth (as in the figures of the paper): origin = centre of the bounding box of the ground-truth points, scale = its diagonal, axes = frame_axes of the ground-truth cameras."""
    g = hw3(gt_pts)[gt_depth > 0].astype(np.float64)
    return Frame((g.max(0) + g.min(0)) / 2, frame_axes(c2w_gt.astype(np.float64), i0), float(np.linalg.norm(g.max(0) - g.min(0))), "gt")


def frame_from_pred(p, c2w, i0):
    """Display frame without ground truth: origin / scale = bounding box of the selected predicted points (0.5%-99.5% quantiles
    per axis, so that a few floaters do not inflate the box), axes = frame_axes of the cameras used for the queries
    (the cameras of the input views are the model's own estimates)."""
    lo, hi = np.percentile(p, 0.5, 0), np.percentile(p, 99.5, 0)
    return Frame((hi + lo) / 2, frame_axes(c2w.astype(np.float64), i0), float(np.linalg.norm(hi - lo)), "pred")


def unit_from_cloud(y):
    """Length unit (256 route): median distance to the nearest neighbour over the first 20000 points of the merged cloud. y are points in the display frame."""
    return float(np.median(cKDTree(y).query(y[:20000], k=2)[0][:, 1]))


def unit_from_gt(frame, gt_pts, gt_depth, gt_alpha):
    """Length unit nn_gt used for the figures of the paper on the 256 route: unit_from_cloud of the ground-truth points
    (ground-truth depth > 0 and alpha of the source image, resized to 256, >= 0.99).
    gt_alpha [V,S,S] uint8 = alpha channel of the 512 source image resized to 256 with LANCZOS."""
    ga = (gt_depth > 0) & (gt_alpha.astype(np.float64) / 255.0 >= 0.99)
    return unit_from_cloud(frame(hw3(gt_pts)[ga].astype(np.float64)))


def pixel_footprint(frame, pts, keep):
    """Pixel footprint: median distance (display frame) between the points of two horizontally adjacent pixels that are both kept.
    Length unit of the native route; needs no ground truth. pts [V,S,S,3] float64, keep [V,S,S]."""
    a = keep[:, :, :-1] & keep[:, :, 1:]
    return float(np.median(np.linalg.norm(frame(pts[:, :, :-1][a]) - frame(pts[:, :, 1:][a]), axis=1)))


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: fusion
# ---------------------------------------------------------------------------------------------------------------------
def _knn(p, k, nt):
    d, i = cKDTree(p).query(p, k=k + 1, workers=nt)
    return d[:, 1:], i[:, 1:]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _chunks(n, ch):
    return [slice(0, n)] if not ch else [slice(s, s + ch) for s in range(0, n, ch)]


def _normals(p, idx, cam, ch):
    """Normal of every point = smallest principal direction of its k nearest neighbours, flipped towards the camera that saw the point."""
    if not ch:
        x = p[idx] - p[idx].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", x, x))
        n = v[:, :, 0]
    else:
        n = np.empty_like(p)
        for s in range(0, len(p), ch):
            x = p[idx[s:s + ch]]
            x = x - x.mean(1, keepdims=True)
            w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", x, x))
            n[s:s + ch] = v[:, :, 0]
    flip = ((cam - p) * n).sum(1) < 0
    n[flip] *= -1
    return n


def _smooth_normals(nrm, idx, dd, ch):
    """Gaussian-weighted mean of the neighbours' normals (same-side neighbours only); used for display and for the Poisson reconstruction."""
    out = np.empty(nrm.shape, np.float64)
    for sl in _chunks(len(nrm), ch):
        nj = nrm[idx[sl]]
        w = np.exp(-(dd[sl] ** 2) / (np.median(dd[sl], 1, keepdims=True) * 1.5) ** 2) * (np.einsum("nkj,nj->nk", nj, nrm[sl]) > 0.0)
        s = nrm[sl] + (w[..., None] * nj).sum(1)
        out[sl] = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)
    return out


def fuse(y, c, cam, nn, route="256", nthreads=4):
    """Fuse the points selected in all views into a single surface layer. Only the model's own outputs are used (points,
    colours, the position of the camera that saw each point).

    y [n,3] points in the display frame; c [n,3] colours 0-255 (float64); cam [n,3] position of the camera that saw each point
    (display frame); nn length unit (only used for the radius of the colour fusion). route selects a parameter set of ROUTES:
      k            number of neighbours. Native points are denser, so 48 there covers about the same radius as 24 at 256
      sor          floater removal: points whose distance to the 8th neighbour is > sor x the median over all points are
                   removed; None = skipped (the native route has no such step)
      graze_n      for grazing points: how many frontally seen points of the same orientation must be nearby
      color_k      number of nearest points used for the colour fusion
      raw_normals  how the normals of the unfused points are smoothed (only affects the display of P_raw, not the fusion)
      chunk        chunk size (saves memory; does not change the result)
    Steps:
      1. Remove floaters (see sor).
      2. Remove inconsistent / grazing points: fewer than 30% of the k neighbours have a normal of the same orientation
         (cosine > 0.4); or the point itself was seen at a grazing angle (normal . view direction < 0.12) while at least
         graze_n points of the same orientation nearby were seen frontally (normal . view direction > 0.35).
      3. Position fusion (2 passes): every point moves only along its own normal, onto the weighted mean plane of the
         same-orientation points around it; weight = Gaussian of the distance x (0.15 + normal . view direction), so
         frontally seen points dominate. Points move along the normal only, so texture does not shift in the tangent plane.
         This flattens the slightly offset surfaces predicted from different views into one layer.
      4. Colour fusion: the colour of every point becomes the weighted mean over the points within 0.8 x nn that have the
         same orientation (cosine > 0.6); weight = Gaussian of the distance x (0.05 + normal . view direction)^2.
    Returns (out, stats): out = P_raw C_raw N_raw (the selected points as they are) and P_fus C_fus N_fus (after fusion; the
    final point cloud)."""
    r = ROUTES[route]
    k, ch = r["k"], r["chunk"]
    out, st = {}, {"n_raw": int(len(y))}
    dd, idx = _knn(y, k, nthreads)
    na = _normals(y, idx, cam, ch)
    if r["raw_normals"] == "gauss":
        n_raw = _smooth_normals(na, idx, dd, ch)
    else:
        n_raw = np.empty_like(na)
        for sl in _chunks(len(y), ch):
            n_raw[sl] = _unit(na[sl] + na[idx[sl, :12]].sum(1))
    out["P_raw"], out["C_raw"], out["N_raw"] = y.astype(np.float32), c.astype(np.uint8), n_raw.astype(np.float32)
    # 1. remove floaters
    if r["sor"] is not None:
        d8 = dd[:, 7]
        keep = d8 <= r["sor"] * np.median(d8)
        y, c, cam = y[keep], c[keep], cam[keep]
        dd, idx = _knn(y, k, nthreads)
        na = _normals(y, idx, cam, ch)
        st.update(n_after_floaters=int(len(y)), pct_floaters=float(100 * (1 - keep.mean())))
    # 2. remove inconsistent / grazing points
    fr = np.clip((_unit(cam - y) * na).sum(1), 0, 1)          # normal . view direction when the point was seen (1 = frontal, 0 = grazing)
    bad = np.zeros(len(y), bool)
    for sl in _chunks(len(y), ch):
        ag = np.einsum("nkj,nj->nk", na[idx[sl]], na[sl]) > 0.4
        bad[sl] = (ag.mean(1) < 0.3) | ((fr[sl] < 0.12) & ((ag & (fr[idx[sl]] > 0.35)).sum(1) >= r["graze_n"]))
    y3, c3, cam3 = y[~bad], c[~bad], cam[~bad]
    dd, idx = _knn(y3, k, nthreads)
    n3 = _normals(y3, idx, cam3, ch)
    y30 = y3.copy()
    # 3. position fusion
    for _ in range(2):
        fr = np.clip((_unit(cam3 - y3) * n3).sum(1), 0, 1)
        ctr = np.empty_like(y3)
        for sl in _chunks(len(y3), ch):
            qj = y3[idx[sl]]
            dj = np.linalg.norm(qj - y3[sl, None], axis=2)
            w = np.exp(-(dj ** 2) / (np.median(dj, 1, keepdims=True) * 1.5) ** 2) * (np.einsum("nkj,nj->nk", n3[idx[sl]], n3[sl]) > 0.4) * (0.15 + fr[idx[sl]]) + 1e-12
            ctr[sl] = ((w[..., None] * qj).sum(1) + (0.15 + fr[sl])[:, None] * y3[sl]) / (w.sum(1, keepdims=True) + (0.15 + fr[sl])[:, None])
        y3 = y3 - ((y3 - ctr) * n3).sum(1, keepdims=True) * n3
        dd, idx = _knn(y3, k, nthreads)
        n3 = _normals(y3, idx, cam3, ch)
    # 4. colour fusion
    fr = np.clip((_unit(cam3 - y3) * n3).sum(1), 0, 1)
    n3s = _smooth_normals(n3, idx, dd, ch)
    c3s = np.empty_like(c3)
    ck = r["color_k"]
    for sl in _chunks(len(y3), ch):
        dj, ij = dd[sl, :ck], idx[sl, :ck]
        w = np.exp(-(dj ** 2) / (0.8 * nn) ** 2) * (np.einsum("nkj,nj->nk", n3s[ij], n3s[sl]) > 0.6) * (0.05 + fr[ij]) ** 2
        ws = ((0.05 + fr[sl]) ** 2)[:, None]
        c3s[sl] = (ws * c3[sl] + (w[..., None] * c3[ij]).sum(1)) / (ws + w.sum(1, keepdims=True))
    out["P_fus"], out["C_fus"], out["N_fus"] = y3.astype(np.float32), np.clip(np.rint(c3s), 0, 255).astype(np.uint8), n3s.astype(np.float32)
    mv = np.linalg.norm(y3 - y30, axis=1)
    st.update(pct_inconsistent=float(100 * bad.mean()), n_fus=int(len(y3)), move_median=float(np.median(mv)), move_p95=float(np.percentile(mv, 95)),
              color_change=float(np.abs(c3s - c3).mean()))
    return out, st


# ---------------------------------------------------------------------------------------------------------------------
# PLY (binary little-endian; point clouds carry normals and colours, meshes carry vertex colours)
# ---------------------------------------------------------------------------------------------------------------------
def write_ply_points(path, p, c, n=None):
    cols = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")] if n is not None else []) \
        + [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    a = np.empty(len(p), dtype=cols)
    for j, key in enumerate("xyz"):
        a[key] = p[:, j]
    if n is not None:
        for j, key in enumerate(("nx", "ny", "nz")):
            a[key] = n[:, j]
    for j, key in enumerate(("red", "green", "blue")):
        a[key] = c[:, j]
    names = {"<f4": "float", "u1": "uchar"}
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(p)}\n" + "".join(f"property {names[t]} {k}\n" for k, t in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(a.tobytes())


def write_ply_mesh(path, v, f, vc):
    a = np.empty(len(v), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for j, key in enumerate("xyz"):
        a[key] = v[:, j]
    for j, key in enumerate(("red", "green", "blue")):
        a[key] = vc[:, j]
    b = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    b["n"] = 3
    b["i"] = f
    head = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(v)}\n"
            + "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
            + f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(a.tobytes())
        fh.write(b.tobytes())
