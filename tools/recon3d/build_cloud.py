"""Steps 2 and 3 (CPU): export files -> point selection -> fusion -> final point cloud.

Reads the output of export_views.py and writes, for every object, <out>/<object>/:
  pcx.npz     P_raw C_raw N_raw (the selected points / colours / normals as they are), P_fus C_fus N_fus (after fusion =
              the final point cloud), nn (length unit), route, frame_ctr / frame_rot / frame_diag / frame_src (definition
              of the display frame, see below), views, ctx; with --frame gt also gt_rmax (distance of the farthest
              ground-truth point from the origin of the display frame; the camera of the paper's figures uses it)
  stats.json  how many points every step kept / removed
  cloud.ply   (with --ply) the final point cloud with normals and colours
All points are stored in the "display frame": Y = (X - frame_ctr) @ frame_rot.T / frame_diag, where X is a point in the
model frame; the diagonal of the object's bounding box is about 1 and y points up.
Back to the model frame: X = (Y * frame_diag) @ frame_rot + frame_ctr.

--route 256     points are selected and fused at 256 (the route of the comparison figures of the paper)
--route native  the 256 keep map is upsampled to 448 and the points come from the network's native 448 output (denser);
                export with recon3d.save_native=true first
--frame pred    no ground truth: display frame from the bounding box of the predicted points and the query cameras,
                length unit from the predicted points (default)
--frame gt      as in the figures of the paper: display frame from the ground-truth points and cameras; on the 256 route
                the length unit is the spacing of the ground-truth points. Export with recon3d.save_gt=true first
--input-only    use only the points of the input views (no novel-view points; cross-view cleaning among input views only)

Point selection and colours follow one recipe for GSO objects and for photos (the defaults below; the per-view rule and the
cross-view cleaning are described in recon_lib.py, Views.keep_per_view and Views.clean_cross_view):
--protect-inputs     (default) in the cross-view cleaning, novel views do not judge the input views' points;
                     --no-protect-inputs: they do
--merge-sparse S     all kept input-view pixels stay; a novel-view pixel is added only where fewer than S x pi x 3^2 input
                     points lie within 3 input-pixel footprints (default S = 0.5: rule nd05; 0 = off, every kept novel-view
                     pixel is added)
--seen-through N     drop a novel-view pixel that at least N other views see past by 5% of the depth (default N = 2: rule v2;
                     0 = off)
--photo-colour M     render: colours from the model's renders; photo: the input-view points take the pixels of the input
                     images (export field image); affine (default on the 256 route): photo, and the novel views' renders
                     mapped to the input images' colours by one 3 x 4 affine map fitted on the input views. The native route
                     takes its colours from the 448 renders (render)
--whole              photos only (exports of export_views.py recon3d.photos=true, whose per-view intrinsics K are used
                     automatically): whole scene, no white background to remove, every confident pixel is a candidate
The paper's in-the-wild results used this recipe with --whole. The figures of the paper's GSO comparison used none of the
four rules: --no-protect-inputs --merge-sparse 0 --seen-through 0 --photo-colour render (run_gso_samples.sh passes these).

Example: python tools/recon3d/build_cloud.py --export $OUT/export --out $OUT/obj --route 256 --threads 8 BIRD_RATTLE
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_lib as L  # noqa: E402


def process(name, a):
    t0 = time.time()
    ex = L.load_export(f"{a.export}/{name}.npz")
    views, ci = ex["views"], ex["ci"]
    V = L.Views(ex["pts"], ex["conf"], ex["render"], ex["c2w"], K=ex.get("K"), whole=a.whole)
    excl = tuple(v for v in range(V.n) if v not in ci) if a.input_only else ()
    keep = V.keep_clean(excl, protect=ci if a.protect_inputs else ())   # step 2: per-pixel keep map at 256
    photo_info = {}
    if a.merge_sparse > 0:                                    # photos: the novel views only fill where the input views are sparse
        keep_c = keep
        keep, photo_info["input_footprint_model_frame"] = L.merge_novel_sparse(V, keep_c, ci, share=a.merge_sparse, nthreads=a.threads)
        if a.seen_through > 0:
            keep = L.drop_seen_through(V, keep, keep_c, ci, need=a.seen_through)
        photo_info.update(n_novel_after_cleaning=int(keep_c.sum() - keep_c[ci].sum()), n_novel_kept=int(keep.sum() - keep[ci].sum()))
    elif a.seen_through > 0:
        keep = L.drop_seen_through(V, keep, keep, ci, need=a.seen_through)
    if a.photo_colour != "render":                            # colours from the input images (geometry unchanged)
        assert "image" in ex, (f"{name}: --photo-colour {a.photo_colour} (the default) needs the input images in the export (field image, "
                               "written by export_views.py unless recon3d.save_images=false); export again, or pass --photo-colour render")
        m = L.photo_colours(V, ex["image"], ci, affine=a.photo_colour == "affine")
        if m is not None:
            photo_info["colour_map"] = m.tolist()
    assert keep.sum() > 1000, f"{name}: only {int(keep.sum())} pixels left after point selection; check the export and the input images"
    if a.frame == "gt":
        g = np.load(f"{a.export}/gt/{name}.npz")
        assert [int(v) for v in g["views"]] == [int(v) for v in views], name
        frame = L.frame_from_gt(g["gt_pts"], g["gt_depth"], g["c2w_gt"], ci[0])
        # distance of the farthest ground-truth point from the origin of the display frame (camera distance of the paper's figures)
        gt_rmax = float(np.linalg.norm(frame(L.hw3(g["gt_pts"])[g["gt_depth"] > 0].astype(np.float64)), axis=1).max())
    else:
        frame = L.frame_from_pred(V.pts[keep], ex["c2w"], ci[0])
    extra = {"gt_rmax": np.float64(gt_rmax)} if a.frame == "gt" else {}
    cams = frame(V.c2w[:, :3, 3])                             # camera position of every view (input views: estimated by the model)
    info = {"n_keep_256": int(keep.sum()), **photo_info}
    if a.frame == "gt":
        info["gt_rmax"] = gt_rmax
    if a.route == "256":
        p, c, vid = V.pts[keep], np.clip(np.rint(V.ren[keep]), 0, 255).astype(np.float64), np.nonzero(keep)[0]
        y = frame(p)
        info["unit_cloud_pred"] = L.unit_from_cloud(y)
        info["footprint_256"] = L.pixel_footprint(frame, V.pts, keep)
        if a.frame == "gt":
            nn = info["unit_gt"] = L.unit_from_gt(frame, g["gt_pts"], g["gt_depth"], g["gt_alpha"])
        else:
            nn = info["unit_cloud_pred"]
    else:
        z = np.load(f"{a.export}/native/{name}.npz")
        assert [int(v) for v in z["views"]] == [int(v) for v in views] and [int(v) for v in z["ctx"]] == [int(v) for v in ex["ctx"]], name
        pts_n, conf_n, ren_n = L.hw3(z["pts"]).astype(np.float64), z["conf"], L.hw3(z["render"])
        keep_n = L.native_keep(keep, pts_n, conf_n, ren_n, excl)
        nn = info["footprint_native"] = L.pixel_footprint(frame, pts_n, keep_n)
        info["n_keep_native"], info["native_size"] = int(keep_n.sum()), int(conf_n.shape[-1])
        y, c, vid = frame(pts_n[keep_n]), ren_n[keep_n].astype(np.float64), np.nonzero(keep_n)[0]
    assert len(y) > 1000 and np.isfinite(nn) and nn > 0, f"{name}: {len(y)} points and length unit {nn} look wrong"
    out, st = L.fuse(y, c, cams[vid], nn, a.route, a.threads)  # step 3
    recipe = dict(whole=bool(a.whole), protect_inputs=bool(a.protect_inputs), merge_sparse=a.merge_sparse, seen_through=a.seen_through, photo_colour=a.photo_colour)
    st.update(info, recipe=recipe, n_from_input_views=int(np.isin(vid, ci).sum()), nn=nn, route=a.route, frame=a.frame, input_only=bool(a.input_only),
              views=[int(v) for v in views], ctx=[int(v) for v in ex["ctx"]], seconds=round(time.time() - t0, 1))
    od = f"{a.out}/{name}"
    os.makedirs(od, exist_ok=True)
    np.savez(f"{od}/pcx.npz", **out, nn=np.float64(nn), route=np.array(a.route), frame_ctr=frame.ctr, frame_rot=frame.rot, frame_diag=np.float64(frame.diag),
             frame_src=np.array(frame.src), views=views, ctx=ex["ctx"], **extra)
    json.dump(st, open(f"{od}/stats.json", "w"), indent=1)
    if a.ply:
        L.write_ply_points(f"{od}/cloud.ply", out["P_fus"], out["C_fus"], out["N_fus"])
    flo = f"floaters removed {st['pct_floaters']:.2f}% -> " if "pct_floaters" in st else ""
    print(f"CLOUD {name} route {a.route} frame {a.frame}: {V.n} views ({len(ci)} input); selected {st['n_raw']} points ({st['n_from_input_views']} from input views) -> {flo}"
          f"inconsistent / grazing removed {st['pct_inconsistent']:.2f}% -> kept {st['n_fus']}; length unit {nn:.6f}; median displacement of the position fusion {st['move_median'] / nn:.3f} units; "
          f"mean colour change {st['color_change']:.2f}/255; {st['seconds']} s", flush=True)
    extra = " ".join(f"{k} {v:.6f}" for k, v in info.items() if isinstance(v, float))
    print(f"CLOUD_UNITS {name} {extra}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="output directory of export_views.py (recon3d.out_dir)")
    ap.add_argument("--out", required=True, help="output directory; one sub-directory per object")
    ap.add_argument("--route", choices=("256", "native"), default="256")
    ap.add_argument("--frame", choices=("pred", "gt"), default="pred")
    ap.add_argument("--input-only", action="store_true")
    ap.add_argument("--whole", action="store_true", help="whole scene (photos): every confident pixel is a candidate, nothing is removed as white background")
    ap.add_argument("--protect-inputs", dest="protect_inputs", action="store_true", default=True,
                    help="cross-view cleaning: novel views do not judge the input views' points (default)")
    ap.add_argument("--no-protect-inputs", dest="protect_inputs", action="store_false", help="cross-view cleaning: every view judges every other view")
    ap.add_argument("--merge-sparse", type=float, default=0.5, help="novel-view pixels only where the input views are sparse (default 0.5 = rule nd05; 0 = off)")
    ap.add_argument("--seen-through", type=int, default=2, help="drop novel-view pixels that this many other views see past (default 2 = rule v2; 0 = off)")
    ap.add_argument("--photo-colour", choices=("render", "photo", "affine"), default=None,
                    help="colours of the points (see the header); default affine on the 256 route, render on the native route")
    ap.add_argument("--threads", type=int, default=4, help="threads of the nearest-neighbour search")
    ap.add_argument("--ply", action="store_true", help="also write cloud.ply")
    ap.add_argument("--list", help="file with object names (first column of every line); alternative to giving the names directly")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    assert not (a.whole and a.route == "native"), "--whole is for the 256 route (the native route selects points by the white background)"
    if a.photo_colour is None:
        a.photo_colour = "affine" if a.route == "256" else "render"
    assert a.route == "256" or a.photo_colour == "render", "--photo-colour photo / affine is for the 256 route (the native route takes its colours from the 448 renders)"
    names = list(a.names)
    if a.list:
        names += [x.split()[0] for x in open(a.list).read().splitlines() if x.strip()]
    assert names, "no object names given"
    for name in names:
        process(L.safe_name(name), a)
    print(f"CLOUD_DONE {len(names)}", flush=True)


if __name__ == "__main__":
    main()
