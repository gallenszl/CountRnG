"""Step 4 (CPU, needs open3d): final point cloud -> mesh.

Reads P_fus / N_fus / C_fus from <dir>/<object>/pcx.npz and writes <dir>/<object>/mesh_fus<depth>.npz (V vertices float32,
F triangles int32, VC vertex colours uint8; same display frame as pcx.npz); --ply also writes mesh.ply.
Method:
  1. Poisson surface reconstruction (open3d create_from_point_cloud_poisson, depth 9 by default, scale=1.1,
     linear_fit=False), from our points and normals only;
  2. remove the mesh vertices farther than trim x nn from our points (and the triangles that use them). Poisson closes
     the regions without points (holes that no view has seen); that part is not an output of the model and is not kept.
     The default trim follows the route stored in pcx.npz: 3.0 for the 256 route, 5.25 for the native route;
  3. vertex colour = colours of the 4 nearest points, weighted by the inverse squared distance.

Example: python tools/recon3d/build_mesh.py --dir $OUT/obj --threads 8 BIRD_RATTLE
"""
import argparse
import os
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_lib as L  # noqa: E402


def process(name, a):
    t0 = time.time()
    od = f"{a.dir}/{name}"
    z = np.load(f"{od}/pcx.npz")
    p, n, c, nn = z["P_fus"].astype(np.float64), z["N_fus"].astype(np.float64), z["C_fus"].astype(np.float64), float(z["nn"])
    trim = a.trim if a.trim is not None else L.ROUTES[str(z["route"])]["trim"]
    pcd = o3d.geometry.PointCloud()
    pcd.points, pcd.normals = o3d.utility.Vector3dVector(p), o3d.utility.Vector3dVector(n)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=a.depth, scale=1.1, linear_fit=False, n_threads=a.threads)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    dist, j = cKDTree(p).query(v, k=4, workers=a.threads)
    keep = dist[:, 0] <= trim * nn
    remap = -np.ones(len(v), np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    f2 = remap[f[keep[f].all(1)]]
    w = 1.0 / np.maximum(dist[keep], 1e-9) ** 2
    vc = (w[..., None] * c[j[keep]]).sum(1) / w.sum(1, keepdims=True)
    v2, f2, vc = v[keep].astype(np.float32), f2.astype(np.int32), np.clip(np.rint(vc), 0, 255).astype(np.uint8)
    np.savez(f"{od}/mesh_fus{a.depth}.npz", V=v2, F=f2, VC=vc)
    if a.ply:
        L.write_ply_mesh(f"{od}/mesh.ply", v2, f2, vc)
    print(f"MESH {name} Poisson depth {a.depth}, threshold {trim} x {nn:.6f}: vertices {len(v)} -> kept {len(v2)} ({100 * (1 - keep.mean()):.1f}% far from the points removed), triangles {len(f2)}; {time.time() - t0:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="output directory of build_cloud.py")
    ap.add_argument("--depth", type=int, default=9, help="depth of the Poisson octree")
    ap.add_argument("--trim", type=float, default=None, help="vertices farther than this many length units from the points are removed (default by route: 256 -> 3.0, native -> 5.25)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ply", action="store_true", help="also write mesh.ply")
    ap.add_argument("--list", help="file with object names (first column of every line)")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    names = list(a.names)
    if a.list:
        names += [x.split()[0] for x in open(a.list).read().splitlines() if x.strip()]
    assert names, "no object names given"
    for name in names:
        process(L.safe_name(name), a)
    print(f"MESH_DONE {len(names)}", flush=True)


if __name__ == "__main__":
    main()
