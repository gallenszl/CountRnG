"""Write the view table that export_views.py needs in dataset mode: {object: {"context": [input views], "target": [views to query]}}.

  python tools/recon3d/make_views.py --pairs gso_pairs.txt --out $OUT/views/all25_in4.json                              # the first 4 views of every line are the inputs, all 25 views are queried
  python tools/recon3d/make_views.py --pairs gso_pairs.txt --out $OUT/views/all25_in8.json --n-input 8 --fps $GSO_DIR   # 8 evenly spread input views

--pairs   every line: object name followed by view indices (gso_pairs.txt of this repository: the first 4 are the input
          views of the paper's evaluation)
--n-input number of input views. Without --fps the first n of every line are taken
--fps     with the data directory (<dir>/<object>/transforms.json) the inputs are spread evenly instead, by farthest-point
          sampling on the camera positions: the 1st input is the 1st view of the line (it defines the model frame and is
          kept), then the camera with the largest minimum angle to the views chosen so far is added until there are n.
          Angle = angle between two camera positions seen from the origin of the model frame; ties go to the smaller index.
          Needs the data loader of the repository (run from the repository root in the model's environment)
--n-views number of views per object (default 25); target = 0..n-1
"""
import argparse
import json
import os
import sys

import numpy as np


def canonical_positions(gso_dir, name, first):
    """Camera positions of all views in the model frame (same computation as preprocess_frames in data/dataset_objaverse.py: normalised by the camera of the 1st input view)."""
    from data.dataset_objaverse import ObjaverseDataset
    frames = json.load(open(os.path.join(gso_dir, name, "transforms.json")))["frames"]
    c = np.stack([ObjaverseDataset.transform_pose(f["transform_matrix"]) for f in frames]).astype(np.float64)
    c[:, :3, 3] /= np.linalg.norm(c[first, :3, 3])
    t = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1.0]])
    return (t @ np.linalg.inv(c[first]) @ c)[:, :3, 3]


def fps(pos, first, n):
    d = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))
    sel = [first]
    while len(sel) < n:
        m = ang[:, sel].min(1)
        m[sel] = -1
        sel.append(int(np.argmax(m)))
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-input", type=int, default=4)
    ap.add_argument("--fps", default=None, metavar="GSO_DIR")
    ap.add_argument("--n-views", type=int, default=25)
    a = ap.parse_args()
    if a.fps:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    out = {}
    for t in (x.split() for x in open(a.pairs).read().splitlines() if x.strip()):
        name, v = t[0], [int(x) for x in t[1:]]
        if a.fps:
            ctx = fps(canonical_positions(a.fps, name, v[0]), v[0], a.n_input)
        else:
            assert len(v) >= a.n_input, (name, len(v))
            ctx = v[:a.n_input]
        out[name] = {"context": ctx, "target": list(range(a.n_views))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    k = next(iter(out))
    print(f"VIEWS {len(out)} objects, {a.n_input} input views ({'evenly spread' if a.fps else 'first of every line'}), {a.n_views} views queried -> {a.out}; example {k}: {out[k]['context']}", flush=True)


if __name__ == "__main__":
    main()
