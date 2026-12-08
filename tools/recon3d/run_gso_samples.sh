#!/bin/bash
# The four GSO sample objects of the README (the CountRnG cells of the paper's 3D reconstruction comparison figure), listed
# in tools/recon3d/gso_samples.json: 4 unposed input views -> point cloud -> mesh -> two renderings per object. The settings
# (input views, route, frame, point-selection recipe, mesh depth, camera, renderer) come from that file; the recipe is the
# one of the paper's figure, not the current default of build_cloud.py.
#
#   WEIGHTS=<weights file> GSO_DIR=<GSO renderings> OUT=<output root> BLENDER=<blender 4.5 executable> \
#       bash tools/recon3d/run_gso_samples.sh
#
# Optional: PYTHON (model environment, default python), PY_MESH (a python with open3d, default $PYTHON), THREADS (8),
# STEPS (default "0 1 2 3 4"; step 1 needs a GPU, the others run on the CPU).
# Output: $OUT/obj/<object>/{pcx.npz, cloud.ply, mesh_fus9.npz, mesh.ply} and $OUT/renders/<object>_v<0|1>.png.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${WEIGHTS:?}" "${GSO_DIR:?}" "${OUT:?}"
PYTHON=${PYTHON:-python}; PY_MESH=${PY_MESH:-$PYTHON}; THREADS=${THREADS:-8}; STEPS=" ${STEPS:-0 1 2 3 4} "
RECIPE=tools/recon3d/gso_samples.json
read -r NAMES N_INPUT ROUTE FRAME LENS RES SPP EMIT CLOUD_FLAGS < <($PYTHON -c "
import json
r = json.load(open('$RECIPE'))
assert r['poisson_depth'] == 9, 'build_mesh.py is called with its default depth 9'
print(','.join(o['name'] for o in r['objects']), r['num_input_views'], r['route'], r['frame'], r['render']['lens'], r['render']['res'], r['render']['spp'], r['render']['emit'], r['cloud_flags'])")
NAMES=${NAMES//,/ }

# steps 0-3: view table, export, point selection + fusion (the recipe of the figure: CLOUD_FLAGS), mesh
PRE=""; for s in 0 1 2 3; do [[ "$STEPS" == *" $s "* ]] && PRE="$PRE $s"; done
if [ -n "$PRE" ]; then
  WEIGHTS="$WEIGHTS" GSO_DIR="$GSO_DIR" OUT="$OUT" NAMES="$NAMES" PYTHON="$PYTHON" PY_MESH="$PY_MESH" THREADS="$THREADS" \
    ROUTE="$ROUTE" N_INPUT="$N_INPUT" FRAME="$FRAME" CLOUD_FLAGS="$CLOUD_FLAGS" STEPS="$PRE" bash tools/recon3d/run_example.sh
fi

# step 4: the camera of the figure (looks at the centre of the object from a fixed direction; no ground plane)
if [[ "$STEPS" == *" 4 "* ]]; then
  : "${BLENDER:?give BLENDER=<blender 4.5 executable> for the rendering step}"
  mkdir -p "$OUT/renders"
  $PYTHON -c "
import json
for o in json.load(open('$RECIPE'))['objects']:
    for k, d in enumerate(o['view_dirs']):
        print(o['name'], k, ','.join(repr(float(x)) for x in d))" | while read -r name k dir; do
    "$BLENDER" -b --factory-startup --python-exit-code 1 --python tools/recon3d/render_blender.py -- \
      "$OUT/obj/$name/pcx.npz" "$OUT/renders/${name}_v$k.png" --view-dir="$dir" --lens "$LENS" --res "$RES" --spp "$SPP" \
      --style mesh --mesh "$OUT/obj/$name/mesh_fus9.npz" --emit "$EMIT" --threads "$THREADS" \
      > "$OUT/renders/${name}_v$k.log" 2>&1 < /dev/null
    echo "rendered $OUT/renders/${name}_v$k.png"
  done
fi
echo "GSO_SAMPLES_DONE steps$STEPS$OUT"
