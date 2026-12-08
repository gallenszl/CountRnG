#!/bin/bash
# Example of the whole 3D reconstruction pipeline on GSO objects: N input images -> point cloud -> mesh -> (optional) a
# rendered image. What the mesh and the rendering need: the Visualization section of README.md.
# Step 1 needs a GPU; steps 2-4 only use the CPU.
#
# Required environment variables:
#   WEIGHTS  the weights file
#   GSO_DIR  the directory with the GSO renderings
#   OUT      output root
#   NAMES    object names, separated by spaces
# Optional:
#   PYTHON=python      python of the model's environment
#   ROUTE=256|native   points from the 256 working resolution (default) or from the network's native 448 output
#   N_INPUT=4          number of input views; 4 = the first 4 views of every line of gso_pairs.txt (the input views of the
#                      paper's evaluation), any other number = evenly spread views (farthest-point sampling)
#   FRAME=pred|gt      display frame and length unit without ground truth (default) / from the ground truth (as in the
#                      figures of the paper)
#   STEPS="0 1 2 3 4"  which steps to run: 0 view table, 1 export, 2 point selection + fusion, 3 mesh, 4 render
#   CLOUD_FLAGS        more options of build_cloud.py in step 2 (run_gso_samples.sh passes the recipe of the paper's figure)
#   PY_MESH            a python that has open3d (default: $PYTHON)
#   BLENDER            the Blender 4.5 executable; step 4 only runs when it is given (AZ / EL = azimuth / elevation,
#                      default 35 / 28; RES = image side in pixels, default 1600)
#   THREADS=8
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${WEIGHTS:?}" "${OUT:?}" "${NAMES:?}" "${GSO_DIR:?}"
PYTHON=${PYTHON:-python}
ROUTE=${ROUTE:-256}; N_INPUT=${N_INPUT:-4}; FRAME=${FRAME:-pred}; PY_MESH=${PY_MESH:-$PYTHON}; THREADS=${THREADS:-8}
AZ=${AZ:-35}; EL=${EL:-28}; RES=${RES:-1600}; STEPS=" ${STEPS:-0 1 2 3 4} "
VIEWS=$OUT/views/all25_in$N_INPUT.json
mkdir -p "$OUT"

# 0. view table: which views are the inputs and which views are queried
if [[ "$STEPS" == *" 0 "* ]]; then
  if [ "$N_INPUT" = 4 ]; then $PYTHON tools/recon3d/make_views.py --pairs gso_pairs.txt --out "$VIEWS"
  else $PYTHON tools/recon3d/make_views.py --pairs gso_pairs.txt --out "$VIEWS" --n-input "$N_INPUT" --fps "$GSO_DIR"; fi
fi

# 1. (GPU) pose estimation + one query per view -> $OUT/export/
if [[ "$STEPS" == *" 1 "* ]]; then
  EXTRA=""
  [ "$ROUTE" = native ] && EXTRA="$EXTRA recon3d.save_native=true"
  [ "$FRAME" = gt ] && EXTRA="$EXTRA recon3d.save_gt=true"
  $PYTHON tools/recon3d/export_views.py --config configs/countrng_256.yaml inference.weights="$WEIGHTS" \
    training.val_dataset_cfgs.root_dir="$GSO_DIR" \
    inference.view_idx_file_path="$VIEWS" recon3d.out_dir="$OUT/export" recon3d.objects="$(echo $NAMES | tr ' ' ',')" $EXTRA
fi

# 2. (CPU) point selection + fusion -> $OUT/obj/<object>/pcx.npz, cloud.ply
if [[ "$STEPS" == *" 2 "* ]]; then
  $PYTHON tools/recon3d/build_cloud.py --export "$OUT/export" --out "$OUT/obj" --route "$ROUTE" --frame "$FRAME" --threads "$THREADS" --ply ${CLOUD_FLAGS:-} $NAMES
fi

# 3. (CPU, open3d) mesh -> $OUT/obj/<object>/mesh_fus9.npz, mesh.ply
if [[ "$STEPS" == *" 3 "* ]]; then
  $PY_MESH tools/recon3d/build_mesh.py --dir "$OUT/obj" --threads "$THREADS" --ply $NAMES
fi

# 4. (optional) render the mesh, with 35% of the colour emitted directly
if [[ "$STEPS" == *" 4 "* ]] && [ -n "${BLENDER:-}" ]; then
  for n in $NAMES; do
    "$BLENDER" -b --factory-startup --python-exit-code 1 --python tools/recon3d/render_blender.py -- \
      "$OUT/obj/$n/pcx.npz" "$OUT/obj/$n/render_mesh.png" --az "$AZ" --el "$EL" --res "$RES" --style mesh --mesh "$OUT/obj/$n/mesh_fus9.npz" --emit 0.35 --threads "$THREADS" \
      > "$OUT/obj/$n/render.log" 2>&1
  done
fi
echo "RECON3D_EXAMPLE_DONE steps$STEPS$OUT"
