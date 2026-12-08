#!/bin/bash
# Your own photos -> point cloud -> a page to view it in a browser, with the model fine-tuned on real captures (as the in-the-wild
# results of the paper). Step 1 needs a GPU; steps 2 and 3 run on the CPU; the optional step 4 (a turntable video) uses the GPU when
# there is one.
#
# Required environment variables:
#   WEIGHTS  the weights of the real-data model (countrng_256_real.safetensors)
#   PHOTOS   a directory with the photos (taken in name order), or comma-separated photo paths: photos of one object from
#            different sides, with the object near the centre of every photo (the centred square of each photo is used), any
#            size and aspect. 4 photos by default (the number the model was fine-tuned with); any other number works the same
#            way, just put that many photos in the directory
#   OUT      output root
# Optional:
#   NAME=<directory name of PHOTOS, or "object">   name of the object (used in the output paths)
#   PYTHON=python      python of the model's environment
#   NOVEL=32           number of novel views on the circle around the object
#   CAMERAS            an .npz file with cameras of your choice (c2w [M,4,4] in the frame of the export, optional K [M,4]):
#                      their images and depth go to $OUT/export/${NAME}_cameras.npz
#   STEPS="1 2 3"      which steps to run: 1 export, 2 point cloud, 3 viewer page, 4 turntable (not run by default)
#   FRAMES=180         frames of the turntable (one turn); MP4=1 also writes turntable.mp4 (needs ffmpeg)
#   THREADS=8
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${WEIGHTS:?}" "${PHOTOS:?}" "${OUT:?}"
PYTHON=${PYTHON:-python}
if [ -z "${NAME:-}" ]; then
  if [ -d "$PHOTOS" ]; then NAME=$(basename "$PHOTOS"); else NAME=object; fi
fi
NOVEL=${NOVEL:-32}; FRAMES=${FRAMES:-180}; THREADS=${THREADS:-8}; STEPS=" ${STEPS:-1 2 3} "
mkdir -p "$OUT"

# 1. (GPU) the camera head estimates the input cameras and fields of view; every input view is queried at its own camera,
#    then NOVEL views on a circle around the object -> $OUT/export/$NAME.npz
if [[ "$STEPS" == *" 1 "* ]]; then
  EXTRA=()
  [ -n "${CAMERAS:-}" ] && EXTRA+=("recon3d.cameras=$CAMERAS")
  $PYTHON tools/recon3d/export_views.py --config configs/countrng_256.yaml inference.weights="$WEIGHTS" \
    recon3d.photos=true recon3d.images="$PHOTOS" recon3d.name="$NAME" recon3d.novel_n="$NOVEL" recon3d.out_dir="$OUT/export" ${EXTRA[@]+"${EXTRA[@]}"}
fi

# 2. (CPU) point selection + fusion -> $OUT/obj/$NAME/cloud.ply and pcx.npz (display frame; pcx.npz holds the transform back to
#    the model frame). The same recipe as for GSO objects (the defaults of build_cloud.py), plus --whole: real backgrounds, so no
#    white background is removed
if [[ "$STEPS" == *" 2 "* ]]; then
  $PYTHON tools/recon3d/build_cloud.py --export "$OUT/export" --out "$OUT/obj" --threads "$THREADS" --ply --whole "$NAME"
fi

# 3. (CPU) the point cloud in one HTML file -> $OUT/obj/$NAME/viewer.html (open it in a browser and drag; it loads three.js
#    from the internet)
if [[ "$STEPS" == *" 3 "* ]]; then
  $PYTHON tools/recon3d/make_viewer.py --export "$OUT/export/$NAME.npz" --cloud "$OUT/obj/$NAME/pcx.npz" --out "$OUT/obj/$NAME/viewer.html"
fi

# 4. (optional) turntable of the point cloud -> $OUT/render/$NAME/f_*.png (RGBA), in_*.png, meta.json [, turntable.mp4]
if [[ "$STEPS" == *" 4 "* ]]; then
  $PYTHON tools/recon3d/render_points.py --export "$OUT/export/$NAME.npz" --cloud "$OUT/obj/$NAME/pcx.npz" --out "$OUT/render/$NAME" \
    --frames "$FRAMES" $([ "${MP4:-0}" = 1 ] && echo --mp4)
fi
echo "RECON3D_PHOTOS_DONE steps$STEPS$OUT"
