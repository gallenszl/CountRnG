"""Step 3 (CPU) of the photo pipeline: an interactive viewer of the point cloud, written as ONE HTML file that opens in a browser
(drag to rotate, scroll or pinch to zoom, right-drag or two fingers to pan). The points and the input photos are stored inside the
file, so it can be copied anywhere and opened by double-clicking; three.js 0.160.0 is loaded from the jsDelivr CDN when the page is
opened (an internet connection is needed for that).

What is shown (the same rules as the turntable of render_points.py and as the in-the-wild figure of the paper):
  - the points of build_cloud.py's pcx.npz within --crop x the object radius of the object centre (both from the export);
  - in a frame with the object centre at the origin and the up direction of the export as up; the first view looks at the object
    from the side of input photo 1, at the mean elevation of the input cameras (clipped to 10..55 degrees) and their mean distance,
    with the field of view chosen so that the object fills the picture (--fit, as render_points.py, including its auto-framing);
  - every point as a small square whose size is a length at the object (it scales with zooming, so zooming in opens no holes).

Example: python tools/recon3d/make_viewer.py --export $OUT/export/my_object.npz --cloud $OUT/obj/my_object/pcx.npz \
             --out $OUT/obj/my_object/viewer.html
"""
import argparse
import base64
import html
import io
import json
import math
import os

import numpy as np
from PIL import Image

THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0/"


def autoframe(q, elev, rad, f0, res=492):
    """The auto-framing of render_points.py in this frame (y up, the first view on +z): the camera goes round the object at 24
    azimuths; if the drawn points (0.2%..99.8% of them) do not fit into 96% of the picture, the focal length is reduced, and the
    picture is shifted vertically to centre them. Returns (focal factor, vertical shift in pixels of a res x res picture)."""
    if len(q) > 300000:
        q = q[np.random.default_rng(0).permutation(len(q))[:300000]]
    x0 = y0 = 1e9
    x1 = y1 = -1e9
    for k in range(24):
        az = 2 * math.pi * k / 24
        pos = rad * np.array([math.cos(elev) * math.sin(az), math.sin(elev), math.cos(elev) * math.cos(az)])
        zc = -pos / np.linalg.norm(pos)
        xc = np.cross(zc, [0.0, 1.0, 0.0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        d = q - pos
        z = np.maximum(d @ zc, 1e-6)
        u, v = (d @ xc) / z, (d @ yc) / z
        a, b = np.quantile(u, [0.002, 0.998])
        c, e = np.quantile(v, [0.002, 0.998])
        x0, x1, y0, y1 = min(x0, a), max(x1, b), min(y0, c), max(y1, e)
    f = f0
    half = max(abs(x0), abs(x1), (y1 - y0) / 2.0) * f
    if half > 0.96 * res / 2:
        f = f * 0.96 * (res / 2) / half
    return f / f0, -f * (y0 + y1) / 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="the photo export of export_views.py (recon3d.photos=true), <out_dir>/<name>.npz")
    ap.add_argument("--cloud", required=True, help="pcx.npz of build_cloud.py")
    ap.add_argument("--out", required=True, help="the HTML file to write")
    ap.add_argument("--title", help="shown on the page (default: the object name)")
    ap.add_argument("--crop", type=float, default=1.4, help="points within this many object radii of the object centre are shown")
    ap.add_argument("--fit", type=float, default=1.25, help="the first view frames this many object radii")
    a = ap.parse_args()
    ex, cl = np.load(a.export), np.load(a.cloud)
    assert "novel_centre" in ex.files, f"{a.export}: not a photo export (export_views.py recon3d.photos=true)"
    name = a.title or os.path.basename(os.path.dirname(os.path.abspath(a.cloud)))

    # the cloud back in the model frame (build_cloud.py header), and the scene of the export
    p = (cl["P_fus"].astype(np.float64) * float(cl["frame_diag"])) @ cl["frame_rot"].astype(np.float64) + cl["frame_ctr"].astype(np.float64)
    col = np.clip(np.rint(cl["C_fus"].astype(np.float64)), 0, 255).astype(np.uint8)
    c_obj, r_obj = ex["novel_centre"].astype(np.float64), float(ex["obj_radius"])
    up = ex["novel_up"].astype(np.float64)
    up /= np.linalg.norm(up)
    cc = ex["c2w_pred"].astype(np.float64)[:, :3, 3] - c_obj
    dist = float(np.mean(np.linalg.norm(cc, axis=1)))
    elev = float(np.clip(np.degrees(np.mean(np.arcsin(np.clip(cc @ up / np.linalg.norm(cc, axis=1), -1, 1)))), 10.0, 55.0))
    d0 = cc[0] - (cc[0] @ up) * up
    d0 /= max(np.linalg.norm(d0), 1e-9)
    rot = np.stack([np.cross(up, d0), up, d0])                      # rows: x, y (up), z (towards input camera 1)
    keep = np.linalg.norm(p - c_obj, axis=1) < a.crop * r_obj
    assert keep.sum() >= 100, f"only {int(keep.sum())} points within {a.crop} object radii of the object centre"
    q = (p[keep] - c_obj) @ rot.T / r_obj                           # unit = the object radius

    # first view and point size, with the numbers of render_points.py (picture of 492 px; dot rule of 320 px)
    rad = dist / r_obj
    foot = dist / float(ex["K"][0, 0])
    f320 = 160.0 * rad / (1.15 * a.fit)
    d320 = int(np.clip(round(1.6 * f320 * foot / dist), 2, 9))
    pt = d320 / f320 * rad                                          # the dot as a length at the object, in object radii
    f0 = 246.0 * rad / (1.15 * a.fit)
    fs, shift = autoframe(q, math.radians(elev), rad, f0)
    fov = math.degrees(2 * math.atan(246.0 / (f0 * fs)))
    qi = np.round(q / a.crop * 32767).astype("<i2")
    blob = qi.tobytes() + np.ascontiguousarray(col[keep]).tobytes()
    data = {"n": int(keep.sum()), "qr": a.crop, "pt": round(pt, 6), "fov": round(fov, 4), "shift": round(shift / 492.0, 5),
            "cam": [0.0, round(rad * math.sin(math.radians(elev)), 5), round(rad * math.cos(math.radians(elev)), 5)],
            "b64": base64.b64encode(blob).decode("ascii")}

    thumbs = []
    for im in ex["image"].transpose(0, 2, 3, 1):                    # the photos as the model saw them (256, centre square)
        buf = io.BytesIO()
        Image.fromarray(im).resize((128, 128), Image.LANCZOS).save(buf, "JPEG", quality=88)
        thumbs.append('<img alt="input photo" src="data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode("ascii") + '">')
    page = (PAGE.replace("__TITLE__", html.escape(name)).replace("__THREE__", THREE).replace("__THUMBS__", "".join(thumbs))
            .replace("__N__", f"{data['n']:,}").replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(page)
    print(f"VIEWER {a.out}: {data['n']} of {len(p)} points within {a.crop} object radii, {len(thumbs)} photos, "
          f"{os.path.getsize(a.out) / 1e6:.1f} MB; first view: elevation {elev:.1f} deg, field of view {fov:.1f} deg", flush=True)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ - CountRnG point cloud</title>
<style>
  body { margin: 0; background: #fff; color: #1a1a1a; font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 1100px; margin: 0 auto; padding: 18px 16px 28px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .hint { color: #6b6b6b; margin: 0 0 12px; }
  .stage { position: relative; border: 1px solid #e3e3e3; border-radius: 12px; overflow: hidden; background: #fff; aspect-ratio: 16 / 10; cursor: grab; touch-action: none; }
  .stage:active { cursor: grabbing; }
  .stage canvas { position: absolute; inset: 0; display: block; width: 100%; height: 100%; }
  .status { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); color: #6b6b6b; pointer-events: none; text-align: center; }
  .status:empty { display: none; }
  .photos { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; align-items: center; color: #6b6b6b; }
  .photos img { width: 64px; height: 64px; border-radius: 6px; }
  @media (max-width: 40rem) { .stage { aspect-ratio: 1; } }
</style>
</head>
<body>
<div class="wrap">
  <h1>__TITLE__</h1>
  <p class="hint">__N__ points. Drag to rotate, scroll to zoom, right-drag to pan; double-click to go back to the first view.</p>
  <div class="stage" id="stage"><div class="status" id="status">Loading the viewer&hellip;</div></div>
  <div class="photos">Input photos: __THUMBS__</div>
</div>
<script type="application/json" id="cloud">__DATA__</script>
<script type="importmap">{"imports": {"three": "__THREE__build/three.module.min.js", "three/addons/": "__THREE__examples/jsm/"}}</script>
<script type="module">
  const stage = document.getElementById('stage'), status = document.getElementById('status');
  const say = (t) => { status.textContent = t; };
  let THREE, OrbitControls;
  try {
    THREE = await import('three');
    ({ OrbitControls } = await import('three/addons/controls/OrbitControls.js'));
  } catch (e) { say('three.js could not be loaded from the internet (cdn.jsdelivr.net); the viewer needs a connection.'); throw e; }
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); }
  catch (e) { say('This browser does not provide WebGL.'); throw e; }
  const c = JSON.parse(document.getElementById('cloud').textContent);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;          /* the colours are stored as they are shown */
  renderer.setClearColor(0xffffff, 1);
  stage.insertBefore(renderer.domElement, stage.firstChild);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(c.fov, 1, 0.02, 200);
  const bin = atob(c.b64), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
  for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
  const g = new THREE.BufferGeometry();                            /* int16 positions (scaled by qr), then uint8 colours */
  g.setAttribute('position', new THREE.BufferAttribute(new Int16Array(buf, 0, c.n * 3), 3, true));
  g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buf, c.n * 6, c.n * 3), 3, true));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({ size: c.pt / Math.tan(c.fov * Math.PI / 360), vertexColors: true }));
  pts.scale.setScalar(c.qr);
  scene.add(pts);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.09; controls.rotateSpeed = 0.75; controls.zoomSpeed = 0.8;
  controls.screenSpacePanning = true;
  let dirty = true;
  controls.addEventListener('change', () => { dirty = true; });
  function size() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    if (c.shift) camera.setViewOffset(w, h, 0, -c.shift * h, w, h); else camera.clearViewOffset();
    camera.updateProjectionMatrix(); dirty = true;
  }
  function first() {                                               /* the first view */
    camera.position.fromArray(c.cam); camera.up.set(0, 1, 0);
    controls.target.set(0, 0, 0); controls.update();
    const d = camera.position.length(); controls.minDistance = 0.3 * d; controls.maxDistance = 3 * d;
    size();
  }
  new ResizeObserver(size).observe(stage);
  renderer.domElement.addEventListener('dblclick', first);
  first(); say('');
  (function loop() {
    requestAnimationFrame(loop);
    if (controls.update() || dirty) { dirty = false; renderer.render(scene, camera); }
  })();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
