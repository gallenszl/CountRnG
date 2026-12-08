"""Step 5 (optional; Blender 4.5 Cycles, CPU): render the final point cloud or the mesh to an image (transparent background + a ground plane that only catches the shadow).

  blender -b --factory-startup --python-exit-code 1 --python tools/recon3d/render_blender.py -- \
      <pcx.npz> <out.png> --az 35 --el 28 [--style mesh --mesh <mesh_fus9.npz>] [--emit 0.35] [--res 1600] [--spp 48] [--threads 8]

--style:
  mesh    the mesh (output of build_mesh.py, given with --mesh), smooth shading, vertex colours (use it with --emit 0.35)
  sphere  one small sphere per point, lit with the sphere's own geometric normal (the surface looks grainy)
  smooth  spheres, but lit with the smoothed normals of the point cloud (continuous shading)
Other options:
  --key        which point set the point styles draw: fus (after fusion, default) or raw (the selected points as they are)
  --rf         sphere radius = rf x nn (the length unit stored in pcx.npz)
  --emit       0-1, share of emission: 1 = colours as they are, unaffected by the lighting; 0 = fully diffuse. Values in between keep the colours close to the model's while retaining some shading
  --sun / --world / --sun-angle  strength of the key light, strength of the ambient light, angular size of the key light (larger = softer shadow)
  --lens       focal length of the camera (mm; the sensor is 36 mm wide); --marg margin of the framing
  --frame-from take the framing and the ground height from the points of another pcx.npz (to compare two results pixel by pixel)
  --view-dir x,y,z  camera of the paper's figures instead of --az / --el: the camera looks at the origin of the display frame from this direction (display frame, y up), at the distance rmax / sin(half field of view) x 1.15, and there is no ground plane. rmax is read from pcx.npz (gt_rmax, written by build_cloud.py --frame gt) unless --rmax is given. The figures use --lens 70 --res 1000 --spp 64 --emit 0.35.
Azimuth az and elevation el (degrees) are measured in the display frame: at az = 0 the camera is in the horizontal direction of the first input view's camera. Framing and ground height follow the 0.2%-99.8% range of the points; no ground truth is used.
"""
import argparse
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

ap = argparse.ArgumentParser()
ap.add_argument("pcx")
ap.add_argument("out")
ap.add_argument("--az", type=float, default=None)
ap.add_argument("--el", type=float, default=None)
ap.add_argument("--view-dir", default=None)
ap.add_argument("--rmax", type=float, default=None)
ap.add_argument("--res", type=int, default=1600)
ap.add_argument("--spp", type=int, default=48)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--style", choices=("mesh", "sphere", "smooth"), default="sphere")
ap.add_argument("--mesh", default=None)
ap.add_argument("--key", default="fus")
ap.add_argument("--rf", type=float, default=2.0)
ap.add_argument("--marg", type=float, default=1.3)
ap.add_argument("--emit", type=float, default=0.0)
ap.add_argument("--sun", type=float, default=0.9)
ap.add_argument("--world", type=float, default=0.8)
ap.add_argument("--sun-angle", type=float, default=12.0)
ap.add_argument("--lens", type=float, default=60.0)
ap.add_argument("--frame-from", default=None)
O = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
assert O.view_dir is not None or (O.az is not None and O.el is not None), "give --az and --el, or --view-dir"
z = np.load(O.pcx)
nn = float(z["nn"])

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = O.spp
sc.cycles.use_adaptive_sampling = True
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.render.film_transparent = True
sc.render.resolution_x = sc.render.resolution_y = O.res
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.render.image_settings.color_depth = "8"
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.render.threads_mode = "FIXED"
sc.render.threads = O.threads
world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = O.world


def srgb2lin(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def tob(p):
    """display frame (y up) -> Blender (z up)"""
    p = np.asarray(p, np.float64)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1).astype(np.float32)


# material: colour attribute Col -> diffuse (optionally mixed with emission)
mat = bpy.data.materials.new("m")
mat.use_nodes = True
nt = mat.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
att = nt.nodes.new("ShaderNodeAttribute")
att.attribute_name = "Col"
att.attribute_type = "GEOMETRY"
dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
mo = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(att.outputs["Color"], dif.inputs["Color"])
if O.style == "smooth":
    na = nt.nodes.new("ShaderNodeAttribute")
    na.attribute_name = "Nrm"
    na.attribute_type = "GEOMETRY"
    # two-sided: flip the normal when it faces away from the viewer (a few estimated normals point inwards and would render as black dots)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    sgn = nt.nodes.new("ShaderNodeMath")
    sgn.operation = "SIGN"
    scl = nt.nodes.new("ShaderNodeVectorMath")
    scl.operation = "SCALE"
    nt.links.new(na.outputs["Vector"], dot.inputs[0])
    nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
    nt.links.new(dot.outputs["Value"], sgn.inputs[0])
    nt.links.new(na.outputs["Vector"], scl.inputs[0])
    nt.links.new(sgn.outputs["Value"], scl.inputs["Scale"])
    nt.links.new(scl.outputs["Vector"], dif.inputs["Normal"])
if O.emit > 0:
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(att.outputs["Color"], em.inputs["Color"])
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = O.emit
    nt.links.new(dif.outputs["BSDF"], mx.inputs[1])
    nt.links.new(em.outputs["Emission"], mx.inputs[2])
    nt.links.new(mx.outputs["Shader"], mo.inputs["Surface"])
else:
    nt.links.new(dif.outputs["BSDF"], mo.inputs["Surface"])

if O.style == "mesh":
    assert O.mesh, "--style mesh needs --mesh"
    mz = np.load(O.mesh)
    vb, fm, vc = tob(mz["V"]), mz["F"], mz["VC"]
    me = bpy.data.meshes.new("mesh")
    me.vertices.add(len(vb))
    me.vertices.foreach_set("co", vb.reshape(-1))
    me.loops.add(len(fm) * 3)
    me.loops.foreach_set("vertex_index", fm.reshape(-1).astype(np.int32))
    me.polygons.add(len(fm))
    me.polygons.foreach_set("loop_start", np.arange(0, len(fm) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(fm), 3, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(fm), bool))
    ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    ca.data.foreach_set("color", np.concatenate([srgb2lin(vc), np.ones((len(vc), 1))], 1).astype(np.float32).reshape(-1))
    me.update()
    me.validate()
    ob = bpy.data.objects.new("mesh", me)
    sc.collection.objects.link(ob)
    ob.data.materials.append(mat)
else:
    pb, c = tob(z[f"P_{O.key}"]), z[f"C_{O.key}"]
    assert len(c) == len(pb), (len(c), len(pb))
    ng = bpy.data.node_groups.new("ToPoints", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints")
    m2p.mode = "VERTICES"
    m2p.inputs["Radius"].default_value = O.rf * nn
    smat = ng.nodes.new("GeometryNodeSetMaterial")
    smat.inputs["Material"].default_value = mat
    ng.links.new(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    ng.links.new(m2p.outputs["Points"], smat.inputs["Geometry"])
    ng.links.new(smat.outputs["Geometry"], go.inputs["Geometry"])
    me = bpy.data.meshes.new("pc")
    me.vertices.add(len(pb))
    me.vertices.foreach_set("co", pb.reshape(-1))
    ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    ca.data.foreach_set("color", np.concatenate([srgb2lin(c), np.ones((len(c), 1))], 1).astype(np.float32).reshape(-1))
    if O.style == "smooth":
        na_ = me.attributes.new(name="Nrm", type="FLOAT_VECTOR", domain="POINT")
        na_.data.foreach_set("vector", tob(z[f"N_{O.key}"]).reshape(-1))
    me.update()
    ob = bpy.data.objects.new("pc", me)
    sc.collection.objects.link(ob)
    ob.modifiers.new("gn", "NODES").node_group = ng

def add_camera():
    camd = bpy.data.cameras.new("cam")
    camd.lens, camd.sensor_width, camd.sensor_fit, camd.clip_start, camd.clip_end = O.lens, 36.0, "HORIZONTAL", 0.01, 100
    cam = bpy.data.objects.new("cam", camd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


if O.view_dir is not None:
    # Camera of the paper's figures: it looks at the origin of the display frame from the given direction, far enough for a
    # sphere of radius rmax around the origin to fit into the image (x 1.15). No ground plane, so that the object can also
    # be shown from below. All methods of a figure share this camera.
    cam = add_camera()
    d = [float(x) for x in O.view_dir.split(",")]
    rmax = O.rmax if O.rmax is not None else float(z["gt_rmax"])
    loc = Vector((d[0], -d[2], d[1])) * (rmax / math.sin(math.atan(18.0 / O.lens)) * 1.15)
    cam.location = loc
    cam.rotation_euler = (-loc).to_track_quat("-Z", "Y").to_euler()
    q = cam.rotation_euler.to_quaternion()
    right, up = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0))
    dv = loc.normalized()
else:
    # Framing and ground: the robust range of the points themselves (P_raw, the selected points as they are); all styles of an object share the same camera
    fr = tob((np.load(O.frame_from) if O.frame_from else z)["P_raw"])
    lo, hi = np.percentile(fr, 0.2, 0), np.percentile(fr, 99.8, 0)
    box = fr[(fr >= lo).all(1) & (fr <= hi).all(1)]
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, float(lo[2]) - 0.002))
    bpy.context.active_object.is_shadow_catcher = True
    cam = add_camera()
    a, e = math.radians(O.az), math.radians(O.el)
    dv = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))).normalized()
    ctr = Vector(((hi + lo) / 2).tolist())
    cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
    q = cam.rotation_euler.to_quaternion()
    right, up = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0))
    hx = math.atan(18.0 / O.lens)
    need = 0.0
    for p in box[:: max(1, len(box) // 6000)]:
        r = Vector(p.tolist()) - ctr
        along = r.dot(dv)
        need = max(need, along + abs(r.dot(right)) / math.tan(hx) * O.marg, along + abs(r.dot(up)) / math.tan(hx) * O.marg)
    cam.location = ctr + dv * need
sund = bpy.data.lights.new("sun", "SUN")
sund.energy, sund.angle = O.sun, math.radians(O.sun_angle)
sun = bpy.data.objects.new("sun", sund)
sc.collection.objects.link(sun)
lv = (dv * 0.6 + up * 1.2 - right * 0.7).normalized()
sun.rotation_euler = (-lv).to_track_quat("-Z", "Y").to_euler()
sc.render.filepath = O.out
bpy.ops.render.render(write_still=True)
print("RENDER_DONE", O.out, vars(O), flush=True)
