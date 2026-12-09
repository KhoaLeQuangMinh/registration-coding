"""Build a Blender scene of the gravity simulation. Run with Blender:

    $BLENDER_BIN --background --python scene/blend_gravity.py -- out/sim/s0050

Uses out/sim/<case>/scene/*.ply (static anatomy), liver_surface.stl, meta.json and the runs of scene/sim_gravity.py
(supine.npz plus position / CO2 runs). One collection per run: the supine check raw, every other run as
CT + (run - supine). Liver colour = how far each point moves by the end (blue-grey little, red most); arrow = gravity;
blue plane = CO2 level. Saves out/sim/<case>/liver_positions.blend.

Axes: the prep files are RAS (x patient's right, y front, z head), metres. In Blender the patient lies on a bed:
Blender Z = front (up), Y = towards the feet, so gravity (to the patient's back) points down (-Z).
"""
import json
import struct
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

ROT = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # RAS -> Blender (a rotation, no mirror)
CUT = {"skin", "body wall muscle", "ribs and sternum", "lungs", "diaphragm", "heart"}     # opened at the front
ALPHA = {"skin": 0.25, "body wall muscle": 0.55, "lungs": 0.25, "diaphragm": 0.6, "heart": 0.6, "small bowel": 0.5,
         "colon": 0.8}
HIDDEN = {"small bowel", "heart"}


def hex_rgba(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def material(name, rgba, vertex_colors=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.55
    if rgba[3] < 1:
        bsdf.inputs["Alpha"].default_value = rgba[3]
        m.blend_method = "BLEND"
        m.shadow_method = "NONE"
        m.show_transparent_back = False
    if vertex_colors:
        attr = m.node_tree.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "displacement"
        m.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    m.diffuse_color = rgba
    return m


def collection(name, hidden=False):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    if hidden:
        bpy.context.view_layer.layer_collection.children[c.name].hide_viewport = True     # names cut at 63 chars
        c.hide_render = True
    return c


def mesh_object(name, verts, faces, coll, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.transform(ROT)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def read_ply(path):
    bpy.ops.import_mesh.ply(filepath=str(path))
    ob = bpy.context.selected_objects[0]
    v = np.array([vv.co[:] for vv in ob.data.vertices])
    f = [tuple(p.vertices) for p in ob.data.polygons]
    bpy.data.objects.remove(ob, do_unlink=True)
    return v, f


def read_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)          # (n, 3, 3)


def cut_front(ob, z):
    """Remove everything in front of the plane Blender Z = z (the patient's front is up)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1),
                           clear_outer=True)
    bm.to_mesh(ob.data)
    bm.free()


def colormap(t):
    """0 -> blue, 0.5 -> light, 1 -> red (diverging-free sequential-ish ramp for displacement)."""
    stops = np.array([[0.23, 0.30, 0.75], [0.87, 0.87, 0.87], [0.75, 0.12, 0.10]])
    t = np.clip(t, 0, 1) * 2
    i = np.minimum(t.astype(int), 1)
    f = (t - i)[:, None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def animated_liver(name, faces, frames, coll, fps_frames, scale_mm):
    ob = mesh_object(name, frames[0], faces, coll, material(name, (1, 1, 1, 1), vertex_colors=True))
    ob.shape_key_add(name="CT")
    for k in range(1, len(frames)):
        sk = ob.shape_key_add(name=f"t{k}")
        co = np.asarray(frames[k]) @ np.array(ROT.to_3x3()).T
        sk.data.foreach_set("co", co.ravel())
        for fr, val in ((k - 1, 0.0), (k, 1.0), (k + 1, 0.0)):
            if fr >= 0:
                sk.value = val
                sk.keyframe_insert("value", frame=fr * fps_frames + 1)
    # colour by final displacement
    d = np.linalg.norm(frames[-1] - frames[0], axis=1) * 1000
    col = colormap(d / scale_mm)
    me = ob.data
    layer = me.vertex_colors.new(name="displacement")
    for poly in me.polygons:
        for li in poly.loop_indices:
            c = col[me.loops[li].vertex_index]
            layer.data[li].color = (c[0], c[1], c[2], 1.0)
    return ob, d


def scenario_title(name, info):
    lig = [p for p in name.split("_") if p.startswith("lig")]
    cut = sorted(info.get("cut", []))
    stage = {(): "stage 1", ("left_triangular",): "stage 2, left freed",
             ("bare_area", "right_triangular"): "stage 3, right freed"}.get(tuple(cut), f"cut {len(cut)}")
    scale = lig[0].split("-")[0][4:] if lig else ""
    tag = (f" [{stage}" + (f", lig x{scale}" if scale else "") + "]") if lig else " [IVC pins]"
    if name.startswith("supine") and "co2" not in name:
        return "Supine check" + tag
    bits = []
    if info.get("head_up_deg") or info.get("left_down_deg"):
        bits.append(f"head-up {info['head_up_deg']:g}, left-down {info['left_down_deg']:g}")
    if info.get("gas_ml"):
        bits.append(f"CO2 {info['gas_ml'] / 1000:g} L")
    return " + ".join(bits) + tag


def gas_plane(name, up, level, coll):
    """Translucent plane at the gas / contents interface (perpendicular to gravity)."""
    from mathutils import Vector
    n = ROT.to_3x3() @ Vector(up)
    bpy.ops.mesh.primitive_plane_add(size=0.32, location=n * level)
    ob = bpy.context.active_object
    ob.name = name
    ob.rotation_euler = Vector((0, 0, 1)).rotation_difference(n).to_euler()
    for c in ob.users_collection:
        c.objects.unlink(ob)
    coll.objects.link(ob)
    ob.data.materials.append(material(name, (0.55, 0.75, 1.0, 0.25)))
    return ob


def gravity_arrow(name, g, coll):
    from mathutils import Vector
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "SINGLE_ARROW"
    ob.empty_display_size = 0.12
    ob.location = (0.0, 0.0, 0.17)
    ob.rotation_euler = Vector((0, 0, 1)).rotation_difference(ROT.to_3x3() @ Vector(g)).to_euler()
    coll.objects.link(ob)
    return ob


def arrow(name, a, b, coll, mat, radius=0.003):
    """Straight arrow a -> b (sim frame, metres) as a bevelled curve with a cone head."""
    from mathutils import Vector
    a, b = ROT.to_3x3() @ Vector(a), ROT.to_3x3() @ Vector(b)
    head = 0.018
    d = (b - a).normalized()
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (*a, 1)
    sp.points[1].co = (*(b - d * head), 1)
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    coll.objects.link(ob)
    bpy.ops.mesh.primitive_cone_add(radius1=radius * 3, depth=head, location=b - d * head / 2)
    cone = bpy.context.active_object
    cone.name = name + " head"
    cone.rotation_euler = Vector((0, 0, 1)).rotation_difference(d).to_euler()
    for c in cone.users_collection:
        c.objects.unlink(cone)
    coll.objects.link(cone)
    cone.data.materials.append(mat)
    return ob, cone


def gas_view(folder, n_frames):
    """CO2 entering at the umbilical port and filling the top of the abdomen in stages (scene/gas_fill.py)."""
    gj = folder / "gas" / "gas.json"
    if not gj.exists():
        return
    g = json.loads(gj.read_text())
    c = collection(f"CO2: where the gas goes (head-up {g['head_up_deg']:g}, left-down {g['left_down_deg']:g})")
    gas_mat = material("CO2", (0.35, 0.65, 1.0, 0.28))
    port_mat = material("port", (1.0, 0.75, 0.1, 1.0))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.008, location=ROT.to_3x3() @ __import__("mathutils").Vector(g["port_m"]))
    port = bpy.context.active_object
    port.name = "port (umbilicus)"
    for cc in port.users_collection:
        cc.objects.unlink(port)
    c.objects.link(port)
    port.data.materials.append(port_mat)
    arrow("gas enters and rises", g["port_m"], g["stages"][0]["centroid_m"], c, port_mat)
    stages = g["stages"]
    starts = [1 + int(i * (n_frames - 1) / len(stages)) for i in range(len(stages))] + [n_frames + 10]
    for i, st in enumerate(stages):
        v, f = read_ply(folder / "gas" / f"gas_{st['ml']}.ply")
        ob = mesh_object(f"gas {st['ml']} ml", v, f, c, gas_mat)
        for fr, hidden in ((1, True), (starts[i], False), (starts[i + 1], True)):
            if i == len(stages) - 1 and fr == starts[i + 1]:
                continue
            ob.hide_viewport = ob.hide_render = hidden
            ob.keyframe_insert("hide_viewport", frame=fr)
            ob.keyframe_insert("hide_render", frame=fr)
        if i > 0:
            arrow(f"gas front moves ({st['ml']} ml)", stages[i - 1]["centroid_m"], st["centroid_m"], c, gas_mat, 0.002)


def main():
    folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    meta = json.loads((folder / "meta.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    runs = {p.stem: np.load(p) for p in sorted(folder.glob("*.npz")) if not p.stem.endswith(".partial")}
    runs = {k: r for k, r in runs.items() if "frames" in r.files}       # skip attachments.npz etc.
    info = {k: json.loads((folder / f"{k}.json").read_text()) if (folder / f"{k}.json").exists() else {} for k in runs}
    ref = runs["supine"]
    ct = ref["frames"][0]

    # Liver triangles: STL facets -> indices of the simulation's surface vertices (frame 0 = STL vertices)
    tri = read_stl(folder / "liver_surface.stl")
    key = {tuple(np.round(p, 7)): i for i, p in enumerate(ct)}
    faces = [[key[tuple(np.round(p, 7))] for p in t] for t in tri]

    organs, body, closed = collection("Anatomy"), collection("Body (opened at the front)"), \
        collection("Body (closed)", hidden=True)
    for ply in sorted((folder / "scene").glob("*.ply")):
        name = ply.stem.replace("_", " ")
        v, f = read_ply(ply)
        rgba = hex_rgba(meta["colors"][ply.name], ALPHA.get(name, 1.0))
        mat = material(name, rgba)
        if name in CUT:
            mesh_object(name + " (closed)", v, f, closed, mat)
            ob = mesh_object(name, v, f, body, mat)
            cut_front(ob, z=0.0)
        else:
            ob = mesh_object(name, v, f, organs, mat)
            ob.hide_set(name in HIDDEN)
            ob.hide_render = name in HIDDEN

    ghost_coll = collection("Liver at the CT position (outline)")
    ghost = mesh_object("liver at CT position (outline)", ct, faces, ghost_coll,
                        material("liver CT ghost", (0.71, 0.33, 0.24, 0.18)))
    ghost.display_type = "WIRE"

    # Scenarios: the supine check shown raw; every other position / CO2 run as CT + (run - supine)
    fps_frames = 2
    def refname(k):                     # same model, intact ligaments (the CT is before anything was cut)
        lig = [p for p in k.split("_") if p.startswith("lig")]
        return "supine" + ("_" + lig[0].split("-")[0] if lig else "")
    shown = "tilt20up10left_co2_1500ml_lig" if "tilt20up10left_co2_1500ml_lig" in runs else "tilt20up10left_co2_1500ml"
    rel = {k: r["frames"] - runs[refname(k)]["frames"] + ct for k, r in runs.items()
           if k != refname(k) and refname(k) in runs and len(r["frames"]) == len(runs[refname(k)]["frames"])
           and "no_fluid" not in k}
    scale = max(2.0, max((float(np.percentile(np.linalg.norm(f[-1] - f[0], axis=1) * 1000, 99)) for f in rel.values()),
                         default=2.0))
    notes = {"colour_scale_mm": scale}
    order = [k for k in runs if k == refname(k) and "no_" not in k] + \
        sorted(rel, key=lambda k: ("lig" not in k, info[k].get("gas_ml", 0) > 0, info[k].get("head_up_deg", 0) > 0,
                                   info[k].get("gas_ml", 0), k))
    for k in order:
        frames = runs[k]["frames"] if k == refname(k) else rel[k]
        title = scenario_title(k, info[k])
        c = collection(title, hidden=(k != shown))
        ob, d = animated_liver(f"liver: {k}", faces, frames, c, fps_frames, scale_mm=scale)
        gravity_arrow(f"gravity: {k}", runs[k]["gravity_dir"] if "gravity_dir" in runs[k].files else (0, -1, 0), c)
        if "gas_level_m" in runs[k].files and np.isfinite(runs[k]["gas_level_m"]):
            gas_plane(f"gas level: {k}", -np.asarray(runs[k]["gravity_dir"]), float(runs[k]["gas_level_m"]), c)
        notes[k] = {"max_mm": float(d.max()), "mean_mm": float(d.mean())}
    for k, title in (("supine_no_fluid_800pts", "Earlier: supine, no support from surroundings (raw)"),
                     ("supine_no_collision", "Earlier: supine, pins only, no collisions (raw)")):
        if k in runs:
            c = collection(title, hidden=True)
            _, d = animated_liver(f"liver: {k}", faces, runs[k]["frames"], c, fps_frames,
                                  scale_mm=float(np.ceil(np.linalg.norm(runs[k]["frames"][-1] - ct, axis=1).max()
                                                         * 1000)))
            notes[k] = {"max_mm": float(d.max()), "mean_mm": float(d.mean())}

    gas_view(folder, len(ref["frames"]) * fps_frames)

    # Bed under the patient's back
    bed_z = meta["bed_y_m"] - 0.01
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -0.05, bed_z))
    bed = bpy.context.active_object
    bed.name = "bed"
    bed.scale = (0.7, 2.2, 1)
    bed.data.materials.append(material("bed", (0.32, 0.36, 0.40, 1)))

    # Camera from the patient's right side, level with the liver, so movement to the back and to the feet shows
    bpy.ops.object.camera_add(location=(0.75, 0.0, 0.05), rotation=(np.radians(88), 0, np.radians(90)))
    scene.camera = bpy.context.active_object
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 1))
    bpy.context.active_object.data.energy = 3.5
    world = bpy.data.worlds.new("world")
    world.color = (0.9, 0.9, 0.88)
    scene.world = world
    scene.frame_start, scene.frame_end = 1, (len(ref["frames"]) - 1) * fps_frames + 1
    scene.frame_current = scene.frame_end
    scene.render.fps = 10
    scene.render.engine = "BLENDER_EEVEE"
    for screen in bpy.data.screens:                 # open in material preview, so the colours show
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces[0].shading.type = "MATERIAL"
                area.spaces[0].clip_end = 100
    out = folder / "liver_positions.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print("NOTES", json.dumps(notes))
    print("SAVED", out)


main()
