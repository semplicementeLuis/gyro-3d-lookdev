import bpy
import bmesh
import math
import os
import random
import sys
import time
from mathutils import Vector, Matrix, Euler

BASE_DIR = "/home/luis/gyro-3d-lookdev"
TEX_DIR = os.path.join(BASE_DIR, "textures")
RENDER_DIR = os.path.join(BASE_DIR, "renders")
GLB_DIR = os.path.join(BASE_DIR, "glb")
os.makedirs(RENDER_DIR, exist_ok=True)
os.makedirs(GLB_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(samples=84, res=1024, glass_bounces=False, contrast="AgX - Punchy"):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    scene.cycles.max_bounces = 12 if glass_bounces else 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 8 if glass_bounces else 4
    scene.cycles.transmission_bounces = 12 if glass_bounces else 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_bounces = 2
    scene.cycles.sample_clamp_indirect = 8.0

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'

    scene.view_settings.view_transform = 'AgX'
    try:
        scene.view_settings.look = contrast
    except Exception:
        scene.view_settings.look = 'None'
    scene.view_settings.exposure = -0.15


def load_tex(name, colorspace='sRGB'):
    path = os.path.join(TEX_DIR, name)
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_studio_world(bg_rgb=(0.010, 0.012, 0.017), strip_strength=3.2, rainbow_strips=False):
    """Dark studio world: pure dark studio backdrop for camera rays, crisp softbox strips for glossy/glass reflections."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix_cam = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*bg_rgb, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'DIAGONAL' if rainbow_strips else 'X'
    wave.inputs["Scale"].default_value = 0.75 if rainbow_strips else 2.4
    wave.inputs["Distortion"].default_value = 0.35 if rainbow_strips else 0.0
    nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    if rainbow_strips:
        # Broad, silky luxury studio softbox gradient (zero zebra stripes!) with soft holographic pastel highlights
        cr.interpolation = 'B_SPLINE'
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.015, 0.020, 0.032, 1.0)
        cr.elements[1].position = 0.45
        cr.elements[1].color = (0.08, 0.14, 0.24, 1.0)
        e2 = cr.elements.new(0.68)
        e2.color = (0.38, 0.86, 1.0, 1.0)
        e3 = cr.elements.new(0.82)
        e3.color = (1.0, 0.99, 0.98, 1.0)
        e4 = cr.elements.new(0.92)
        e4.color = (0.98, 0.52, 0.96, 1.0)
    else:
        cr.elements[0].position = 0.0
        cr.elements[0].color = (0.015, 0.018, 0.024, 1.0)
        cr.elements[1].position = 0.78
        cr.elements[1].color = (0.06, 0.07, 0.09, 1.0)
        e2 = cr.elements.new(0.90)
        e2.color = (1.0, 0.98, 0.95, 1.0)

    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])

    bg_refl = nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Strength"].default_value = strip_strength
    nt.links.new(ramp.outputs["Color"], bg_refl.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_cam.inputs["Fac"])
    nt.links.new(bg_refl.outputs["Background"], mix_cam.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_cam.inputs[2])
    nt.links.new(mix_cam.outputs["Shader"], out.inputs["Surface"])


def add_area_light(name, loc, target, energy, size, size_y=None, color=(1.0, 1.0, 1.0), spread_deg=80):
    ldata = bpy.data.lights.new(name=name, type='AREA')
    ldata.energy = energy
    ldata.color = color
    if size_y is not None:
        ldata.shape = 'RECTANGLE'
        ldata.size = size
        ldata.size_y = size_y
    else:
        ldata.shape = 'DISK'
        ldata.size = size
    ldata.spread = math.radians(spread_deg)
    obj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    return obj


def add_studio_camera(loc, target, lens=65.0, fstop=7.1):
    cdata = bpy.data.cameras.new("Camera")
    cdata.lens = lens
    cdata.sensor_width = 36.0
    cdata.dof.use_dof = True
    cdata.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cdata.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new("Camera", cdata)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = cam
    return cam


def add_seamless_pedestal_floor(z_level=-1.14, base_color=(0.008, 0.010, 0.014), roughness=0.22,
                                metallic=0.10, radius=3.2):
    """
    Radial-alpha fading dark studio disk under the hero object:
    catches authentic contact shadows & colored crystal/chrome reflections directly beneath the fruit,
    while fading seamlessly to transparent at outer radius -> ZERO harsh horizon line!
    """
    bpy.ops.mesh.primitive_plane_add(size=radius * 2.0, location=(0.0, -0.15, z_level))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    mat = bpy.data.materials.new("StudioFloorFadeMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = 0.50

    # Smooth radial fade using UV distance from center (0.5, 0.5)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vec_math = nt.nodes.new("ShaderNodeVectorMath")
    vec_math.operation = 'DISTANCE'
    vec_math.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(tc.outputs["UV"], vec_math.inputs[0])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'EASE'
    ramp.color_ramp.elements[0].position = 0.14
    ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)  # solid floor directly under hero
    ramp.color_ramp.elements[1].position = 0.46
    ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)  # 100% transparent before edges!
    nt.links.new(vec_math.outputs["Value"], ramp.inputs["Fac"])

    nt.links.new(ramp.outputs["Color"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    floor.data.materials.append(mat)
    return floor


def set_smooth(obj, smooth=True):
    mesh = obj.data
    vals = [smooth] * len(mesh.polygons)
    mesh.polygons.foreach_set("use_smooth", vals)
    mesh.update()


# ==============================================================================
# PROCEDURAL 3D GEOMETRY BUILDERS
# ==============================================================================

def create_whole_watermelon(name="WatermelonWhole", segs_u=64, segs_v=40,
                            rx=1.02, ry=0.95, rz=0.92, ribbing=0.015, flat_crystal=False):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    for iv in range(segs_v + 1):
        v_t = iv / segs_v
        phi = v_t * math.pi
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        pole_indent = 1.0 - 0.045 * (abs(cos_p) ** 8) if not flat_crystal else 1.0

        ring = []
        for iu in range(segs_u + 1):
            u_t = iu / segs_u
            theta = u_t * 2.0 * math.pi
            rib = 1.0 + ribbing * math.cos(12.0 * theta) * (sin_p ** 2) if ribbing > 0 else 1.0
            x = rx * sin_p * math.cos(theta) * rib
            y = ry * sin_p * math.sin(theta) * rib
            z = rz * cos_p * pole_indent
            if not flat_crystal:
                z += 0.012 * math.sin(theta * 2.0) * sin_p
            vert = bm.verts.new((x, y, z))
            ring.append((vert, u_t, 1.0 - v_t))
        rings.append(ring)

    for iv in range(segs_v):
        for iu in range(segs_u):
            v00, u00, w00 = rings[iv][iu]
            v01, u01, w01 = rings[iv][iu + 1]
            v11, u11, w11 = rings[iv + 1][iu + 1]
            v10, u10, w10 = rings[iv + 1][iu]
            if iv == 0:
                try:
                    f = bm.faces.new((v00, v10, v11))
                    f.loops[0][uv_layer].uv = (0.5 * (u00 + u01), w00)
                    f.loops[1][uv_layer].uv = (u10, w10)
                    f.loops[2][uv_layer].uv = (u11, w11)
                except ValueError:
                    pass
            elif iv == segs_v - 1:
                try:
                    f = bm.faces.new((v00, v10, v01))
                    f.loops[0][uv_layer].uv = (u00, w00)
                    f.loops[1][uv_layer].uv = (0.5 * (u10 + u11), w10)
                    f.loops[2][uv_layer].uv = (u01, w01)
                except ValueError:
                    pass
            else:
                try:
                    f = bm.faces.new((v00, v10, v11, v01))
                    f.loops[0][uv_layer].uv = (u00, w00)
                    f.loops[1][uv_layer].uv = (u10, w10)
                    f.loops[2][uv_layer].uv = (u11, w11)
                    f.loops[3][uv_layer].uv = (u01, w01)
                except ValueError:
                    pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    set_smooth(obj, not flat_crystal)
    return obj


def create_curly_stem(name="WatermelonStem", base_z=0.87):
    curve_data = bpy.data.curves.new(name=name + "_Curve", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = 20
    curve_data.bevel_depth = 0.048
    curve_data.bevel_resolution = 8
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new('POLY')
    pts = []
    n_pts = 48
    for i in range(n_pts):
        t = i / (n_pts - 1)
        if t < 0.35:
            s = t / 0.35
            x = 0.08 * math.sin(s * math.pi * 0.65)
            y = -0.04 * s
            z = base_z - 0.03 + 0.24 * s
            rad = 1.50 - 0.55 * s
        else:
            s = (t - 0.35) / 0.65
            ang = s * math.pi * 2.55
            spiral_r = 0.16 * (1.0 - 0.55 * s)
            x = 0.075 + spiral_r * (1.0 - math.cos(ang)) + 0.11 * s
            y = -0.04 + 0.05 * math.sin(ang * 0.7)
            z = base_z + 0.21 + spiral_r * math.sin(ang) + 0.04 * s
            rad = 0.95 * (1.0 - 0.65 * s)
        pts.append((x, y, z, max(0.20, rad)))

    spline.points.add(len(pts) - 1)
    for i, (x, y, z, rad) in enumerate(pts):
        spline.points[i].co = (x, y, z, 1.0)
        spline.points[i].radius = rad

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target='MESH')
    obj = bpy.context.active_object
    obj.select_set(False)
    set_smooth(obj, True)
    return obj


def create_water_droplets(parent_melon, count=85, seed=101):
    rng = random.Random(seed)
    bm = bmesh.new()
    rx, ry, rz = 1.02, 0.95, 0.92
    for _ in range(count):
        theta = rng.uniform(-math.pi * 0.85, math.pi * 0.22)
        phi = rng.uniform(0.25, math.pi * 0.70)
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        rib = 1.0 + 0.014 * math.cos(12.0 * theta) * (sin_p ** 2)
        pos = Vector((rx * sin_p * math.cos(theta) * rib,
                      ry * sin_p * math.sin(theta) * rib,
                      rz * cos_p))
        nrm = Vector((pos.x / (rx * rx), pos.y / (ry * ry), pos.z / (rz * rz))).normalized()
        is_hero = rng.random() < 0.20
        drop_r = rng.uniform(0.025, 0.046) if is_hero else rng.uniform(0.009, 0.021)
        elong = rng.uniform(1.0, 1.32) if is_hero else rng.uniform(1.0, 1.15)
        quat = nrm.to_track_quat('Z', 'Y')
        mat = Matrix.Translation(pos - nrm * (drop_r * 0.16)) @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((drop_r, drop_r * elong, drop_r * 0.62, 1.0))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=mat)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("WaterDroplets")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("WaterDroplets", mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent_melon
    set_smooth(obj, True)
    return obj


def create_watermelon_wedge(name="WatermelonWedge", radius=0.80, half_thick_outer=0.22,
                            half_thick_apex=0.055, arc_deg=116.0, arc_segs=28,
                            flat_crystal=False):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    half_arc = math.radians(arc_deg * 0.5)
    arc_cy = 0.34
    r_levels = [0.0, 0.32, 0.64, 0.855, 0.935, 1.0] if not flat_crystal else [0.0, 0.45, 0.84, 0.93, 1.0]
    n_r = len(r_levels)

    def slice_pt(r_f, ang, side):
        thick = half_thick_apex + (half_thick_outer - half_thick_apex) * (r_f ** 0.85)
        if r_f >= 0.999:
            thick *= 0.92
        x = (r_f * radius) * math.sin(ang)
        z = arc_cy - (r_f * radius) * math.cos(ang)
        y = side * thick
        return (x, y, z)

    def face_uv(r_f, ang):
        u = 0.5 + 0.44 * r_f * math.sin(ang)
        v = 0.5 - 0.44 * r_f * math.cos(ang)
        return (u, v)

    grids = {}
    for side in (1, -1):
        grid = []
        apex_v = bm.verts.new(slice_pt(0.0, 0.0, side))
        grid.append([apex_v] * (arc_segs + 1))
        for ir in range(1, n_r):
            r_f = r_levels[ir]
            row = []
            for ia in range(arc_segs + 1):
                ang = -half_arc + (2.0 * half_arc) * (ia / arc_segs)
                row.append(bm.verts.new(slice_pt(r_f, ang, side)))
            grid.append(row)
        grids[side] = grid

    for side in (1, -1):
        grid = grids[side]
        for ir in range(n_r - 1):
            r0, r1 = r_levels[ir], r_levels[ir + 1]
            mat_idx = 2 if r1 <= 0.86 else (1 if r1 <= 0.94 else 0)
            for ia in range(arc_segs):
                a0 = -half_arc + (2.0 * half_arc) * (ia / arc_segs)
                a1 = -half_arc + (2.0 * half_arc) * ((ia + 1) / arc_segs)
                if ir == 0:
                    verts = (grid[0][0], grid[1][ia], grid[1][ia + 1]) if side == 1 else (grid[0][0], grid[1][ia + 1], grid[1][ia])
                    uvs = (face_uv(0, 0), face_uv(r1, a0), face_uv(r1, a1)) if side == 1 else (face_uv(0, 0), face_uv(r1, a1), face_uv(r1, a0))
                else:
                    if side == 1:
                        verts = (grid[ir][ia], grid[ir + 1][ia], grid[ir + 1][ia + 1], grid[ir][ia + 1])
                        uvs = (face_uv(r0, a0), face_uv(r1, a0), face_uv(r1, a1), face_uv(r0, a1))
                    else:
                        verts = (grid[ir][ia + 1], grid[ir + 1][ia + 1], grid[ir + 1][ia], grid[ir][ia])
                        uvs = (face_uv(r0, a1), face_uv(r1, a1), face_uv(r1, a0), face_uv(r0, a0))
                try:
                    f = bm.faces.new(verts)
                    f.material_index = mat_idx
                    for loop, uv in zip(f.loops, uvs):
                        loop[uv_layer].uv = uv
                except ValueError:
                    pass

    mid_ring = []
    for ia in range(arc_segs + 1):
        ang = -half_arc + (2.0 * half_arc) * (ia / arc_segs)
        x = (radius * 1.035) * math.sin(ang)
        z = arc_cy - (radius * 1.035) * math.cos(ang)
        mid_ring.append(bm.verts.new((x, 0.0, z)))

    fg, bg = grids[1], grids[-1]
    for ia in range(arc_segs):
        u0 = ia / arc_segs * 0.45
        u1 = (ia + 1) / arc_segs * 0.45
        f1 = bm.faces.new((fg[n_r - 1][ia], mid_ring[ia], mid_ring[ia + 1], fg[n_r - 1][ia + 1]))
        f1.material_index = 0
        for loop, uv in zip(f1.loops, [(u0, 0.2), (u0, 0.5), (u1, 0.5), (u1, 0.2)]):
            loop[uv_layer].uv = uv
        f2 = bm.faces.new((mid_ring[ia], bg[n_r - 1][ia], bg[n_r - 1][ia + 1], mid_ring[ia + 1]))
        f2.material_index = 0
        for loop, uv in zip(f2.loops, [(u0, 0.5), (u0, 0.8), (u1, 0.8), (u1, 0.5)]):
            loop[uv_layer].uv = uv

    for edge_idx, reverse in ((0, True), (arc_segs, False)):
        for ir in range(n_r - 1):
            r0, r1 = r_levels[ir], r_levels[ir + 1]
            mat_idx = 2 if r1 <= 0.86 else (1 if r1 <= 0.94 else 0)
            v_f0, v_f1 = fg[ir][edge_idx], fg[ir + 1][edge_idx]
            v_b0, v_b1 = bg[ir][edge_idx], bg[ir + 1][edge_idx]
            verts = (v_f0, v_b0, v_b1, v_f1) if reverse else (v_f0, v_f1, v_b1, v_b0)
            try:
                f = bm.faces.new(verts)
                f.material_index = mat_idx
                for loop, uv in zip(f.loops, [(r0, 0.3), (r0, 0.7), (r1, 0.7), (r1, 0.3)]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass
        v_fm, v_bm, v_m = fg[n_r - 1][edge_idx], bg[n_r - 1][edge_idx], mid_ring[edge_idx]
        try:
            f = bm.faces.new((v_fm, v_bm, v_m) if reverse else (v_fm, v_m, v_bm))
            f.material_index = 0
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    set_smooth(obj, not flat_crystal)
    if not flat_crystal:
        bev = obj.modifiers.new("JuicyBevel", 'BEVEL')
        bev.width = 0.012
        bev.segments = 2
        bev.limit_method = 'ANGLE'
        bev.angle_limit = math.radians(38)
    return obj


def create_wedge_seeds(parent_wedge, radius=0.80, half_thick_outer=0.22, half_thick_apex=0.055,
                       arc_deg=116.0, flat_crystal=False, seed_rng=77):
    rng = random.Random(seed_rng)
    bm = bmesh.new()
    arc_cy = 0.34
    half_arc = math.radians(arc_deg * 0.5)

    seed_coords = []
    for k in range(8):
        t = (k + 0.5) / 8.0
        ang = -half_arc * 0.76 + t * (2.0 * half_arc * 0.76) + rng.uniform(-0.04, 0.04)
        seed_coords.append((rng.uniform(0.60, 0.72), ang))
    for k in range(5):
        t = (k + 0.5) / 5.0
        ang = -half_arc * 0.60 + t * (2.0 * half_arc * 0.60) + rng.uniform(-0.05, 0.05)
        seed_coords.append((rng.uniform(0.36, 0.50), ang))

    for side in (1, -1):
        for r_f, ang in seed_coords:
            thick = half_thick_apex + (half_thick_outer - half_thick_apex) * (r_f ** 0.85)
            x = (r_f * radius) * math.sin(ang)
            z = arc_cy - (r_f * radius) * math.cos(ang)
            y = side * (thick * 0.42 if flat_crystal else (thick + 0.002))

            dir_to_apex = Vector((-math.sin(ang), 0.0, math.cos(ang))).normalized()
            rot_y = math.atan2(-dir_to_apex.x, dir_to_apex.z)
            s_len = rng.uniform(0.046, 0.058)
            s_wid = s_len * 0.54
            s_dep = s_len * (0.42 if flat_crystal else 0.34)

            if flat_crystal:
                m = (Matrix.Translation((x, y, z))
                     @ Euler((0.0, rot_y, 0.0), 'XYZ').to_matrix().to_4x4()
                     @ Matrix.Diagonal((s_wid, s_dep, s_len, 1.0)))
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=m)
            else:
                ret = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=8, radius=1.0)
                rot_m = Euler((0.0, rot_y, rng.uniform(-0.1, 0.1)), 'XYZ').to_matrix().to_4x4()
                for v in ret['verts']:
                    taper = 1.0 - 0.55 * max(0.0, v.co.z)
                    local = Vector((v.co.x * s_wid * taper, v.co.y * s_dep, v.co.z * s_len))
                    v.co = Vector((x, y, z)) + (rot_m @ local)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("WedgeSeeds")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("WedgeSeeds", mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent_wedge
    set_smooth(obj, not flat_crystal)
    return obj


def create_chrome_cutaway_watermelon(name="ChromeCutawayMelon"):
    """Sculpted liquid-chrome watermelon sphere with a crisp 96-deg cutaway revealing glowing ruby-glass core & obsidian pearl seeds."""
    import numpy as np
    theta_cut = math.radians(46.0)
    theta_start = theta_cut
    theta_end = 2.0 * math.pi - theta_cut

    h_img = bpy.data.images.load(os.path.join(TEX_DIR, "tex_10_rind_height.png"), check_existing=True)
    hw, hh = h_img.size
    h_arr = np.array(h_img.pixels[:], dtype=np.float32).reshape((hh, hw, 4))[..., 0]

    def sample_h(u, v):
        return float(h_arr[int(v * (hh - 1)) % hh, int(u * (hw - 1)) % hw])

    bm_shell = bmesh.new()
    uv_shell = bm_shell.loops.layers.uv.new("UVMap")
    u_steps = 88
    v_steps = 56

    # Smooth rolled thick chrome bezel rim around the cutaway!
    u_samples = [
        ("lip", theta_start, 0.87, 0.02),
        ("lip", theta_start - 0.018, 0.94, 0.015),
        ("lip", theta_start - 0.010, 0.99, 0.01),
    ]
    for iu in range(u_steps + 1):
        t = iu / u_steps
        th = theta_start + t * (theta_end - theta_start)
        u_samples.append(("outer", th, 1.0, th / (2.0 * math.pi)))
    u_samples.extend([
        ("lip", theta_end + 0.010, 0.99, 0.99),
        ("lip", theta_end + 0.018, 0.94, 0.985),
        ("lip", theta_end, 0.87, 0.98),
    ])

    shell_rings = []
    for iv in range(v_steps + 1):
        v_t = iv / v_steps
        phi = 0.03 + v_t * (math.pi - 0.06)
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        ring = []
        for kind, th, r_base, u_uv in u_samples:
            if kind == "outer":
                h_val = sample_h(u_uv % 1.0, 1.0 - v_t)
                edge_dist = min(th - theta_start, theta_end - th)
                edge_fade = min(1.0, edge_dist / 0.16)
                r = r_base + 0.034 * (h_val - 0.5) * (sin_p ** 1.4) * edge_fade
            else:
                r = r_base
            x = r * sin_p * math.cos(th)
            y = r * sin_p * math.sin(th)
            z = r * 0.96 * cos_p
            ring.append((bm_shell.verts.new((x, y, z)), u_uv, 1.0 - v_t))
        shell_rings.append(ring)

    n_u_ext = len(u_samples)
    for iv in range(v_steps):
        for iu in range(n_u_ext - 1):
            v00, u00, w00 = shell_rings[iv][iu]
            v01, u01, w01 = shell_rings[iv][iu + 1]
            v11, u11, w11 = shell_rings[iv + 1][iu + 1]
            v10, u10, w10 = shell_rings[iv + 1][iu]
            f = bm_shell.faces.new((v00, v10, v11, v01))
            f.loops[0][uv_shell].uv = (u00, w00)
            f.loops[1][uv_shell].uv = (u10, w10)
            f.loops[2][uv_shell].uv = (u11, w11)
            f.loops[3][uv_shell].uv = (u01, w01)

    bmesh.ops.recalc_face_normals(bm_shell, faces=bm_shell.faces)
    mesh_shell = bpy.data.meshes.new(name + "_ChromeShell")
    bm_shell.to_mesh(mesh_shell)
    bm_shell.free()
    obj_shell = bpy.data.objects.new(name + "_ChromeShell", mesh_shell)
    bpy.context.collection.objects.link(obj_shell)
    set_smooth(obj_shell, True)

    # Ruby Glass Core
    bm_flesh = bmesh.new()
    uv_flesh = bm_flesh.loops.layers.uv.new("UVMap")
    s_steps = 44
    flesh_rings = []
    for iv in range(v_steps + 1):
        v_t = iv / v_steps
        phi = 0.03 + v_t * (math.pi - 0.06)
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        z = 0.96 * 0.90 * cos_p
        ring = []
        for is_idx in range(s_steps + 1):
            s = (is_idx / s_steps) * 2.0 - 1.0
            r_rad = 0.90 * sin_p * math.sqrt(s * s + 0.025) / math.sqrt(1.025)
            blend = 0.5 + 0.5 * math.tanh(s * 6.0)
            th = theta_cut * (1.0 - 2.0 * blend)
            pillow = 0.032 * math.sin(abs(s) * math.pi) * sin_p
            x = r_rad * math.cos(th) + pillow
            y = r_rad * math.sin(th)
            vert = bm_flesh.verts.new((x, y, z))
            ring.append((vert, 0.5 + 0.44 * s * sin_p, 0.5 + 0.44 * cos_p))
        flesh_rings.append(ring)

    for iv in range(v_steps):
        for is_idx in range(s_steps):
            v00, u00, w00 = flesh_rings[iv][is_idx]
            v01, u01, w01 = flesh_rings[iv][is_idx + 1]
            v11, u11, w11 = flesh_rings[iv + 1][is_idx + 1]
            v10, u10, w10 = flesh_rings[iv + 1][is_idx]
            f = bm_flesh.faces.new((v00, v01, v11, v10))
            f.loops[0][uv_flesh].uv = (u00, w00)
            f.loops[1][uv_flesh].uv = (u01, w01)
            f.loops[2][uv_flesh].uv = (u11, w11)
            f.loops[3][uv_flesh].uv = (u10, w10)

    bmesh.ops.recalc_face_normals(bm_flesh, faces=bm_flesh.faces)
    mesh_flesh = bpy.data.meshes.new(name + "_RubyCore")
    bm_flesh.to_mesh(mesh_flesh)
    bm_flesh.free()
    obj_flesh = bpy.data.objects.new(name + "_RubyCore", mesh_flesh)
    bpy.context.collection.objects.link(obj_flesh)
    obj_flesh.parent = obj_shell
    set_smooth(obj_flesh, True)

    # Obsidian-Pearl 3D Seeds
    rng = random.Random(1010)
    bm_seeds = bmesh.new()
    for wall_sign in (-1.0, 1.0):
        th_wall = -wall_sign * theta_cut
        wall_nrm = Vector((math.sin(theta_cut), wall_sign * math.cos(theta_cut), 0.0)).normalized()
        for row_r in (0.42, 0.66):
            n_seeds = 6 if row_r < 0.5 else 9
            for k in range(n_seeds):
                t = (k + 0.5) / n_seeds
                phi = 0.44 + t * (math.pi - 0.88) + rng.uniform(-0.05, 0.05)
                sin_p, cos_p = math.sin(phi), math.cos(phi)
                rr = row_r * 0.89 * sin_p + rng.uniform(-0.025, 0.025)
                pos = Vector((
                    rr * math.cos(th_wall) + 0.024 * sin_p,
                    rr * math.sin(th_wall),
                    0.96 * 0.90 * cos_p
                )) + wall_nrm * 0.008

                to_center = Vector((-math.cos(th_wall), -math.sin(th_wall), -0.3 * cos_p)).normalized()
                s_len = rng.uniform(0.052, 0.066)
                s_wid = s_len * 0.54
                s_dep = s_len * 0.40

                ret = bmesh.ops.create_uvsphere(bm_seeds, u_segments=12, v_segments=8, radius=1.0)
                z_ax = to_center
                x_ax = wall_nrm.cross(z_ax).normalized()
                y_ax = z_ax.cross(x_ax).normalized()
                basis = Matrix((
                    (x_ax.x, y_ax.x, z_ax.x, 0.0),
                    (x_ax.y, y_ax.y, z_ax.y, 0.0),
                    (x_ax.z, y_ax.z, z_ax.z, 0.0),
                    (0.0, 0.0, 0.0, 1.0)
                ))
                for v in ret['verts']:
                    taper = 1.0 - 0.5 * max(0.0, v.co.z)
                    local = Vector((v.co.x * s_wid * taper, v.co.y * s_dep, v.co.z * s_len))
                    v.co = pos + (basis @ local)

    bmesh.ops.recalc_face_normals(bm_seeds, faces=bm_seeds.faces)
    mesh_seeds = bpy.data.meshes.new(name + "_ObsidianSeeds")
    bm_seeds.to_mesh(mesh_seeds)
    bm_seeds.free()
    obj_seeds = bpy.data.objects.new(name + "_ObsidianSeeds", mesh_seeds)
    bpy.context.collection.objects.link(obj_seeds)
    obj_seeds.parent = obj_shell
    set_smooth(obj_seeds, True)

    return obj_shell, obj_flesh, obj_seeds


# ==============================================================================
# FIXED INVERTED-HULL SUMI-E INK OUTLINE SHADER
# ==============================================================================
def make_ink_outline_material(name="SumiInkOutline"):
    """
    Camera-only backface-culled Sumi-e black ink material for inverted-hull outlines.
    Shadow/diffuse/glossy rays pass 100% transparently through the hull so the inner painted mesh
    receives full studio lighting with ZERO self-shadowing!
    Only Camera Rays hitting the silhouette back-shell (Backfacing=0 & IsCameraRay=1) render black ink!
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    ink = nt.nodes.new("ShaderNodeEmission")
    ink.inputs["Color"].default_value = (0.005, 0.004, 0.004, 1.0)
    ink.inputs["Strength"].default_value = 1.0

    # show_ink = (1 - Backfacing) * IsCameraRay
    inv_bf = nt.nodes.new("ShaderNodeMath")
    inv_bf.operation = 'SUBTRACT'
    inv_bf.inputs[0].default_value = 1.0
    nt.links.new(geom.outputs["Backfacing"], inv_bf.inputs[1])

    show_ink = nt.nodes.new("ShaderNodeMath")
    show_ink.operation = 'MULTIPLY'
    nt.links.new(inv_bf.outputs["Value"], show_ink.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], show_ink.inputs[1])

    nt.links.new(show_ink.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(ink.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def add_sumi_outline(obj, ink_mat, thickness=0.026):
    slot_idx = len(obj.data.materials)
    obj.data.materials.append(ink_mat)
    sol = obj.modifiers.new("SumiOutline", 'SOLIDIFY')
    sol.thickness = thickness
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.material_offset = slot_idx
    sol.use_rim = False


def export_glb(filename):
    path = os.path.join(GLB_DIR, filename)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH' and obj.name != "StudioFloor":
            obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
    )
    print(f"Exported GLB: {path}")


# ==============================================================================
# SCENE 01: STYLIZED 3D (NINTENDO / PIXAR) — REFINED
# ==============================================================================
def render_style_01():
    print("\n=== RENDERING STYLE 01: 3D STILIZZATO (NINTENDO / PIXAR) ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=84, res=1024, glass_bounces=False, contrast="AgX - Punchy")
    setup_studio_world(bg_rgb=(0.011, 0.014, 0.020), strip_strength=1.8, rainbow_strips=False)

    # Rich Pixar Rind
    mat_rind = bpy.data.materials.new("Style01_Rind")
    mat_rind.use_nodes = True
    nt = mat_rind.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = load_tex("tex_01_rind_clean.png", 'sRGB')
    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = load_tex("tex_01_rind_rough.png", 'Non-Color')
    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.image = load_tex("tex_01_rind_bump.png", 'Non-Color')

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.24
    hsv.inputs["Value"].default_value = 0.68
    nt.links.new(tex_c.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.42
    bsdf.inputs["Coat Roughness"].default_value = 0.16
    bsdf.inputs["Subsurface Weight"].default_value = 0.06

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(tex_b.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Creamy-Mint Pith
    mat_pith = bpy.data.materials.new("Style01_Pith")
    mat_pith.use_nodes = True
    bsdf_p = mat_pith.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = (0.78, 0.88, 0.60, 1.0)
    bsdf_p.inputs["Roughness"].default_value = 0.28
    bsdf_p.inputs["Subsurface Weight"].default_value = 0.35
    bsdf_p.inputs["Coat Weight"].default_value = 0.30

    # Deep Juicy Ruby Flesh (richer crimson under AgX!)
    mat_flesh = bpy.data.materials.new("Style01_Flesh")
    mat_flesh.use_nodes = True
    ntf = mat_flesh.node_tree
    bsdf_f = ntf.nodes["Principled BSDF"]
    tex_fc = ntf.nodes.new("ShaderNodeTexImage")
    tex_fc.image = load_tex("tex_01_flesh_clean.png", 'sRGB')
    tex_fb = ntf.nodes.new("ShaderNodeTexImage")
    tex_fb.image = load_tex("tex_01_flesh_bump.png", 'Non-Color')

    hsv_f = ntf.nodes.new("ShaderNodeHueSaturation")
    hsv_f.inputs["Hue"].default_value = 0.492
    hsv_f.inputs["Saturation"].default_value = 1.38
    hsv_f.inputs["Value"].default_value = 0.52
    ntf.links.new(tex_fc.outputs["Color"], hsv_f.inputs["Color"])
    ntf.links.new(hsv_f.outputs["Color"], bsdf_f.inputs["Base Color"])

    bsdf_f.inputs["Roughness"].default_value = 0.14
    bsdf_f.inputs["Coat Weight"].default_value = 0.90
    bsdf_f.inputs["Coat Roughness"].default_value = 0.05
    bsdf_f.inputs["Subsurface Weight"].default_value = 0.42
    bsdf_f.inputs["Subsurface Scale"].default_value = 0.06
    bsdf_f.inputs["Subsurface Radius"].default_value = (1.0, 0.12, 0.08)

    bump_f = ntf.nodes.new("ShaderNodeBump")
    bump_f.inputs["Strength"].default_value = 0.26
    bump_f.inputs["Distance"].default_value = 0.008
    ntf.links.new(tex_fb.outputs["Color"], bump_f.inputs["Height"])
    ntf.links.new(bump_f.outputs["Normal"], bsdf_f.inputs["Normal"])

    # Stem, Seed, Water Droplets
    mat_stem = bpy.data.materials.new("Style01_Stem")
    mat_stem.use_nodes = True
    bsdf_st = mat_stem.node_tree.nodes["Principled BSDF"]
    bsdf_st.inputs["Base Color"].default_value = (0.14, 0.32, 0.06, 1.0)
    bsdf_st.inputs["Roughness"].default_value = 0.34
    bsdf_st.inputs["Subsurface Weight"].default_value = 0.20
    bsdf_st.inputs["Coat Weight"].default_value = 0.25

    mat_seed = bpy.data.materials.new("Style01_Seed")
    mat_seed.use_nodes = True
    bsdf_s = mat_seed.node_tree.nodes["Principled BSDF"]
    bsdf_s.inputs["Base Color"].default_value = (0.032, 0.012, 0.005, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.06
    bsdf_s.inputs["Coat Weight"].default_value = 1.0
    bsdf_s.inputs["Coat Roughness"].default_value = 0.02

    mat_drop = bpy.data.materials.new("Style01_WaterDrop")
    mat_drop.use_nodes = True
    bsdf_d = mat_drop.node_tree.nodes["Principled BSDF"]
    bsdf_d.inputs["Base Color"].default_value = (0.98, 1.0, 1.0, 1.0)
    bsdf_d.inputs["Roughness"].default_value = 0.015
    bsdf_d.inputs["IOR"].default_value = 1.333
    bsdf_d.inputs["Transmission Weight"].default_value = 0.98

    # Build & Frame Cleanly
    melon = create_whole_watermelon("Melon01_Whole", rx=1.02, ry=0.95, rz=0.93, ribbing=0.014)
    melon.data.materials.append(mat_rind)
    melon.location = (-0.30, 0.14, 0.02)
    melon.rotation_euler = (math.radians(8), math.radians(-16), math.radians(24))

    stem = create_curly_stem("Melon01_Stem", base_z=0.90)
    stem.data.materials.append(mat_stem)
    stem.parent = melon

    drops = create_water_droplets(melon, count=90, seed=101)
    drops.data.materials.append(mat_drop)

    wedge = create_watermelon_wedge("Melon01_Wedge", radius=0.80, half_thick_outer=0.22, half_thick_apex=0.055, arc_deg=116.0)
    wedge.data.materials.append(mat_rind)
    wedge.data.materials.append(mat_pith)
    wedge.data.materials.append(mat_flesh)
    wedge.location = (0.58, -0.66, -0.36)
    wedge.rotation_euler = (math.radians(-6), math.radians(14), math.radians(160))

    seeds = create_wedge_seeds(wedge, radius=0.80, half_thick_outer=0.22, half_thick_apex=0.055, arc_deg=116.0)
    seeds.data.materials.append(mat_seed)

    add_seamless_pedestal_floor(z_level=-1.12, base_color=(0.012, 0.015, 0.022), roughness=0.40, radius=3.6)

    # Studio Lighting
    add_area_light("KeyLight", loc=(-3.4, -4.2, 3.6), target=(0.05, -0.2, 0.0), energy=220, size=2.6, color=(1.0, 0.97, 0.92), spread_deg=68)
    add_area_light("RimCool", loc=(2.8, 3.4, 2.8), target=(-0.1, 0.0, 0.0), energy=240, size=2.2, color=(0.76, 0.94, 1.0), spread_deg=62)
    add_area_light("FillSoft", loc=(3.8, -3.0, 0.7), target=(0.3, -0.3, -0.1), energy=55, size=2.8, color=(1.0, 0.90, 0.85), spread_deg=90)

    # Pulled back to frame full melon + curly stem + full wedge cleanly!
    add_studio_camera(loc=(0.14, -5.95, 0.65), target=(0.10, -0.10, -0.02), lens=65.0, fstop=7.1)

    export_glb("watermelon_01_stylized.glb")
    out_path = os.path.join(RENDER_DIR, "render_01_3d_stylized.png")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Style 01 rendered in {time.time() - t0:.1f}s -> {out_path}")


# ==============================================================================
# SCENE 06: UKIYO-E / SUMI-E INK & GOLD LEAF (OKAMI) — FIXED & REFINED
# ==============================================================================
def render_style_06():
    print("\n=== RENDERING STYLE 06: UKIYO-E / SUMI-E INK & GOLD LEAF ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=84, res=1024, glass_bounces=False, contrast="AgX - Medium High Contrast")
    setup_studio_world(bg_rgb=(0.016, 0.014, 0.012), strip_strength=2.2, rainbow_strips=False)

    ink_mat = make_ink_outline_material("Style06_SumiInk")

    # Ukiyo-e Washi Malachite + Real Metallic Kintsugi Gold Leaf!
    mat_rind = bpy.data.materials.new("Style06_Rind")
    mat_rind.use_nodes = True
    nt = mat_rind.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    # Tile 2x horizontally for rich multi-stripe Japanese brushwork wrap!
    tc6 = nt.nodes.new("ShaderNodeTexCoord")
    mp6 = nt.nodes.new("ShaderNodeMapping")
    mp6.inputs["Scale"].default_value = (2.0, 1.0, 1.0)
    nt.links.new(tc6.outputs["UV"], mp6.inputs["Vector"])

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = load_tex("tex_06_rind_clean.png", 'sRGB')
    nt.links.new(mp6.outputs["Vector"], tex_c.inputs["Vector"])
    tex_g = nt.nodes.new("ShaderNodeTexImage")
    tex_g.image = load_tex("tex_06_rind_gold.png", 'Non-Color')
    nt.links.new(mp6.outputs["Vector"], tex_g.inputs["Vector"])
    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.image = load_tex("tex_06_rind_bump.png", 'Non-Color')
    nt.links.new(mp6.outputs["Vector"], tex_b.inputs["Vector"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.28
    hsv.inputs["Value"].default_value = 0.54
    nt.links.new(tex_c.outputs["Color"], hsv.inputs["Color"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = 'RGBA'
    mix_col.inputs[7].default_value = (1.0, 0.78, 0.24, 1.0)
    nt.links.new(tex_g.outputs["Color"], mix_col.inputs["Factor"])
    nt.links.new(hsv.outputs["Color"], mix_col.inputs[6])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(tex_g.outputs["Color"], bsdf.inputs["Metallic"])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.82
    map_r.inputs["To Max"].default_value = 0.12
    nt.links.new(tex_g.outputs["Color"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Warm gold shimmer on gold leaf flecks!
    nt.links.new(tex_g.outputs["Color"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.76, 0.22, 1.0)
    mul_em = nt.nodes.new("ShaderNodeMath")
    mul_em.operation = 'MULTIPLY'
    mul_em.inputs[1].default_value = 0.95
    nt.links.new(tex_g.outputs["Color"], mul_em.inputs[0])
    nt.links.new(mul_em.outputs["Value"], bsdf.inputs["Emission Strength"])

    bsdf.inputs["Sheen Weight"].default_value = 0.30
    bsdf.inputs["Sheen Roughness"].default_value = 0.45
    bsdf.inputs["Sheen Tint"].default_value = (0.98, 0.80, 0.36, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(tex_b.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Pale Washi Cream Pith
    mat_pith = bpy.data.materials.new("Style06_Pith")
    mat_pith.use_nodes = True
    bsdf_p = mat_pith.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = (0.76, 0.72, 0.54, 1.0)
    bsdf_p.inputs["Roughness"].default_value = 0.80

    # Deep Vermilion Watercolor Flesh + Kintsugi Gold Flecks
    mat_flesh = bpy.data.materials.new("Style06_Flesh")
    mat_flesh.use_nodes = True
    ntf = mat_flesh.node_tree
    bsdf_f = ntf.nodes["Principled BSDF"]
    tex_fc = ntf.nodes.new("ShaderNodeTexImage")
    tex_fc.image = load_tex("tex_06_flesh_clean.png", 'sRGB')
    tex_fg = ntf.nodes.new("ShaderNodeTexImage")
    tex_fg.image = load_tex("tex_06_flesh_gold.png", 'Non-Color')
    tex_fb = ntf.nodes.new("ShaderNodeTexImage")
    tex_fb.image = load_tex("tex_06_flesh_bump.png", 'Non-Color')

    hsv_fl = ntf.nodes.new("ShaderNodeHueSaturation")
    hsv_fl.inputs["Saturation"].default_value = 1.35
    hsv_fl.inputs["Value"].default_value = 0.52
    ntf.links.new(tex_fc.outputs["Color"], hsv_fl.inputs["Color"])
    ntf.links.new(hsv_fl.outputs["Color"], bsdf_f.inputs["Base Color"])
    ntf.links.new(tex_fg.outputs["Color"], bsdf_f.inputs["Metallic"])
    map_rf = ntf.nodes.new("ShaderNodeMapRange")
    map_rf.inputs["To Min"].default_value = 0.72
    map_rf.inputs["To Max"].default_value = 0.12
    ntf.links.new(tex_fg.outputs["Color"], map_rf.inputs["Value"])
    ntf.links.new(map_rf.outputs["Result"], bsdf_f.inputs["Roughness"])

    bsdf_f.inputs["Emission Color"].default_value = (1.0, 0.76, 0.24, 1.0)
    mul_ef = ntf.nodes.new("ShaderNodeMath")
    mul_ef.operation = 'MULTIPLY'
    mul_ef.inputs[1].default_value = 0.90
    ntf.links.new(tex_fg.outputs["Color"], mul_ef.inputs[0])
    ntf.links.new(mul_ef.outputs["Value"], bsdf_f.inputs["Emission Strength"])

    bump_f = ntf.nodes.new("ShaderNodeBump")
    bump_f.inputs["Strength"].default_value = 0.22
    bump_f.inputs["Distance"].default_value = 0.008
    ntf.links.new(tex_fb.outputs["Color"], bump_f.inputs["Height"])
    ntf.links.new(bump_f.outputs["Normal"], bsdf_f.inputs["Normal"])

    # Sumi Stem & Ink-Black Seeds
    mat_stem = bpy.data.materials.new("Style06_Stem")
    mat_stem.use_nodes = True
    bsdf_st = mat_stem.node_tree.nodes["Principled BSDF"]
    bsdf_st.inputs["Base Color"].default_value = (0.09, 0.19, 0.08, 1.0)
    bsdf_st.inputs["Roughness"].default_value = 0.78

    mat_seed = bpy.data.materials.new("Style06_Seed")
    mat_seed.use_nodes = True
    bsdf_s = mat_seed.node_tree.nodes["Principled BSDF"]
    bsdf_s.inputs["Base Color"].default_value = (0.008, 0.007, 0.007, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.35

    # Build Meshes + Fixed Inverted-Hull Sumi-e Brush Outlines!
    melon = create_whole_watermelon("Melon06_Whole", rx=0.99, ry=0.96, rz=0.94, ribbing=0.012)
    melon.data.materials.append(mat_rind)
    add_sumi_outline(melon, ink_mat, thickness=0.030)
    melon.location = (-0.28, 0.14, 0.02)
    melon.rotation_euler = (math.radians(8), math.radians(-10), math.radians(18))

    stem = create_curly_stem("Melon06_Stem", base_z=0.91)
    stem.data.materials.append(mat_stem)
    add_sumi_outline(stem, ink_mat, thickness=0.015)
    stem.parent = melon

    wedge = create_watermelon_wedge("Melon06_Wedge", radius=0.80, half_thick_outer=0.20, half_thick_apex=0.055, arc_deg=118.0)
    wedge.data.materials.append(mat_rind)
    wedge.data.materials.append(mat_pith)
    wedge.data.materials.append(mat_flesh)
    add_sumi_outline(wedge, ink_mat, thickness=0.024)
    wedge.location = (0.58, -0.66, -0.36)
    wedge.rotation_euler = (math.radians(-6), math.radians(12), math.radians(162))

    seeds = create_wedge_seeds(wedge, radius=0.80, half_thick_outer=0.20, half_thick_apex=0.055, arc_deg=118.0)
    seeds.data.materials.append(mat_seed)

    add_seamless_pedestal_floor(z_level=-1.12, base_color=(0.004, 0.0035, 0.003), roughness=0.78, radius=3.4)

    # Moody Warm Washi & Golden Kintsugi Rim Lighting (rich deep Japanese pigments!)
    add_area_light("KeyWarm", loc=(-3.4, -4.0, 3.2), target=(0.08, -0.2, 0.0), energy=155, size=3.2, color=(1.0, 0.94, 0.84), spread_deg=68)
    add_area_light("GoldRimLeft", loc=(-3.8, 2.2, 2.2), target=(-0.2, 0.0, 0.0), energy=190, size=1.8, color=(1.0, 0.78, 0.28), spread_deg=52)
    add_area_light("GoldRimRight", loc=(3.6, 2.4, 2.4), target=(0.2, -0.2, 0.0), energy=160, size=1.8, color=(1.0, 0.84, 0.38), spread_deg=52)
    add_area_light("SoftFill", loc=(3.4, -3.6, 0.8), target=(0.3, -0.3, -0.1), energy=45, size=3.4, color=(1.0, 0.88, 0.82), spread_deg=85)

    add_studio_camera(loc=(0.14, -5.95, 0.62), target=(0.10, -0.10, -0.02), lens=65.0, fstop=7.1)

    export_glb("watermelon_06_ukiyoe.glb")
    out_path = os.path.join(RENDER_DIR, "render_06_ukiyoe.png")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Style 06 rendered in {time.time() - t0:.1f}s -> {out_path}")


# ==============================================================================
# SCENE 08: FACETED LOW-POLY TRANSLUCENT CRYSTAL GEM — REFINED
# ==============================================================================
def render_style_08():
    print("\n=== RENDERING STYLE 08: CRISTALLO LOW-POLY SFACCETTATO ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=96, res=1024, glass_bounces=True, contrast="AgX - Punchy")
    setup_studio_world(bg_rgb=(0.006, 0.009, 0.014), strip_strength=4.2, rainbow_strips=False)

    # Emerald Crystal Material
    mat_emerald = bpy.data.materials.new("Style08_EmeraldCrystal")
    mat_emerald.use_nodes = True
    nt = mat_emerald.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = load_tex("tex_08_rind_clean.png", 'sRGB')
    tex_c.interpolation = 'Closest'
    nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.028
    bsdf.inputs["IOR"].default_value = 1.62
    bsdf.inputs["Transmission Weight"].default_value = 0.94
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.01
    bsdf.inputs["Emission Color"].default_value = (0.04, 0.60, 0.28, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.05

    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (0.10, 0.86, 0.40, 1.0)
    vol.inputs["Density"].default_value = 2.8
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    # Clear Quartz Crystal Pith Rim
    mat_pith = bpy.data.materials.new("Style08_QuartzPith")
    mat_pith.use_nodes = True
    bsdf_p = mat_pith.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = (0.94, 0.99, 0.96, 1.0)
    bsdf_p.inputs["Roughness"].default_value = 0.04
    bsdf_p.inputs["IOR"].default_value = 1.54
    bsdf_p.inputs["Transmission Weight"].default_value = 0.88
    bsdf_p.inputs["Coat Weight"].default_value = 1.0

    # Deep Pigeon-Blood Ruby Crystal Flesh
    mat_ruby = bpy.data.materials.new("Style08_RubyCrystal")
    mat_ruby.use_nodes = True
    ntr = mat_ruby.node_tree
    bsdf_r = ntr.nodes["Principled BSDF"]
    out_r = ntr.nodes["Material Output"]

    tex_rc = ntr.nodes.new("ShaderNodeTexImage")
    tex_rc.image = load_tex("tex_08_flesh_clean.png", 'sRGB')
    hsv_r = ntr.nodes.new("ShaderNodeHueSaturation")
    hsv_r.inputs["Saturation"].default_value = 1.25
    hsv_r.inputs["Value"].default_value = 0.72
    ntr.links.new(tex_rc.outputs["Color"], hsv_r.inputs["Color"])
    ntr.links.new(hsv_r.outputs["Color"], bsdf_r.inputs["Base Color"])

    bsdf_r.inputs["Roughness"].default_value = 0.025
    bsdf_r.inputs["IOR"].default_value = 1.74
    bsdf_r.inputs["Transmission Weight"].default_value = 0.93
    bsdf_r.inputs["Coat Weight"].default_value = 1.0
    bsdf_r.inputs["Coat Roughness"].default_value = 0.01
    bsdf_r.inputs["Emission Color"].default_value = (0.92, 0.03, 0.12, 1.0)
    bsdf_r.inputs["Emission Strength"].default_value = 0.10

    vol_r = ntr.nodes.new("ShaderNodeVolumeAbsorption")
    vol_r.inputs["Color"].default_value = (0.88, 0.04, 0.14, 1.0)
    vol_r.inputs["Density"].default_value = 3.8
    ntr.links.new(vol_r.outputs["Volume"], out_r.inputs["Volume"])

    # Faceted Obsidian Diamond Seeds
    mat_seed = bpy.data.materials.new("Style08_ObsidianSeed")
    mat_seed.use_nodes = True
    bsdf_s = mat_seed.node_tree.nodes["Principled BSDF"]
    bsdf_s.inputs["Base Color"].default_value = (0.008, 0.008, 0.012, 1.0)
    bsdf_s.inputs["Metallic"].default_value = 0.40
    bsdf_s.inputs["Roughness"].default_value = 0.03
    bsdf_s.inputs["Coat Weight"].default_value = 1.0

    # Build Faceted Crystal Gems
    melon = create_whole_watermelon("Melon08_CrystalWhole", segs_u=16, segs_v=8,
                                    rx=1.00, ry=1.00, rz=0.97, ribbing=0.0, flat_crystal=True)
    melon.data.materials.append(mat_emerald)
    bev_m = melon.modifiers.new("GemFacetBevel", 'BEVEL')
    bev_m.width = 0.005
    bev_m.segments = 1
    melon.location = (-0.28, 0.10, -0.10)
    melon.rotation_euler = (math.radians(8), math.radians(-12), math.radians(11))

    wedge = create_watermelon_wedge("Melon08_CrystalWedge", radius=0.84, half_thick_outer=0.22,
                                    half_thick_apex=0.055, arc_deg=116.0, arc_segs=10, flat_crystal=True)
    wedge.data.materials.append(mat_emerald)
    wedge.data.materials.append(mat_pith)
    wedge.data.materials.append(mat_ruby)
    bev_w = wedge.modifiers.new("GemWedgeBevel", 'BEVEL')
    bev_w.width = 0.004
    bev_w.segments = 1
    wedge.location = (0.54, -0.66, -0.40)
    wedge.rotation_euler = (math.radians(-10), math.radians(18), math.radians(160))

    seeds = create_wedge_seeds(wedge, radius=0.84, half_thick_outer=0.22, half_thick_apex=0.055,
                               arc_deg=116.0, flat_crystal=True, seed_rng=808)
    seeds.data.materials.append(mat_seed)

    # Seamless fading obsidian crystal floor (zero harsh grey horizon!)
    add_seamless_pedestal_floor(z_level=-1.08, base_color=(0.005, 0.007, 0.011), roughness=0.14, metallic=0.15, radius=3.5)

    # Jeweler's Lighting + Colored Caustic Pool Reflections
    add_area_light("BackEmeraldGlow", loc=(-0.7, 3.4, 1.5), target=(-0.2, 0.0, -0.1), energy=420, size=2.4, color=(0.50, 1.0, 0.74), spread_deg=55)
    add_area_light("BackRubyGlow", loc=(1.5, 2.6, 0.9), target=(0.5, -0.6, -0.4), energy=300, size=1.8, color=(1.0, 0.35, 0.45), spread_deg=55)
    add_area_light("TopStripKey", loc=(-1.6, -2.6, 4.4), target=(0.0, -0.1, -0.1), energy=190, size=0.75, size_y=4.0, color=(0.98, 1.0, 1.0), spread_deg=58)
    add_area_light("FrontSparkle", loc=(3.0, -3.8, 1.6), target=(0.2, -0.3, -0.2), energy=115, size=1.1, color=(1.0, 0.96, 0.98), spread_deg=60)
    add_area_light("EmeraldPool", loc=(-0.28, 0.0, -0.74), target=(-0.28, 0.0, -1.08), energy=22, size=0.55, color=(0.08, 1.0, 0.42), spread_deg=95)
    add_area_light("RubyPool", loc=(0.54, -0.66, -0.82), target=(0.54, -0.66, -1.08), energy=18, size=0.45, color=(1.0, 0.08, 0.20), spread_deg=95)

    add_studio_camera(loc=(0.14, -5.85, 0.56), target=(0.10, -0.14, -0.12), lens=65.0, fstop=7.1)

    export_glb("watermelon_08_crystal.glb")
    out_path = os.path.join(RENDER_DIR, "render_08_lowpoly_crystal.png")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Style 08 rendered in {time.time() - t0:.1f}s -> {out_path}")


# ==============================================================================
# SCENE 10: LIQUID CHROME & IRIDESCENT GLASS (AVANT-GARDE 3D) — MUSEUM SCULPTURE
# ==============================================================================
def render_style_10():
    print("\n=== RENDERING STYLE 10: CROMO LIQUIDO & VETRO IRIDESCENTE ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=96, res=1024, glass_bounces=True, contrast="AgX - Punchy")
    setup_studio_world(bg_rgb=(0.004, 0.005, 0.008), strip_strength=3.4, rainbow_strips=True)

    # Liquid Chrome & Holographic Emerald Rind (silky mirror mercury + anodized emerald + rainbow oil-slick!)
    mat_chrome = bpy.data.materials.new("Style10_LiquidChrome")
    mat_chrome.use_nodes = True
    nt = mat_chrome.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = load_tex("tex_10_rind_albedo.png", 'sRGB')
    tex_msk = nt.nodes.new("ShaderNodeTexImage")
    tex_msk.image = load_tex("tex_10_rind_mask.png", 'Non-Color')
    tex_h = nt.nodes.new("ShaderNodeTexImage")
    tex_h.image = load_tex("tex_10_rind_height.png", 'Non-Color')

    # Thin-film rainbow iridescence driven by Layer Weight (Facing)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.48
    irid_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = irid_ramp.color_ramp
    cr.interpolation = 'B_SPLINE'
    cr.elements[0].position = 0.05
    cr.elements[0].color = (0.94, 0.97, 1.0, 1.0)
    cr.elements[1].position = 0.34
    cr.elements[1].color = (0.36, 0.90, 1.0, 1.0)
    e2 = cr.elements.new(0.56)
    e2.color = (0.96, 0.38, 1.0, 1.0)
    e3 = cr.elements.new(0.76)
    e3.color = (1.0, 0.85, 0.32, 1.0)
    e4 = cr.elements.new(0.92)
    e4.color = (0.32, 1.0, 0.65, 1.0)
    nt.links.new(lw.outputs["Facing"], irid_ramp.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = 'RGBA'
    nt.links.new(tex_msk.outputs["Color"], mix_col.inputs["Factor"])
    nt.links.new(irid_ramp.outputs["Color"], mix_col.inputs[6])
    nt.links.new(tex_alb.outputs["Color"], mix_col.inputs[7])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.055
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.02
    bsdf.inputs["Coat IOR"].default_value = 1.9

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(tex_h.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Pure Liquid Mirror Silver Chrome Pith Bezel (separates green chrome rind from glowing ruby glass!)
    mat_silver_rim = bpy.data.materials.new("Style10_SilverBezel")
    mat_silver_rim.use_nodes = True
    bsdf_sr = mat_silver_rim.node_tree.nodes["Principled BSDF"]
    bsdf_sr.inputs["Base Color"].default_value = (0.96, 0.98, 1.0, 1.0)
    bsdf_sr.inputs["Metallic"].default_value = 1.0
    bsdf_sr.inputs["Roughness"].default_value = 0.025
    bsdf_sr.inputs["Coat Weight"].default_value = 1.0

    # Deep Glowing Translucent Liquid-Ruby Glass Flesh!
    mat_ruby_glass = bpy.data.materials.new("Style10_LiquidRubyGlass")
    mat_ruby_glass.use_nodes = True
    ntf = mat_ruby_glass.node_tree
    bsdf_f = ntf.nodes["Principled BSDF"]
    out_f = ntf.nodes["Material Output"]

    tex_fc = ntf.nodes.new("ShaderNodeTexImage")
    tex_fc.image = load_tex("tex_10_flesh_albedo.png", 'sRGB')
    tex_fb = ntf.nodes.new("ShaderNodeTexImage")
    tex_fb.image = load_tex("tex_10_flesh_bump.png", 'Non-Color')

    hsv_f = ntf.nodes.new("ShaderNodeHueSaturation")
    hsv_f.inputs["Hue"].default_value = 0.488
    hsv_f.inputs["Saturation"].default_value = 1.45
    hsv_f.inputs["Value"].default_value = 0.34
    ntf.links.new(tex_fc.outputs["Color"], hsv_f.inputs["Color"])
    ntf.links.new(hsv_f.outputs["Color"], bsdf_f.inputs["Base Color"])

    bsdf_f.inputs["Roughness"].default_value = 0.04
    bsdf_f.inputs["IOR"].default_value = 1.56
    bsdf_f.inputs["Transmission Weight"].default_value = 0.86
    bsdf_f.inputs["Coat Weight"].default_value = 1.0
    bsdf_f.inputs["Coat Roughness"].default_value = 0.015
    ntf.links.new(hsv_f.outputs["Color"], bsdf_f.inputs["Emission Color"])
    bsdf_f.inputs["Emission Strength"].default_value = 0.34

    vol_f = ntf.nodes.new("ShaderNodeVolumeAbsorption")
    vol_f.inputs["Color"].default_value = (0.90, 0.02, 0.14, 1.0)
    vol_f.inputs["Density"].default_value = 3.6
    ntf.links.new(vol_f.outputs["Volume"], out_f.inputs["Volume"])

    bump_f = ntf.nodes.new("ShaderNodeBump")
    bump_f.inputs["Strength"].default_value = 0.32
    bump_f.inputs["Distance"].default_value = 0.012
    ntf.links.new(tex_fb.outputs["Color"], bump_f.inputs["Height"])
    ntf.links.new(bump_f.outputs["Normal"], bsdf_f.inputs["Normal"])

    # Glossy Obsidian-Pearl Seeds
    mat_pearl = bpy.data.materials.new("Style10_ObsidianPearl")
    mat_pearl.use_nodes = True
    bsdf_p = mat_pearl.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = (0.006, 0.006, 0.012, 1.0)
    bsdf_p.inputs["Metallic"].default_value = 0.85
    bsdf_p.inputs["Roughness"].default_value = 0.02
    bsdf_p.inputs["Coat Weight"].default_value = 1.0

    # Build Sleek Liquid-Chrome Whole Melon (with physical undulating 3D liquid-mercury ribs!) + Chrome-Bezel Ruby Glass Wedge!
    melon = create_whole_watermelon("Melon10_ChromeWhole", segs_u=96, segs_v=60,
                                    rx=1.00, ry=0.98, rz=0.95, ribbing=0.026, flat_crystal=False)
    melon.data.materials.append(mat_chrome)
    melon.location = (-0.28, 0.12, 0.02)
    melon.rotation_euler = (math.radians(10), math.radians(-16), math.radians(26))

    # Sleek Chrome Sculptural Curly Stem!
    stem = create_curly_stem("Melon10_ChromeStem", base_z=0.91)
    stem.data.materials.append(mat_silver_rim)
    stem.parent = melon

    # Chrome-Rimmed Glowing Liquid-Ruby Glass Wedge!
    wedge = create_watermelon_wedge("Melon10_RubyGlassWedge", radius=0.82, half_thick_outer=0.22,
                                    half_thick_apex=0.06, arc_deg=116.0, arc_segs=36, flat_crystal=False)
    wedge.data.materials.append(mat_chrome)
    wedge.data.materials.append(mat_silver_rim)
    wedge.data.materials.append(mat_ruby_glass)
    wedge.location = (0.58, -0.66, -0.36)
    wedge.rotation_euler = (math.radians(-8), math.radians(16), math.radians(160))

    seeds = create_wedge_seeds(wedge, radius=0.82, half_thick_outer=0.22, half_thick_apex=0.06,
                               arc_deg=116.0, flat_crystal=False, seed_rng=1010)
    seeds.data.materials.append(mat_pearl)

    # Dark Mirror Obsidian Floor reflecting rainbow chrome & neon ruby glow!
    add_seamless_pedestal_floor(z_level=-1.10, base_color=(0.004, 0.005, 0.008), roughness=0.10, metallic=0.35, radius=3.6)

    # Luxury Studio Softbox Lighting (creates silky holographic specular ribbons!)
    add_area_light("SoftboxTop", loc=(-2.0, -2.4, 4.4), target=(0.0, -0.1, 0.0), energy=260, size=1.4, size_y=4.8, color=(0.95, 0.99, 1.0), spread_deg=55)
    add_area_light("CyanStripLeft", loc=(-4.5, -1.5, 1.0), target=(-0.2, 0.0, 0.0), energy=320, size=1.2, size_y=4.2, color=(0.45, 0.90, 1.0), spread_deg=60)
    add_area_light("MagentaStripRight", loc=(4.4, -1.2, 1.6), target=(0.3, -0.2, -0.1), energy=260, size=1.2, size_y=4.0, color=(1.0, 0.45, 0.92), spread_deg=60)
    add_area_light("RubyBacklight", loc=(1.4, 2.4, 0.6), target=(0.55, -0.65, -0.35), energy=320, size=1.8, color=(1.0, 0.18, 0.34), spread_deg=55)
    add_area_light("ChromeRimBack", loc=(-0.8, 3.8, 2.4), target=(-0.2, 0.0, 0.0), energy=280, size=3.2, color=(0.82, 0.96, 1.0), spread_deg=65)

    add_studio_camera(loc=(0.14, -5.90, 0.62), target=(0.10, -0.12, -0.04), lens=65.0, fstop=7.1)

    export_glb("watermelon_10_chrome.glb")
    out_path = os.path.join(RENDER_DIR, "render_10_liquid_chrome.png")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Style 10 rendered in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["01", "06", "08", "10"]
    dispatch = {
        "01": render_style_01,
        "06": render_style_06,
        "08": render_style_08,
        "10": render_style_10,
    }
    for k in args:
        if k in dispatch:
            dispatch[k]()
    print("\nALL REQUESTED 3D RENDERS COMPLETED!")
