"""
Blender 4.2 Cycles Headless — 4 Cinematic 16:9 Crystal Arena Backgrounds for GYRO DOJO
Designed specifically as clean game-arena backdrops:
  - Dramatic 3D crystal / obsidian framing around the perimeter with true Depth of Field bokeh
  - Deep, atmospheric, uncluttered center so colorful foreground 3D crystal fruits POP!
"""
import bpy
import bmesh
import math
import os
import random
import time
from mathutils import Vector, Euler

OUT_DIR = "/home/luis/gyro-3d-lookdev/crystal_bgs"
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(samples=64, w=1600, h=900, exposure=0.0):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 6
    sc.cycles.transmission_bounces = 8
    sc.cycles.volume_bounces = 1
    sc.cycles.sample_clamp_indirect = 8.0

    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'JPEG'
    sc.render.image_settings.quality = 92

    sc.view_settings.view_transform = 'AgX'
    try:
        sc.view_settings.look = 'AgX - Punchy'
    except Exception:
        pass
    sc.view_settings.exposure = exposure


def setup_world(color=(0.008, 0.011, 0.022), strength=1.0, fog_density=0.0, fog_color=(0.08, 0.16, 0.30)):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("CrystalWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    if fog_density > 0:
        vol = nt.nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Color"].default_value = (*fog_color, 1.0)
        vol.inputs["Density"].default_value = fog_density
        vol.inputs["Anisotropy"].default_value = 0.55
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])


def add_cam(loc, target, lens=35.0, focus_dist=10.0, fstop=2.2):
    cd = bpy.data.cameras.new("Cam")
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_distance = focus_dist
    cd.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = cam
    return cam


def add_area(name, loc, target, energy, sx, sy, col=(1, 1, 1), spread=70):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.shape = 'RECTANGLE'
    ld.size = sx
    ld.size_y = sy
    ld.color = col
    ld.spread = math.radians(spread)
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - lo.location).to_track_quat('-Z', 'Y').to_euler()
    return lo


def add_point(name, loc, energy, radius, col=(1, 1, 1)):
    ld = bpy.data.lights.new(name, type='POINT')
    ld.energy = energy
    ld.shadow_soft_size = radius
    ld.color = col
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    return lo


def create_crystal_spire(name, radius, height, sides=6, mat=None, bevel_w=0.025):
    """Authentic hexagonal/pentagonal pointed quartz crystal pillar!"""
    bm = bmesh.new()
    base_verts = []
    shoulder_verts = []
    shoulder_h = height * 0.72
    for i in range(sides):
        a = (i / sides) * 2.0 * math.pi
        r_var = radius * (0.90 + 0.20 * ((i * 37) % 7) / 6.0)
        base_verts.append(bm.verts.new((r_var * math.cos(a), r_var * math.sin(a), 0.0)))
        shoulder_verts.append(bm.verts.new((r_var * 0.88 * math.cos(a), r_var * 0.88 * math.sin(a), shoulder_h)))
    tip = bm.verts.new((0.0, 0.0, height))
    for i in range(sides):
        ni = (i + 1) % sides
        bm.faces.new((base_verts[i], base_verts[ni], shoulder_verts[ni], shoulder_verts[i]))
        bm.faces.new((shoulder_verts[i], shoulder_verts[ni], tip))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.polygons.foreach_set("use_smooth", [False] * len(obj.data.polygons))
    if bevel_w > 0:
        bev = obj.modifiers.new("Bevel", 'BEVEL')
        bev.width = bevel_w
        bev.segments = 1
    if mat:
        obj.data.materials.append(mat)
    return obj


def make_crystal_mat(name, color, emissive=None, em_str=0.0, rough=0.08, trans=0.82, ior=1.62, metal=0.15):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Transmission Weight"].default_value = trans
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.02
    if emissive and em_str > 0:
        bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return mat


def make_obsidian_mat(name, color=(0.015, 0.018, 0.026), rough=0.22, metal=0.35):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.14
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 8.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.05, rough - 0.12)
    mr.inputs["To Max"].default_value = min(0.85, rough + 0.18)
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def scatter_bokeh_motes(count, x_range, y_range, z_range, colors, seed=1):
    rng = random.Random(seed)
    mats = [make_crystal_mat(f"MoteMat_{i}", c, emissive=c, em_str=14.0, rough=0.1, trans=0.0, metal=0.0) for i, c in enumerate(colors)]
    for i in range(count):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1,
            radius=rng.uniform(0.035, 0.095),
            location=(rng.uniform(*x_range), rng.uniform(*y_range), rng.uniform(*z_range))
        )
        o = bpy.context.active_object
        o.data.materials.append(mats[i % len(mats)])


# ==============================================================================
# BG 01: CATTEDRALE DI AMETISTA & ZAFFIRO (Caverna Cristallina Epica)
# ==============================================================================
def render_bg_01():
    print("\n=== RENDERING BG 01: AMETHYST & SAPPHIRE CRYSTAL CATHEDRAL ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=64, w=1600, h=900, exposure=0.05)
    setup_world(color=(0.005, 0.007, 0.018), strength=1.0, fog_density=0.022, fog_color=(0.14, 0.22, 0.48))

    mat_obs = make_obsidian_mat("ObsidianRock", (0.014, 0.016, 0.028), rough=0.28, metal=0.25)
    mat_ame = make_crystal_mat("Amethyst", (0.45, 0.08, 0.88), emissive=(0.35, 0.06, 0.78), em_str=0.35, trans=0.82)
    mat_sap = make_crystal_mat("Sapphire", (0.06, 0.45, 0.96), emissive=(0.05, 0.40, 0.92), em_str=0.38, trans=0.85)
    mat_cyn = make_crystal_mat("CyanQuartz", (0.08, 0.88, 0.96), emissive=(0.08, 0.82, 0.95), em_str=0.65, trans=0.88)

    # Dark mirror cavern floor
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0, 8, -3.4))
    fl = bpy.context.active_object
    fl.data.materials.append(make_obsidian_mat("WetCavernFloor", (0.008, 0.010, 0.018), rough=0.14, metal=0.45))

    rng = random.Random(101)
    # Towering crystal clusters framing LEFT and RIGHT edges (leaving center open & moody!)
    for side in (-1, 1):
        for i in range(22):
            depth = rng.uniform(2.5, 16.0)
            # Keep central corridor clear so game fruits stand out cleanly!
            x_base = side * rng.uniform(3.2 + depth * 0.24, 7.5 + depth * 0.45)
            z_base = rng.uniform(-3.8, -1.6)
            h = rng.uniform(3.2, 8.8)
            r = rng.uniform(0.45, 1.35)
            mat = rng.choice([mat_obs, mat_ame, mat_sap, mat_cyn])
            sp = create_crystal_spire(f"Spire_{side}_{i}", r, h, sides=rng.choice([5, 6]), mat=mat, bevel_w=0.03)
            sp.location = (x_base, depth, z_base)
            # Lean gently inward like a natural crystal cathedral arch!
            sp.rotation_euler = (rng.uniform(-0.22, 0.22), side * rng.uniform(0.14, 0.52), rng.uniform(0, 6.28))

        # Hanging stalactite crystals from upper corners!
        for i in range(10):
            depth = rng.uniform(3.5, 14.0)
            x_base = side * rng.uniform(2.8 + depth * 0.22, 8.0 + depth * 0.4)
            h = rng.uniform(2.6, 5.5)
            r = rng.uniform(0.35, 0.95)
            sp = create_crystal_spire(f"Stal_{side}_{i}", r, h, sides=6, mat=rng.choice([mat_ame, mat_sap, mat_obs]), bevel_w=0.025)
            sp.location = (x_base, depth, rng.uniform(4.8, 6.8))
            sp.rotation_euler = (math.pi + rng.uniform(-0.18, 0.18), -side * rng.uniform(0.12, 0.42), rng.uniform(0, 6.28))

    # Distant subtle glowing horizon crystal monoliths far back
    for i in range(9):
        x = rng.uniform(-9.0, 9.0)
        sp = create_crystal_spire(f"Far_{i}", rng.uniform(0.7, 1.6), rng.uniform(4.5, 10.0), sides=6, mat=mat_obs, bevel_w=0.04)
        sp.location = (x, rng.uniform(18.0, 26.0), -3.8)
        sp.rotation_euler = (rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2), rng.uniform(0, 6.28))

    scatter_bokeh_motes(45, (-9, 9), (2.0, 15.0), (-2.6, 4.2), [(0.2, 0.9, 1.0), (0.75, 0.35, 1.0), (0.95, 0.98, 1.0)], seed=11)

    # Volumetric Cathedral Rim Lights
    add_area("TopCyanBeam", (-2.0, 10.0, 9.5), (0.0, 8.0, -2.0), 4200, 6.0, 3.0, (0.22, 0.85, 1.0), spread=42)
    add_point("LeftAmethystGlow", (-6.5, 6.5, 0.8), 1800, 1.8, (0.68, 0.18, 1.0))
    add_point("RightSapphireGlow", (6.5, 6.5, 0.8), 1800, 1.8, (0.12, 0.65, 1.0))
    add_point("DeepBackGlow", (0.0, 20.0, 1.5), 3200, 3.0, (0.20, 0.42, 1.0))

    add_cam((0.0, -5.8, 0.4), (0.0, 8.0, 0.3), lens=32.0, focus_dist=11.5, fstop=2.0)

    out_path = os.path.join(OUT_DIR, "crystal_bg_01_cathedral.jpg")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


# ==============================================================================
# BG 02: SANTUARIO DI OSSIDIANA & VENE CIANO (Basalt Hexagonal Monoliths)
# ==============================================================================
def render_bg_02():
    print("\n=== RENDERING BG 02: OBSIDIAN HEXAGONAL SANCTUARY ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=64, w=1600, h=900, exposure=0.0)
    setup_world(color=(0.004, 0.007, 0.012), strength=1.0, fog_density=0.018, fog_color=(0.05, 0.25, 0.35))

    mat_basalt = make_obsidian_mat("BasaltDark", (0.012, 0.015, 0.020), rough=0.22, metal=0.42)
    mat_vein = make_crystal_mat("CyanVein", (0.04, 0.92, 0.96), emissive=(0.04, 0.95, 1.0), em_str=5.5, rough=0.05, trans=0.3)
    mat_teal = make_crystal_mat("TealGem", (0.02, 0.78, 0.68), emissive=(0.02, 0.70, 0.62), em_str=0.55, rough=0.05, trans=0.86)

    # Mirror obsidian arena floor
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0, 8, -3.2))
    fl = bpy.context.active_object
    fl.data.materials.append(make_obsidian_mat("ObsidianMirror", (0.006, 0.009, 0.013), rough=0.10, metal=0.55))

    # Hexagonal Giant's Causeway basalt pillars curving around the amphitheater!
    rng = random.Random(202)
    for row in range(6):
        rad_arc = 7.5 + row * 2.1
        n_cols = 20 + row * 4
        for i in range(n_cols):
            ang = math.radians(-118 + (236.0 * i / (n_cols - 1)))
            x = rad_arc * math.sin(ang)
            y = 4.0 + rad_arc * math.cos(ang) * 0.75
            # Keep center-rear lower to create dramatic V-shaped amphitheater opening!
            center_dip = math.exp(-((x / 4.2) ** 2))
            h = rng.uniform(4.5, 9.5) * (1.0 - 0.58 * center_dip) + row * 0.8
            bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=rng.uniform(0.62, 0.85), depth=h, location=(x, y, -3.2 + h * 0.5))
            col = bpy.context.active_object
            col.rotation_euler = (0, 0, math.radians(30))
            col.data.polygons.foreach_set("use_smooth", [False] * len(col.data.polygons))
            bev = col.modifiers.new("Bev", 'BEVEL')
            bev.width = 0.03
            col.data.materials.append(mat_basalt)

            # Luminous cyan energy ring / crystal cap on selected flanking columns!
            if abs(x) > 3.2 and rng.random() < 0.32:
                bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.68, depth=0.09, location=(x, y, -3.2 + h + 0.05))
                cap = bpy.context.active_object
                cap.rotation_euler = (0, 0, math.radians(30))
                cap.data.materials.append(mat_vein)

    # Sharp glowing teal crystal clusters erupting from left & right foreground!
    for side in (-1, 1):
        for k in range(8):
            sp = create_crystal_spire(f"Teal_{side}_{k}", rng.uniform(0.28, 0.65), rng.uniform(1.8, 4.4), sides=6, mat=mat_teal, bevel_w=0.02)
            sp.location = (side * rng.uniform(3.8, 7.2), rng.uniform(1.5, 7.5), -3.2)
            sp.rotation_euler = (rng.uniform(-0.25, 0.25), side * rng.uniform(0.18, 0.55), rng.uniform(0, 6.28))

    scatter_bokeh_motes(38, (-8, 8), (1.0, 14.0), (-2.2, 3.8), [(0.08, 0.96, 1.0), (0.2, 1.0, 0.72)], seed=22)

    add_area("TopIceRim", (0.0, 10.0, 9.0), (0.0, 8.0, -1.0), 3400, 10.0, 2.5, (0.28, 0.92, 1.0), spread=55)
    add_point("BackCore", (0.0, 14.0, 0.5), 2400, 2.5, (0.06, 0.80, 0.95))
    add_point("LeftAccent", (-6.0, 4.0, 0.0), 1100, 1.5, (0.08, 1.0, 0.78))
    add_point("RightAccent", (6.0, 4.0, 0.0), 1100, 1.5, (0.12, 0.75, 1.0))

    add_cam((0.0, -5.8, 0.6), (0.0, 8.0, 0.1), lens=32.0, focus_dist=10.5, fstop=2.2)

    out_path = os.path.join(OUT_DIR, "crystal_bg_02_obsidian.jpg")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


# ==============================================================================
# BG 03: GEODE PRISMATICO & AURORA (Dark Velvet Geode + Glowing Prism Rim)
# ==============================================================================
def render_bg_03():
    print("\n=== RENDERING BG 03: PRISMATIC GEODE & AURORA ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=64, w=1600, h=900, exposure=0.05)
    setup_world(color=(0.004, 0.004, 0.012), strength=1.0, fog_density=0.020, fog_color=(0.24, 0.12, 0.38))

    mat_dark = make_obsidian_mat("GeodeCrust", (0.010, 0.010, 0.018), rough=0.32, metal=0.28)
    mat_mag = make_crystal_mat("MagentaGem", (0.95, 0.08, 0.55), emissive=(0.90, 0.08, 0.52), em_str=0.55, trans=0.84)
    mat_em = make_crystal_mat("EmeraldGem", (0.04, 0.88, 0.55), emissive=(0.04, 0.82, 0.48), em_str=0.45, trans=0.84)
    mat_vio = make_crystal_mat("VioletGem", (0.48, 0.12, 1.0), emissive=(0.45, 0.10, 0.95), em_str=0.42, trans=0.85)

    # Circular ring of dramatic faceted crystal geodes framing the entire viewport perimeter like looking inside a giant geode!
    rng = random.Random(303)
    for i in range(44):
        ang = (i / 44.0) * 2.0 * math.pi + rng.uniform(-0.05, 0.05)
        depth = rng.uniform(3.5, 12.5)
        rx = 5.4 + depth * 0.36
        rz = 3.2 + depth * 0.22
        px = rx * math.cos(ang)
        pz = rz * math.sin(ang)
        h = rng.uniform(1.8, 4.2)
        r = rng.uniform(0.40, 0.95)
        mat = rng.choice([mat_dark, mat_mag, mat_em, mat_vio])
        sp = create_crystal_spire(f"Geo_{i}", r, h, sides=rng.choice([5, 6]), mat=mat, bevel_w=0.025)
        sp.location = (px, depth, pz)
        # Point crystal tip inward toward center!
        inward = (Vector((0.0, depth + 2.5, 0.0)) - Vector((px, depth, pz))).normalized()
        sp.rotation_euler = inward.to_track_quat('Z', 'Y').to_euler()

    # Ethereal glowing prism aurora ribbons far in the deep background
    for idx, (z_off, col) in enumerate([(1.2, (0.08, 0.92, 0.78)), (-0.8, (0.92, 0.12, 0.65))]):
        bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0, 22.0 + idx * 2.0, z_off))
        rib = bpy.context.active_object
        rib.scale = (1.6, 0.16, 1.0)
        rib.rotation_euler = (math.radians(90), math.radians(14 * (1 if idx == 0 else -1)), 0)
        rib.data.materials.append(make_crystal_mat(f"Aurora_{idx}", col, emissive=col, em_str=3.5, rough=0.5, trans=0.0, metal=0.0))

    scatter_bokeh_motes(55, (-9, 9), (1.5, 14.0), (-3.5, 3.5), [(0.98, 0.22, 0.68), (0.12, 0.96, 0.75), (0.65, 0.38, 1.0)], seed=33)

    add_point("LeftEmerald", (-6.2, 5.0, 1.0), 1600, 1.8, (0.08, 0.95, 0.62))
    add_point("RightMagenta", (6.2, 5.0, -0.5), 1600, 1.8, (1.0, 0.14, 0.62))
    add_point("TopViolet", (0.0, 8.0, 6.0), 2200, 2.2, (0.52, 0.24, 1.0))

    add_cam((0.0, -5.5, 0.0), (0.0, 8.0, 0.0), lens=30.0, focus_dist=11.0, fstop=1.8)

    out_path = os.path.join(OUT_DIR, "crystal_bg_03_geode.jpg")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


# ==============================================================================
# BG 04: DOJO DI OSSIDIANA & ORO KINTSUGI (Luxury Dark Crystal Temple)
# ==============================================================================
def render_bg_04():
    print("\n=== RENDERING BG 04: OBSIDIAN & KINTSUGI GOLD CRYSTAL DOJO ===")
    t0 = time.time()
    clear_scene()
    setup_cycles(samples=64, w=1600, h=900, exposure=0.0)
    setup_world(color=(0.006, 0.005, 0.007), strength=1.0, fog_density=0.016, fog_color=(0.30, 0.22, 0.12))

    mat_obs = make_obsidian_mat("KintsugiObsidian", (0.012, 0.011, 0.014), rough=0.18, metal=0.45)
    mat_gold = make_crystal_mat("MoltenGold", (1.0, 0.74, 0.18), emissive=(1.0, 0.68, 0.14), em_str=2.6, rough=0.12, trans=0.0, metal=0.95)
    mat_amber = make_crystal_mat("SmokyQuartz", (0.28, 0.20, 0.14), emissive=(0.95, 0.62, 0.12), em_str=0.22, rough=0.06, trans=0.82)

    # Glossy obsidian dojo floor
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0, 8, -3.2))
    fl = bpy.context.active_object
    fl.data.materials.append(make_obsidian_mat("GoldDojoFloor", (0.007, 0.006, 0.008), rough=0.12, metal=0.5))

    # Minimalist monumental Torii-inspired obsidian & gold architectural gate framing the arena!
    def add_bar(loc, scale, mat, rot=(0, 0, 0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.scale = scale
        o.rotation_euler = rot
        bev = o.modifiers.new("Bev", 'BEVEL')
        bev.width = 0.04
        o.data.materials.append(mat)
        return o

    # Giant flanking obsidian pillars with glowing gold vertical inlays
    for side in (-1, 1):
        add_bar((side * 5.8, 7.5, 1.0), (1.1, 1.1, 9.5), mat_obs)
        add_bar((side * 5.22, 7.0, 1.0), (0.08, 0.08, 9.0), mat_gold)
        add_bar((side * 9.5, 12.0, 1.5), (1.6, 1.6, 12.0), mat_obs)
        add_bar((side * 8.65, 11.2, 1.5), (0.10, 0.10, 11.0), mat_gold)

    # Overhead sleek obsidian lintel beam + golden kintsugi accent line
    add_bar((0.0, 7.5, 4.6), (16.5, 1.2, 0.75), mat_obs)
    add_bar((0.0, 6.88, 4.22), (16.2, 0.07, 0.07), mat_gold)

    # Faceted dark obsidian & smoky-gold crystal clusters around base of pillars
    rng = random.Random(404)
    for side in (-1, 1):
        for k in range(12):
            sp = create_crystal_spire(f"GoldCry_{side}_{k}", rng.uniform(0.32, 0.82), rng.uniform(2.0, 5.2), sides=6,
                                      mat=rng.choice([mat_obs, mat_amber]), bevel_w=0.025)
            sp.location = (side * rng.uniform(4.4, 9.2), rng.uniform(2.5, 10.5), -3.2)
            sp.rotation_euler = (rng.uniform(-0.2, 0.2), side * rng.uniform(0.10, 0.44), rng.uniform(0, 6.28))

    # Subtle glowing gold zen circle far back on dark backdrop
    bpy.ops.mesh.primitive_torus_add(major_radius=3.4, minor_radius=0.045, major_segments=64, location=(0.0, 16.5, 0.5), rotation=(math.radians(90), 0, 0))
    ring = bpy.context.active_object
    ring.data.materials.append(mat_gold)

    scatter_bokeh_motes(40, (-8, 8), (1.5, 15.0), (-2.5, 4.0), [(1.0, 0.78, 0.24), (1.0, 0.92, 0.65)], seed=44)

    add_area("WarmTop", (0.0, 6.0, 8.5), (0.0, 8.0, -1.0), 2600, 9.0, 2.2, (1.0, 0.85, 0.58), spread=55)
    add_point("BackGoldGlow", (0.0, 15.5, 0.5), 2200, 2.8, (1.0, 0.72, 0.22))
    add_point("LeftGold", (-5.5, 5.0, -0.5), 1100, 1.5, (1.0, 0.78, 0.30))
    add_point("RightGold", (5.5, 5.0, -0.5), 1100, 1.5, (1.0, 0.78, 0.30))

    add_cam((0.0, -5.8, 0.35), (0.0, 8.0, 0.25), lens=32.0, focus_dist=10.5, fstop=2.2)

    out_path = os.path.join(OUT_DIR, "crystal_bg_04_kintsugi.jpg")
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    render_bg_01()
    render_bg_02()
    render_bg_03()
    render_bg_04()
    print("\nALL 4 CRYSTAL BACKGROUNDS RENDERED!")
