"""
Blender 4.2 Headless 3D Game Asset Factory for GYRO DOJO (v2 - Verified)
Coordinate Convention (Blender Z-up -> glTF/Three.js Y-up):
  - All fruits stand upright along Blender +Z (which exports as Three.js +Y UP!).
  - Banana curves gracefully in the Blender X-Z plane (Three.js X-Y front silhouette!).
  - All Style 01 cut halves are bisected cleanly along Blender Z=0 (Three.js Y=0 horizontal cut plane!),
    with clean planar circular UV-mapped interior flesh caps:
      - HalfPos (Blender Z >= 0 -> Three.js Y >= 0)
      - HalfNeg (Blender Z <= 0 -> Three.js Y <= 0)
  - All Style 08 crystal fruits export Whole + 3 distinct faceted crystal shards (ShardA, ShardB, ShardC).
"""
import bpy
import bmesh
import math
import os
import random
import time
import numpy as np
from mathutils import Vector, Matrix, Euler

BASE_DIR = "/home/luis/gyro-3d-lookdev/game_assets"
OLD_TEX_DIR = "/home/luis/gyro-3d-lookdev/textures"
TEX_DIR = os.path.join(BASE_DIR, "textures")
GLB_DIR = os.path.join(BASE_DIR, "glb")
PREVIEW_DIR = os.path.join(BASE_DIR, "previews")
for d in (TEX_DIR, GLB_DIR, PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)


# ==============================================================================
# TEXTURE SYNTHESIS (512x512 crisp game-ready PBR maps)
# ==============================================================================

def save_np_png(arr, filename, colorspace='sRGB'):
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., 0] = arr
        rgba[..., 1] = arr
        rgba[..., 2] = arr
    elif arr.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = arr
    else:
        rgba = arr.astype(np.float32)
    rgba = np.clip(rgba, 0.0, 1.0)
    img = bpy.data.images.new(filename, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba.ravel())
    out_path = os.path.join(TEX_DIR, filename)
    img.filepath_raw = out_path
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
    return out_path


def fbm_periodic(h, w, freqs=(4, 8, 16, 32), weights=(0.5, 0.25, 0.15, 0.10), seed=1):
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 2 * np.pi, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0, 2 * np.pi, h, endpoint=False, dtype=np.float32)[:, None]
    acc = np.zeros((h, w), dtype=np.float32)
    for freq, wt in zip(freqs, weights):
        layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(5):
            kx = rng.integers(1, freq + 1)
            ky = rng.integers(1, freq + 1)
            sx = rng.choice([-1, 1])
            ph = rng.uniform(0, 2 * np.pi)
            layer += np.sin(sx * kx * u + ky * v + ph)
        acc += wt * (layer / 5.0)
    return (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)


def resize_np(arr, target_size=512):
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr
    if h == target_size * 2 and w == target_size * 2:
        return 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
    ys = np.linspace(0, h - 1, target_size).astype(np.int32)
    xs = np.linspace(0, w - 1, target_size).astype(np.int32)
    return arr[ys[:, None], xs[None, :]]


def height_to_normal_map(height, strength=1.5):
    """True tangent-space normal map (R=0.5+dx, G=0.5+dy, B=1.0) safe for glTF export!"""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    dz = np.ones_like(height)
    nlen = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    nmap = np.stack([
        0.5 - (dx / nlen) * 0.5,
        0.5 - (dy / nlen) * 0.5,
        0.5 + (dz / nlen) * 0.5,
    ], axis=-1)
    return np.clip(nmap, 0.0, 1.0)


def generate_all_textures():
    print("Generating clean PBR textures for all 4 fruits (Style 01 & Style 08)...")
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx = (xx / S - 0.5) * 2.0
    cy = (yy / S - 0.5) * 2.0
    rad = np.sqrt(cx * cx + cy * cy)
    ang = np.arctan2(cy, cx)

    # 1) WATERMELON (Style 01: AI Pixar rind + rich ruby flesh with crisp pith & seeds!)
    for src_name, dst_name, mult in [
        ("tex_01_rind_clean.png", "s01_watermelon_rind.png", (0.86, 0.88, 0.80)),
        ("tex_01_flesh_clean.png", "s01_watermelon_flesh.png", (0.98, 0.36, 0.36)),
    ]:
        src_path = os.path.join(OLD_TEX_DIR, src_name)
        img = bpy.data.images.load(src_path, check_existing=False)
        w, h = img.size
        arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        bpy.data.images.remove(img)
        arr = resize_np(arr, S)
        arr[..., 0] = np.clip(arr[..., 0] * mult[0], 0.0, 1.0)
        arr[..., 1] = np.clip(arr[..., 1] * mult[1], 0.0, 1.0)
        arr[..., 2] = np.clip(arr[..., 2] * mult[2], 0.0, 1.0)
        if dst_name.endswith("flesh.png"):
            pith_mask = np.clip((rad - 0.78) / 0.05, 0.0, 1.0) * (1.0 - np.clip((rad - 0.90) / 0.04, 0.0, 1.0))
            rind_mask = np.clip((rad - 0.90) / 0.04, 0.0, 1.0)
            rgb = arr[..., :3]
            rgb = rgb * (1.0 - pith_mask[..., None]) + np.array([0.88, 0.95, 0.72]) * pith_mask[..., None]
            rgb = rgb * (1.0 - rind_mask[..., None]) + np.array([0.08, 0.42, 0.14]) * rind_mask[..., None]
            rng_s = np.random.default_rng(11)
            for ring_r, n_s in ((0.42, 7), (0.63, 11)):
                for k in range(n_s):
                    a = (k / n_s) * 2 * np.pi + rng_s.uniform(-0.10, 0.10)
                    dx = cx - ring_r * np.cos(a)
                    dy = cy - ring_r * np.sin(a)
                    ca, sa = np.cos(-a), np.sin(-a)
                    lx = dx * ca - dy * sa
                    ly = dx * sa + dy * ca
                    d_seed = (lx / 0.056) ** 2 + (ly / 0.030) ** 2
                    sm = np.clip((1.0 - d_seed) * 5.0, 0.0, 1.0)
                    rgb = rgb * (1.0 - sm[..., None]) + np.array([0.05, 0.02, 0.01]) * sm[..., None]
            arr[..., :3] = rgb
        save_np_png(arr, dst_name, 'sRGB')

    # 2) BANANA (Style 01: Iconic sunny Pixar banana gold + fresh lime neck + woody brown tips!)
    fbm_b = fbm_periodic(S, S, freqs=(4, 10, 22), weights=(0.5, 0.3, 0.2), seed=201)
    v_lin = np.linspace(0.0, 1.0, S, dtype=np.float32)[:, None]  # 0=bottom tip, 1=top stalk
    u_lin = np.linspace(0.0, 1.0, S, dtype=np.float32)[None, :]
    ridge_shade = 0.94 + 0.08 * np.cos(u_lin * 2 * np.pi * 5.0)
    peel = (np.array([0.96, 0.70, 0.06]) * (1.0 - fbm_b[..., None]) +
            np.array([1.00, 0.85, 0.16]) * fbm_b[..., None]) * ridge_shade[..., None]
    green_neck = np.clip((v_lin - 0.81) / 0.10, 0.0, 1.0) ** 1.2
    peel = peel * (1.0 - green_neck[..., None]) + np.array([0.46, 0.70, 0.14]) * green_neck[..., None]
    tips = np.maximum(np.clip((v_lin - 0.93) / 0.04, 0.0, 1.0), np.clip((0.06 - v_lin) / 0.04, 0.0, 1.0))
    peel = peel * (1.0 - tips[..., None]) + np.array([0.22, 0.13, 0.05]) * tips[..., None]
    speck = np.clip((fbm_periodic(S, S, freqs=(28, 56), weights=(0.6, 0.4), seed=202) - 0.82) * 7.0, 0.0, 0.45)
    peel = peel * (1.0 - speck[..., None]) + np.array([0.42, 0.25, 0.06]) * speck[..., None]
    save_np_png(peel, "s01_banana_peel.png", 'sRGB')

    trilobe = np.exp(-((rad - 0.28) ** 2) / 0.024) * (0.5 + 0.5 * np.cos(ang * 3.0))
    bflesh = (np.array([0.99, 0.95, 0.78]) * (1.0 - 0.45 * trilobe[..., None]) +
              np.array([0.88, 0.78, 0.50]) * (0.45 * trilobe[..., None])) * (0.94 + 0.08 * fbm_b[..., None])
    rim_b = np.clip((rad - 0.82) / 0.07, 0.0, 1.0)
    bflesh = bflesh * (1.0 - rim_b[..., None]) + np.array([0.98, 0.78, 0.10]) * rim_b[..., None]
    save_np_png(bflesh, "s01_banana_flesh.png", 'sRGB')

    # 3) ORANGE (Style 01: Lush Pixar tangerine + subtle real tangent-space pore normal map + 10 citrus segments!)
    fbm_o = fbm_periodic(S, S, freqs=(5, 12, 24), weights=(0.5, 0.3, 0.2), seed=301)
    pores = fbm_periodic(S, S, freqs=(28, 56), weights=(0.55, 0.45), seed=302)
    orind = (np.array([0.96, 0.30, 0.01]) * (1.0 - fbm_o[..., None]) +
             np.array([1.00, 0.50, 0.04]) * fbm_o[..., None])
    # Gentle warm dimple shading directly in albedo (NO black spots!)
    orind *= (0.92 + 0.12 * pores[..., None])
    save_np_png(orind, "s01_orange_rind.png", 'sRGB')
    save_np_png(height_to_normal_map(pores, strength=1.1), "s01_orange_normal.png", 'Non-Color')

    n_seg = 10
    seg_frac = np.abs((((ang + np.pi) / (2.0 * np.pi) * n_seg) % 1.0) - 0.5) * 2.0
    spoke_mask = np.clip((seg_frac - 0.84) / 0.10, 0.0, 1.0) * (1.0 - np.clip((rad - 0.78) / 0.04, 0.0, 1.0))
    center_pith = np.clip((0.12 - rad) / 0.05, 0.0, 1.0)
    outer_pith = np.clip((rad - 0.76) / 0.05, 0.0, 1.0) * (1.0 - np.clip((rad - 0.88) / 0.04, 0.0, 1.0))
    outer_rind = np.clip((rad - 0.88) / 0.04, 0.0, 1.0)
    white_mem = np.clip(spoke_mask + center_pith + outer_pith, 0.0, 1.0)
    vesicles = 0.5 + 0.5 * np.sin(rad * 42.0 + fbm_o * 4.0) * np.cos(ang * 30.0)
    oflesh = (np.array([0.98, 0.38, 0.02]) * (1.0 - 0.55 * vesicles[..., None]) +
              np.array([1.00, 0.68, 0.12]) * (0.55 * vesicles[..., None]))
    oflesh = oflesh * (1.0 - white_mem[..., None]) + np.array([0.99, 0.95, 0.84]) * white_mem[..., None]
    oflesh = oflesh * (1.0 - outer_rind[..., None]) + np.array([0.98, 0.40, 0.02]) * outer_rind[..., None]
    save_np_png(oflesh, "s01_orange_flesh.png", 'sRGB')

    # 4) POMEGRANATE (Style 01: Royal glossy wine-crimson skin + packed jewel-ruby arils cross-section!)
    fbm_p = fbm_periodic(S, S, freqs=(3, 7, 16, 32), weights=(0.45, 0.28, 0.17, 0.10), seed=401)
    prind = (np.array([0.58, 0.03, 0.09]) * (1.0 - fbm_p[..., None]) +
             np.array([0.88, 0.12, 0.16]) * fbm_p[..., None])
    blush = np.clip((fbm_p - 0.62) * 2.4, 0.0, 0.42)
    prind = prind * (1.0 - blush[..., None]) + np.array([0.94, 0.44, 0.16]) * blush[..., None]
    save_np_png(prind, "s01_pomegranate_rind.png", 'sRGB')

    ch_frac = np.abs((((ang + np.pi) / (2.0 * np.pi) * 5.0) % 1.0) - 0.5) * 2.0
    walls = np.clip(
        np.clip((ch_frac - 0.82) / 0.10, 0.0, 1.0) +
        np.clip((rad - 0.77) / 0.05, 0.0, 1.0) +
        np.clip((0.14 - rad) / 0.05, 0.0, 1.0),
        0.0, 1.0
    )
    skin_rim = np.clip((rad - 0.88) / 0.04, 0.0, 1.0)
    rng_a = np.random.default_rng(402)
    pts_x = rng_a.uniform(-0.80, 0.80, 175)
    pts_y = rng_a.uniform(-0.80, 0.80, 175)
    min_d = np.full((S, S), 99.0, dtype=np.float32)
    min_dx = np.zeros((S, S), dtype=np.float32)
    min_dy = np.zeros((S, S), dtype=np.float32)
    for px, py in zip(pts_x, pts_y):
        if px * px + py * py > 0.62:
            continue
        dx = cx - px
        dy = cy - py
        d2 = dx * dx + dy * dy
        m = d2 < min_d
        min_d[m] = d2[m]
        min_dx[m] = dx[m]
        min_dy[m] = dy[m]
    dist = np.sqrt(min_d)
    aril_dome = np.clip(1.0 - dist / 0.085, 0.0, 1.0)
    glint = np.clip(1.0 - np.sqrt((min_dx + 0.020) ** 2 + (min_dy - 0.020) ** 2) / 0.025, 0.0, 1.0) ** 2.0
    pflesh = (np.array([0.42, 0.01, 0.05]) * (1.0 - aril_dome[..., None]) +
              np.array([0.98, 0.07, 0.22]) * aril_dome[..., None])
    pflesh = np.clip(pflesh + glint[..., None] * 0.90, 0.0, 1.0)
    pflesh = pflesh * (1.0 - walls[..., None]) + np.array([0.95, 0.86, 0.64]) * walls[..., None]
    pflesh = pflesh * (1.0 - skin_rim[..., None]) + np.array([0.74, 0.06, 0.12]) * skin_rim[..., None]
    save_np_png(pflesh, "s01_pomegranate_flesh.png", 'sRGB')

    # 5) STYLE 08 CRYSTAL WATERMELON STRIPES
    u_lin512 = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[None, :]
    v_lin512 = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)[:, None]
    is_dark = (np.floor(u_lin512 * 16.0).astype(np.int32) % 2 == 0).astype(np.float32)
    v_band = 0.85 + 0.22 * np.sin(v_lin512 * np.pi)
    crind_wm = (np.array([0.04, 0.42, 0.20]) * is_dark[..., None] +
                np.array([0.36, 0.96, 0.62]) * (1.0 - is_dark[..., None])) * v_band[..., None]
    save_np_png(crind_wm, "s08_watermelon_rind.png", 'sRGB')

    print("All game PBR textures generated cleanly!")


# ==============================================================================
# MESH + EXACT Z=0 BISECT BUILDERS (EXPORTS AS THREE.JS Y=0 CUT PLANE!)
# ==============================================================================

def set_smooth(obj, smooth=True):
    vals = [smooth] * len(obj.data.polygons)
    obj.data.polygons.foreach_set("use_smooth", vals)
    obj.data.update()


def load_tex(name, colorspace='sRGB'):
    path = os.path.join(TEX_DIR, name)
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_pbr_mat(name, tex_name=None, color=(1, 1, 1), roughness=0.25, metallic=0.0,
                 coat=0.45, coat_rough=0.12, normal_tex=None, normal_strength=0.35,
                 transmission=0.0, ior=1.5, emission=None, emission_strength=0.0,
                 closest_filter=False, vol_color=None, vol_density=2.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    if tex_name:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_tex(tex_name, 'sRGB')
        if closest_filter:
            t.interpolation = 'Closest'
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = coat_rough
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = transmission

    if emission is not None and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if normal_tex:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = load_tex(normal_tex, 'Non-Color')
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    if vol_color is not None:
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.inputs["Color"].default_value = (*vol_color, 1.0)
        vol.inputs["Density"].default_value = vol_density
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    return mat


def bisect_into_halves_z0(whole_obj, cap_mat, name_prefix):
    """
    Bisects along Blender Z=0 horizontal plane -> exports cleanly as Three.js Y=0 horizontal cut plane!
      - HalfPos (Blender Z >= 0 -> Three.js Y >= 0, upper half)
      - HalfNeg (Blender Z <= 0 -> Three.js Y <= 0, lower half)
    Fills the exact circular/oval cut cross-section with cleanly centered planar UV coordinates [0..1].
    """
    halves = []
    for side_name, clear_inner, clear_outer in (("HalfPos", True, False), ("HalfNeg", False, True)):
        copy_mesh = whole_obj.data.copy()
        copy_mesh.name = f"{name_prefix}_{side_name}"
        obj = bpy.data.objects.new(copy_mesh.name, copy_mesh)
        bpy.context.collection.objects.link(obj)
        obj.matrix_world = whole_obj.matrix_world.copy()

        cap_slot = len(obj.data.materials)
        obj.data.materials.append(cap_mat)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.verify()

        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        res = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=(0.0, 0.0, 0.0),
            plane_no=(0.0, 0.0, 1.0),
            clear_inner=clear_inner,
            clear_outer=clear_outer,
            use_snap_center=False,
        )

        cut_edges = [g for g in res["geom_cut"] if isinstance(g, bmesh.types.BMEdge)]
        if cut_edges:
            filled = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=cut_edges)
            cap_faces = [g for g in filled["geom"] if isinstance(g, bmesh.types.BMFace)]
            cut_verts = set()
            for e in cut_edges:
                cut_verts.update(e.verts)
            cx0 = sum(v.co.x for v in cut_verts) / max(1, len(cut_verts))
            cy0 = sum(v.co.y for v in cut_verts) / max(1, len(cut_verts))
            max_r = max((math.hypot(v.co.x - cx0, v.co.y - cy0) for v in cut_verts), default=0.5)
            max_r = max(max_r, 0.01)

            for f in cap_faces:
                f.material_index = cap_slot
                f.smooth = False
                for loop in f.loops:
                    u = 0.5 + 0.48 * (loop.vert.co.x - cx0) / max_r
                    v = 0.5 + 0.48 * (loop.vert.co.y - cy0) / max_r
                    loop[uv_layer].uv = (u, v)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        halves.append(obj)
    return halves[0], halves[1]


def build_ellipsoid_mesh(name, segs_u, segs_v, rx, ry, rz, ribbing=0.0, lobes=12,
                         pole_indent=0.04, flat=False):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    for iv in range(segs_v + 1):
        v_t = iv / segs_v
        phi = v_t * math.pi
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        p_ind = 1.0 - pole_indent * (abs(cos_p) ** 8) if pole_indent > 0 else 1.0
        ring = []
        for iu in range(segs_u + 1):
            u_t = iu / segs_u
            theta = u_t * 2.0 * math.pi
            rib = 1.0 + ribbing * math.cos(lobes * theta) * (sin_p ** 2) if ribbing > 0 else 1.0
            x = rx * sin_p * math.cos(theta) * rib
            y = ry * sin_p * math.sin(theta) * rib
            z = rz * cos_p * p_ind
            ring.append((bm.verts.new((x, y, z)), u_t, 1.0 - v_t))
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
    set_smooth(obj, not flat)
    return obj


def build_banana_mesh(name, segs_len=28, segs_ring=10, flat=False):
    """
    Iconic slender curved crescent banana in the Blender X-Z plane (front silhouette in glTF/Three.js!).
    Spans vertically along Z in [-1.05, +1.05] with a graceful sweeping crescent curve along X,
    so Blender Z=0 (Three.js Y=0) cuts it cleanly right across the middle!
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    for il in range(segs_len + 1):
        t = il / segs_len  # 0=bottom blossom tip (-Z), 1=top woody stalk (+Z)
        ang = (t - 0.5) * math.radians(118.0)
        R_arc = 1.24
        # Curve in X-Z plane! Convex belly bows toward -X, tips curve toward +X!
        cx = R_arc * (0.76 - math.cos(ang))
        cz = R_arc * math.sin(ang)
        # Outward radial normal in X-Z plane
        nx = -math.cos(ang)
        nz = math.sin(ang)

        # Authentic banana thickness profile: slender graceful curve, woody stem handle at top!
        if t < 0.06:
            rad = 0.035 + 0.16 * (t / 0.06) ** 0.7
        elif t < 0.80:
            s = (t - 0.06) / 0.74
            rad = 0.195 + 0.095 * math.sin(s * math.pi)
        elif t < 0.90:
            # Taper into stem neck
            s = (t - 0.80) / 0.10
            rad = 0.195 * (1.0 - 0.55 * s)
        else:
            # Woody square banana stalk handle!
            s = (t - 0.90) / 0.10
            rad = 0.088 * (1.0 - 0.15 * s)

        ring = []
        for ir in range(segs_ring + 1):
            u_t = ir / segs_ring
            theta = u_t * 2.0 * math.pi
            pent = 1.0 + (0.09 if not flat else 0.14) * math.cos(5.0 * theta)
            r_loc = rad * pent
            px = cx + nx * (r_loc * math.cos(theta))
            pz = cz + nz * (r_loc * math.cos(theta))
            py = r_loc * math.sin(theta) * 0.92
            ring.append((bm.verts.new((px, py, pz)), u_t, t))
        rings.append(ring)

    for il in range(segs_len):
        for ir in range(segs_ring):
            v00, u00, w00 = rings[il][ir]
            v01, u01, w01 = rings[il][ir + 1]
            v11, u11, w11 = rings[il + 1][ir + 1]
            v10, u10, w10 = rings[il + 1][ir]
            f = bm.faces.new((v00, v10, v11, v01))
            f.loops[0][uv_layer].uv = (u00, w00)
            f.loops[1][uv_layer].uv = (u10, w10)
            f.loops[2][uv_layer].uv = (u11, w11)
            f.loops[3][uv_layer].uv = (u01, w01)

    # Cap both ends
    for end_ring, flip in ((rings[0], False), (rings[-1], True)):
        center = sum((v.co for v, _, _ in end_ring[:-1]), Vector()) / (len(end_ring) - 1)
        vc = bm.verts.new(center)
        for ir in range(segs_ring):
            v0, u0, w0 = end_ring[ir]
            v1, u1, w1 = end_ring[ir + 1]
            f = bm.faces.new((vc, v1, v0) if flip else (vc, v0, v1))
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, w0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    set_smooth(obj, not flat)
    return obj


def add_curly_stem_child(parent, mat, base_z=0.90, scale=1.0, flat=False):
    curve_data = bpy.data.curves.new(name=parent.name + "_Stem", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = 10 if flat else 16
    curve_data.bevel_depth = 0.044 * scale
    curve_data.bevel_resolution = 1 if flat else 5
    curve_data.use_fill_caps = True
    spline = curve_data.splines.new('POLY')
    n_pts = 20 if flat else 34
    spline.points.add(n_pts - 1)
    for i in range(n_pts):
        t = i / (n_pts - 1)
        if t < 0.35:
            s = t / 0.35
            x = 0.06 * math.sin(s * math.pi * 0.65) * scale
            y = 0.02 * s * scale
            z = base_z - 0.03 + 0.21 * s * scale
            rad = 1.4 - 0.5 * s
        else:
            s = (t - 0.35) / 0.65
            ang = s * math.pi * 2.4
            sr = 0.14 * (1.0 - 0.55 * s) * scale
            x = (0.06 * scale) + sr * (1.0 - math.cos(ang)) + 0.08 * s * scale
            y = 0.02 * scale + 0.04 * math.sin(ang * 0.7) * scale
            z = base_z + 0.18 * scale + sr * math.sin(ang) + 0.03 * s * scale
            rad = 0.9 * (1.0 - 0.62 * s)
        spline.points[i].co = (x, y, z, 1.0)
        spline.points[i].radius = max(0.22, rad)
    obj = bpy.data.objects.new(parent.name + "_Stem", curve_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target='MESH')
    obj = bpy.context.active_object
    obj.select_set(False)
    obj.data.materials.append(mat)
    set_smooth(obj, not flat)
    obj.parent = parent
    return obj


def add_citrus_leaf_child(parent, mat, base_z=0.88, flat=False):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1 if flat else 2, radius=0.14,
                               matrix=Matrix.Translation((0, 0, base_z - 0.01)) @ Matrix.Diagonal((1.0, 1.0, 0.35, 1.0)))
    n_u = 6 if flat else 12
    n_v = 3 if flat else 5
    grid = []
    for iu in range(n_u + 1):
        t = iu / n_u
        width = 0.24 * math.sin(t * math.pi) ** 0.75
        lx = 0.06 + t * 0.62
        lz = base_z + 0.04 + 0.22 * math.sin(t * math.pi * 0.85) - 0.10 * (t ** 2)
        row = []
        for iv in range(n_v + 1):
            s = (iv / n_v) * 2.0 - 1.0
            ly = s * width
            row.append(bm.verts.new((lx, ly, lz + 0.035 * s * s)))
        grid.append(row)
    for iu in range(n_u):
        for iv in range(n_v):
            bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(parent.name + "_Leaf")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(parent.name + "_Leaf", mesh)
    bpy.context.collection.objects.link(obj)
    sol = obj.modifiers.new("LeafThick", 'SOLIDIFY')
    sol.thickness = 0.025
    obj.data.materials.append(mat)
    set_smooth(obj, not flat)
    obj.parent = parent
    return obj


def add_pomegranate_crown_child(parent, mat, base_z=0.85, flat=False):
    bm = bmesh.new()
    n_petals = 6
    segs = n_petals * (2 if flat else 4)
    rings = []
    levels = [
        (base_z - 0.06, 0.24, 0.0),
        (base_z + 0.06, 0.20, 0.02),
        (base_z + 0.18, 0.27, 0.09),
        (base_z + 0.28, 0.34, 0.16),
    ]
    for z_l, r_base, petal_amp in levels:
        ring = []
        for i in range(segs):
            a = (i / segs) * 2.0 * math.pi
            peak = max(0.0, math.cos(n_petals * a))
            r = r_base + petal_amp * (peak ** 1.4)
            z = z_l + (0.09 * peak if z_l > base_z + 0.20 else 0.0)
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)
    for il in range(len(levels) - 1):
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((rings[il][i], rings[il][ni], rings[il + 1][ni], rings[il + 1][i]))
    vc = bm.verts.new((0.0, 0.0, base_z + 0.06))
    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((vc, rings[1][ni], rings[1][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(parent.name + "_Crown")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(parent.name + "_Crown", mesh)
    bpy.context.collection.objects.link(obj)
    sol = obj.modifiers.new("CrownThick", 'SOLIDIFY')
    sol.thickness = 0.032
    obj.data.materials.append(mat)
    set_smooth(obj, not flat)
    obj.parent = parent
    return obj


def build_crystal_shards(prefix, outer_mat, core_mat, seed_base=1):
    shards = []
    for idx, (sname, mat) in enumerate([("ShardA", outer_mat), ("ShardB", core_mat), ("ShardC", core_mat)]):
        rng = random.Random(seed_base + idx * 17)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.22)
        sx = rng.uniform(0.55, 1.45)
        sy = rng.uniform(0.32, 0.65)
        sz = rng.uniform(1.15, 1.95)
        for v in bm.verts:
            v.co.x = v.co.x * sx * rng.uniform(0.75, 1.25)
            v.co.y = v.co.y * sy * rng.uniform(0.70, 1.20)
            v.co.z = v.co.z * sz * rng.uniform(0.75, 1.30)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{prefix}_{sname}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(sname, mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(mat)
        set_smooth(obj, False)
        shards.append(obj)
    return shards


def join_children_into_parent(parent):
    children = list(parent.children)
    if not children:
        return parent
    bpy.ops.object.select_all(action='DESELECT')
    for ch in children:
        bpy.context.view_layer.objects.active = ch
        for m in list(ch.modifiers):
            bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.ops.object.select_all(action='DESELECT')
    parent.select_set(True)
    for ch in children:
        ch.select_set(True)
    bpy.context.view_layer.objects.active = parent
    bpy.ops.object.join()
    parent.select_set(False)
    return parent


def export_asset_glb(objects, glb_name):
    path = os.path.join(GLB_DIR, glb_name)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_image_format='AUTO',
        export_draco_mesh_compression_enable=False,
    )
    print(f"  Exported {glb_name} ({os.path.getsize(path) / 1024.0:.0f} KB)")


# ==============================================================================
# BUILD ALL 10 GAME ASSET PACKS
# ==============================================================================

def build_all_style01_assets():
    print("\n=== BUILDING STYLE 01 (ORGANIC 3D) ASSETS ===")
    # 1) WATERMELON
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_wm_rind = make_pbr_mat("WM_Rind", tex_name="s01_watermelon_rind.png", roughness=0.25, coat=0.55, coat_rough=0.12)
    mat_wm_flesh = make_pbr_mat("WM_Flesh", tex_name="s01_watermelon_flesh.png", roughness=0.14, coat=0.90, coat_rough=0.05)
    mat_stem = make_pbr_mat("StemGreen", color=(0.15, 0.36, 0.07), roughness=0.36, coat=0.25)

    whole = build_ellipsoid_mesh("Whole", 36, 24, 1.0, 0.94, 0.94, ribbing=0.016, lobes=12, pole_indent=0.045)
    whole.data.materials.append(mat_wm_rind)
    add_curly_stem_child(whole, mat_stem, base_z=0.90, scale=0.95)
    join_children_into_parent(whole)
    h_pos, h_neg = bisect_into_halves_z0(whole, mat_wm_flesh, "WM")
    h_pos.name, h_neg.name = "HalfPos", "HalfNeg"
    export_asset_glb([whole, h_pos, h_neg], "stylized_watermelon.glb")

    # 2) BANANA (slender curved crescent in X-Z plane, bisected cleanly at Z=0!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_ban_peel = make_pbr_mat("Ban_Peel", tex_name="s01_banana_peel.png", roughness=0.28, coat=0.45, coat_rough=0.14)
    mat_ban_flesh = make_pbr_mat("Ban_Flesh", tex_name="s01_banana_flesh.png", roughness=0.35, coat=0.30, coat_rough=0.15)
    whole = build_banana_mesh("Whole", segs_len=28, segs_ring=12, flat=False)
    whole.data.materials.append(mat_ban_peel)
    h_pos, h_neg = bisect_into_halves_z0(whole, mat_ban_flesh, "BAN")
    h_pos.name, h_neg.name = "HalfPos", "HalfNeg"
    export_asset_glb([whole, h_pos, h_neg], "stylized_banana.glb")

    # 3) ORANGE (clean tangerine albedo + subtle true tangent-space pore normal map!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_or_rind = make_pbr_mat("Or_Rind", tex_name="s01_orange_rind.png", roughness=0.24, coat=0.58, coat_rough=0.12,
                               normal_tex="s01_orange_normal.png", normal_strength=0.32)
    mat_or_flesh = make_pbr_mat("Or_Flesh", tex_name="s01_orange_flesh.png", roughness=0.12, coat=0.92, coat_rough=0.04)
    mat_leaf = make_pbr_mat("CitrusLeaf", color=(0.12, 0.44, 0.08), roughness=0.28, coat=0.45)

    whole = build_ellipsoid_mesh("Whole", 36, 24, 0.96, 0.96, 0.91, ribbing=0.008, lobes=10, pole_indent=0.05)
    whole.data.materials.append(mat_or_rind)
    add_citrus_leaf_child(whole, mat_leaf, base_z=0.88, flat=False)
    join_children_into_parent(whole)
    h_pos, h_neg = bisect_into_halves_z0(whole, mat_or_flesh, "OR")
    h_pos.name, h_neg.name = "HalfPos", "HalfNeg"
    export_asset_glb([whole, h_pos, h_neg], "stylized_orange.glb")

    # 4) POMEGRANATE
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_pom_rind = make_pbr_mat("Pom_Rind", tex_name="s01_pomegranate_rind.png", roughness=0.22, coat=0.68, coat_rough=0.09)
    mat_pom_flesh = make_pbr_mat("Pom_Flesh", tex_name="s01_pomegranate_flesh.png", roughness=0.10, coat=0.95, coat_rough=0.03)

    whole = build_ellipsoid_mesh("Whole", 36, 24, 0.97, 0.95, 0.90, ribbing=0.028, lobes=6, pole_indent=0.04)
    whole.data.materials.append(mat_pom_rind)
    add_pomegranate_crown_child(whole, mat_pom_rind, base_z=0.85, flat=False)
    join_children_into_parent(whole)
    h_pos, h_neg = bisect_into_halves_z0(whole, mat_pom_flesh, "POM")
    h_pos.name, h_neg.name = "HalfPos", "HalfNeg"
    export_asset_glb([whole, h_pos, h_neg], "stylized_pomegranate.glb")

    # 5) STYLIZED BOMB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_iron = make_pbr_mat("BombIron", color=(0.06, 0.065, 0.08), roughness=0.26, metallic=0.82, coat=0.4)
    mat_brass = make_pbr_mat("BombBrass", color=(0.75, 0.50, 0.14), roughness=0.28, metallic=0.88)
    mat_spark = make_pbr_mat("BombSpark", color=(1.0, 0.45, 0.05), roughness=0.15, emission=(1.0, 0.35, 0.04), emission_strength=4.0)
    whole = build_ellipsoid_mesh("Whole", 28, 20, 0.92, 0.92, 0.92, ribbing=0.0, pole_indent=0.0)
    whole.data.materials.append(mat_iron)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.28, depth=0.22, location=(0, 0, 0.88))
    collar = bpy.context.active_object
    collar.data.materials.append(mat_brass)
    collar.parent = whole
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.16, location=(0.24, 0.0, 1.24))
    spark = bpy.context.active_object
    spark.data.materials.append(mat_spark)
    spark.parent = whole
    add_curly_stem_child(whole, mat_brass, base_z=0.95, scale=0.65)
    join_children_into_parent(whole)
    export_asset_glb([whole], "stylized_bomb.glb")


def build_all_style08_assets():
    print("\n=== BUILDING STYLE 08 (CRYSTAL LOW-POLY) ASSETS ===")
    # 1) CRYSTAL WATERMELON
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_em = make_pbr_mat("Cry_WM_Emerald", tex_name="s08_watermelon_rind.png", roughness=0.04,
                          coat=1.0, coat_rough=0.01, transmission=0.92, ior=1.62,
                          emission=(0.04, 0.55, 0.25), emission_strength=0.08,
                          closest_filter=True, vol_color=(0.10, 0.88, 0.42), vol_density=2.6)
    mat_ruby = make_pbr_mat("Cry_WM_Ruby", color=(0.92, 0.08, 0.20), roughness=0.04,
                            coat=1.0, coat_rough=0.01, transmission=0.90, ior=1.74,
                            emission=(0.95, 0.08, 0.20), emission_strength=0.18,
                            vol_color=(0.90, 0.06, 0.16), vol_density=3.2)
    whole = build_ellipsoid_mesh("Whole", 16, 8, 1.0, 1.0, 0.96, ribbing=0.0, pole_indent=0.0, flat=True)
    whole.data.materials.append(mat_em)
    bev = whole.modifiers.new("GemBevel", 'BEVEL')
    bev.width = 0.008
    bev.segments = 1
    shards = build_crystal_shards("CryWM", mat_em, mat_ruby, seed_base=101)
    export_asset_glb([whole] + shards, "crystal_watermelon.glb")

    # 2) CRYSTAL BANANA (slender faceted citrine gold crescent in X-Z plane!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_cit = make_pbr_mat("Cry_Ban_Citrine", color=(1.0, 0.78, 0.08), roughness=0.04,
                           coat=1.0, coat_rough=0.01, transmission=0.90, ior=1.64,
                           emission=(1.0, 0.72, 0.08), emission_strength=0.14,
                           vol_color=(1.0, 0.75, 0.10), vol_density=2.5)
    mat_topaz = make_pbr_mat("Cry_Ban_Topaz", color=(1.0, 0.92, 0.45), roughness=0.04,
                             coat=1.0, coat_rough=0.01, transmission=0.92, ior=1.62,
                             emission=(1.0, 0.88, 0.35), emission_strength=0.18)
    whole = build_banana_mesh("Whole", segs_len=12, segs_ring=6, flat=True)
    whole.data.materials.append(mat_cit)
    bev = whole.modifiers.new("GemBevel", 'BEVEL')
    bev.width = 0.007
    bev.segments = 1
    shards = build_crystal_shards("CryBan", mat_cit, mat_topaz, seed_base=202)
    export_asset_glb([whole] + shards, "crystal_banana.glb")

    # 3) CRYSTAL ORANGE
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_amb = make_pbr_mat("Cry_Or_Amber", color=(1.0, 0.42, 0.04), roughness=0.04,
                           coat=1.0, coat_rough=0.01, transmission=0.92, ior=1.64,
                           emission=(1.0, 0.38, 0.04), emission_strength=0.14,
                           vol_color=(1.0, 0.42, 0.04), vol_density=2.8)
    mat_leaf_cry = make_pbr_mat("Cry_Or_Leaf", color=(0.14, 0.88, 0.42), roughness=0.04,
                                coat=1.0, transmission=0.88, ior=1.60,
                                emission=(0.08, 0.65, 0.30), emission_strength=0.12)
    mat_or_core = make_pbr_mat("Cry_Or_Core", color=(1.0, 0.66, 0.14), roughness=0.04,
                               coat=1.0, transmission=0.92, ior=1.66,
                               emission=(1.0, 0.56, 0.10), emission_strength=0.18)
    whole = build_ellipsoid_mesh("Whole", 14, 8, 0.96, 0.96, 0.92, ribbing=0.0, pole_indent=0.0, flat=True)
    whole.data.materials.append(mat_amb)
    add_citrus_leaf_child(whole, mat_leaf_cry, base_z=0.88, flat=True)
    join_children_into_parent(whole)
    bev = whole.modifiers.new("GemBevel", 'BEVEL')
    bev.width = 0.006
    bev.segments = 1
    shards = build_crystal_shards("CryOr", mat_amb, mat_or_core, seed_base=303)
    export_asset_glb([whole] + shards, "crystal_orange.glb")

    # 4) CRYSTAL POMEGRANATE
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_garnet = make_pbr_mat("Cry_Pom_Garnet", color=(0.82, 0.04, 0.18), roughness=0.035,
                              coat=1.0, coat_rough=0.01, transmission=0.91, ior=1.78,
                              emission=(0.88, 0.04, 0.22), emission_strength=0.16,
                              vol_color=(0.82, 0.03, 0.16), vol_density=3.2)
    mat_aril_cry = make_pbr_mat("Cry_Pom_Aril", color=(1.0, 0.14, 0.38), roughness=0.03,
                                coat=1.0, transmission=0.92, ior=1.76,
                                emission=(1.0, 0.12, 0.34), emission_strength=0.26)
    whole = build_ellipsoid_mesh("Whole", 12, 8, 0.96, 0.96, 0.91, ribbing=0.03, lobes=6, pole_indent=0.0, flat=True)
    whole.data.materials.append(mat_garnet)
    add_pomegranate_crown_child(whole, mat_garnet, base_z=0.85, flat=True)
    join_children_into_parent(whole)
    bev = whole.modifiers.new("GemBevel", 'BEVEL')
    bev.width = 0.006
    bev.segments = 1
    shards = build_crystal_shards("CryPom", mat_garnet, mat_aril_cry, seed_base=404)
    export_asset_glb([whole] + shards, "crystal_pomegranate.glb")

    # 5) CRYSTAL BOMB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_obs = make_pbr_mat("Cry_Bomb_Obsidian", color=(0.03, 0.03, 0.05), roughness=0.05,
                           metallic=0.35, coat=1.0, coat_rough=0.01, transmission=0.25, ior=1.65)
    mat_magma = make_pbr_mat("Cry_Bomb_Magma", color=(1.0, 0.10, 0.06), roughness=0.08,
                             emission=(1.0, 0.14, 0.05), emission_strength=4.5)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.92)
    whole = bpy.context.active_object
    whole.name = "Whole"
    whole.data.materials.append(mat_obs)
    set_smooth(whole, False)
    for sp_dir in [(0, 0, 1), (0.85, 0.5, 0.2), (-0.85, 0.4, 0.3), (0.1, -0.85, 0.45), (-0.3, -0.5, -0.8)]:
        v = Vector(sp_dir).normalized()
        bpy.ops.mesh.primitive_cone_add(vertices=5, radius1=0.22, depth=0.65, location=v * 0.90)
        cone = bpy.context.active_object
        cone.rotation_euler = v.to_track_quat('Z', 'Y').to_euler()
        cone.data.materials.append(mat_magma)
        set_smooth(cone, False)
        cone.parent = whole
    join_children_into_parent(whole)
    export_asset_glb([whole], "crystal_bomb.glb")


# ==============================================================================
# WIDE STUDIO 4-FRUIT SHOWCASE PREVIEW RENDERS (ALL 4 FRUITS CLEARLY FRAMED!)
# ==============================================================================

def render_style_preview(style_key, out_png):
    print(f"\n=== RENDERING 4-FRUIT SHOWCASE PREVIEW: {style_key} ===")
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 56
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.max_bounces = 10 if style_key == "crystal" else 6
    scene.cycles.transmission_bounces = 10 if style_key == "crystal" else 4
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 600
    scene.view_settings.view_transform = 'AgX'
    try:
        scene.view_settings.look = 'AgX - Punchy'
    except Exception:
        pass
    scene.view_settings.exposure = -0.18

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix_cam = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.007, 0.009, 0.014, 1.0) if style_key == "crystal" else (0.014, 0.011, 0.009, 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 2.0
    nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.02, 0.025, 0.035, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (1.0, 0.98, 0.95, 1.0)
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    bg_refl = nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Strength"].default_value = 4.2 if style_key == "crystal" else 2.0
    nt.links.new(ramp.outputs["Color"], bg_refl.inputs["Color"])
    nt.links.new(lp.outputs["Is Camera Ray"], mix_cam.inputs["Fac"])
    nt.links.new(bg_refl.outputs["Background"], mix_cam.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_cam.inputs[2])
    nt.links.new(mix_cam.outputs["Shader"], out.inputs["Surface"])

    fruits = ["watermelon", "banana", "orange", "pomegranate"]
    xs = [-4.05, -1.35, 1.35, 4.05]
    for fkind, x_pos in zip(fruits, xs):
        glb_path = os.path.join(GLB_DIR, f"{style_key}_{fkind}.glb")
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb_path)
        imported = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
        for obj in imported:
            if obj.name.startswith("Whole"):
                obj.location = (x_pos - 0.12, 0.25, 0.12)
                if fkind == "banana":
                    obj.rotation_euler = (math.radians(8), math.radians(-16), math.radians(-12))
                else:
                    obj.rotation_euler = (math.radians(10), math.radians(-12), math.radians(22))
            elif obj.name.startswith("HalfNeg"):
                # Show the freshly cut Z=0 textured cross-section tilted right toward the camera!
                obj.location = (x_pos + 0.56, -0.78, -0.42)
                obj.scale = (0.64, 0.64, 0.64)
                # HalfNeg has cap facing +Z; tilt -62° around X so the juicy cut cap faces camera!
                obj.rotation_euler = (math.radians(-62), math.radians(12), math.radians(10))
            elif obj.name.startswith("Shard"):
                idx = 0 if "A" in obj.name else (1 if "B" in obj.name else 2)
                offsets = [(0.74, -0.75, -0.45), (0.44, -0.88, -0.68), (0.94, -0.58, -0.14)]
                ox, oy, oz = offsets[idx]
                obj.location = (x_pos + ox, oy, oz)
                obj.scale = (1.15, 1.15, 1.15)
                obj.rotation_euler = (math.radians(28 * (idx + 1)), math.radians(45 * idx), math.radians(20 * idx))
            else:
                obj.hide_render = True

    def add_l(name, loc, tgt, energy, sx, sy, col=(1, 1, 1)):
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy = energy
        ld.shape = 'RECTANGLE'
        ld.size = sx
        ld.size_y = sy
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat('-Z', 'Y').to_euler()

    add_l("KeyStrip", (-2.0, -5.5, 4.5), (0, 0, 0), 620, 11.0, 2.2, (1.0, 0.97, 0.92))
    add_l("BackRim", (0.0, 5.2, 3.4), (0, 0, 0), 920 if style_key == "crystal" else 540, 12.0, 2.5, (0.85, 0.95, 1.0))
    add_l("FrontFill", (2.5, -6.0, 0.6), (0, 0, -0.2), 160, 10.0, 2.0, (1.0, 0.92, 0.88))

    cd = bpy.data.cameras.new("Cam")
    cd.lens = 38.0
    cam = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector((0.0, -11.6, 1.25))
    cam.rotation_euler = (Vector((0.0, 0.0, -0.05)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam

    out_path = os.path.join(PREVIEW_DIR, out_png)
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"Rendered preview {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    generate_all_textures()
    build_all_style01_assets()
    build_all_style08_assets()
    render_style_preview("stylized", "preview_style_01_fruits.png")
    render_style_preview("crystal", "preview_style_08_fruits.png")
    print("\nALL 10 GLB ASSETS & 2 SHOWCASE PREVIEWS COMPLETE!")
