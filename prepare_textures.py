import bpy
import numpy as np
import os

TEX_DIR = "/home/luis/gyro-3d-lookdev/textures"

def load_img_np(filename):
    path = os.path.join(TEX_DIR, filename)
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    bpy.data.images.remove(img)
    return arr

def save_img_np(arr, filename, colorspace='sRGB'):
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
    print(f"Saved {out_path} ({w}x{h})")

def make_seamless_x(arr, blend_frac=0.07):
    """Smooth horizontal wrap cross-fade so UV sphere has zero visible seam."""
    h, w, c = arr.shape
    bw = max(8, int(w * blend_frac))
    out = arr.copy()
    # Roll half-width, blend across center seam, roll back
    rolled = np.roll(arr, w // 2, axis=1)
    mid = w // 2
    t = np.linspace(0.0, 1.0, bw, dtype=np.float32)
    # Cosine ease
    alpha = 0.5 - 0.5 * np.cos(np.pi * t)
    left_strip = rolled[:, mid - bw:mid, :]
    right_strip = rolled[:, mid:mid + bw, :]
    # Mirror-blend right across seam
    blended = left_strip * (1.0 - alpha[None, :, None]) + right_strip[:, ::-1, :] * alpha[None, :, None]
    # Softly blend into both sides around the seam
    half = bw // 2
    t2 = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :, None]
    w_cos = 0.5 - 0.5 * np.cos(np.pi * t2)
    # Use smooth overlap between left edge and right edge directly
    out = arr.copy()
    edge_l = arr[:, :bw, :]
    edge_r = arr[:, -bw:, :]
    # Blend left edge toward right edge smoothly
    w_l = (0.5 + 0.5 * np.cos(np.pi * np.linspace(0, 1, bw, dtype=np.float32)))[None, :, None] * 0.5
    out[:, :bw, :] = edge_l * (1.0 - w_l) + edge_r[:, ::-1, :] * w_l
    out[:, -bw:, :] = edge_r * (1.0 - w_l[:, ::-1, :]) + edge_l[:, ::-1, :] * w_l[:, ::-1, :]
    return out

def fbm_2d_seamless_x(h, w, freqs=(4, 8, 16, 32), weights=(0.5, 0.25, 0.15, 0.10), seed=42):
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 2 * np.pi, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0, 2 * np.pi, h, endpoint=False, dtype=np.float32)[:, None]
    acc = np.zeros((h, w), dtype=np.float32)
    for freq, wt in zip(freqs, weights):
        # Sum several random periodic harmonics (strictly seamless in X and Y!)
        layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(6):
            kx = rng.integers(1, freq + 1)
            ky = rng.integers(1, freq + 1)
            sx = rng.choice([-1, 1])
            ph = rng.uniform(0, 2 * np.pi)
            layer += np.sin(sx * kx * u + ky * v + ph)
        layer /= 6.0
        acc += wt * layer
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)
    return acc

# -------------------------------------------------------
# 1) STYLE 01: Stylized 3D (Nintendo / Pixar)
# -------------------------------------------------------
rind01 = load_img_np("tex_01_rind_1796569477098.jpg")
rind01_s = make_seamless_x(rind01, 0.06)
save_img_np(rind01_s, "tex_01_rind_clean.png", 'sRGB')

# Painterly bump & roughness from luminance
lum01 = 0.299 * rind01_s[..., 0] + 0.587 * rind01_s[..., 1] + 0.114 * rind01_s[..., 2]
bump01 = np.clip(0.5 + (lum01 - np.mean(lum01)) * 0.9, 0.0, 1.0)
rough01 = np.clip(0.24 + (1.0 - lum01) * 0.18, 0.16, 0.48)
save_img_np(bump01, "tex_01_rind_bump.png", 'Non-Color')
save_img_np(rough01, "tex_01_rind_rough.png", 'Non-Color')

flesh01 = load_img_np("tex_01_flesh_1796569493097.jpg")
save_img_np(flesh01, "tex_01_flesh_clean.png", 'sRGB')
lum_f01 = 0.299 * flesh01[..., 0] + 0.587 * flesh01[..., 1] + 0.114 * flesh01[..., 2]
save_img_np(np.clip(lum_f01, 0.0, 1.0), "tex_01_flesh_bump.png", 'Non-Color')

# -------------------------------------------------------
# 2) STYLE 06: Ukiyo-e Sumi-e & Gold Leaf (Okami)
# -------------------------------------------------------
rind06 = load_img_np("tex_06_rind_1796569476669.jpg")
rind06_s = make_seamless_x(rind06, 0.06)
save_img_np(rind06_s, "tex_06_rind_clean.png", 'sRGB')

# Extract gold-leaf mask: bright warm yellow-gold flecks (high R, med-high G, low B, R > G * 0.95)
r6, g6, b6 = rind06_s[..., 0], rind06_s[..., 1], rind06_s[..., 2]
gold_score = np.clip(((r6 - b6) - 0.22) * 3.5, 0.0, 1.0) * np.clip((r6 - 0.52) * 4.0, 0.0, 1.0) * np.clip((r6 - g6 * 0.85) * 4.5, 0.0, 1.0)
gold_mask06 = np.clip(gold_score * 2.2, 0.0, 1.0)
save_img_np(gold_mask06, "tex_06_rind_gold.png", 'Non-Color')

# Washi paper grain high-frequency extraction from rind06
lum06 = 0.299 * r6 + 0.587 * g6 + 0.114 * b6
save_img_np(np.clip(0.5 + (lum06 - np.mean(lum06)) * 1.1, 0.0, 1.0), "tex_06_rind_bump.png", 'Non-Color')

# Synthesize matching Ukiyo-e Vermilion Watercolor Washi Flesh + Gold Flecks (1024x1024)
H, W = 1024, 1024
fbm_wash = fbm_2d_seamless_x(H, W, freqs=(3, 7, 15, 31), weights=(0.45, 0.28, 0.17, 0.10), seed=606)
fbm_fine = fbm_2d_seamless_x(H, W, freqs=(24, 48, 96), weights=(0.5, 0.3, 0.2), seed=607)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = (xx / W - 0.5) * 2.0, (yy / H - 0.5) * 2.0
rad = np.sqrt(cx * cx + cy * cy)
ang = np.arctan2(cy, cx)
# Radial painterly watercolor strokes + pigment granulation
radial_strokes = 0.5 + 0.5 * np.sin(ang * 14.0 + fbm_wash * 5.0)
wash = np.clip(0.55 * fbm_wash + 0.25 * radial_strokes + 0.20 * fbm_fine, 0.0, 1.0)

# Vermilion-red mineral pigment palette (matching concept #06!)
c_deep = np.array([0.62, 0.10, 0.08], dtype=np.float32)
c_mid  = np.array([0.86, 0.22, 0.17], dtype=np.float32)
c_pale = np.array([0.96, 0.52, 0.42], dtype=np.float32)

flesh06 = np.zeros((H, W, 3), dtype=np.float32)
t_lo = np.clip(wash * 1.6, 0.0, 1.0)[..., None]
t_hi = np.clip((wash - 0.55) * 2.2, 0.0, 1.0)[..., None]
flesh06 = c_deep * (1.0 - t_lo) + c_mid * t_lo
flesh06 = flesh06 * (1.0 - t_hi * 0.55) + c_pale * (t_hi * 0.55)
# Subtle washi fiber texture overlay
flesh06 *= (0.90 + 0.18 * fbm_fine[..., None])

# Add crisp kintsugi gold-leaf flecks on flesh
rng = np.random.default_rng(608)
gold_flesh_mask = np.zeros((H, W), dtype=np.float32)
for _ in range(95):
    gx = rng.integers(40, W - 40)
    gy = rng.integers(40, H - 40)
    gr = rng.uniform(2.5, 9.5)
    y0, y1 = max(0, int(gy - gr * 2)), min(H, int(gy + gr * 2))
    x0, x1 = max(0, int(gx - gr * 2)), min(W, int(gx + gr * 2))
    dy = (np.arange(y0, y1)[:, None] - gy)
    dx = (np.arange(x0, x1)[None, :] - gx)
    d = np.sqrt(dx * dx + dy * dy) / gr
    irregular = d + 0.35 * np.sin(np.arctan2(dy, dx) * 3.0 + rng.uniform(0, 6))
    patch = (irregular < 0.95).astype(np.float32)
    gold_flesh_mask[y0:y1, x0:x1] = np.maximum(gold_flesh_mask[y0:y1, x0:x1], patch)

gold_col = np.array([0.95, 0.78, 0.32], dtype=np.float32)
flesh06 = flesh06 * (1.0 - gold_flesh_mask[..., None]) + gold_col * gold_flesh_mask[..., None]
save_img_np(flesh06, "tex_06_flesh_clean.png", 'sRGB')
save_img_np(gold_flesh_mask, "tex_06_flesh_gold.png", 'Non-Color')
save_img_np(np.clip(0.5 + (fbm_fine - 0.5) * 0.9, 0.0, 1.0), "tex_06_flesh_bump.png", 'Non-Color')

# -------------------------------------------------------
# 3) STYLE 08: Faceted Low-Poly Translucent Crystal
# -------------------------------------------------------
# 16 meridian facets -> 8 pairs of alternating deep emerald & luminous mint-jade!
u_lin = np.linspace(0.0, 1.0, W, endpoint=False, dtype=np.float32)[None, :]
v_lin = np.linspace(0.0, 1.0, H, endpoint=False, dtype=np.float32)[:, None]
stripe_idx = np.floor(u_lin * 16.0).astype(np.int32)
is_dark = (stripe_idx % 2 == 0).astype(np.float32)
# Subtle vertical facet brilliance gradient
v_band = 0.85 + 0.25 * np.sin(v_lin * np.pi)
c_emerald_dark = np.array([0.04, 0.38, 0.19], dtype=np.float32)
c_emerald_lite = np.array([0.36, 0.95, 0.62], dtype=np.float32)
rind08 = (c_emerald_dark * is_dark[..., None] + c_emerald_lite * (1.0 - is_dark[..., None])) * v_band[..., None]
save_img_np(rind08, "tex_08_rind_clean.png", 'sRGB')

# Ruby crystal flesh albedo (rich faceted crimson with internal glow variation)
fbm08 = fbm_2d_seamless_x(H, W, freqs=(4, 10, 20), weights=(0.5, 0.3, 0.2), seed=808)
c_ruby_lo = np.array([0.55, 0.02, 0.08], dtype=np.float32)
c_ruby_hi = np.array([0.98, 0.14, 0.24], dtype=np.float32)
flesh08 = c_ruby_lo * (1.0 - fbm08[..., None]) + c_ruby_hi * fbm08[..., None]
save_img_np(flesh08, "tex_08_flesh_clean.png", 'sRGB')

# -------------------------------------------------------
# 4) STYLE 10: Liquid Chrome & Iridescent Glass (Avant-Garde 3D)
# -------------------------------------------------------
# Organic flowing wavy vertical chrome vs emerald-chrome stripes (strictly seamless in X!)
warp = fbm_2d_seamless_x(H, W, freqs=(3, 6, 12), weights=(0.55, 0.30, 0.15), seed=1010)
u_rad = u_lin * 2.0 * np.pi
# 9 lush wavy liquid-emerald stripes alternating with mirror silver-chrome!
wave_phase = 9.0 * u_rad + (warp - 0.5) * 2.4 + 0.55 * np.sin(v_lin * 2.0 * np.pi * 2.0 + u_rad * 3.0)
stripe_wave = 0.5 + 0.5 * np.sin(wave_phase)
# Crisp sculpted transitions with glossy liquid bevel
emerald_mask = np.clip((stripe_wave - 0.38) / 0.24, 0.0, 1.0)
# Smoothstep
emerald_mask = emerald_mask * emerald_mask * (3.0 - 2.0 * emerald_mask)

# Subtle liquid-mercury height displacement along stripes!
height10 = 0.35 + 0.55 * emerald_mask + 0.10 * np.sin(wave_phase * 2.0) * 0.5

# Albedo: bright mirror silver-chrome (#EEF4FF) vs saturated deep anodized emerald (#089E4A)
c_silver = np.array([0.92, 0.95, 0.99], dtype=np.float32)
c_chrome_green = np.array([0.05, 0.58, 0.24], dtype=np.float32)
c_chrome_green_hi = np.array([0.16, 0.85, 0.42], dtype=np.float32)
green_var = c_chrome_green * (1.0 - warp[..., None]) + c_chrome_green_hi * warp[..., None]
rind10 = c_silver * (1.0 - emerald_mask[..., None]) + green_var * emerald_mask[..., None]
save_img_np(rind10, "tex_10_rind_albedo.png", 'sRGB')
save_img_np(emerald_mask, "tex_10_rind_mask.png", 'Non-Color')
save_img_np(np.clip(height10, 0.0, 1.0), "tex_10_rind_height.png", 'Non-Color')

# Liquid-ruby glass flesh derived from flesh01 fibrous veins shifted to electric neon-crimson
flesh10 = flesh01[..., :3].copy()
# Enhance fibrous contrast & shift to juicy neon-crimson/ruby glass
flesh10[..., 0] = np.clip(flesh10[..., 0] * 1.18, 0.0, 1.0)
flesh10[..., 1] = np.clip(flesh10[..., 1] * 0.38, 0.0, 1.0)
flesh10[..., 2] = np.clip(flesh10[..., 2] * 0.58 + 0.08, 0.0, 1.0)
save_img_np(flesh10, "tex_10_flesh_albedo.png", 'sRGB')
lum_f10 = 0.299 * flesh10[..., 0] + 0.587 * flesh10[..., 1] + 0.114 * flesh10[..., 2]
save_img_np(np.clip(lum_f10 * 1.25, 0.0, 1.0), "tex_10_flesh_bump.png", 'Non-Color')

print("ALL TEXTURES PREPARED SUCCESSFULLY!")
