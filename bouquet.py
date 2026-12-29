import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Colors
BG = "#120309"
GOLD_TRIM = "#ffe299"
GOLD_GLOW = "#ffb84d"
WRAP_BACK_FILL = "#b83b6e"
WRAP_FRONT_FILL = "#e66ca0"
WRAP_EDGE = "#ffe6a8"
BOW_CORE = "#fff0f7"
BOW_GLOW = "#ff66a3"

# Vibrant individual palettes for the 7 roses: (petal rim, petal fill)
ROSE_PALETTES = [
    ("#ffccd9", "#ff2e63"),  # Top center: Ruby crimson
    ("#ffe6b3", "#ff9933"),  # Upper left: Golden amber
    ("#f0ccff", "#c44dff"),  # Upper right: Glowing lavender
    ("#fff0f5", "#ff4d94"),  # Center hero: Bright hot pink
    ("#ffd6cc", "#ff664d"),  # Lower left: Coral peach
    ("#ffd9ec", "#e60073"),  # Lower right: Deep magenta
    ("#fff2cc", "#ff5e99"),  # Bottom front: Rose-gold pink
]

rng = np.random.default_rng(7)


# Helper: build glowing fairy-light dots (halo + bright core) that also store scattered start coords
def make_assembly_layer(ax, x, y, z, color, s_core=2.8, s_halo=22, alpha_core=0.88, alpha_halo=0.09, z_ord=5):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(x)

    # Random 3D scattered starting positions ("come out of nowhere")
    ang = rng.uniform(0, 2 * np.pi, n)
    elev = rng.uniform(-1.0, 1.0, n)
    dist = rng.uniform(1.8, 3.8, n)
    sx = dist * np.sqrt(1 - elev ** 2) * np.cos(ang)
    sy = dist * elev
    sz = dist * np.sqrt(1 - elev ** 2) * np.sin(ang)

    # Staggered arrival delay so the bouquet shimmers into shape piece by piece
    delay = rng.uniform(0.0, 0.35, n)

    halo = ax.scatter(sx, sy, s=s_halo, c=color, alpha=alpha_halo, edgecolors="none", zorder=z_ord)
    core = ax.scatter(sx, sy, s=s_core, c=color, alpha=alpha_core, edgecolors="none", zorder=z_ord + 0.1)
    return {
        "halo": halo,
        "core": core,
        "tx": x,
        "ty": y,
        "tz": z,
        "sx": sx,
        "sy": sy,
        "sz": sz,
        "delay": delay,
        "s_core": s_core,
        "s_halo": s_halo,
    }


# 1. Rose shaped from glowing fairy-light petal outlines + inner filler
def make_light_rose(cx, cy, cz, radius=0.30):
    xs, ys, zs, is_rim = [], [], [], []

    rings = [
        (3, 0.08, 0.22, 0.26, 0.0),
        (4, 0.15, 0.34, 0.38, 0.6),
        (5, 0.23, 0.44, 0.48, 0.2),
        (6, 0.32, 0.54, 0.56, 0.9),
        (7, 0.41, 0.62, 0.60, 0.4),
    ]

    for n_petals, r_off, p_w, p_h, ang_off in rings:
        for k in range(n_petals):
            base_ang = ang_off + k * (2 * np.pi / n_petals)
            t = np.linspace(0, 1, 20)
            px_right = (p_w * radius * 0.5) * np.sin(t * np.pi) ** 0.72
            py_right = (p_h * radius) * (t ** 0.85)
            px = np.concatenate([px_right, -px_right[::-1]])
            py = np.concatenate([py_right, py_right[::-1]]) + r_off * radius * 0.35

            ca, sa = np.cos(base_ang), np.sin(base_ang)
            rx = cx + px * ca - py * sa
            ry = cy + px * sa + py * ca
            rz = cz + 0.06 * np.sin(t.tolist() * 2) if False else np.full_like(rx, cz)

            xs.append(rx)
            ys.append(ry)
            zs.append(rz)
            is_rim.append(np.ones(len(rx), dtype=bool))

            n_fill = 10
            ft = rng.uniform(0.15, 0.92, n_fill)
            fw = rng.uniform(-0.75, 0.75, n_fill)
            fpx = fw * (p_w * radius * 0.45) * np.sin(ft * np.pi) ** 0.72
            fpy = (p_h * radius) * (ft ** 0.85) + r_off * radius * 0.35
            frx = cx + fpx * ca - fpy * sa
            fry = cy + fpx * sa + fpy * ca
            frz = np.full(n_fill, cz - 0.02)

            xs.append(frx)
            ys.append(fry)
            zs.append(frz)
            is_rim.append(np.zeros(n_fill, dtype=bool))

    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(is_rim)


# 2. Build a wrapping sheet with dense glowing fill and ALL edges highlighted
def make_sheet_lights(corners, z_val=0.0, n_fill=420, n_edge=48):
    pts = np.array(corners, dtype=float)
    u = rng.uniform(0, 1, n_fill)
    v = rng.uniform(0, 1, n_fill)
    fx = (1 - u) * (1 - v) * pts[0, 0] + u * (1 - v) * pts[1, 0] + u * v * pts[2, 0] + (1 - u) * v * pts[3, 0]
    fy = (1 - u) * (1 - v) * pts[0, 1] + u * (1 - v) * pts[1, 1] + u * v * pts[2, 1] + (1 - u) * v * pts[3, 1]
    fz = np.full(n_fill, z_val)

    ex, ey = [], []
    # Outline all 4 edges so the wrapping paper shape is unmistakably clear
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        t = np.linspace(0, 1, n_edge)
        ex.append(p1[0] + (p2[0] - p1[0]) * t)
        ey.append(p1[1] + (p2[1] - p1[1]) * t)
    ex = np.concatenate(ex)
    ey = np.concatenate(ey)
    ez = np.full_like(ex, z_val + 0.01)
    return fx, fy, fz, ex, ey, ez


# 3. Fluffy glowing ribbon bow with flowing tails (made of lights)
def make_bow_lights(y_tie=-0.56, z_front=0.22):
    xs, ys, zs = [], [], []
    for side in (-1, 1):
        for scale, y_off in [(1.0, 0.0), (0.76, 0.015), (0.52, -0.01)]:
            u = rng.uniform(0, 2 * np.pi, 220)
            v = rng.uniform(-1, 1, 220)
            lr = 0.52 * scale * (np.abs(np.sin(u / 2)) ** 0.85)
            lx = side * (0.04 + lr * (0.9 + 0.1 * np.cos(u)))
            ly = y_tie + y_off + 0.21 * scale * np.sin(u) + v * 0.045 * np.abs(np.sin(u / 2))
            lz = z_front + 0.05 * np.sin(u / 2)
            xs.append(lx)
            ys.append(ly)
            zs.append(lz)

        p = rng.uniform(0, 1, 190)
        w = rng.uniform(-1, 1, 190) * (0.032 + 0.02 * p)
        tx = side * (0.05 + 0.42 * p + 0.08 * np.sin(p * 5.5)) + w
        ty = y_tie - 0.04 - 0.78 * p
        tz = z_front + 0.04 * np.cos(p * 4.0)
        xs.append(tx)
        ys.append(ty)
        zs.append(tz)

    kt = rng.uniform(0, 2 * np.pi, 180)
    kr = np.sqrt(rng.uniform(0, 1, 180))
    xs.append(0.11 * kr * np.cos(kt))
    ys.append(y_tie + 0.09 * kr * np.sin(kt))
    zs.append(np.full(180, z_front + 0.08))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)


def rotate_y(x, y, z, angle):
    ca, sa = np.cos(angle), np.sin(angle)
    xr = x * ca + z * sa
    return xr, y


def main():
    fig, ax = plt.subplots(figsize=(7.5, 9.4), facecolor=BG)
    ax.set_facecolor(BG)

    layers = []

    # --- A. BACK WRAPPING SHEETS (much brighter & fully outlined) ---
    back_sheets = [
        ([(-0.62, 1.32), (0.62, 1.32), (0.42, -0.56), (-0.42, -0.56)], -0.18),
        ([(-1.26, 0.96), (-0.32, 1.18), (-0.12, -0.56), (-0.68, -0.30)], -0.12),
        ([(0.32, 1.18), (1.26, 0.96), (0.68, -0.30), (0.12, -0.56)], -0.12),
    ]
    for corners, zv in back_sheets:
        fx, fy, fz, ex, ey, ez = make_sheet_lights(corners, z_val=zv, n_fill=420, n_edge=46)
        layers.append(make_assembly_layer(ax, fx, fy, fz, WRAP_BACK_FILL, s_core=2.8, s_halo=18, alpha_core=0.58, alpha_halo=0.07, z_ord=1))
        layers.append(make_assembly_layer(ax, ex, ey, ez, GOLD_TRIM, s_core=3.8, s_halo=26, alpha_core=0.90, alpha_halo=0.14, z_ord=2))

    # --- B. EXACTLY 7 COLOURFUL GLOWING ROSES (1-2-1-2-1 layout, no leaves) ---
    rose_layout = [
        (0.00, 0.86, -0.02, 0.29),   # Top center
        (-0.56, 0.54, 0.04, 0.28),   # Upper left
        (0.56, 0.54, 0.04, 0.28),    # Upper right
        (0.00, 0.34, 0.09, 0.33),    # Big hero center rose
        (-0.58, 0.02, 0.05, 0.29),   # Lower left
        (0.58, 0.02, 0.05, 0.29),    # Lower right
        (0.00, -0.18, 0.10, 0.29),   # Bottom front rose
    ]
    for idx, (cx, cy, cz, rad) in enumerate(rose_layout):
        rx, ry, rz, rim = make_light_rose(cx, cy, cz, radius=rad)
        rim_col, fill_col = ROSE_PALETTES[idx % len(ROSE_PALETTES)]
        layers.append(make_assembly_layer(ax, rx[~rim], ry[~rim], rz[~rim], fill_col, s_core=3.4, s_halo=24, alpha_core=0.65, alpha_halo=0.09, z_ord=10 + idx * 0.2))
        layers.append(make_assembly_layer(ax, rx[rim], ry[rim], rz[rim], rim_col, s_core=2.8, s_halo=18, alpha_core=0.92, alpha_halo=0.10, z_ord=10.1 + idx * 0.2))

    # --- C. FRONT SIDE-FOLDED WRAPPING SHEETS (clearly visible holding the bouquet) ---
    front_sheets = [
        ([(-1.18, 0.42), (-0.86, 0.60), (-0.28, -0.48), (-0.70, -0.26)], 0.12),
        ([(0.86, 0.60), (1.18, 0.42), (0.70, -0.26), (0.28, -0.48)], 0.12),
        ([(-0.42, -0.54), (0.42, -0.54), (0.54, -1.42), (-0.54, -1.42)], 0.10),
    ]
    for corners, zv in front_sheets:
        fx, fy, fz, ex, ey, ez = make_sheet_lights(corners, z_val=zv, n_fill=360, n_edge=46)
        layers.append(make_assembly_layer(ax, fx, fy, fz, WRAP_FRONT_FILL, s_core=2.5, s_halo=16, alpha_core=0.52, alpha_halo=0.06, z_ord=16))
        layers.append(make_assembly_layer(ax, ex, ey, ez, WRAP_EDGE, s_core=3.6, s_halo=24, alpha_core=0.90, alpha_halo=0.14, z_ord=17))

    # --- D. FLUFFY GLOWING BOW ---
    bx, by, bz = make_bow_lights(y_tie=-0.56, z_front=0.22)
    layers.append(make_assembly_layer(ax, bx, by, bz, BOW_GLOW, s_core=3.6, s_halo=28, alpha_core=0.58, alpha_halo=0.12, z_ord=22))
    layers.append(make_assembly_layer(ax, bx, by, bz, BOW_CORE, s_core=2.2, s_halo=10, alpha_core=0.94, alpha_halo=0.08, z_ord=23))

    # --- E. TWINKLING AMBIENT FAIRY LIGHTS ---
    n_lights = 140
    angles = rng.uniform(0, 2 * np.pi, n_lights)
    radii = np.sqrt(rng.uniform(0.20, 1.0, n_lights))
    fx_base = radii * np.cos(angles) * 1.65
    fy_base = radii * np.sin(angles) * 1.55 + 0.02
    f_phase = rng.uniform(0, 2 * np.pi, n_lights)
    f_sizes = rng.uniform(2.0, 5.5, n_lights)

    fairy_glow = ax.scatter(fx_base, fy_base, s=f_sizes * 16, c=GOLD_GLOW, alpha=0.12, edgecolors="none", zorder=28)
    fairy_core = ax.scatter(fx_base, fy_base, s=f_sizes, c="#fff9e6", alpha=0.90, edgecolors="none", zorder=29)

    # --- F. BIRTHDAY MESSAGE (fades in as the bouquet assembles) ---
    txt1 = ax.text(
        0.0, -1.62, "Happy Birthday Sneha!!",
        color="#ffd6eb", fontsize=15, ha="center",
        fontstyle="italic", family="serif", alpha=0.0
    )
    txt2 = ax.text(
        0.0, -1.80, "May your year be filled with love, joy, and beautiful memories.",
        color=GOLD_TRIM, fontsize=11.5, ha="center",
        fontstyle="italic", family="serif", alpha=0.0
    )
    txt3 = ax.text(
        0.88, -1.98, "with love, your Tess",
        color="#ff85c1", fontsize=11.5, ha="right",
        fontstyle="italic", family="serif", alpha=0.0
    )

    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-2.16, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()

    assembly_frames = 75.0

    def update(frame):
        t = frame * 0.05
        # Progress from 0.0 (scattered dust) to 1.0 (fully assembled bouquet)
        global_prog = min(1.0, frame / assembly_frames)
        # Begin smooth continuous 3D spin once assembled (slight drift during assembly)
        spin_angle = 0.0 if frame < 20 else (frame - 20) * 0.032

        for ly in layers:
            # Individual per-dot eased arrival
            p = np.clip((global_prog - ly["delay"]) / (1.0 - ly["delay"]), 0.0, 1.0)
            ease = 1.0 - (1.0 - p) ** 3

            # Interpolate from scattered fairy dust -> final bouquet shape
            cur_x = ly["sx"] + (ly["tx"] - ly["sx"]) * ease
            cur_y = ly["sy"] + (ly["ty"] - ly["sy"]) * ease
            cur_z = ly["sz"] + (ly["tz"] - ly["sz"]) * ease

            # Apply smooth 3D spin around Y-axis
            rx, ry = rotate_y(cur_x, cur_y, cur_z, spin_angle)
            coords = np.column_stack((rx, ry))
            ly["halo"].set_offsets(coords)
            ly["core"].set_offsets(coords)

        # Fade in birthday message near the end of assembly
        msg_alpha = np.clip((global_prog - 0.55) / 0.45, 0.0, 1.0)
        txt1.set_alpha(msg_alpha)
        txt2.set_alpha(msg_alpha)
        txt3.set_alpha(msg_alpha)

        # Twinkling fairy lights
        fx = fx_base + 0.035 * np.sin(t * 0.9 + f_phase)
        fy = fy_base + 0.035 * np.cos(t * 1.1 + f_phase)
        twinkle = 0.42 + 0.58 * np.sin(t * 2.6 + f_phase)
        fairy_core.set_offsets(np.column_stack((fx, fy)))
        fairy_glow.set_offsets(np.column_stack((fx, fy)))
        fairy_core.set_sizes(f_sizes * twinkle)
        fairy_glow.set_sizes(f_sizes * 16 * twinkle)

        return [fairy_core, fairy_glow, txt1, txt2, txt3] + [ly["core"] for ly in layers] + [ly["halo"] for ly in layers]

    anim = FuncAnimation(fig, update, frames=360, interval=35, blit=False)
    plt.show()


if __name__ == "__main__":
    main()