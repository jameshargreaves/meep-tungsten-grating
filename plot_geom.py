"""
Draws the MEEP simulation cell geometry for W_sine_grating_paramscan.py.
All values computed with the exact same formulas as the simulation file.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
import W_sine_grating_paramscan as sim

# ── Parameters — imported from W_sine_grating_paramscan.py ─────────────────
substrate_t = sim.substrate_t
absorber_t  = sim.absorber_t
vac_gap     = sim.vac_gap
resolution  = sim.resolution

grating_period = 9.5   # representative mid-range value (µm)
grating_aspect = 0.20  # representative mid-range value
grating_depth  = grating_aspect * grating_period
N_layers       = min(30, max(1, int(grating_depth * resolution)))
sy             = substrate_t + grating_depth + vac_gap + absorber_t

y0     = substrate_t - sy / 2
src_y  = y0 + grating_depth + vac_gap * 0.60
flux_y = y0 + grating_depth + vac_gap * 0.25

# Cell extents
ylo = -sy / 2   # -5.0
yhi =  sy / 2   # +5.0
xlo = -grating_period / 2
xhi =  grating_period / 2

# Geometry extents derived from the MEEP Block definitions
sub_ybot  = ylo                        # -5.0  (substrate bottom)
sub_ytop  = y0                         # -4.5  (substrate top / grating base)
grat_ytop = y0 + grating_depth        # -2.062 (grating peak)
abs_ybot  = yhi - absorber_t          # +4.0  (absorber bottom, side=mp.High)
vac_ytop  = abs_ybot                   # vacuum extends all the way to absorber

# ── Staircase slabs (mirrors the for-loop in the sim file) ───────────────────
dh = grating_depth / N_layers
slabs = []   # (y_bottom, width)
for i in range(N_layers):
    y_mid   = (i + 0.5) * dh
    cos_arg = np.clip(2 * y_mid / grating_depth - 1, -1.0, 1.0)
    x_half  = grating_period / (2 * np.pi) * np.arccos(cos_arg)
    slab_w  = 2 * x_half
    if slab_w > 0:
        slabs.append((y0 + i * dh, slab_w))


# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 10))
ax.set_aspect("equal")
ax.set_xlim(xlo - 0.4, xhi + 3.6)
ax.set_ylim(ylo - 0.6, yhi + 0.5)

# Vacuum (fill entire cell first, then overwrite with W and absorber)
ax.add_patch(mpatches.Rectangle(
    (xlo, ylo), grating_period, sy,
    facecolor="#f5f5ff", edgecolor="none", zorder=0
))

# W substrate (Block: center y = y0 - substrate_t/2, size y = substrate_t)
ax.add_patch(mpatches.Rectangle(
    (xlo, sub_ybot), grating_period, substrate_t,
    facecolor="#888888", edgecolor="none", zorder=2, label="Tungsten (W)"
))
ax.text(0, sub_ybot + substrate_t / 2, "W substrate",
        ha="center", va="center", fontsize=8, color="white", zorder=6)

# Staircase grating slabs (Block: center y = y0 + y_mid, size y = dh)
for idx, (yb, w) in enumerate(slabs):
    ax.add_patch(mpatches.Rectangle(
        (-w / 2, yb), w, dh,
        facecolor="#666666", edgecolor="none", zorder=3,
        label="Grating (staircase)" if idx == 0 else None
    ))


# Absorber (mp.Absorber, side=mp.High → top absorber_t of cell)
ax.add_patch(mpatches.Rectangle(
    (xlo, abs_ybot), grating_period, absorber_t,
    facecolor="#ffe0b2", edgecolor="#e65100", linestyle="--",
    linewidth=0.8, zorder=2, label="Absorber (mp.High)"
))
ax.text(0, abs_ybot + absorber_t / 2, "Absorber  (mp.Y, side=High)",
        ha="center", va="center", fontsize=8, color="#e65100", zorder=6)

# Label the large vacuum gap
vac_mid = (grat_ytop + vac_ytop) / 2
ax.text(0, vac_mid, "vacuum", ha="center", va="center",
        fontsize=9, color="#9999cc", zorder=6)

# Cell boundary
ax.add_patch(mpatches.Rectangle(
    (xlo, ylo), grating_period, sy,
    facecolor="none", edgecolor="black", linewidth=1.2, zorder=7
))

# Periodic BC verticals
for xv in [xlo, xhi]:
    ax.axvline(xv, color="steelblue", linestyle=":", linewidth=1.0, zorder=8)
ax.text(xlo + 0.15, yhi - 0.2, "periodic", fontsize=7,
        color="steelblue", va="top")
ax.text(xhi - 0.15, yhi - 0.2, "periodic", fontsize=7,
        color="steelblue", va="top", ha="right")

# Grating base reference
ax.axhline(y0, color="black", linewidth=0.5, linestyle=":", zorder=8)

# Source line (center=(0, src_y), size=(grating_period, 0))
ax.plot([xlo, xhi], [src_y, src_y],
        color="blue", linewidth=2.0, zorder=9,
        label=f"Source  y = {src_y:.2f} µm")
ax.annotate("Source (Hz)", xy=(xhi, src_y),
            xytext=(xhi + 0.15, src_y), va="center", fontsize=7.5, color="blue")
# Downward arrow
ax.annotate("", xy=(0, src_y - 0.5), xytext=(0, src_y + 0.9),
            arrowprops=dict(arrowstyle="-|>", color="navy", lw=1.6), zorder=10)

# Flux monitor (center=(0, flux_y), size=(grating_period, 0))
ax.plot([xlo, xhi], [flux_y, flux_y],
        color="green", linewidth=1.5, linestyle="--", zorder=9,
        label=f"Flux monitor  y = {flux_y:.2f} µm")
ax.annotate("Flux monitor", xy=(xhi, flux_y),
            xytext=(xhi + 0.15, flux_y), va="center", fontsize=7.5, color="green")

# ── Dimension annotations ─────────────────────────────────────────────────────
ann_x = xhi + 3.0
col   = "dimgray"
lw_a  = 0.7

def dim_arrow(y1, y2, label):
    ax.annotate("", xy=(ann_x, y2), xytext=(ann_x, y1),
                arrowprops=dict(arrowstyle="<->", color=col, lw=lw_a))
    ax.text(ann_x + 0.12, (y1 + y2) / 2, label,
            va="center", fontsize=7.5, color=col)

dim_arrow(sub_ybot,  sub_ytop,  f"substrate\n= {substrate_t} µm")
dim_arrow(sub_ytop,  grat_ytop, f"h = {grating_depth:.2f} µm")
dim_arrow(grat_ytop, abs_ybot,  f"vacuum\n= {abs_ybot - grat_ytop:.2f} µm")
dim_arrow(abs_ybot,  yhi,       f"absorber\n= {absorber_t} µm")


# Period
ax.annotate("", xy=(xhi, ylo - 0.4), xytext=(xlo, ylo - 0.4),
            arrowprops=dict(arrowstyle="<->", color=col, lw=lw_a))
ax.text(0, ylo - 0.48, f"Λ = {grating_period} µm",
        ha="center", va="top", fontsize=8, color=col)

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel("x  (µm)")
ax.set_ylabel("y  (µm)  [MEEP coordinates, origin at cell centre]")
ax.set_title(
    f"MEEP cell — W sine grating (paramscans2)\n"
    f"Λ = {grating_period} µm,  h = {grating_depth:.2f} µm,  sy = {sy:.2f} µm,  {N_layers} staircase layers",
    fontsize=10,
)
ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
plt.tight_layout()
plt.savefig("figures/geometry.png", dpi=150, bbox_inches="tight")
print("Saved geometry.png")
plt.show()
