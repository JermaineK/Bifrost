# -*- coding: utf-8 -*-
"""
make_regime_map.py
Bifrost / GPT v94 -- single summary figure showing all three stability regimes.
Recomputes CoV(tau) and CoV(kappa/tau) on a 60x60 (alpha, beta) grid.
Saves:  results/thor_gka_summary/regime_map.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

# ── Output directory ───────────────────────────────────────────────────────────
outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "results", "thor_gka_summary")
os.makedirs(outdir, exist_ok=True)

# ── Grid parameters ────────────────────────────────────────────────────────────
N_ALPHA   = 60
N_BETA    = 60
N_THETA   = 600
S         = 1.0
THETA_MIN = 4.0 * np.pi
THETA_MAX = 20.0 * np.pi

alpha_vals = np.linspace(0.5, 2.0, N_ALPHA)
beta_vals  = np.linspace(0.5, 2.0, N_BETA)
theta      = np.linspace(THETA_MIN, THETA_MAX, N_THETA)


# ── Frenet-Serret CoV computation ──────────────────────────────────────────────
def compute_covs(alpha, beta, s=1.0):
    t = theta

    ta  = t ** alpha
    tb  = t ** beta

    ta1 = alpha * t ** (alpha - 1.0)
    tb1 = s * beta * t ** (beta - 1.0)

    rpx = ta1 * np.cos(t) - ta * np.sin(t)
    rpy = ta1 * np.sin(t) + ta * np.cos(t)
    rpz = tb1

    ta2 = alpha * (alpha - 1.0) * t ** (alpha - 2.0)
    tb2 = s * beta * (beta - 1.0) * t ** (beta - 2.0)

    rppx = (ta2 - ta) * np.cos(t) - 2.0 * ta1 * np.sin(t)
    rppy = (ta2 - ta) * np.sin(t) + 2.0 * ta1 * np.cos(t)
    rppz = tb2

    ta3 = alpha * (alpha - 1.0) * (alpha - 2.0) * t ** (alpha - 3.0)
    tb3 = s * beta * (beta - 1.0) * (beta - 2.0) * t ** (beta - 3.0)
    A   = ta2 - ta
    Ap  = ta3 - ta1

    rpppx = (Ap - 2.0 * ta1) * np.cos(t) + (-A - 2.0 * ta2) * np.sin(t)
    rpppy = (A  + 2.0 * ta2) * np.cos(t) + (Ap - 2.0 * ta1) * np.sin(t)
    rpppz = tb3

    cx = rpy * rppz - rpz * rppy
    cy = rpz * rppx - rpx * rppz
    cz = rpx * rppy - rpy * rppx

    cross_norm = np.sqrt(cx**2 + cy**2 + cz**2)
    rp_norm    = np.sqrt(rpx**2 + rpy**2 + rpz**2)

    kappa = cross_norm / (rp_norm ** 3)
    triple = cx * rpppx + cy * rpppy + cz * rpppz
    tau    = triple / (cross_norm ** 2)

    cov_tau   = np.std(tau)   / np.abs(np.mean(tau))
    ratio     = kappa / tau
    cov_ratio = np.std(ratio) / np.abs(np.mean(ratio))

    return float(cov_tau), float(cov_ratio)


# ── Grid sweep ─────────────────────────────────────────────────────────────────
cov_tau_grid   = np.zeros((N_ALPHA, N_BETA))
cov_ratio_grid = np.zeros((N_ALPHA, N_BETA))

print("Grid sweep: " + str(N_ALPHA) + "x" + str(N_BETA) + " = " + str(N_ALPHA * N_BETA) + " points ...")
for i, alpha in enumerate(alpha_vals):
    if i % 10 == 0:
        print("  row " + str(i) + "/" + str(N_ALPHA) + "  (alpha=" + f"{alpha:.3f}" + ")")
    for j, beta in enumerate(beta_vals):
        ct, cr = compute_covs(alpha, beta, S)
        cov_tau_grid[i, j]   = ct
        cov_ratio_grid[i, j] = cr

print("Sweep complete.")

# ── Diagonal slices ────────────────────────────────────────────────────────────
diag_cov_tau   = np.array([cov_tau_grid[i, i]   for i in range(N_ALPHA)])
diag_cov_ratio = np.array([cov_ratio_grid[i, i] for i in range(N_ALPHA)])

# ── Publication figure ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       11,
    "axes.linewidth":  1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi":      150,
})

fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6))
fig.subplots_adjust(left=0.07, right=0.97, bottom=0.12, top=0.90, wspace=0.32)

# ─────────────────────────────────────────────────────────────────────────────
# LEFT PANEL — stability landscape
# ─────────────────────────────────────────────────────────────────────────────
ax = ax_left

# Clip CoV(tau) for display (saturate extreme outliers)
vmax_tau = float(np.nanpercentile(cov_tau_grid, 95))
tau_display = np.clip(cov_tau_grid, 0, vmax_tau)

# Background heatmap: CoV(tau), blue colormap, low (stable) = dark
im = ax.pcolormesh(alpha_vals, beta_vals, tau_display.T,
                   cmap="Blues_r", vmin=0, vmax=vmax_tau,
                   shading="auto", zorder=1)

cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label(r"CoV($\tau$) — torsion amplitude stability", fontsize=10)
cb.ax.tick_params(labelsize=9)

# Contours of CoV(kappa/tau) in orange dashed
ratio_display = np.clip(cov_ratio_grid, 0, 3.0)
contour_levels = [0.3, 0.5, 0.8]
cs = ax.contour(alpha_vals, beta_vals, ratio_display.T,
                levels=contour_levels,
                colors="darkorange", linestyles="--", linewidths=1.4,
                zorder=2)
ax.clabel(cs, fmt={0.3: "0.3", 0.5: "0.5", 0.8: "0.8"},
          fontsize=8.5, inline=True, inline_spacing=4)

# alpha=beta diagonal: white dashed
diag_line = np.linspace(0.5, 2.0, 300)
ax.plot(diag_line, diag_line, "w--", lw=1.3, alpha=0.85, zorder=3)

# Key markers
# 1) Archimedean helix: alpha=beta=1.0  -- white star
ax.plot(1.0, 1.0, "w*", ms=14, zorder=5,
        markeredgecolor="k", markeredgewidth=0.5)
ax.annotate("Archimedean\n(balance point)",
            xy=(1.0, 1.0), xytext=(1.12, 0.75),
            fontsize=8.5, color="white",
            arrowprops=dict(arrowstyle="-", color="white", lw=0.9),
            zorder=6)

# 2) Ratio-stable optimum: alpha=beta=1.17  -- white circle
ax.plot(1.17, 1.17, "wo", ms=9, zorder=5,
        markeredgecolor="k", markeredgewidth=0.6)
ax.annotate(r"$\alpha^*$ (ratio-stable)",
            xy=(1.17, 1.17), xytext=(1.28, 1.32),
            fontsize=8.5, color="white",
            arrowprops=dict(arrowstyle="-", color="white", lw=0.9),
            zorder=6)

# 3) Torsion-stable minimum: alpha=0.5, beta=1.45  -- white diamond
ax.plot(0.5, 1.45, "wD", ms=9, zorder=5,
        markeredgecolor="k", markeredgewidth=0.6)
ax.annotate("Torsion-stable\n(steep helix)",
            xy=(0.5, 1.45), xytext=(0.62, 1.65),
            fontsize=8.5, color="white",
            arrowprops=dict(arrowstyle="-", color="white", lw=0.9),
            zorder=6)

# Directional arrows for competing gradients
# Arrow: -> ratio stability (decreasing CoV(kappa/tau): toward high alpha)
ax.annotate("", xy=(1.85, 1.10), xytext=(1.15, 0.62),
            arrowprops=dict(arrowstyle="-|>", color="darkorange",
                            lw=1.6, mutation_scale=14),
            zorder=4)
ax.text(1.38, 0.62, r"$\rightarrow$ ratio stability",
        color="darkorange", fontsize=9, zorder=4, ha="center")

# Arrow: -> torsion stability (decreasing CoV(tau): toward low alpha / high beta)
ax.annotate("", xy=(0.62, 1.82), xytext=(1.30, 1.20),
            arrowprops=dict(arrowstyle="-|>", color="steelblue",
                            lw=1.6, mutation_scale=14),
            zorder=4)
ax.text(1.05, 1.62, r"$\rightarrow$ torsion stability",
        color="steelblue", fontsize=9, zorder=4, ha="center")

ax.set_xlabel(r"$\alpha$", fontsize=12)
ax.set_ylabel(r"$\beta$", fontsize=12)
ax.set_xlim(0.5, 2.0)
ax.set_ylim(0.5, 2.0)
ax.set_title("Competing stability regimes", fontsize=12, fontweight="bold", pad=8)

# Legend for contour color
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], color="darkorange", lw=1.4, ls="--",
           label=r"CoV($\kappa/\tau$) contours"),
    Line2D([0], [0], color="white",     lw=1.3, ls="--",
           label=r"$\alpha = \beta$ diagonal"),
    Line2D([0], [0], marker="*", color="white", linestyle="None",
           ms=10, markeredgecolor="k", label=r"Archimedean ($\alpha=\beta=1$)"),
    Line2D([0], [0], marker="o", color="white", linestyle="None",
           ms=8,  markeredgecolor="k", label=r"$\alpha^*=1.17$ (ratio-stable)"),
    Line2D([0], [0], marker="D", color="white", linestyle="None",
           ms=8,  markeredgecolor="k", label=r"Torsion-stable ($\alpha=0.5,\,\beta=1.45$)"),
]
ax.legend(handles=legend_handles, loc="lower right", fontsize=7.5,
          framealpha=0.35, edgecolor="white",
          labelcolor="white", facecolor="#1a2a3a")

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT PANEL — beta=alpha diagonal slice
# ─────────────────────────────────────────────────────────────────────────────
ax2 = ax_right
ax2r = ax2.twinx()

color_tau   = "#2166ac"   # blue
color_ratio = "#d6604d"   # orange-red

# Clip for readability
diag_tau_plot   = np.clip(diag_cov_tau,   0, 3.5)
diag_ratio_plot = np.clip(diag_cov_ratio, 0, 3.5)

ln1, = ax2.plot(alpha_vals, diag_tau_plot,   color=color_tau,
                lw=2.0, ls="-",  label=r"CoV($\tau$)")
ln2, = ax2r.plot(alpha_vals, diag_ratio_plot, color=color_ratio,
                 lw=2.0, ls="--", label=r"CoV($\kappa/\tau$)")

# Shaded region between curves — map ratio onto tau axis scale
# Interpolate ratio values to tau axis by normalising independently
tau_max   = max(diag_tau_plot.max(),   0.01)
ratio_max = max(diag_ratio_plot.max(), 0.01)
ratio_on_tau_scale = diag_ratio_plot * (tau_max / ratio_max)

ax2.fill_between(alpha_vals, diag_tau_plot, ratio_on_tau_scale,
                 alpha=0.18, color="gray", zorder=0,
                 label="tension region")

# Vertical reference lines
ax2.axvline(1.0,  color="gray",   lw=1.3, ls="--", zorder=2)
ax2.axvline(1.17, color="purple", lw=1.3, ls="--", zorder=2)

# Labels for vertical lines
ypos = ax2.get_ylim()[1] if ax2.get_ylim()[1] > 0 else 3.0
ax2.text(1.0,  0.02, r"$\alpha=1.0$",  color="gray",   fontsize=8.5,
         ha="center", va="bottom",
         transform=ax2.get_xaxis_transform())
ax2.text(1.17, 0.02, r"$\alpha^*=1.17$", color="purple", fontsize=8.5,
         ha="center", va="bottom",
         transform=ax2.get_xaxis_transform())

ax2.set_xlabel(r"$\alpha$  (along $\beta = \alpha$ diagonal)", fontsize=12)
ax2.set_ylabel(r"CoV($\tau$)", fontsize=12, color=color_tau)
ax2r.set_ylabel(r"CoV($\kappa/\tau$)", fontsize=12, color=color_ratio)
ax2.tick_params(axis="y", labelcolor=color_tau)
ax2r.tick_params(axis="y", labelcolor=color_ratio)

ax2.set_xlim(0.5, 2.0)
ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
ax2r.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
ax2.grid(True, which="major", ls=":", alpha=0.5)
ax2.set_title(r"Diagonal $\beta = \alpha$: competing objectives",
              fontsize=12, fontweight="bold", pad=8)

# Combined legend
lines_all  = [ln1, ln2]
labels_all = [l.get_label() for l in lines_all]
ax2.legend(lines_all, labels_all, loc="upper right", fontsize=9,
           framealpha=0.8)

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────
fig_path = os.path.join(outdir, "regime_map.png")
plt.savefig(fig_path, dpi=180, bbox_inches="tight")
plt.close(fig)
print("Figure saved: " + fig_path)
