"""
Calc 1g v3 — Bifrost / GPT v94
Map CoV(tau) over (alpha, beta) grid to find torsion amplitude stability minimum.
Also computes CoV(kappa) and CoV(kappa/tau) for comparison.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import os

# ── Output directory ──────────────────────────────────────────────────────────
outdir = "C:/GKA/results/thor_gka_persistent_twist_v3"
os.makedirs(outdir, exist_ok=True)

# ── Parameters ────────────────────────────────────────────────────────────────
N_ALPHA = 80
N_BETA  = 80
N_THETA = 800
S       = 1.0
THETA_MIN = 4.0 * np.pi
THETA_MAX = 20.0 * np.pi

alpha_vals = np.linspace(0.5, 2.0, N_ALPHA)
beta_vals  = np.linspace(0.5, 2.0, N_BETA)

theta = np.linspace(THETA_MIN, THETA_MAX, N_THETA)


def compute_covs(alpha, beta, s=1.0):
    """
    Return (cov_tau, cov_kappa, cov_ratio) for r(theta) = (theta^alpha cos, theta^alpha sin, s*theta^beta).
    Uses exact Frenet-Serret via cross-product / triple-product formula.
    """
    t = theta  # shorthand

    # ── r' (first derivative) ─────────────────────────────────────────────────
    ta  = t ** alpha
    tb  = t ** beta

    # r = (ta*cos, ta*sin, s*tb)
    # r' = (alpha*t^(alpha-1)*cos - ta*sin,
    #        alpha*t^(alpha-1)*sin + ta*cos,
    #        s*beta*t^(beta-1))
    ta1 = alpha * t ** (alpha - 1.0)
    tb1 = s * beta * t ** (beta - 1.0)

    rx  = ta * np.cos(t);  ry = ta * np.sin(t);  rz = s * tb
    rpx = ta1 * np.cos(t) - ta * np.sin(t)
    rpy = ta1 * np.sin(t) + ta * np.cos(t)
    rpz = tb1

    # ── r'' (second derivative) ───────────────────────────────────────────────
    # d/dt[ta1*cos - ta*sin]
    #   = (alpha*(alpha-1)*t^(alpha-2))*cos - ta1*sin - ta1*sin - ta*cos
    #   = (alpha*(alpha-1)*t^(alpha-2) - ta)*cos - 2*ta1*sin
    ta2 = alpha * (alpha - 1.0) * t ** (alpha - 2.0)
    tb2 = s * beta * (beta - 1.0) * t ** (beta - 2.0)

    rppx = (ta2 - ta) * np.cos(t) - 2.0 * ta1 * np.sin(t)
    rppy = (ta2 - ta) * np.sin(t) + 2.0 * ta1 * np.cos(t)
    rppz = tb2

    # ── r''' (third derivative) ───────────────────────────────────────────────
    # d/dt[(ta2 - ta)*cos - 2*ta1*sin]
    # Let A = ta2 - ta, B = -2*ta1
    # A' = alpha*(alpha-1)*(alpha-2)*t^(alpha-3) - ta1
    # B' = -2*ta2
    # rpppx = A'*cos + A*(-sin) + B'*sin + B*cos
    #       = (A' + B)*cos + (-A + B')*sin   ... wait, let me be careful

    # d/dt[A*cos - 2*ta1*sin]
    #   = A'*cos - A*sin - 2*ta2*sin - 2*ta1*cos
    #   = (A' - 2*ta1)*cos + (-A - 2*ta2)*sin

    ta3 = alpha * (alpha - 1.0) * (alpha - 2.0) * t ** (alpha - 3.0)
    tb3 = s * beta * (beta - 1.0) * (beta - 2.0) * t ** (beta - 3.0)
    A   = ta2 - ta
    Ap  = ta3 - ta1

    rpppx = (Ap - 2.0 * ta1) * np.cos(t) + (-A - 2.0 * ta2) * np.sin(t)

    # d/dt[(ta2 - ta)*sin + 2*ta1*cos]
    #   = A'*sin + A*cos + 2*ta2*cos - 2*ta1*sin
    #   = (A + 2*ta2)*cos + (Ap - 2*ta1)*sin
    rpppy = (A + 2.0 * ta2) * np.cos(t) + (Ap - 2.0 * ta1) * np.sin(t)

    rpppz = tb3

    # ── Cross products ─────────────────────────────────────────────────────────
    # rp x rpp
    cx = rpy * rppz - rpz * rppy
    cy = rpz * rppx - rpx * rppz
    cz = rpx * rppy - rpy * rppx

    cross_norm = np.sqrt(cx**2 + cy**2 + cz**2)  # |r' x r''|
    rp_norm    = np.sqrt(rpx**2 + rpy**2 + rpz**2)  # |r'|

    # kappa = |r' x r''| / |r'|^3
    kappa = cross_norm / (rp_norm ** 3)

    # tau = (r' x r'') . r''' / |r' x r''|^2
    triple = cx * rpppx + cy * rpppy + cz * rpppz
    tau    = triple / (cross_norm ** 2)

    # ── CoV ───────────────────────────────────────────────────────────────────
    cov_tau   = np.std(tau)   / np.abs(np.mean(tau))
    cov_kappa = np.std(kappa) / np.abs(np.mean(kappa))

    ratio     = kappa / tau
    cov_ratio = np.std(ratio) / np.abs(np.mean(ratio))

    return float(cov_tau), float(cov_kappa), float(cov_ratio)


# ── Main grid sweep ───────────────────────────────────────────────────────────
cov_tau_grid   = np.zeros((N_ALPHA, N_BETA))
cov_kappa_grid = np.zeros((N_ALPHA, N_BETA))
cov_ratio_grid = np.zeros((N_ALPHA, N_BETA))

print("Starting (alpha, beta) grid sweep — 80x80 = 6400 points")

for i, alpha in enumerate(alpha_vals):
    if i % 10 == 0:
        print(f"row {i}/80  (alpha={alpha:.3f})")
    for j, beta in enumerate(beta_vals):
        ct, ck, cr = compute_covs(alpha, beta, S)
        cov_tau_grid[i, j]   = ct
        cov_kappa_grid[i, j] = ck
        cov_ratio_grid[i, j] = cr

print("row 80/80 — sweep complete")

# ── Summary statistics ────────────────────────────────────────────────────────

# Grid indices closest to alpha=1.0 and alpha=1.17
def nearest_idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))

i_1p0  = nearest_idx(alpha_vals, 1.00)
j_1p0  = nearest_idx(beta_vals,  1.00)
i_1p17 = nearest_idx(alpha_vals, 1.17)
j_1p17 = nearest_idx(beta_vals,  1.17)

cov_tau_at_1p0   = cov_tau_grid[i_1p0,  j_1p0]
cov_tau_at_1p17  = cov_tau_grid[i_1p17, j_1p17]
cov_ratio_at_1p0  = cov_ratio_grid[i_1p0,  j_1p0]
cov_ratio_at_1p17 = cov_ratio_grid[i_1p17, j_1p17]

# Global minimum of cov_tau
flat_min_idx = np.argmin(cov_tau_grid)
min_i, min_j = np.unravel_index(flat_min_idx, cov_tau_grid.shape)
min_alpha_global = float(alpha_vals[min_i])
min_beta_global  = float(beta_vals[min_j])
min_cov_tau_val  = float(cov_tau_grid[min_i, min_j])

# Diagonal (beta=alpha) — nearest diagonal indices
diag_cov_tau   = np.array([cov_tau_grid[i, i]   for i in range(N_ALPHA)])
diag_cov_ratio = np.array([cov_ratio_grid[i, i] for i in range(N_ALPHA)])

diag_min_tau_idx   = int(np.argmin(diag_cov_tau))
diag_min_ratio_idx = int(np.argmin(diag_cov_ratio))
min_cov_tau_diag_alpha   = float(alpha_vals[diag_min_tau_idx])
min_cov_ratio_diag_alpha = float(alpha_vals[diag_min_ratio_idx])

do_minima_coincide = bool(abs(min_cov_tau_diag_alpha - min_cov_ratio_diag_alpha) < 0.1)

print(f"\n--- RESULTS ---")
print(f"cov_tau  at alpha=beta=1.00 : {cov_tau_at_1p0:.4f}")
print(f"cov_tau  at alpha=beta=1.17 : {cov_tau_at_1p17:.4f}")
print(f"cov_ratio at alpha=beta=1.00 : {cov_ratio_at_1p0:.4f}")
print(f"cov_ratio at alpha=beta=1.17 : {cov_ratio_at_1p17:.4f}")
print(f"Global cov_tau minimum: {min_cov_tau_val:.4f}  at (alpha={min_alpha_global:.3f}, beta={min_beta_global:.3f})")
print(f"Diagonal cov_tau minimum  at alpha={min_cov_tau_diag_alpha:.3f}")
print(f"Diagonal cov_ratio minimum at alpha={min_cov_ratio_diag_alpha:.3f}")
print(f"Minima coincide (within 0.1): {do_minima_coincide}")

# ── JSON output ───────────────────────────────────────────────────────────────
summary = {
    "cov_tau_at_alpha1":        round(cov_tau_at_1p0,  6),
    "cov_tau_at_alphastar":     round(cov_tau_at_1p17, 6),
    "cov_ratio_at_alpha1":      round(cov_ratio_at_1p0,  6),
    "cov_ratio_at_alphastar":   round(cov_ratio_at_1p17, 6),
    "min_cov_tau_point":        [round(min_alpha_global, 4), round(min_beta_global, 4)],
    "min_cov_tau_value":        round(min_cov_tau_val, 6),
    "min_cov_tau_on_diagonal":  round(min_cov_tau_diag_alpha, 4),
    "min_cov_ratio_on_diagonal": round(min_cov_ratio_diag_alpha, 4),
    "do_minima_coincide":       do_minima_coincide,
}

json_path = os.path.join(outdir, "cov_tau_summary.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\nJSON saved: {json_path}")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Calc 1g v3 — CoV(tau) stability map  |  GPT v94 Bifrost", fontsize=13)

ALPHA_GRID, BETA_GRID = np.meshgrid(alpha_vals, beta_vals, indexing="ij")

# Helper: mark reference points and diagonal
def add_markers(ax, cdata):
    # Diagonal
    diag_line = np.linspace(0.5, 2.0, 200)
    ax.plot(diag_line, diag_line, "w--", lw=0.8, alpha=0.6, label="alpha=beta")
    # alpha=beta=1.0 circle
    ax.plot(1.0, 1.0, "wo", ms=9, mew=1.5, label="(1.0,1.0)")
    # alpha=beta=1.17 square
    ax.plot(1.17, 1.17, "ws", ms=9, mew=1.5, label="(1.17,1.17)")

# ── Panel (a): cov_tau ────────────────────────────────────────────────────────
ax = axes[0, 0]
vmax_tau = min(3.0, np.nanpercentile(cov_tau_grid, 98))
im = ax.pcolormesh(alpha_vals, beta_vals, cov_tau_grid.T,
                   cmap="plasma_r", vmin=0, vmax=vmax_tau, shading="auto")
plt.colorbar(im, ax=ax, label="CoV(tau)")
add_markers(ax, cov_tau_grid)
ax.plot(min_alpha_global, min_beta_global, "w*", ms=14, label="min")
ax.set_xlabel("alpha"); ax.set_ylabel("beta")
ax.set_title("(a) CoV(tau)  [clipped at 3.0]")
ax.legend(fontsize=7, loc="upper left")

# ── Panel (b): cov_ratio ──────────────────────────────────────────────────────
ax = axes[0, 1]
vmax_ratio = min(3.0, np.nanpercentile(cov_ratio_grid, 98))
im2 = ax.pcolormesh(alpha_vals, beta_vals, cov_ratio_grid.T,
                    cmap="plasma_r", vmin=0, vmax=vmax_ratio, shading="auto")
plt.colorbar(im2, ax=ax, label="CoV(kappa/tau)")
add_markers(ax, cov_ratio_grid)
# Mark global min of cov_ratio
flat_min_ratio = np.argmin(cov_ratio_grid)
ri, rj = np.unravel_index(flat_min_ratio, cov_ratio_grid.shape)
ax.plot(alpha_vals[ri], beta_vals[rj], "w*", ms=14, label="min")
ax.set_xlabel("alpha"); ax.set_ylabel("beta")
ax.set_title("(b) CoV(kappa/tau)  [Calc 1b objective]")
ax.legend(fontsize=7, loc="upper left")

# ── Panel (c): diagonal scatter ───────────────────────────────────────────────
ax = axes[1, 0]
ax.plot(alpha_vals, diag_cov_tau,   "b-o", ms=3, label="CoV(tau)")
ax.plot(alpha_vals, diag_cov_ratio, "r-s", ms=3, label="CoV(kappa/tau)")
ax.axvline(1.0,  color="gray",   lw=1.2, ls="--", label="alpha=1.0")
ax.axvline(1.17, color="purple", lw=1.2, ls="--", label="alpha=1.17")
# Label minima
ax.axvline(min_cov_tau_diag_alpha,   color="blue",   lw=1.0, ls=":",
           label=f"tau-min={min_cov_tau_diag_alpha:.3f}")
ax.axvline(min_cov_ratio_diag_alpha, color="red",    lw=1.0, ls=":",
           label=f"ratio-min={min_cov_ratio_diag_alpha:.3f}")
ax.set_xlabel("alpha  (beta=alpha diagonal)")
ax.set_ylabel("CoV")
ax.set_title("(c) Diagonal slice: beta=alpha")
ax.legend(fontsize=7)
ax.set_ylim(0, min(3.0, diag_cov_tau.max() * 1.15))

# ── Panel (d): difference map ─────────────────────────────────────────────────
ax = axes[1, 1]
diff_grid = cov_tau_grid - cov_ratio_grid
vext = min(2.0, np.nanpercentile(np.abs(diff_grid), 97))
im3 = ax.pcolormesh(alpha_vals, beta_vals, diff_grid.T,
                    cmap="RdBu_r", vmin=-vext, vmax=vext, shading="auto")
plt.colorbar(im3, ax=ax, label="CoV(tau) - CoV(kappa/tau)")
add_markers(ax, diff_grid)
ax.set_xlabel("alpha"); ax.set_ylabel("beta")
ax.set_title("(d) Difference: CoV(tau) - CoV(kappa/tau)")
ax.legend(fontsize=7, loc="upper left")

plt.tight_layout()
fig_path = os.path.join(outdir, "cov_tau_map.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure saved: {fig_path}")
print("Done.")
