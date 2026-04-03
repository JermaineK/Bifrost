"""
Bifrost/GPT v94 - Calc 1d: Pitch Angle CoV for Lifted Spiral
=============================================================
Replaces CoV(kappa/tau) with CoV of pitch angle phi(theta).

For r(theta) = (theta^alpha * cos(theta), theta^alpha * sin(theta), s * theta^beta),
the pitch angle is:
    phi(theta) = arctan( s * beta * theta^(beta-alpha) / alpha )

When beta = alpha: phi = constant (perfect scale invariance).
When beta != alpha: phi drifts with theta.

Objective: minimize CoV(phi) = std(phi)/mean(phi) over theta in [4*pi, 20*pi].
"""

import numpy as np
import json
import os
import time
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── output dir ──────────────────────────────────────────────────────────────
OUT_DIR = "C:/GKA/results/thor_gka_pitch_cov"
os.makedirs(OUT_DIR, exist_ok=True)

# ── theta grid ───────────────────────────────────────────────────────────────
THETA = np.linspace(4 * np.pi, 20 * np.pi, 2000)

# ── natural constants as reference (starting points only) ────────────────────
PI_OVER_E = np.pi / np.e          # ~1.1557
E_OVER_PI = np.e / np.pi          # ~0.8652

print(f"pi/e = {PI_OVER_E:.6f}")
print(f"e/pi = {E_OVER_PI:.6f}")


def pitch_angle(theta, alpha, beta, s):
    """phi(theta) = arctan( s * beta * theta^(beta-alpha) / alpha )"""
    exponent = beta - alpha
    return np.arctan(s * beta * (theta ** exponent) / alpha)


def cov_phi(alpha, beta, s):
    """CoV(phi) = std(phi)/mean(phi), returns np.inf if invalid."""
    if alpha <= 0 or s <= 0:
        return np.inf
    phi = pitch_angle(THETA, alpha, beta, s)
    # phi should be positive; if arctan arg is always positive, fine
    mean_phi = np.mean(phi)
    if mean_phi <= 0:
        return np.inf
    return np.std(phi) / mean_phi


def cov_for_optimizer(params):
    alpha, beta, s = params
    return cov_phi(alpha, beta, s)


# ── 1. Grid sweep ─────────────────────────────────────────────────────────────
print("\n=== Grid Sweep (32,000 evaluations) ===")
t0 = time.time()

alpha_grid = np.linspace(0.80, 1.50, 40)
beta_grid  = np.linspace(0.80, 1.50, 40)
s_grid     = np.linspace(0.50, 2.00, 20)

AA, BB, SS = np.meshgrid(alpha_grid, beta_grid, s_grid, indexing='ij')  # (40,40,20)

# Vectorized computation
# phi(theta) = arctan( s * beta * theta^(beta-alpha) / alpha )
# theta shape: (2000,)  ->  broadcast over (40,40,20,2000)
THETA_4D = THETA[np.newaxis, np.newaxis, np.newaxis, :]  # (1,1,1,2000)
AA4 = AA[..., np.newaxis]   # (40,40,20,1)
BB4 = BB[..., np.newaxis]
SS4 = SS[..., np.newaxis]

# theta^(beta-alpha) per (alpha,beta,s,theta)
exp_grid = BB4 - AA4  # (40,40,20,1)  -- broadcast OK since theta is last
phi_grid = np.arctan(SS4 * BB4 * (THETA_4D ** exp_grid) / AA4)  # (40,40,20,2000)

mean_phi = phi_grid.mean(axis=-1)   # (40,40,20)
std_phi  = phi_grid.std(axis=-1)

# Guard: mean must be positive
with np.errstate(divide='ignore', invalid='ignore'):
    cov_grid = np.where(mean_phi > 0, std_phi / mean_phi, np.inf)

t1 = time.time()
print(f"Grid sweep done in {t1-t0:.2f}s")

# Global minimum
idx_flat = np.argmin(cov_grid)
i_a, i_b, i_s = np.unravel_index(idx_flat, cov_grid.shape)

alpha_grid_min = alpha_grid[i_a]
beta_grid_min  = beta_grid[i_b]
s_grid_min     = s_grid[i_s]
cov_grid_min   = cov_grid[i_a, i_b, i_s]

print(f"\nGrid minimum:")
print(f"  alpha* = {alpha_grid_min:.4f}   (pi/e={PI_OVER_E:.4f}, e/pi={E_OVER_PI:.4f})")
print(f"  beta*  = {beta_grid_min:.4f}")
print(f"  s*     = {s_grid_min:.4f}   (e/pi={E_OVER_PI:.4f})")
print(f"  CoV*   = {cov_grid_min:.6e}")


# ── 2. Refined local optimization ────────────────────────────────────────────
print("\n=== Local Optimization (Nelder-Mead) ===")

starts = [
    ("grid_min",    [alpha_grid_min, beta_grid_min, s_grid_min]),
    ("pi/e,pi/e,e/pi", [PI_OVER_E, PI_OVER_E, E_OVER_PI]),
    ("pi/e,pi/e,pi/e", [PI_OVER_E, PI_OVER_E, np.pi / np.e]),
    ("e/pi,e/pi,e/pi", [E_OVER_PI, E_OVER_PI, E_OVER_PI]),
]

results_local = []
for label, x0 in starts:
    res = minimize(
        cov_for_optimizer, x0, method='Nelder-Mead',
        options={'xatol': 1e-8, 'fatol': 1e-12, 'maxiter': 10000}
    )
    a, b, s = res.x
    cov_val = res.fun
    print(f"  [{label}] -> alpha={a:.6f}, beta={b:.6f}, s={s:.6f}, CoV={cov_val:.4e}, success={res.success}")
    results_local.append({
        "start": label,
        "alpha": float(a), "beta": float(b), "s": float(s),
        "CoV": float(cov_val),
        "success": bool(res.success)
    })

# Best local result
best_local = min(results_local, key=lambda r: r["CoV"])
alpha_star = best_local["alpha"]
beta_star  = best_local["beta"]
s_star     = best_local["s"]
cov_star   = best_local["CoV"]

print(f"\nBest local result:")
print(f"  alpha* = {alpha_star:.6f}")
print(f"  beta*  = {beta_star:.6f}")
print(f"  s*     = {s_star:.6f}")
print(f"  CoV*   = {cov_star:.4e}")

# Compute phi* at optimum
phi_at_star = pitch_angle(THETA, alpha_star, beta_star, s_star)
phi_star_deg = float(np.degrees(np.mean(phi_at_star)))
print(f"  phi*   = {phi_star_deg:.4f} degrees (mean)")

# Distance from natural constants
dist_pi_e = np.sqrt((alpha_star - PI_OVER_E)**2 + (beta_star - PI_OVER_E)**2 + (s_star - E_OVER_PI)**2)
dist_e_pi = np.sqrt((alpha_star - E_OVER_PI)**2 + (beta_star - E_OVER_PI)**2 + (s_star - E_OVER_PI)**2)
print(f"\n  Distance from (pi/e, pi/e, e/pi): {dist_pi_e:.4f}")
print(f"  Distance from (e/pi, e/pi, e/pi): {dist_e_pi:.4f}")

# CoV at natural constant starting points
cov_at_pioe = cov_phi(PI_OVER_E, PI_OVER_E, E_OVER_PI)
cov_at_eopi = cov_phi(E_OVER_PI, E_OVER_PI, E_OVER_PI)
print(f"\n  CoV at (pi/e, pi/e, e/pi) = {cov_at_pioe:.4e}")
print(f"  CoV at (e/pi, e/pi, e/pi)  = {cov_at_eopi:.4e}")


# ── 3. Heatmap: CoV(phi) in (alpha, beta) plane at s = s_grid_min ────────────
# Also at s=s_star if different
print("\n=== Plotting ===")

fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

# -- (a) Heatmap at s = s_grid_min (coarser grid for display)
alpha_plot = np.linspace(0.80, 1.50, 120)
beta_plot  = np.linspace(0.80, 1.50, 120)
AP, BP = np.meshgrid(alpha_plot, beta_plot, indexing='ij')
cov_2d = np.zeros_like(AP)
for ia in range(len(alpha_plot)):
    for ib in range(len(beta_plot)):
        cov_2d[ia, ib] = cov_phi(alpha_plot[ia], beta_plot[ib], s_grid_min)

ax1 = fig.add_subplot(gs[0, :2])
im1 = ax1.pcolormesh(beta_plot, alpha_plot, np.log10(cov_2d + 1e-12),
                     cmap='viridis_r', shading='auto')
plt.colorbar(im1, ax=ax1, label='log₁₀ CoV(φ)')
ax1.set_xlabel('β')
ax1.set_ylabel('α')
ax1.set_title(f'CoV(φ) heatmap at s = {s_grid_min:.3f} (grid s*)')

# Mark grid minimum
ax1.scatter([beta_grid_min], [alpha_grid_min], c='red', s=120, zorder=5,
            marker='*', label=f'Grid min (α={alpha_grid_min:.3f}, β={beta_grid_min:.3f})')
# Mark natural constants
ax1.scatter([PI_OVER_E], [PI_OVER_E], c='orange', s=80, zorder=5,
            marker='D', label=f'π/e={PI_OVER_E:.3f}')
ax1.scatter([E_OVER_PI], [E_OVER_PI], c='cyan', s=80, zorder=5,
            marker='D', label=f'e/π={E_OVER_PI:.3f}')
# Diagonal line beta=alpha
diag = np.linspace(0.80, 1.50, 100)
ax1.plot(diag, diag, 'w--', alpha=0.5, lw=1, label='β=α (perfect SI)')
ax1.legend(fontsize=7, loc='upper left')

# -- (b) CoV vs s at (alpha*, beta*)
s_dense = np.linspace(0.20, 3.00, 200)
cov_vs_s = [cov_phi(alpha_star, beta_star, sv) for sv in s_dense]

ax2 = fig.add_subplot(gs[0, 2])
ax2.semilogy(s_dense, cov_vs_s, 'b-', lw=2)
ax2.axvline(s_star,     color='red',    ls='--', lw=1.5, label=f's* = {s_star:.4f}')
ax2.axvline(E_OVER_PI,  color='orange', ls='--', lw=1.5, label=f'e/π = {E_OVER_PI:.4f}')
ax2.axvline(np.pi/np.e, color='purple', ls='--', lw=1.5, label=f'π/e = {PI_OVER_E:.4f}')
ax2.set_xlabel('s')
ax2.set_ylabel('CoV(φ)')
ax2.set_title(f'CoV(φ) vs s\nat (α*={alpha_star:.4f}, β*={beta_star:.4f})')
ax2.legend(fontsize=7)
ax2.grid(True, alpha=0.3)

# -- (c) CoV vs alpha at (beta=alpha, s=s_star)  (diagonal slice — scale-invariant line)
alpha_slice = np.linspace(0.80, 1.50, 200)
cov_diag = [cov_phi(a, a, s_star) for a in alpha_slice]

ax3 = fig.add_subplot(gs[1, 0])
ax3.semilogy(alpha_slice, cov_diag, 'g-', lw=2)
ax3.axvline(alpha_star,  color='red',    ls='--', lw=1.5, label=f'α* = {alpha_star:.4f}')
ax3.axvline(PI_OVER_E,   color='orange', ls='--', lw=1.5, label=f'π/e')
ax3.axvline(E_OVER_PI,   color='cyan',   ls='--', lw=1.5, label=f'e/π')
ax3.set_xlabel('α  (with β=α)')
ax3.set_ylabel('CoV(φ)')
ax3.set_title('Diagonal slice β=α')
ax3.legend(fontsize=7)
ax3.grid(True, alpha=0.3)

# -- (d) phi(theta) profile at the optimal point
ax4 = fig.add_subplot(gs[1, 1])
phi_opt = np.degrees(pitch_angle(THETA, alpha_star, beta_star, s_star))
phi_ref1 = np.degrees(pitch_angle(THETA, PI_OVER_E, PI_OVER_E, E_OVER_PI))
phi_ref2 = np.degrees(pitch_angle(THETA, E_OVER_PI, E_OVER_PI, E_OVER_PI))
ax4.plot(THETA / np.pi, phi_opt,  'b-',  lw=2, label=f'Optimal: CoV={cov_star:.2e}')
ax4.plot(THETA / np.pi, phi_ref1, 'r--', lw=1.5, label=f'π/e,π/e,e/π: CoV={cov_at_pioe:.2e}')
ax4.plot(THETA / np.pi, phi_ref2, 'g--', lw=1.5, label=f'e/π,e/π,e/π: CoV={cov_at_eopi:.2e}')
ax4.set_xlabel('θ / π')
ax4.set_ylabel('φ (degrees)')
ax4.set_title('Pitch angle profile φ(θ)')
ax4.legend(fontsize=7)
ax4.grid(True, alpha=0.3)

# -- (e) 2D heatmap: CoV in (alpha, s) plane at beta = beta_star
s_2d = np.linspace(0.20, 3.00, 80)
alpha_2d = np.linspace(0.80, 1.50, 80)
cov_as = np.zeros((len(alpha_2d), len(s_2d)))
for ia, a in enumerate(alpha_2d):
    for is_, sv in enumerate(s_2d):
        cov_as[ia, is_] = cov_phi(a, beta_star, sv)

ax5 = fig.add_subplot(gs[1, 2])
im5 = ax5.pcolormesh(s_2d, alpha_2d, np.log10(cov_as + 1e-12),
                     cmap='plasma_r', shading='auto')
plt.colorbar(im5, ax=ax5, label='log₁₀ CoV(φ)')
ax5.scatter([s_star], [alpha_star], c='red', s=120, marker='*', zorder=5,
            label=f'Opt (α*={alpha_star:.3f}, s*={s_star:.3f})')
ax5.axhline(PI_OVER_E, color='orange', ls='--', lw=1, label='π/e')
ax5.axhline(E_OVER_PI, color='cyan',   ls='--', lw=1, label='e/π')
ax5.axvline(E_OVER_PI, color='orange', ls=':',  lw=1)
ax5.set_xlabel('s')
ax5.set_ylabel('α')
ax5.set_title(f'CoV(φ) in (α, s) at β={beta_star:.4f}')
ax5.legend(fontsize=7)

fig.suptitle(
    f'Bifrost/GPT v94 Calc 1d — Pitch Angle CoV\n'
    f'Global min: α*={alpha_star:.5f}, β*={beta_star:.5f}, s*={s_star:.5f}, '
    f'CoV*={cov_star:.3e}, φ*={phi_star_deg:.3f}°',
    fontsize=11, fontweight='bold'
)

plot_path = os.path.join(OUT_DIR, "pitch_cov_analysis.png")
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Plot saved: {plot_path}")


# ── 4. Summary JSON ───────────────────────────────────────────────────────────
summary = {
    "calc": "1d",
    "description": "Pitch angle CoV for lifted spiral r(theta) = (theta^alpha cos theta, theta^alpha sin theta, s theta^beta)",
    "objective": "minimize CoV(phi) = std(phi)/mean(phi) where phi = arctan(s*beta*theta^(beta-alpha)/alpha)",
    "theta_range": [float(4*np.pi), float(20*np.pi)],
    "n_theta": 2000,

    "grid_sweep": {
        "alpha_range": [0.80, 1.50], "n_alpha": 40,
        "beta_range":  [0.80, 1.50], "n_beta":  40,
        "s_range":     [0.50, 2.00], "n_s":     20,
        "total_evals": 32000,
        "grid_min": {
            "alpha": float(alpha_grid_min),
            "beta":  float(beta_grid_min),
            "s":     float(s_grid_min),
            "CoV":   float(cov_grid_min)
        }
    },

    "local_optimization": results_local,

    "global_optimum": {
        "alpha_star": alpha_star,
        "beta_star":  beta_star,
        "s_star":     s_star,
        "CoV_min":    cov_star,
        "phi_star_degrees": phi_star_deg,
    },

    "natural_constants": {
        "pi_over_e": PI_OVER_E,
        "e_over_pi": E_OVER_PI,
        "CoV_at_pioe_pioe_eopi": float(cov_at_pioe),
        "CoV_at_eopi_eopi_eopi": float(cov_at_eopi),
        "dist_from_pioe_pioe_eopi": float(dist_pi_e),
        "dist_from_eopi_eopi_eopi": float(dist_e_pi),
    },

    "interpretation": {
        "beta_eq_alpha_meaning": "When beta=alpha, phi is constant (perfect scale invariance). CoV=0 on diagonal.",
        "note": "If global min has beta=alpha, CoV->0 trivially. Check whether optimum is ON or NEAR diagonal.",
        "beta_star_minus_alpha_star": float(beta_star - alpha_star),
    }
}

json_path = os.path.join(OUT_DIR, "pitch_cov_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Summary JSON saved: {json_path}")

# ── 5. Landscape report ───────────────────────────────────────────────────────
print("\n=== Landscape Report ===")
print(f"  beta* - alpha* = {beta_star - alpha_star:.6f}")
if abs(beta_star - alpha_star) < 0.01:
    print("  WARNING: optimum is essentially ON the beta=alpha diagonal — CoV->0 trivially.")
    print("  The minimum is the scale-invariant fixed point (not a free-parameter selection).")
else:
    print("  Optimum is OFF the diagonal — genuine off-diagonal structure found.")

print(f"\n  phi*(theta) at optimum:")
print(f"    min  = {np.degrees(phi_at_star.min()):.4f} deg")
print(f"    max  = {np.degrees(phi_at_star.max()):.4f} deg")
print(f"    mean = {phi_star_deg:.4f} deg")
print(f"    std  = {np.degrees(phi_at_star.std()):.6f} deg")

print(f"\n  CoV ratio: CoV(natural constants) / CoV(optimum) = {cov_at_pioe/max(cov_star,1e-15):.2f}x")

print("\nDone.")
