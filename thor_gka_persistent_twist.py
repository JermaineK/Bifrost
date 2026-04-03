#!/usr/bin/env python3
"""
Calc 1g -- Persistent-Twist Basin Map
Maps the (alpha, beta) region where lifted spiral torsion is persistent.
r(theta) = (theta^alpha * cos(theta), theta^alpha * sin(theta), s * theta^beta)
Torsion via exact Frenet-Serret: tau = (r' x r'') . r''' / |r' x r''|^2
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

outdir = "results/thor_gka_persistent_twist"
os.makedirs(outdir, exist_ok=True)

# Grid parameters
alpha_vals = np.linspace(0.5, 2.0, 60)
beta_vals  = np.linspace(0.5, 2.0, 60)
s        = 1.0
n_theta  = 1000
theta    = np.linspace(4 * np.pi, 20 * np.pi, n_theta)

NA = len(alpha_vals)
NB = len(beta_vals)

# Result arrays indexed [i_beta, i_alpha]
sign_stable_grid = np.zeros((NB, NA))
tau_cov_grid     = np.full((NB, NA), np.inf)
mean_tau_grid    = np.zeros((NB, NA))

print("Starting grid sweep (60x60 = 3600 points)...")

for i_a, alpha in enumerate(alpha_vals):
    # Alpha-dependent curve components (reused for all beta)
    tha     = theta ** alpha
    cos_th  = np.cos(theta)
    sin_th  = np.sin(theta)

    rx  = tha * cos_th
    ry  = tha * sin_th

    drx   = np.gradient(rx, theta)
    dry   = np.gradient(ry, theta)
    ddrx  = np.gradient(drx, theta)
    ddry  = np.gradient(dry, theta)
    dddrx = np.gradient(ddrx, theta)
    dddry = np.gradient(ddry, theta)

    for i_b, beta in enumerate(beta_vals):
        rz    = s * theta ** beta
        drz   = np.gradient(rz, theta)
        ddrz  = np.gradient(drz, theta)
        dddrz = np.gradient(ddrz, theta)

        # r' x r''
        cx = dry * ddrz - drz * ddry
        cy = drz * ddrx - drx * ddrz
        cz = drx * ddry - dry * ddrx

        # (r' x r'') . r'''
        dot = cx * dddrx + cy * dddry + cz * dddrz

        # |r' x r''|^2
        cross_sq = cx**2 + cy**2 + cz**2

        # Torsion
        tau = np.where(cross_sq > 1e-15, dot / cross_sq, 0.0)

        # Sign stability: fraction with same sign as midpoint
        mid_sign = np.sign(tau[n_theta // 2])
        if mid_sign == 0:
            sign_frac = 0.0
        else:
            sign_frac = float(np.mean(np.sign(tau) == mid_sign))

        # CoV = std / |mean| over full window
        m  = float(np.mean(tau))
        st = float(np.std(tau))
        cov = (st / abs(m)) if abs(m) > 1e-15 else np.inf

        sign_stable_grid[i_b, i_a] = sign_frac
        tau_cov_grid[i_b, i_a]     = cov
        mean_tau_grid[i_b, i_a]    = m

    if (i_a + 1) % 10 == 0:
        print(f"row {i_a+1}/60 done")

# Basin membership
in_basin_grid = (sign_stable_grid > 0.95) & (tau_cov_grid < 0.5)

print(f"Basin sweep complete. Area fraction = {np.mean(in_basin_grid):.4f}")

# -------------------------------------------------------------------------
# Figure 1: 2x2 panel
# -------------------------------------------------------------------------
extent = [alpha_vals[0], alpha_vals[-1], beta_vals[0], beta_vals[-1]]

fig, axes = plt.subplots(2, 2, figsize=(13, 11))
fig.suptitle('Calc 1g: Persistent-Twist Basin Map', fontsize=14, fontweight='bold')

# (a) sign_stable fraction
ax = axes[0, 0]
im = ax.imshow(sign_stable_grid, origin='lower', extent=extent, aspect='auto',
               cmap='RdYlGn', vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label='Fraction')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'$\beta$')
ax.set_title('(a) Sign-Stable Fraction')
ax.plot([0.5, 2.0], [0.5, 2.0], 'k--', lw=1.2, label=r'$\alpha=\beta$')
ax.plot(1.17, 1.17, 'b*', ms=12, label=r'$\alpha^*=1.17$')
ax.legend(fontsize=8, loc='upper left')

# (b) tau_cov clipped at 2.0
ax = axes[0, 1]
cov_disp = np.clip(tau_cov_grid, 0, 2.0)
im = ax.imshow(cov_disp, origin='lower', extent=extent, aspect='auto',
               cmap='RdYlGn_r', vmin=0, vmax=2.0)
plt.colorbar(im, ax=ax, label='CoV')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'$\beta$')
ax.set_title(r'(b) CoV($\tau$)  [clipped at 2.0]')
ax.plot([0.5, 2.0], [0.5, 2.0], 'k--', lw=1.2)
ax.plot(1.17, 1.17, 'b*', ms=12)

# (c) Binary basin map
ax = axes[1, 0]
im = ax.imshow(in_basin_grid.astype(float), origin='lower', extent=extent, aspect='auto',
               cmap='Blues', vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label='In Basin')
try:
    ax.contour(alpha_vals, beta_vals, in_basin_grid.astype(float),
               levels=[0.5], colors='crimson', linewidths=1.8)
except Exception:
    pass
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'$\beta$')
ax.set_title('(c) In-Basin  (sign_stable>0.95 & CoV<0.5)')
ax.plot([0.5, 2.0], [0.5, 2.0], 'k--', lw=1.2, label=r'$\alpha=\beta$')
ax.plot(1.17, 1.17, 'b*', ms=13, label=r'$\alpha^*=1.17$')
ax.plot(1.0,  1.0,  'r^', ms=11, label=r'$\alpha=1.0$')
ax.legend(fontsize=8, loc='upper left')

# (d) log10|mean_tau|
ax = axes[1, 1]
log_mean = np.log10(np.abs(mean_tau_grid) + 1e-12)
im = ax.imshow(log_mean, origin='lower', extent=extent, aspect='auto', cmap='viridis')
plt.colorbar(im, ax=ax, label=r'$\log_{10}|\bar{\tau}|$')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'$\beta$')
ax.set_title(r'(d) $\log_{10}|\langle\tau\rangle|$  (twist strength)')
ax.plot([0.5, 2.0], [0.5, 2.0], 'k--', lw=1.2)
ax.plot(1.17, 1.17, 'b*', ms=12)

plt.tight_layout()
out1 = os.path.join(outdir, 'persistent_twist_basin.png')
fig.savefig(out1, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Figure 1 saved: {out1}")

# -------------------------------------------------------------------------
# Figure 2: Diagonal slice beta = alpha
# -------------------------------------------------------------------------
diag_sign = np.array([sign_stable_grid[i, i] for i in range(NA)])
diag_cov  = np.array([min(float(tau_cov_grid[i, i]), 2.0) for i in range(NA)])
diag_in   = np.array([in_basin_grid[i, i] for i in range(NA)])

fig2, ax2 = plt.subplots(figsize=(9, 5))
ax2.plot(alpha_vals, diag_sign, 'g-o', ms=3, lw=2, label='Sign-Stable Fraction')
ax2.plot(alpha_vals, diag_cov,  'r-s', ms=3, lw=2, label=r'CoV($\tau$) [clipped at 2]')
ax2.axhline(0.95, color='g', ls='--', lw=1.0, alpha=0.7, label='Sign-stable threshold (0.95)')
ax2.axhline(0.50, color='r', ls='--', lw=1.0, alpha=0.7, label='CoV threshold (0.5)')
ax2.axvline(1.00, color='k', ls=':', lw=1.5,  label=r'$\alpha=1.0$')
ax2.axvline(1.17, color='b', ls=':', lw=1.5,  label=r'$\alpha^*=1.17$')
# Shade in-basin region
for i in range(NA - 1):
    if diag_in[i]:
        ax2.axvspan(alpha_vals[i], alpha_vals[i+1], alpha=0.12, color='blue')
ax2.set_xlabel(r'$\alpha$  (with $\beta=\alpha$)')
ax2.set_ylabel('Value')
ax2.set_title(r'Calc 1g: Basin Slice along $\beta=\alpha$  (Self-Consistency Manifold)')
ax2.legend(fontsize=9, loc='upper right')
ax2.set_ylim(-0.05, 2.15)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
out2 = os.path.join(outdir, 'basin_alpha_slice.png')
fig2.savefig(out2, dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f"Figure 2 saved: {out2}")

# -------------------------------------------------------------------------
# JSON Summary
# -------------------------------------------------------------------------
basin_pts       = np.argwhere(in_basin_grid)   # shape [N, 2]: [i_beta, i_alpha]
basin_area_frac = float(np.mean(in_basin_grid))

if len(basin_pts) > 0:
    basin_alpha_min = float(alpha_vals[basin_pts[:, 1].min()])
    basin_alpha_max = float(alpha_vals[basin_pts[:, 1].max()])
    basin_beta_min  = float(beta_vals[basin_pts[:, 0].min()])
    basin_beta_max  = float(beta_vals[basin_pts[:, 0].max()])

    in_basin_cov  = np.where(in_basin_grid, tau_cov_grid, np.inf)
    deepest_flat  = int(np.argmin(in_basin_cov))
    deepest_ib, deepest_ia = np.unravel_index(deepest_flat, (NB, NA))
    deepest_point = [float(alpha_vals[deepest_ia]), float(beta_vals[deepest_ib])]
    deepest_cov   = float(tau_cov_grid[deepest_ib, deepest_ia])
else:
    basin_alpha_min = basin_alpha_max = None
    basin_beta_min  = basin_beta_max  = None
    deepest_point   = None
    deepest_cov     = None

# Nearest grid points to alpha*=1.17 and alpha=1.0
a_star_idx = int(np.argmin(np.abs(alpha_vals - 1.17)))
b_star_idx = int(np.argmin(np.abs(beta_vals  - 1.17)))
alpha_star_in_basin = bool(in_basin_grid[b_star_idx, a_star_idx])
alpha_star_sign_stable = float(sign_stable_grid[b_star_idx, a_star_idx])
alpha_star_cov         = float(tau_cov_grid[b_star_idx, a_star_idx])

a1_idx = int(np.argmin(np.abs(alpha_vals - 1.0)))
b1_idx = int(np.argmin(np.abs(beta_vals  - 1.0)))
alpha_1_in_basin    = bool(in_basin_grid[b1_idx, a1_idx])
alpha_1_sign_stable = float(sign_stable_grid[b1_idx, a1_idx])
alpha_1_cov         = float(tau_cov_grid[b1_idx, a1_idx])

summary = {
    "basin_area_fraction":  round(basin_area_frac, 6),
    "basin_alpha_range": ([round(basin_alpha_min, 4), round(basin_alpha_max, 4)]
                          if basin_alpha_min is not None else None),
    "basin_beta_range":  ([round(basin_beta_min, 4), round(basin_beta_max, 4)]
                          if basin_beta_min is not None else None),
    "alpha_star_in_basin":    alpha_star_in_basin,
    "alpha_star_sign_stable": round(alpha_star_sign_stable, 4),
    "alpha_star_cov":         round(alpha_star_cov, 4),
    "alpha_1_in_basin":       alpha_1_in_basin,
    "alpha_1_sign_stable":    round(alpha_1_sign_stable, 4),
    "alpha_1_cov":            round(alpha_1_cov, 4),
    "deepest_basin_point":    ([round(deepest_point[0], 4), round(deepest_point[1], 4)]
                               if deepest_point is not None else None),
    "deepest_basin_cov":      round(deepest_cov, 6) if deepest_cov is not None else None,
}

json_path = os.path.join(outdir, 'persistent_twist_summary.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print(f"JSON saved: {json_path}")

# -------------------------------------------------------------------------
# Console report
# -------------------------------------------------------------------------
print()
print("=== CALC 1G RESULTS ===")
print(f"Basin area fraction:      {basin_area_frac:.4f}  ({basin_area_frac*100:.1f}% of grid)")
if basin_alpha_min is not None:
    print(f"Basin alpha range:        {basin_alpha_min:.3f} -- {basin_alpha_max:.3f}")
    print(f"Basin beta range:         {basin_beta_min:.3f} -- {basin_beta_max:.3f}")
    print(f"Deepest point (min CoV):  alpha={deepest_point[0]:.3f}, beta={deepest_point[1]:.3f}  (CoV={deepest_cov:.4f})")
else:
    print("No basin found under current thresholds.")
print()
print(f"alpha=1.17 (alpha*):      in_basin={alpha_star_in_basin}  sign_stable={alpha_star_sign_stable:.4f}  CoV={alpha_star_cov:.4f}")
print(f"alpha=1.00 (Archim.):     in_basin={alpha_1_in_basin}   sign_stable={alpha_1_sign_stable:.4f}  CoV={alpha_1_cov:.4f}")
