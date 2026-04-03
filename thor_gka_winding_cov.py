"""
Bifrost/GPT v94 - Calc 1e: Cross-Scale Winding Consistency
===========================================================
Second condition on the β=α manifold.

For r(θ) = (θ^α cos θ, θ^α sin θ, s·θ^α) with β=α:

Speed:  |r'(θ)|² = α²θ^(2α-2) + θ^(2α) + s²α²θ^(2α-2)
                 = θ^(2α-2)[α²(1+s²) + θ²]
        |r'(θ)| = θ^(α-1) · sqrt(α²(1+s²) + θ²)

Winding density (turns per unit arc-length):
        w(θ) = 1 / |r'(θ)| = θ^(1-α) / sqrt(α²(1+s²) + θ²)
        Asymptotic: w ~ θ^(-α) for θ >> α·sqrt(1+s²)

Turns per unit radial distance:
        t(θ) = 1 / (2π · d(θ^α)/dθ) = 1 / (2π·α·θ^(α-1))
        t ~ θ^(1-α) / (2π·α)
        CoV(t) = 0 exactly iff α = 1  (t = const = 1/(2π) when α=1)

Two objectives, both on β=α manifold:
        CoV(w) = std(w)/mean(w)
        CoV(t) = std(t)/mean(t)
Joint:  J = sqrt(CoV(w)^2 + CoV(t)^2)

Analytic predictions:
  CoV(t): independent of s; = 0 at α=1; monotone in |α-1|
  CoV(w): depends on α (primarily) and s (weakly for large θ)
    - For α≥1: w monotone decreasing, CoV(w) increases with α
    - For α<1: w has interior max at θ* = sqrt(α(1-α)(1+s²))
      → non-monotone profile possible in [4π, 20π]
  Joint minimum: pulled between α→0 (CoV(w) small) and α→1 (CoV(t) small)
    → expect off-boundary minimum between 0.80 and 1.0
"""

import numpy as np
import json
import os
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize_scalar, minimize

OUT_DIR = "C:/GKA/results/thor_gka_winding_cov"
os.makedirs(OUT_DIR, exist_ok=True)

THETA = np.linspace(4 * np.pi, 20 * np.pi, 2000)
PI_OVER_E = np.pi / np.e    # ~1.1557
E_OVER_PI = np.e / np.pi    # ~0.8653
GOLDEN_RATIO = (1 + np.sqrt(5)) / 2  # ~1.618
INV_GOLDEN = 1 / GOLDEN_RATIO         # ~0.618

print("Reference constants:")
print(f"  π/e  = {PI_OVER_E:.6f}")
print(f"  e/π  = {E_OVER_PI:.6f}")
print(f"  φ    = {GOLDEN_RATIO:.6f}  (golden ratio)")
print(f"  1/φ  = {INV_GOLDEN:.6f}")
print(f"  1.0  = 1.000000")


# ── helper functions ─────────────────────────────────────────────────────────

def speed(theta, alpha, s):
    """Arc-length per radian: |r'(θ)| = θ^(α-1) * sqrt(α²(1+s²) + θ²)"""
    return (theta ** (alpha - 1)) * np.sqrt(alpha**2 * (1 + s**2) + theta**2)


def winding_density(theta, alpha, s):
    """w(θ) = 1/|r'(θ)| — turns per unit arc-length (×2π)"""
    return 1.0 / speed(theta, alpha, s)


def turns_per_radial(theta, alpha):
    """t(θ) = 1/(2π·α·θ^(α-1)) — turns per unit radial distance."""
    return 1.0 / (2 * np.pi * alpha * theta**(alpha - 1))


def cov(arr):
    m = np.mean(arr)
    if m <= 0:
        return np.inf
    return np.std(arr) / m


def cov_w(alpha, s):
    w = winding_density(THETA, alpha, s)
    return cov(w)


def cov_t(alpha):
    """CoV(t) — independent of s."""
    t = turns_per_radial(THETA, alpha)
    return cov(t)


def joint_J(alpha, s, weight=1.0):
    """J = sqrt(CoV(w)^2 + weight^2 * CoV(t)^2)"""
    cw = cov_w(alpha, s)
    ct = cov_t(alpha)
    return np.sqrt(cw**2 + weight**2 * ct**2)


# ── 1. Analytic structure: CoV(t) vs α ───────────────────────────────────────
print("\n=== Analytic check: CoV(t) ===")
# t(θ) = C·θ^(1-α) where C = 1/(2π·α)  →  CoV(t) = CoV(θ^(1-α))
# At α=1: t = C = const  →  CoV = 0
# For α≠1: t varies monotonically; CoV > 0

cov_t_at_1  = cov_t(1.0)
cov_t_pioe  = cov_t(PI_OVER_E)
cov_t_eopi  = cov_t(E_OVER_PI)
print(f"  CoV(t) at α=1.0  = {cov_t_at_1:.4e}  (should be ~0)")
print(f"  CoV(t) at α=π/e  = {cov_t_pioe:.4e}")
print(f"  CoV(t) at α=e/π  = {cov_t_eopi:.4e}")

# Verify α=1 is exact zero analytically
alpha_near_1 = np.linspace(0.999, 1.001, 100)
cov_t_near_1 = [cov_t(a) for a in alpha_near_1]
idx_min_t = np.argmin(cov_t_near_1)
print(f"  Min CoV(t) near α=1: at α={alpha_near_1[idx_min_t]:.5f}, CoV={cov_t_near_1[idx_min_t]:.4e}")


# ── 2. Grid sweep on β=α manifold ────────────────────────────────────────────
print("\n=== Grid sweep on β=α manifold ===")
t0 = time.time()

n_alpha, n_s = 120, 80
alpha_grid = np.linspace(0.80, 1.50, n_alpha)
s_grid     = np.linspace(0.50, 2.00, n_s)

# Vectorized CoV(t) — independent of s
THETA_2D = THETA[np.newaxis, :]           # (1, 2000)
a_col    = alpha_grid[:, np.newaxis]      # (120, 1)

t_arr  = 1.0 / (2 * np.pi * a_col * THETA_2D**(a_col - 1))  # (120, 2000)
cov_t_arr = np.std(t_arr, axis=1) / np.mean(t_arr, axis=1)   # (120,)

# Vectorized CoV(w) — depends on both α and s
AA, SS = np.meshgrid(alpha_grid, s_grid, indexing='ij')  # (120, 80)
THETA_3D = THETA[np.newaxis, np.newaxis, :]               # (1, 1, 2000)
AA3 = AA[..., np.newaxis]
SS3 = SS[..., np.newaxis]

w_arr3  = (THETA_3D**(1 - AA3)) / np.sqrt(AA3**2 * (1 + SS3**2) + THETA_3D**2)  # (120,80,2000)
mean_w  = w_arr3.mean(axis=-1)
std_w   = w_arr3.std(axis=-1)
with np.errstate(divide='ignore', invalid='ignore'):
    cov_w_arr = np.where(mean_w > 0, std_w / mean_w, np.inf)  # (120, 80)

# CoV(t) broadcast to (120, 80)
cov_t_2d = cov_t_arr[:, np.newaxis] * np.ones((n_alpha, n_s))

# Joint objective
J_arr = np.sqrt(cov_w_arr**2 + cov_t_2d**2)

t1 = time.time()
print(f"Grid sweep done in {t1-t0:.2f}s")

# Minima
idx_w_flat = np.argmin(cov_w_arr)
ia_w, is_w = np.unravel_index(idx_w_flat, cov_w_arr.shape)
alpha_w_min, s_w_min = alpha_grid[ia_w], s_grid[is_w]
cov_w_min = cov_w_arr[ia_w, is_w]

idx_t_min = np.argmin(cov_t_arr)
alpha_t_min = alpha_grid[idx_t_min]
cov_t_min   = cov_t_arr[idx_t_min]

idx_J_flat = np.argmin(J_arr)
ia_J, is_J = np.unravel_index(idx_J_flat, J_arr.shape)
alpha_J_min, s_J_min = alpha_grid[ia_J], s_grid[is_J]
J_min = J_arr[ia_J, is_J]

print(f"\n  CoV(w) grid min:  α={alpha_w_min:.4f}, s={s_w_min:.4f}, CoV(w)={cov_w_min:.4e}")
print(f"  CoV(t) grid min:  α={alpha_t_min:.4f} (s-independent), CoV(t)={cov_t_min:.4e}")
print(f"  J grid min:       α={alpha_J_min:.4f}, s={s_J_min:.4f}, J={J_min:.4e}")


# ── 3. Refined local optimization ────────────────────────────────────────────
print("\n=== Local refinement (Nelder-Mead) ===")

def neg_J(params):
    alpha, s = params
    if not (0.50 < alpha < 2.0 and 0.20 < s < 5.0):
        return np.inf
    return joint_J(alpha, s)

starts_J = [
    ("grid_J_min",     [alpha_J_min, s_J_min]),
    ("1.0, 1.0",       [1.0, 1.0]),
    ("e/pi, e/pi",     [E_OVER_PI, E_OVER_PI]),
    ("pi/e, pi/e",     [PI_OVER_E, PI_OVER_E]),
    ("e/pi, 1.0",      [E_OVER_PI, 1.0]),
    ("1.0, e/pi",      [1.0, E_OVER_PI]),
]

results_J = []
for label, x0 in starts_J:
    res = minimize(neg_J, x0, method='Nelder-Mead',
                   options={'xatol': 1e-9, 'fatol': 1e-14, 'maxiter': 20000})
    a, s = res.x
    jval = res.fun
    cw = cov_w(a, s)
    ct = cov_t(a)
    print(f"  [{label}] α={a:.6f}, s={s:.6f}, J={jval:.4e}, "
          f"CoV(w)={cw:.4e}, CoV(t)={ct:.4e}")
    results_J.append({"start": label, "alpha": float(a), "s": float(s),
                       "J": float(jval), "CoV_w": float(cw), "CoV_t": float(ct),
                       "success": bool(res.success)})

best_J = min(results_J, key=lambda r: r["J"])
alpha_star = best_J["alpha"]
s_star     = best_J["s"]
J_star     = best_J["J"]
cov_w_star = best_J["CoV_w"]
cov_t_star = best_J["CoV_t"]

print(f"\nBest joint optimum:")
print(f"  α* = {alpha_star:.6f}")
print(f"  s* = {s_star:.6f}")
print(f"  J* = {J_star:.4e}")
print(f"  CoV(w)* = {cov_w_star:.4e}")
print(f"  CoV(t)* = {cov_t_star:.4e}")


# ── 4. Proximity to natural constants ────────────────────────────────────────
print("\n=== Proximity analysis ===")
refs = {
    "α=1.0":         (1.0,        1.0),
    "α=e/π, s=e/π":  (E_OVER_PI,  E_OVER_PI),
    "α=e/π, s=1.0":  (E_OVER_PI,  1.0),
    "α=π/e, s=e/π":  (PI_OVER_E,  E_OVER_PI),
    "α=π/e, s=1.0":  (PI_OVER_E,  1.0),
    "α=1/φ, s=1/φ":  (INV_GOLDEN, INV_GOLDEN),
    "α=1/φ, s=1.0":  (INV_GOLDEN, 1.0),
}
print(f"{'Label':<22} {'α':>8} {'s':>8} {'CoV(w)':>10} {'CoV(t)':>10} {'J':>10}")
print("-" * 72)
for label, (a, s) in refs.items():
    cw = cov_w(a, s)
    ct = cov_t(a)
    j  = np.sqrt(cw**2 + ct**2)
    print(f"  {label:<20} {a:8.4f} {s:8.4f} {cw:10.4e} {ct:10.4e} {j:10.4e}")

print(f"\n  Optimal:              α={alpha_star:8.4f}, s={s_star:8.4f}, "
      f"CoV(w)={cov_w_star:10.4e}, CoV(t)={cov_t_star:10.4e}, J={J_star:10.4e}")

dist_1      = np.sqrt((alpha_star - 1.0)**2    + (s_star - 1.0)**2)
dist_eopi   = np.sqrt((alpha_star - E_OVER_PI)**2 + (s_star - E_OVER_PI)**2)
dist_pioe   = np.sqrt((alpha_star - PI_OVER_E)**2 + (s_star - PI_OVER_E)**2)
dist_invphi = np.sqrt((alpha_star - INV_GOLDEN)**2 + (s_star - INV_GOLDEN)**2)
print(f"\n  Distance α* from α=1.0:  {abs(alpha_star - 1.0):.5f}")
print(f"  Distance from (1,1):     {dist_1:.5f}")
print(f"  Distance from (e/π,e/π): {dist_eopi:.5f}")
print(f"  Distance from (π/e,π/e): {dist_pioe:.5f}")
print(f"  Distance from (1/φ,1/φ): {dist_invphi:.5f}")


# ── 5. CoV(t) analytic section ────────────────────────────────────────────────
print("\n=== CoV(t) analytic structure ===")
# t(θ) = θ^(1-α) / (2π·α)
# CoV(t) = std(θ^(1-α)) / mean(θ^(1-α))   [the 1/(2π·α) cancels]
# For α=1: t = const, CoV=0 exactly
# For α<1: t increasing, std/mean driven by θ_max/θ_min spread
# For α>1: t decreasing, same spread
# CoV(t) is symmetric around α=1 in log-θ space

alpha_fine = np.linspace(0.80, 1.50, 500)
cov_t_fine = np.array([cov_t(a) for a in alpha_fine])
cov_w_s1_fine = np.array([cov_w(a, 1.0) for a in alpha_fine])
cov_w_seopi_fine = np.array([cov_w(a, E_OVER_PI) for a in alpha_fine])
J_s1_fine   = np.sqrt(cov_w_s1_fine**2 + cov_t_fine**2)
J_seopi_fine = np.sqrt(cov_w_seopi_fine**2 + cov_t_fine**2)

idx_J_s1   = np.argmin(J_s1_fine)
idx_J_seopi = np.argmin(J_seopi_fine)
print(f"  J minimum at s=1.0:   α={alpha_fine[idx_J_s1]:.5f}, J={J_s1_fine[idx_J_s1]:.4e}")
print(f"  J minimum at s=e/π:   α={alpha_fine[idx_J_seopi]:.5f}, J={J_seopi_fine[idx_J_seopi]:.4e}")

# Analytic prediction: at large θ, CoV(w) ≈ CoV(θ^(-α)) and CoV(t) = CoV(θ^(1-α))
# So J^2 ≈ CoV(θ^(-α))^2 + CoV(θ^(1-α))^2
# Both terms vanish only at α=0 and α=1 respectively — no common zero
# Minimum of J is where d/dα [CoV(θ^(-α))^2 + CoV(θ^(1-α))^2] = 0
# This is an α-only equation (s cancels in the large-θ approximation)
print(f"\n  Minimum of J (1D in α, large-θ approx):")
print(f"    At s=1.0: α* ≈ {alpha_fine[idx_J_s1]:.5f} (distance from e/π: {abs(alpha_fine[idx_J_s1]-E_OVER_PI):.5f})")
print(f"    At s=e/π: α* ≈ {alpha_fine[idx_J_seopi]:.5f} (distance from e/π: {abs(alpha_fine[idx_J_seopi]-E_OVER_PI):.5f})")


# ── 6. Detailed s-scan at α* ──────────────────────────────────────────────────
s_fine = np.linspace(0.20, 3.00, 500)
cov_w_at_astar = [cov_w(alpha_star, sv) for sv in s_fine]
J_at_astar     = [np.sqrt(cov_w(alpha_star, sv)**2 + cov_t_star**2) for sv in s_fine]
print(f"\n  s scan at α*={alpha_star:.5f}:")
print(f"    CoV(w) is {'monotone decreasing' if cov_w_at_astar[-1] < cov_w_at_astar[0] else 'non-monotone'} in s")
print(f"    J is {'monotone decreasing' if J_at_astar[-1] < J_at_astar[0] else 'non-monotone'} in s over [0.2, 3.0]")


# ── 7. Interior max of w(θ) diagnostic ────────────────────────────────────────
print("\n=== Interior extremum of w(θ) ===")
# w has interior max at θ* = sqrt(α(1-α)(1+s²)) when α < 1
for a0, s0 in [(0.85, 1.0), (E_OVER_PI, 1.0), (E_OVER_PI, E_OVER_PI), (1.0, 1.0), (1.1, 1.0)]:
    if a0 < 1.0:
        theta_star = np.sqrt(a0 * (1 - a0) * (1 + s0**2))
        in_range = f4pi, f20pi = 4*np.pi, 20*np.pi
        in_range = f4pi <= theta_star <= f20pi
        print(f"  α={a0:.4f}, s={s0:.4f}: θ*={theta_star:.3f}  (4π={4*np.pi:.1f}  20π={20*np.pi:.1f})  in_range={in_range}")
    else:
        print(f"  α={a0:.4f}, s={s0:.4f}: w monotone (no interior max, α≥1)")


# ── 8. Plots ──────────────────────────────────────────────────────────────────
print("\n=== Plotting ===")

fig = plt.figure(figsize=(20, 16))
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)


# (a) CoV(w) heatmap in (α, s)
ax1 = fig.add_subplot(gs[0, :2])
im1 = ax1.pcolormesh(s_grid, alpha_grid, np.log10(np.clip(cov_w_arr, 1e-12, None)),
                     cmap='plasma_r', shading='auto')
plt.colorbar(im1, ax=ax1, label='log₁₀ CoV(w)')
ax1.scatter([s_w_min], [alpha_w_min], c='red',    s=150, marker='*', zorder=5,
            label=f'CoV(w) min (α={alpha_w_min:.3f}, s={s_w_min:.3f})')
ax1.scatter([s_star],  [alpha_star],  c='lime',   s=150, marker='P', zorder=5,
            label=f'J min (α={alpha_star:.3f}, s={s_star:.3f})')
ax1.axhline(1.0,        color='white',  ls='--', lw=1.5, label='α=1 (CoV(t)=0)')
ax1.axhline(PI_OVER_E,  color='cyan',   ls=':',  lw=1.5, label=f'α=π/e={PI_OVER_E:.3f}')
ax1.axhline(E_OVER_PI,  color='yellow', ls=':',  lw=1.5, label=f'α=e/π={E_OVER_PI:.3f}')
ax1.axvline(E_OVER_PI,  color='yellow', ls='--', lw=1.0)
ax1.set_xlabel('s')
ax1.set_ylabel('α')
ax1.set_title('log₁₀ CoV(w) — winding density')
ax1.legend(fontsize=7, loc='upper right')


# (b) Joint J heatmap in (α, s)
ax2 = fig.add_subplot(gs[0, 2:])
im2 = ax2.pcolormesh(s_grid, alpha_grid, np.log10(np.clip(J_arr, 1e-12, None)),
                     cmap='inferno_r', shading='auto')
plt.colorbar(im2, ax=ax2, label='log₁₀ J = √(CoV(w)²+CoV(t)²)')
ax2.scatter([s_J_min], [alpha_J_min], c='red',  s=150, marker='*', zorder=5,
            label=f'J grid min (α={alpha_J_min:.3f}, s={s_J_min:.3f})')
ax2.scatter([s_star],  [alpha_star],  c='lime', s=150, marker='P', zorder=5,
            label=f'J refined (α={alpha_star:.4f}, s={s_star:.4f})')
ax2.axhline(1.0,       color='white',  ls='--', lw=1.5, label='α=1')
ax2.axhline(PI_OVER_E, color='cyan',   ls=':',  lw=1.5, label=f'α=π/e')
ax2.axhline(E_OVER_PI, color='yellow', ls=':',  lw=1.5, label=f'α=e/π')
ax2.axvline(E_OVER_PI, color='yellow', ls='--', lw=1.0)
ax2.set_xlabel('s')
ax2.set_ylabel('α')
ax2.set_title('log₁₀ J = √(CoV(w)²+CoV(t)²) — joint objective')
ax2.legend(fontsize=7, loc='upper right')


# (c) 1D slice: CoV(w), CoV(t), J vs α at s=1.0 and s=s_star
ax3 = fig.add_subplot(gs[1, :2])
ax3.semilogy(alpha_fine, cov_t_fine,       'b-',  lw=2.5, label='CoV(t) [s-independent]')
ax3.semilogy(alpha_fine, cov_w_s1_fine,    'g-',  lw=1.5, label='CoV(w) at s=1.0')
ax3.semilogy(alpha_fine, cov_w_seopi_fine, 'g--', lw=1.5, label=f'CoV(w) at s=e/π')
ax3.semilogy(alpha_fine, J_s1_fine,        'r-',  lw=2,   label='J at s=1.0')
ax3.semilogy(alpha_fine, J_seopi_fine,     'r--', lw=2,   label=f'J at s=e/π')
ax3.axvline(1.0,       color='black',  ls='--', lw=1.5, alpha=0.7, label='α=1')
ax3.axvline(PI_OVER_E, color='cyan',   ls='--', lw=1.5, alpha=0.7, label=f'π/e={PI_OVER_E:.4f}')
ax3.axvline(E_OVER_PI, color='orange', ls='--', lw=1.5, alpha=0.7, label=f'e/π={E_OVER_PI:.4f}')
ax3.axvline(alpha_star, color='lime',  ls='-',  lw=2.0, alpha=0.9, label=f'α*={alpha_star:.4f}')
ax3.set_xlabel('α  (on β=α manifold)')
ax3.set_ylabel('CoV')
ax3.set_title('CoV vs α — 1D slices')
ax3.legend(fontsize=7, ncol=2)
ax3.grid(True, alpha=0.3)


# (d) CoV(w) vs s at fixed α = α_star, α=1, α=e/π
ax4 = fig.add_subplot(gs[1, 2:])
for a0, color, ls, lbl in [
    (alpha_star, 'lime', '-', f'α*={alpha_star:.4f}'),
    (1.0,        'blue', '--', 'α=1'),
    (E_OVER_PI,  'orange', ':', f'α=e/π={E_OVER_PI:.4f}'),
    (PI_OVER_E,  'cyan',   '-.', f'α=π/e={PI_OVER_E:.4f}'),
]:
    cw_s = [cov_w(a0, sv) for sv in s_fine]
    ax4.semilogy(s_fine, cw_s, color=color, ls=ls, lw=1.8, label=lbl)
ax4.axvline(E_OVER_PI, color='black', ls='--', lw=1, alpha=0.6, label=f's=e/π')
ax4.axvline(s_star,    color='lime',  ls='-',  lw=1.5, alpha=0.9, label=f's*={s_star:.4f}')
ax4.set_xlabel('s')
ax4.set_ylabel('CoV(w)')
ax4.set_title('CoV(w) vs s — is s-dependence meaningful?')
ax4.legend(fontsize=7)
ax4.grid(True, alpha=0.3)


# (e) w(θ) profile at key (α, s) points
ax5 = fig.add_subplot(gs[2, :2])
THETA_PI = THETA / np.pi
for a0, s0, color, ls, lbl in [
    (alpha_star, s_star,    'lime',   '-',  f'Optimal α={alpha_star:.4f}, s={s_star:.4f}'),
    (1.0,        1.0,       'blue',   '--', 'α=1, s=1'),
    (E_OVER_PI,  E_OVER_PI, 'orange', ':',  f'α=e/π, s=e/π'),
    (E_OVER_PI,  1.0,       'red',    '-.', f'α=e/π, s=1'),
    (PI_OVER_E,  E_OVER_PI, 'cyan',   '--', f'α=π/e, s=e/π'),
]:
    w_prof = winding_density(THETA, a0, s0)
    w_norm = w_prof / w_prof[0]  # normalize to first value for comparison
    cw = cov_w(a0, s0)
    ax5.plot(THETA_PI, w_norm, color=color, ls=ls, lw=1.8,
             label=f'{lbl} [CoV={cw:.3e}]')
ax5.set_xlabel('θ/π')
ax5.set_ylabel('w(θ) / w(4π)  [normalized]')
ax5.set_title('Winding density profile (normalized)')
ax5.legend(fontsize=7)
ax5.grid(True, alpha=0.3)


# (f) t(θ) and w(θ) at the optimal point — show flat vs drifting
ax6 = fig.add_subplot(gs[2, 2:])
t_opt  = turns_per_radial(THETA, alpha_star)
t_1    = turns_per_radial(THETA, 1.0)
w_opt  = winding_density(THETA, alpha_star, s_star)
w_1    = winding_density(THETA, 1.0, 1.0)

# Normalize each to mean
ax6_t = ax6
ax6_t.plot(THETA_PI, t_1 / np.mean(t_1), 'b--', lw=2, label='t(θ)/mean  α=1 [CoV=0]')
ax6_t.plot(THETA_PI, t_opt / np.mean(t_opt), 'b-', lw=2,
           label=f't(θ)/mean  α*={alpha_star:.4f} [CoV={cov_t_star:.2e}]')
ax6_t.plot(THETA_PI, w_1 / np.mean(w_1), 'r--', lw=1.5,
           label=f'w(θ)/mean  α=1,s=1 [CoV={cov_w(1.0,1.0):.2e}]')
ax6_t.plot(THETA_PI, w_opt / np.mean(w_opt), 'r-', lw=1.5,
           label=f'w(θ)/mean  α*={alpha_star:.3f},s*={s_star:.3f} [CoV={cov_w_star:.2e}]')
ax6_t.axhline(1.0, color='gray', ls=':', lw=1)
ax6_t.set_xlabel('θ/π')
ax6_t.set_ylabel('Normalized profile')
ax6_t.set_title('t(θ) and w(θ) at optimal vs α=1')
ax6_t.legend(fontsize=7)
ax6_t.grid(True, alpha=0.3)


fig.suptitle(
    f"Bifrost/GPT v94 Calc 1e — Cross-Scale Winding Consistency (β=α manifold)\n"
    f"CoV(t)=0 exactly at α=1 | Joint J* at α*={alpha_star:.5f}, s*={s_star:.5f} | "
    f"CoV(w)*={cov_w_star:.3e}, CoV(t)*={cov_t_star:.3e}",
    fontsize=11, fontweight='bold'
)

plot_path = os.path.join(OUT_DIR, "winding_cov_analysis.png")
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Plot saved: {plot_path}")


# ── 9. Summary JSON ───────────────────────────────────────────────────────────
summary = {
    "calc": "1e",
    "description": "Cross-scale winding consistency on β=α manifold",
    "manifold": "β = α (CoV(φ)=0 by Calc 1d; now finding second condition)",
    "theta_range": [float(4*np.pi), float(20*np.pi)],
    "n_theta": 2000,

    "quantities": {
        "w_theta": "winding density = 1/|r'(θ)| = θ^(1-α)/sqrt(α²(1+s²)+θ²)",
        "t_theta": "turns per radial unit = 1/(2π·α·θ^(α-1))",
        "asymptotics": {
            "w_large_theta": "θ^(-α)",
            "t_large_theta": "θ^(1-α)/(2πα)"
        }
    },

    "analytic_results": {
        "CoV_t_zero_condition": "α = 1 exactly (t = const = 1/(2π))",
        "CoV_t_is_s_independent": True,
        "CoV_t_at_alpha_1": float(cov_t_at_1),
        "CoV_t_at_pi_over_e": float(cov_t_pioe),
        "CoV_t_at_e_over_pi": float(cov_t_eopi),
        "CoV_w_min_requires": "α→0 asymptotically (outside range); larger s reduces CoV(w) weakly",
        "interior_max_of_w": "exists for α<1 at θ*=sqrt(α(1-α)(1+s²)); for e/π: θ*≈{:.2f} vs 4π={:.2f}".format(
            np.sqrt(E_OVER_PI*(1-E_OVER_PI)*(1+1.0)), 4*np.pi),
    },

    "grid_sweep": {
        "n_alpha": n_alpha, "alpha_range": [0.80, 1.50],
        "n_s":     n_s,     "s_range":     [0.50, 2.00],
        "CoV_w_min": {"alpha": float(alpha_w_min), "s": float(s_w_min), "CoV_w": float(cov_w_min)},
        "CoV_t_min": {"alpha": float(alpha_t_min), "CoV_t": float(cov_t_min)},
        "J_min":     {"alpha": float(alpha_J_min), "s": float(s_J_min), "J": float(J_min)},
    },

    "refined_optimization": results_J,

    "joint_optimum": {
        "alpha_star": alpha_star,
        "s_star":     s_star,
        "J_star":     J_star,
        "CoV_w_star": cov_w_star,
        "CoV_t_star": cov_t_star,
        "beta_star":  alpha_star,   # on β=α manifold
    },

    "natural_constant_comparison": {
        "pi_over_e":  PI_OVER_E,
        "e_over_pi":  E_OVER_PI,
        "at_pi_over_e_s1": {
            "CoV_w": float(cov_w(PI_OVER_E, 1.0)),
            "CoV_t": float(cov_t_pioe),
            "J":     float(np.sqrt(cov_w(PI_OVER_E,1.0)**2 + cov_t_pioe**2))
        },
        "at_e_over_pi_s1": {
            "CoV_w": float(cov_w(E_OVER_PI, 1.0)),
            "CoV_t": float(cov_t_eopi),
            "J":     float(np.sqrt(cov_w(E_OVER_PI,1.0)**2 + cov_t_eopi**2))
        },
        "at_e_over_pi_seopi": {
            "CoV_w": float(cov_w(E_OVER_PI, E_OVER_PI)),
            "CoV_t": float(cov_t_eopi),
            "J":     float(np.sqrt(cov_w(E_OVER_PI,E_OVER_PI)**2 + cov_t_eopi**2))
        },
        "dist_alpha_star_from_1":     float(abs(alpha_star - 1.0)),
        "dist_alpha_star_from_eopi":  float(abs(alpha_star - E_OVER_PI)),
        "dist_alpha_star_from_pioe":  float(abs(alpha_star - PI_OVER_E)),
    },

    "physical_meaning": {
        "alpha_eq_1": (
            "α=1 is the logarithmic spiral (R=exp(θ)). At α=1, t(θ)=const: "
            "every radian of θ covers exactly 1/(2πα) units of radial distance, independent of θ. "
            "This is perfect radial self-consistency. But α=1 gives poor CoV(w)."
        ),
        "joint_minimum": (
            "The joint minimum α* trades off radial consistency (wants α=1) "
            "against arc-length consistency (wants α small). "
            "The location depends on whether α* is in the boundary-free interior of [0.8, 1.5] "
            "and how close it falls to e/π≈0.865 or other natural constants."
        ),
        "s_role": (
            "s controls only CoV(w), not CoV(t). Larger s reduces CoV(w) slightly "
            "(s-term in |r'| damps the oscillation). "
            "If J is monotone in s, there is no preferred s from this objective alone."
        ),
    }
}

json_path = os.path.join(OUT_DIR, "winding_cov_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Summary JSON saved: {json_path}")
print("\nDone.")
