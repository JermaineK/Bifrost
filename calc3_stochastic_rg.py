#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculation 3 -- Stochastic RG flow in (p_bar, sigma2_p) space.
GPT v94 / Bifrost paper.

Parts:
  A  -- Deterministic flow portrait: fixed points, Lyapunov exponents
  B  -- Stochastic trajectories (Euler-Maruyama), 500 runs
  C  -- Scale-variance relationship: Var[ln eta] vs ell
  D  -- Observable predictions: BORGT slope <Delta_b>

Parameters calibrated from Calc 1b (T_geom) and Calc 2 (Landau F(psi)).
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Output directory
# ─────────────────────────────────────────────────────────────────────────────
outdir = "results/thor_gka_stochastic_rg"
os.makedirs(outdir, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load calibrated parameters from previous calculations
# ─────────────────────────────────────────────────────────────────────────────
fe_path = "results/thor_gka_free_energy/free_energy_summary.json"
print("Loading Calc 2 parameters from:", fe_path)
with open(fe_path, "r", encoding="utf-8") as f:
    fe_data = json.load(f)

# Landau free energy F(psi) = -h*psi + (a/2)*psi^2 + (b/4)*psi^4
# F'(psi) = -h + a*psi + b*psi^3
h      = fe_data["h"]        # 0.352152...
a_coef = fe_data["a"]        # -10.9435... (coeff of psi in F', i.e. a in (a/2)psi^2)
b_coef = fe_data["b"]        # 11.2957...
T_geom = fe_data["T_geom"]   # 0.090526...
psi_A  = fe_data["psi_A"]    # -0.96779...
psi_B  = fe_data["psi_B"]    #  1.00000...

# Remaining calibrated / derived parameters (App. K + App. M conventions)
C_T         = 1.0                           # normalisation (set to unity)
sigma2_p_st = T_geom / C_T                  # fixed-point variance = 0.09053
gamma_p     = -1.0                          # decay rate (unit damping, App. K sketch)
D_p         = -2.0 * gamma_p * sigma2_p_st # diffusion coeff: 2*0.09053 = 0.18106
C_n         = 1.0                           # geometric dispersion coupling
alpha1      = 0.1                           # one-loop coefficient
Delta_hat   = 2.0 - alpha1                  # anomalous dimension = 1.9

print("\n=== Parameters ===")
print(f"  h            = {h:.8f}")
print(f"  a_coef       = {a_coef:.8f}")
print(f"  b_coef       = {b_coef:.8f}")
print(f"  T_geom       = {T_geom:.8f}")
print(f"  sigma2_p_st  = {sigma2_p_st:.8f}")
print(f"  gamma_p      = {gamma_p:.4f}")
print(f"  D_p          = {D_p:.8f}")
print(f"  C_T          = {C_T:.4f}")
print(f"  C_n          = {C_n:.4f}")
print(f"  alpha1       = {alpha1:.4f}")
print(f"  Delta_hat    = {Delta_hat:.4f}")
print(f"  psi_A (Calc2)= {psi_A:.8f}")
print(f"  psi_B (Calc2)= {psi_B:.8f}")

# ─────────────────────────────────────────────────────────────────────────────
# Potential Phi(p_bar) = F(2*p_bar - 1)  [App. M, Eq. M.148]
# Mapping: psi = 2*p_bar - 1,  p_bar = (psi + 1) / 2
#
# F(psi)   = -h*psi + (a/2)*psi^2 + (b/4)*psi^4
# F'(psi)  = -h + a*psi + b*psi^3
# F''(psi) = a + 3*b*psi^2
#
# dPhi/dp_bar  = 2 * F'(2*p_bar - 1)
# d2Phi/dp_bar2 = 4 * F''(2*p_bar - 1)
#
# Flow: dp_bar/dl = -dPhi/dp_bar
# ─────────────────────────────────────────────────────────────────────────────

def F_prime(psi):
    return -h + a_coef * psi + b_coef * psi**3

def F_double_prime(psi):
    return a_coef + 3.0 * b_coef * psi**2

def dPhi_dp(p_bar):
    """Gradient of Phi with respect to p_bar."""
    return 2.0 * F_prime(2.0 * p_bar - 1.0)

def d2Phi_dp2(p_bar):
    """Second derivative of Phi (curvature = Lyapunov exponent k_Phi)."""
    return 4.0 * F_double_prime(2.0 * p_bar - 1.0)

def drift(p_bar):
    """dp_bar/dl = -dPhi/dp_bar  [App. M, Eq. M.148]."""
    return -dPhi_dp(p_bar)

# ─────────────────────────────────────────────────────────────────────────────
# PART A -- Deterministic flow portrait
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Part A: Deterministic flow portrait ===")

p_grid   = np.linspace(0.0, 1.0, 100000)
dp_dl    = drift(p_grid)

# Find zeros of drift (= fixed points) via sign-change + bisection
sign_chg = np.where(np.diff(np.sign(dp_dl)))[0]
fixed_points_raw = []
for idx in sign_chg:
    p_lo, p_hi = p_grid[idx], p_grid[idx + 1]
    if drift(p_lo) * drift(p_hi) < 0:
        try:
            p_star = brentq(drift, p_lo, p_hi, xtol=1e-12, rtol=1e-12)
            fixed_points_raw.append(p_star)
        except ValueError:
            pass

# Also check the boundaries if drift is near zero there
for p_bnd in [0.0, 1.0]:
    if abs(drift(p_bnd)) < 1e-4:
        # Check if it isn't a duplicate
        if all(abs(p_bnd - p) > 1e-4 for p in fixed_points_raw):
            fixed_points_raw.append(p_bnd)

fixed_points_raw = sorted(set(fixed_points_raw))
print(f"  Raw fixed-point candidates: {[f'{p:.6f}' for p in fixed_points_raw]}")

# Classify each fixed point
fp_data = []
for p_star in fixed_points_raw:
    psi_star  = 2.0 * p_star - 1.0
    k_phi     = d2Phi_dp2(p_star)          # k_Phi = Phi''(p_bar*)
    # Stability: d(dp_bar/dl)/dp_bar = -k_phi  =>  stable if k_phi > 0
    stable    = (k_phi > 0)
    classif   = "stable" if stable else "unstable"
    delta_b   = 2.0 - 2.0 * p_star        # <Delta_b> = 2 - 2*p_bar  [M.155]
    fp_info   = {
        "p_bar"          : float(p_star),
        "psi_equiv"      : float(psi_star),
        "k_phi"          : float(k_phi),
        "classification" : classif,
        "delta_b_mean"   : float(delta_b),
    }
    fp_data.append(fp_info)
    print(f"  p_bar*={p_star:.6f}  psi*={psi_star:.6f}  k_phi={k_phi:.4f}  "
          f"class={classif}  <Delta_b>={delta_b:.6f}")

# Separate stable and unstable fixed points
stable_fps   = sorted([fp for fp in fp_data if fp["classification"] == "stable"],
                       key=lambda x: x["p_bar"])
unstable_fps = sorted([fp for fp in fp_data if fp["classification"] == "unstable"],
                       key=lambda x: x["p_bar"])

# Assign Phase A (lower stable), Phase B (upper stable), saddle (unstable)
fp_A      = stable_fps[0]  if len(stable_fps) >= 1 else None
fp_B      = stable_fps[-1] if len(stable_fps) >= 2 else None
fp_saddle = unstable_fps[0] if len(unstable_fps) >= 1 else None

p_bar_A      = fp_A["p_bar"]      if fp_A      else (psi_A + 1.0) / 2.0
p_bar_B      = fp_B["p_bar"]      if fp_B      else (psi_B + 1.0) / 2.0
p_bar_saddle = fp_saddle["p_bar"] if fp_saddle else 0.484

k_phi_A      = fp_A["k_phi"]      if fp_A      else None
k_phi_B      = fp_B["k_phi"]      if fp_B      else None
k_phi_saddle = fp_saddle["k_phi"] if fp_saddle else None

print(f"\n  Phase A : p_bar = {p_bar_A:.6f}  psi = {2*p_bar_A-1:.6f}  k_phi = {k_phi_A}")
print(f"  Saddle  : p_bar = {p_bar_saddle:.6f}  psi = {2*p_bar_saddle-1:.6f}  k_phi = {k_phi_saddle}")
print(f"  Phase B : p_bar = {p_bar_B:.6f}  psi = {2*p_bar_B-1:.6f}  k_phi = {k_phi_B}")

# Also report the theory fixed points from Calc 2 mapping
p_bar_A_theory = (psi_A + 1.0) / 2.0
p_bar_B_theory = (psi_B + 1.0) / 2.0
print(f"\n  Theory check (from Calc 2 psi mapping):")
print(f"    p_bar_A = (psi_A + 1)/2 = ({psi_A:.6f} + 1)/2 = {p_bar_A_theory:.6f}")
print(f"    p_bar_B = (psi_B + 1)/2 = ({psi_B:.6f} + 1)/2 = {p_bar_B_theory:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# PART B -- Stochastic trajectories (Euler-Maruyama)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Part B: Stochastic trajectories (Euler-Maruyama) ===")
print("  n_traj=500, n_steps=2000, dl=0.01, ell_max=20")

rng = np.random.default_rng(42)

n_traj   = 500
n_steps  = 2000
dl       = 0.01
ell_arr  = np.arange(n_steps + 1) * dl   # shape (2001,) from 0 to 20

# Initial conditions: half from Phase A region, half from Phase B region
p0_A  = 0.3
p0_B  = 0.8
n_A   = n_traj // 2   # 250
n_B   = n_traj - n_A  # 250

# Pre-allocate trajectory array
trajs  = np.zeros((n_traj, n_steps + 1), dtype=np.float64)
trajs[:n_A, 0] = p0_A
trajs[n_A:, 0] = p0_B

# Noise standard deviation per step
noise_std = np.sqrt(2.0 * T_geom * dl)

# Per-trajectory Euler-Maruyama integration with reflecting BCs at [0, 1]
for i in range(n_traj):
    if (i + 1) % 100 == 0:
        print(f"  Trajectory {i+1}/{n_traj} ...")
    p = trajs[i, 0]
    for j in range(n_steps):
        p_new = p + drift(p) * dl + noise_std * rng.standard_normal()
        # Reflecting boundary conditions at p_bar = 0 and p_bar = 1
        if p_new < 0.0:
            p_new = -p_new
        if p_new > 1.0:
            p_new = 2.0 - p_new
        # Clamp for safety after double-reflection edge cases
        p_new = max(0.0, min(1.0, p_new))
        p     = p_new
        trajs[i, j + 1] = p

# ── Classification at ell = 20 ──────────────────────────────────────────────
final_p    = trajs[:, -1]
in_B       = final_p > p_bar_saddle
in_A       = final_p <= p_bar_saddle
frac_B     = float(np.mean(in_B))
frac_A     = float(np.mean(in_A))
print(f"\n  Fraction ending in Phase B (p_bar > {p_bar_saddle:.4f}): {frac_B:.4f}")
print(f"  Fraction ending in Phase A (p_bar <= {p_bar_saddle:.4f}): {frac_A:.4f}")

# ── Mean first passage time: Phase A start -> saddle ─────────────────────────
# Only for trajectories starting at p0_A = 0.3 (i < n_A)
A_trajs = trajs[:n_A, :]   # shape (250, 2001)
crossing_ells = []
for i in range(n_A):
    cross_idx = np.where(A_trajs[i, :] > p_bar_saddle)[0]
    if len(cross_idx) > 0:
        crossing_ells.append(ell_arr[cross_idx[0]])

n_crossed = len(crossing_ells)
if n_crossed > 0:
    mfpt = float(np.mean(crossing_ells))
    print(f"  Mean first passage time to saddle (ell units): {mfpt:.4f}")
else:
    mfpt = None
    print(f"  No crossings observed in ell in [0, 20] -- barrier too high (DeltaF/T_geom ~ 33)")
print(f"  ({n_crossed}/{n_A} Phase-A trajectories crossed the saddle)")

# ── Barrier height check ─────────────────────────────────────────────────────
delta_F_A = fe_data.get("delta_F_A", None)
if delta_F_A is not None:
    barrier_ratio = delta_F_A / T_geom
    print(f"  DeltaF_A / T_geom = {delta_F_A:.4f} / {T_geom:.6f} = {barrier_ratio:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# PART C -- Scale-variance relationship: Var[ln p_bar] vs ell
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Part C: Scale-variance relationship ===")

# Clip to avoid log(0); p_bar lives in [0,1] with reflecting BCs so it's >= 0
# Use a small epsilon to handle cases where trajectory hits exactly 0
eps = 1e-6
trajs_safe   = np.clip(trajs, eps, 1.0 - eps)
log_p_trajs  = np.log(trajs_safe)             # shape (500, 2001)

# Variance across all 500 trajectories at each ell step
var_log_p = np.var(log_p_trajs, axis=0)       # shape (2001,)

# Power-law fit in log-log space for ell > 0.5 (skip early transient)
ell_fit  = ell_arr[1:]       # exclude ell=0 (log not defined)
var_fit  = var_log_p[1:]
mask_fit = ell_fit >= 0.5

if np.sum(mask_fit) > 20:
    log_ell  = np.log(ell_fit[mask_fit])
    log_var  = np.log(np.clip(var_fit[mask_fit], 1e-15, None))
    coeffs   = np.polyfit(log_ell, log_var, 1)
    slope_ll = float(coeffs[0])
    intcpt_ll = float(coeffs[1])
    print(f"  Var[ln p_bar] ~ ell^{slope_ll:.4f}  (App. M predicts exponent 1.0)")
    print(f"  Log-log fit: log(Var) = {slope_ll:.4f}*log(ell) + {intcpt_ll:.4f}")
else:
    slope_ll  = float("nan")
    intcpt_ll = float("nan")
    print("  Insufficient points for log-log fit")

# Also report values at select ell
for ell_val in [1.0, 5.0, 10.0, 20.0]:
    idx = int(round(ell_val / dl))
    if idx < len(var_log_p):
        print(f"  Var[ln p_bar] at ell={ell_val:.1f}: {var_log_p[idx]:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# PART D -- Observable predictions
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Part D: Observable predictions ===")

# BORGT slope predictions [M.155-156]
delta_b_A   = 2.0 - 2.0 * p_bar_A        # <Delta_b>_A = 2 - 2*p_bar_A
delta_b_B   = 2.0 - 2.0 * p_bar_B        # <Delta_b>_B = 2 - 2*p_bar_B
var_delta_b = 4.0 * T_geom / C_T          # Var(Delta_b) = 4*T_geom / C_T  [M.156]

print(f"  Phase A: p_bar_A = {p_bar_A:.6f}  <Delta_b>_A = {delta_b_A:.6f}")
print(f"  Phase B: p_bar_B = {p_bar_B:.6f}  <Delta_b>_B = {delta_b_B:.6f}")
print(f"  Var(Delta_b) = 4 * T_geom / C_T = 4 * {T_geom:.6f} / {C_T} = {var_delta_b:.6f}")
print(f"  SD(Delta_b)  = sqrt(Var) = {np.sqrt(var_delta_b):.6f}")

# Map from Calc 2 psi values to delta_b
psi_to_pbar_A = (psi_A + 1.0) / 2.0
psi_to_pbar_B = (psi_B + 1.0) / 2.0
print(f"\n  Mapping Calc 2 psi to delta_b (via p_bar = (psi+1)/2):")
print(f"    psi_A = {psi_A:.6f} -> p_bar = {psi_to_pbar_A:.6f} -> <Delta_b> = {2-2*psi_to_pbar_A:.6f}")
print(f"    psi_B = {psi_B:.6f} -> p_bar = {psi_to_pbar_B:.6f} -> <Delta_b> = {2-2*psi_to_pbar_B:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURES -- 2x2 panel figure
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Generating figures ===")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Stochastic RG Flow  --  p_bar space  (Calc 3, GPT v94)", fontsize=13)

# Colour palette
col_A      = "#2166ac"   # blue   = Phase A
col_B      = "#d6604d"   # red    = Phase B
col_saddle = "#f4a582"   # orange = saddle / forbidden middle
col_stable = "#4dac26"   # green  = stable FP marker
col_unstbl = "#b8550a"   # dark orange = unstable FP marker

# ─── Panel (a): Phase portrait ───────────────────────────────────────────────
ax = axes[0, 0]
ax.axhline(0, color="k", lw=0.8, ls="--", zorder=1)
ax.axvspan(0.0,          p_bar_saddle, alpha=0.10, color=col_A, label=f"Phase A basin (p_bar < {p_bar_saddle:.3f})")
ax.axvspan(p_bar_saddle, 1.0,          alpha=0.10, color=col_B, label=f"Phase B basin (p_bar > {p_bar_saddle:.3f})")
ax.plot(p_grid, dp_dl, color="#333333", lw=1.8, label="dp_bar/dl = -dPhi/dp_bar", zorder=3)

for fp in fp_data:
    col = col_stable if fp["classification"] == "stable" else col_unstbl
    mk  = "o"         if fp["classification"] == "stable" else "^"
    lbl = f"FP p_bar={fp['p_bar']:.4f}  ({fp['classification']}, k_phi={fp['k_phi']:.1f})"
    ax.plot(fp["p_bar"], 0.0, marker=mk, color=col, ms=10, zorder=6, label=lbl)
    ax.axvline(fp["p_bar"], color=col, lw=0.8, ls=":", zorder=2)

ax.set_xlabel("p_bar")
ax.set_ylabel("dp_bar / dl")
ax.set_title("(a) Phase portrait: dp_bar/dl vs p_bar")
ax.legend(fontsize=7, loc="upper right")
ax.set_xlim(0.0, 1.0)
ax.grid(True, alpha=0.3)

# ─── Panel (b): Sample trajectories ─────────────────────────────────────────
ax = axes[0, 1]
n_show_each = 15
alpha_traj  = 0.25

for i in range(min(n_show_each, n_A)):
    ax.plot(ell_arr, trajs[i, :], color=col_A, alpha=alpha_traj, lw=0.6)
for i in range(n_A, min(n_A + n_show_each, n_traj)):
    ax.plot(ell_arr, trajs[i, :], color=col_B, alpha=alpha_traj, lw=0.6)

# Bold mean trajectories
mean_A = np.mean(trajs[:n_A, :], axis=0)
mean_B = np.mean(trajs[n_A:, :], axis=0)
ax.plot(ell_arr, mean_A, color=col_A, lw=2.2, label=f"Mean A (start={p0_A})", zorder=5)
ax.plot(ell_arr, mean_B, color=col_B, lw=2.2, label=f"Mean B (start={p0_B})", zorder=5)

# Fixed-point reference lines
for fp in fp_data:
    col = col_stable if fp["classification"] == "stable" else col_unstbl
    ls  = "-"         if fp["classification"] == "stable" else "--"
    ax.axhline(fp["p_bar"], color=col, lw=1.2, ls=ls,
               label=f"FP {fp['p_bar']:.4f} ({fp['classification']})")

ax.set_xlabel("l = ln(L/L_0)")
ax.set_ylabel("p_bar(l)")
ax.set_title(f"(b) Stochastic trajectories  (30 shown, {n_traj} total)")
ax.legend(fontsize=7, loc="center right")
ax.set_xlim(0.0, 20.0)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

# ─── Panel (c): Var[ln p_bar] vs ell  (log-log) ──────────────────────────────
ax = axes[1, 0]
ell_plot = ell_arr[1:]     # exclude ell=0
var_plot = var_log_p[1:]
ax.loglog(ell_plot, np.clip(var_plot, 1e-15, None),
          color="#333333", lw=1.6, label="Var[ln p_bar] (all trajectories)")

# Overlay power-law fit
if not np.isnan(slope_ll):
    ell_fit_line = ell_plot[ell_plot >= 0.5]
    var_fit_line = np.exp(intcpt_ll) * ell_fit_line**slope_ll
    ax.loglog(ell_fit_line, var_fit_line, color="red", lw=1.6, ls="--",
              label=f"Power-law fit: slope = {slope_ll:.3f}  (theory: 1.0)")

# Reference slope-1 line through data midpoint
ell_ref = np.array([0.5, 20.0])
# anchor at ell=1 value
idx1 = np.argmin(np.abs(ell_plot - 1.0))
var_at_1 = max(var_plot[idx1], 1e-12)
ax.loglog(ell_ref, var_at_1 * ell_ref, color="gray", lw=1.0, ls=":",
          alpha=0.7, label="Reference: slope = 1.0")

ax.set_xlabel("l = ln(L/L_0)")
ax.set_ylabel("Var[ln p_bar]")
ax.set_title("(c) Scale-variance  (App. M: Var[ln eta] ~ l^1)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, which="both")

# ─── Panel (d): Stationary distribution of p_bar at ell=20 ──────────────────
ax = axes[1, 1]
final_all = trajs[:, -1]
n_bins    = 100
ax.hist(final_all, bins=n_bins, density=True, color="steelblue", alpha=0.5,
        label=f"p_bar at l=20  (n={n_traj})", zorder=2)

# Fixed-point reference lines
for fp in fp_data:
    col = col_stable if fp["classification"] == "stable" else col_unstbl
    ls  = "-"         if fp["classification"] == "stable" else "--"
    ax.axvline(fp["p_bar"], color=col, lw=1.8, ls=ls, zorder=4,
               label=f"FP {fp['p_bar']:.4f} ({fp['classification']})")

# Gaussian fits to each stable peak
for fp in stable_fps:
    center    = fp["p_bar"]
    half_win  = 0.15
    peak_data = final_all[(final_all >= center - half_win) &
                           (final_all <= center + half_win)]
    if len(peak_data) >= 10:
        mu_fit  = float(np.mean(peak_data))
        sig_fit = float(np.std(peak_data))
        if sig_fit > 1e-6:
            x_fit = np.linspace(max(0.0, center - 3*sig_fit),
                                 min(1.0, center + 3*sig_fit), 400)
            # Reflect Gaussian if peak is near boundary
            if center < 0.05:
                y_fit = norm.pdf(x_fit, mu_fit, sig_fit) + norm.pdf(-x_fit, mu_fit, sig_fit)
            elif center > 0.95:
                y_fit = norm.pdf(x_fit, mu_fit, sig_fit) + norm.pdf(2.0 - x_fit, mu_fit, sig_fit)
            else:
                y_fit = norm.pdf(x_fit, mu_fit, sig_fit)
            ax.plot(x_fit, y_fit, color="darkred", lw=1.6, ls="--", zorder=5,
                    label=f"Gauss fit: mu={mu_fit:.4f}  sig={sig_fit:.4f}")

ax.set_xlabel("p_bar")
ax.set_ylabel("Density")
ax.set_title("(d) Stationary distribution of p_bar  at  l = 20")
ax.legend(fontsize=7, loc="upper center")
ax.set_xlim(0.0, 1.0)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(outdir, "stochastic_rg.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved figure: {fig_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Save JSON summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Saving JSON summary ===")

summary = {
    "fixed_points"            : fp_data,
    "lyapunov_stable_A"       : k_phi_A,
    "lyapunov_stable_B"       : k_phi_B,
    "lyapunov_unstable"       : k_phi_saddle,
    "T_geom"                  : float(T_geom),
    "D_p"                     : float(D_p),
    "gamma_p"                 : float(gamma_p),
    "sigma2_p_star"           : float(sigma2_p_st),
    "C_T"                     : float(C_T),
    "fraction_to_phase_B"     : frac_B,
    "fraction_to_phase_A"     : frac_A,
    "mean_crossing_time_ell"  : mfpt,
    "n_crossed_saddle"        : n_crossed,
    "var_log_eta_slope"       : (slope_ll if not np.isnan(slope_ll) else None),
    "delta_b_A"               : float(delta_b_A),
    "delta_b_B"               : float(delta_b_B),
    "var_delta_b"             : float(var_delta_b),
    "sd_delta_b"              : float(np.sqrt(var_delta_b)),
    "p_bar_A"                 : float(p_bar_A),
    "p_bar_B"                 : float(p_bar_B),
    "p_bar_saddle"            : float(p_bar_saddle),
    "psi_A_from_fp"           : float(2 * p_bar_A - 1),
    "psi_B_from_fp"           : float(2 * p_bar_B - 1),
    "psi_saddle_from_fp"      : float(2 * p_bar_saddle - 1),
    "psi_A_calc2"             : float(psi_A),
    "psi_B_calc2"             : float(psi_B),
    "p_bar_A_theory"          : float(p_bar_A_theory),
    "p_bar_B_theory"          : float(p_bar_B_theory),
    "alpha1"                  : float(alpha1),
    "Delta_hat"               : float(Delta_hat),
    "C_n"                     : float(C_n),
    "n_trajectories"          : n_traj,
    "n_steps"                 : n_steps,
    "dl"                      : float(dl),
    "ell_max"                 : float(ell_arr[-1]),
    "n_traj_from_A"           : n_A,
    "n_traj_from_B"           : n_B,
}

json_path = os.path.join(outdir, "stochastic_rg_summary.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"  Saved JSON: {json_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Final summary printout
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CALCULATION 3 SUMMARY")
print("=" * 60)
print(f"\nFixed points in p_bar space:")
for fp in fp_data:
    print(f"  p_bar* = {fp['p_bar']:.6f}  psi* = {fp['psi_equiv']:.6f}  "
          f"k_phi = {fp['k_phi']:.4f}  ({fp['classification']})")
print(f"\nLyapunov exponents:")
print(f"  Phase A (stable)  : k_phi_A = {k_phi_A}")
print(f"  Forbidden middle  : k_phi_s = {k_phi_saddle}")
print(f"  Phase B (stable)  : k_phi_B = {k_phi_B}")
print(f"\nBORGT slope predictions:")
print(f"  <Delta_b>_A = 2 - 2*{p_bar_A:.6f} = {delta_b_A:.6f}")
print(f"  <Delta_b>_B = 2 - 2*{p_bar_B:.6f} = {delta_b_B:.6f}")
print(f"  Var(Delta_b) = {var_delta_b:.6f}  SD = {np.sqrt(var_delta_b):.6f}")
print(f"\nStochastic trajectory statistics:")
print(f"  Fraction -> Phase B : {frac_B:.4f}")
print(f"  Fraction -> Phase A : {frac_A:.4f}")
print(f"  MFPT to saddle      : {mfpt}")
print(f"\nScale-variance (App. M test):")
slope_str = f"{slope_ll:.4f}" if not np.isnan(slope_ll) else "nan"
print(f"  Var[ln p_bar] ~ ell^{slope_str}  (prediction: 1.0)")
print(f"\nStochastic RG parameters:")
print(f"  T_geom = {T_geom:.6f}")
print(f"  D_p    = {D_p:.6f}")
print(f"  gamma_p= {gamma_p:.4f}")
print(f"\nOutput files:")
print(f"  {fig_path}")
print(f"  {json_path}")
print("=" * 60)
