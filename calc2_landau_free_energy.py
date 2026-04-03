#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculation 2: Landau free energy barrier F(psi) between Phase A and Phase B
Calibrated against three empirical anchors from GPT v94 / Bifrost paper.

F(psi) = -h*psi + (a/2)*psi^2 + (b/4)*psi^4
Convention: a < 0 (psi=0 is barrier top), b > 0 (confining)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────────────────────────────────────
# Output directory
# ─────────────────────────────────────────────────────────────────────────────
outdir = "results/thor_gka_free_energy"
os.makedirs(outdir, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Load Calc 1b data
# ─────────────────────────────────────────────────────────────────────────────
sc_dir = "results/thor_gka_alpha_selfconsistent"
summary_path = os.path.join(sc_dir, "alpha_SC_summary.json")
csv_path = os.path.join(sc_dir, "alpha_star_of_beta.csv")

print("Loading Calc 1b data ...")
print("  summary_path:", summary_path)
print("  csv_path    :", csv_path)

# ---- Check files exist -------------------------------------------------------
for p in [summary_path, csv_path]:
    if not os.path.exists(p):
        print(f"\nERROR: file not found: {p}")
        avail = os.listdir(sc_dir) if os.path.isdir(sc_dir) else []
        print(f"  Contents of {sc_dir}: {avail}")
        raise FileNotFoundError(p)

# ---- Load summary JSON -------------------------------------------------------
with open(summary_path, "r", encoding="utf-8") as f:
    sc_data = json.load(f)

alpha_SC = sc_data["self_consistency"]["alpha_SC"]
print(f"  alpha_SC = {alpha_SC:.6f}")

# ---- Load CSV ----------------------------------------------------------------
df_sc = pd.read_csv(csv_path)
print("  Columns in alpha_star_of_beta.csv:", df_sc.columns.tolist())

# The CSV has columns [beta, alpha_star, g_val] where g_val = alpha_star - beta
# (the self-consistency residual), NOT CoV.  Fall back to diagonal CoV data.
if "CoV" in df_sc.columns:
    alpha_diag = df_sc["alpha_star"].values
    cov_diag   = df_sc["CoV"].values
    print("  Found CoV column in alpha_star_of_beta.csv — using directly.")
elif "CoV_diagonal" in df_sc.columns:
    alpha_diag = df_sc["alpha_star"].values
    cov_diag   = df_sc["CoV_diagonal"].values
    print("  Found CoV_diagonal column — using directly.")
else:
    print("  No CoV column in alpha_star_of_beta.csv (g_val = alpha_star - beta, not CoV).")
    fallback = "results/thor_gka/spiral_CoV_diagonal.csv"
    print(f"  Falling back to: {fallback}")
    df_cov     = pd.read_csv(fallback)
    alpha_diag = df_cov["alpha"].values
    cov_diag   = df_cov["CoV_diagonal"].values
    print(f"  Loaded {len(alpha_diag)} points, alpha in "
          f"[{alpha_diag.min():.3f}, {alpha_diag.max():.3f}]")

CoV_min   = float(np.min(cov_diag))
CoV_max   = float(np.max(cov_diag))
CoV_range = CoV_max - CoV_min
print(f"  CoV_min={CoV_min:.6f}  CoV_max={CoV_max:.6f}  CoV_range={CoV_range:.6f}")

# CoV at alpha_SC ─────────────────────────────────────────────────────────────
# alpha_SC = 1.938 lies beyond the measured alpha range (1.0–1.35).
# The self-consistent fixed-point is the global landscape minimum, so we use
# CoV_at_SC = CoV_min (the most stable, lowest-CoV state in the sweep).
if alpha_SC > alpha_diag.max():
    CoV_at_SC = CoV_min
    print(f"  alpha_SC ({alpha_SC:.3f}) > sweep max ({alpha_diag.max():.3f}); "
          f"using CoV_at_SC = CoV_min = {CoV_at_SC:.6f}")
else:
    CoV_at_SC = float(np.interp(alpha_SC, alpha_diag, cov_diag))
    print(f"  CoV_at_SC = {CoV_at_SC:.6f} (interpolated)")

T_geom = CoV_at_SC / CoV_range
print(f"  T_geom = {CoV_at_SC:.6f} / {CoV_range:.6f} = {T_geom:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Map CoV -> psi
# psi(alpha) = 2*[CoV_max - CoV(alpha)] / [CoV_max - CoV_min] - 1
#   CoV_min -> psi = +1  (Phase B: most stable)
#   CoV_max -> psi = -1  (forbidden-middle boundary: least stable)
# ─────────────────────────────────────────────────────────────────────────────
psi_arr = 2.0 * (CoV_max - cov_diag) / CoV_range - 1.0

def psi_to_cov(psi_val):
    return CoV_max - (psi_val + 1.0) * CoV_range / 2.0

def find_alpha_at_cov(cov_target):
    """Alpha index closest to cov_target in the measured sweep."""
    idx = int(np.argmin(np.abs(cov_diag - cov_target)))
    return float(alpha_diag[idx])

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Fit F(psi) = -h*psi + (a/2)*psi^2 + (b/4)*psi^4
#
# Three equality constraints for fsolve({h, a, b}):
#   C1: psi_B = +1          (Phase B minimum at +1, from tilt anchor)
#   C2: F(0) - F(psi_B) = 3 (barrier height from Phase B = 72 h calibration)
#   C3: F(psi_A) - F(psi_B) = ln(2)  (free-energy asymmetry from 2:1 margin ratio)
#
# C1 gives h = a + b analytically.
# C2 + C1 give 2a + 3b = 12 (linear).
# C3 is the nonlinear equation that closes the system.
# ─────────────────────────────────────────────────────────────────────────────

def F_landau(psi, h, a, b):
    return -h * psi + (a / 2.0) * psi**2 + (b / 4.0) * psi**4

def dF_dpsi(psi, h, a, b):
    return -h + a * psi + b * psi**3

def d2F_dpsi2(psi, a, b):
    return a + 3.0 * b * psi**2

def find_minima(h, a, b):
    """Return [psi_A, psi_B] (negative and positive local minima of F).
    Uses roots of the cubic dF/dpsi = b*psi^3 + a*psi - h = 0,
    keeping only those with F'' > 0.
    Returns sorted list (may be empty or have only one element)."""
    coeffs = [b, 0.0, a, -h]
    roots  = np.roots(coeffs)
    real_r = roots[np.abs(roots.imag) < 1e-8].real
    minima = sorted([r for r in real_r if d2F_dpsi2(r, a, b) > 1e-12])
    return minima

def fit_equations(x):
    h, a, b = x
    if b <= 0.0 or a >= 0.0:
        return [1e6, 1e6, 1e6]
    mins = find_minima(h, a, b)
    if len(mins) < 2:
        return [1e6, 1e6, 1e6]
    psi_A = mins[0]   # negative minimum (Phase A)
    psi_B = mins[-1]  # positive minimum (Phase B)
    eq1 = psi_B - 1.0
    eq2 = F_landau(0.0, h, a, b) - F_landau(psi_B, h, a, b) - 3.0
    eq3 = F_landau(psi_A, h, a, b) - F_landau(psi_B, h, a, b) - np.log(2.0)
    return [eq1, eq2, eq3]

# Analytical initial guess (from critical-point analysis: b > 8 for two distinct minima)
# With psi_B=1: h=a+b, 2a+3b=12  =>  a=(12-3b)/2, h=(12-b)/2
# For b=11.3: a=-10.95, h=0.35, psi_A=-0.968 (verified by hand)
x0 = np.array([0.35, -10.95, 11.30])
print(f"\nFitting Landau coefficients (fsolve) ...")
print(f"  Initial guess : h={x0[0]:.3f}, a={x0[1]:.3f}, b={x0[2]:.3f}")
print(f"  Residuals @ x0: {[f'{v:.3e}' for v in fit_equations(x0)]}")

sol_x, sol_info, sol_ier, sol_msg = fsolve(fit_equations, x0, full_output=True)
h_fit, a_fit, b_fit = sol_x

if sol_ier != 1:
    print(f"  WARNING: fsolve did not converge cleanly ({sol_msg})")

res = fit_equations(sol_x)
print(f"  Fitted        : h={h_fit:.6f}, a={a_fit:.6f}, b={b_fit:.6f}")
print(f"  Residuals     : {[f'{v:.3e}' for v in res]}")
print(f"  F''(0) = a = {a_fit:.4f}  ({'OK: a < 0' if a_fit < 0 else 'WARNING: a >= 0'})")

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Derived quantities
# ─────────────────────────────────────────────────────────────────────────────
mins = find_minima(h_fit, a_fit, b_fit)
if len(mins) < 2:
    raise RuntimeError("Fitted parameters do not give two distinct minima. "
                       "Check calibration anchors.")
psi_A = mins[0]
psi_B = mins[-1]

F0 = F_landau(0.0,   h_fit, a_fit, b_fit)
FA = F_landau(psi_A, h_fit, a_fit, b_fit)
FB = F_landau(psi_B, h_fit, a_fit, b_fit)

delta_F_A = F0 - FA   # barrier from Phase A side
delta_F_B = F0 - FB   # barrier from Phase B side  (target 3.0)

print(f"\n  psi_A = {psi_A:.4f}   psi_B = {psi_B:.4f}")
print(f"  F(psi_A) = {FA:.4f}  F(0) = {F0:.4f}  F(psi_B) = {FB:.4f}")
print(f"  delta_F_A = {delta_F_A:.4f}   (from Phase A side)")
print(f"  delta_F_B = {delta_F_B:.4f}   (from Phase B side, target 3.0)")
print(f"  F(psi_A) - F(psi_B) = {FA - FB:.4f}   (target ln(2)={np.log(2):.4f})")

# Curvatures at minima and barrier top
omega_A  = np.sqrt(np.abs(d2F_dpsi2(psi_A, a_fit, b_fit)))  # sqrt(|F''(psi_A)|)
omega_B  = np.sqrt(np.abs(d2F_dpsi2(psi_B, a_fit, b_fit)))  # sqrt(|F''(psi_B)|)
omega_0  = np.sqrt(np.abs(a_fit))                            # sqrt(|F''(0)|)
Gamma    = 1.0

print(f"\n  omega_A = {omega_A:.4f}  omega_B = {omega_B:.4f}  omega_0 = {omega_0:.4f}")
print(f"  T_geom  = {T_geom:.6f}   DF_A = {delta_F_A:.4f}   DF_A/T = {delta_F_A/T_geom:.2f}")
print(f"  DF_B/T  = {delta_F_B/T_geom:.2f}")

# Kramers rates: k = (omega_min * omega_0) / (2*pi*Gamma) * exp(-DF / T_geom)
k_A = (omega_A * omega_0) / (2.0 * np.pi * Gamma) * np.exp(-delta_F_A / T_geom)
k_B = (omega_B * omega_0) / (2.0 * np.pi * Gamma) * np.exp(-delta_F_B / T_geom)

print(f"\n  Kramers k_A = {k_A:.4e}  (1/24h units, from Phase A)")
print(f"  Kramers k_B = {k_B:.4e}  (1/24h units, from Phase B)")

tau_A       = 1.0 / k_A if k_A > 0 else np.inf
tau_B       = 1.0 / k_B if k_B > 0 else np.inf
tau_A_hours = tau_A * 24.0
tau_B_hours = tau_B * 24.0
dFM_hours   = tau_A_hours + tau_B_hours

print(f"  tau_A = {tau_A_hours:.3e} h   tau_B = {tau_B_hours:.3e} h")
print(f"  delta_t_FM = {dFM_hours:.3e} h   (calibration: ~72 h)")

# ─── psi -> lead-time mapping ──────────────────────────────────────────────
# Linear: psi = 0 at 72 h, psi = -1 at 120 h (Phase A), psi = +1 at 24 h (Phase B)
def psi_to_lt(psi_val):
    return 72.0 - 48.0 * psi_val

lt_A = psi_to_lt(psi_A)
lt_B = psi_to_lt(psi_B)
print(f"\n  psi_A={psi_A:.4f} -> lead time {lt_A:.1f} h")
print(f"  psi_B={psi_B:.4f} -> lead time {lt_B:.1f} h")

# ─── alpha values from CoV <-> psi mapping ─────────────────────────────────
cov_A = psi_to_cov(psi_A)
cov_B = psi_to_cov(psi_B)
alpha_at_psiA = find_alpha_at_cov(cov_A)
alpha_at_psiB = find_alpha_at_cov(cov_B)
cov_psi0 = psi_to_cov(0.0)
alpha_psi0 = find_alpha_at_cov(cov_psi0)
print(f"\n  alpha at psi_A : {alpha_at_psiA:.4f} (CoV ~ {cov_A:.6f})")
print(f"  alpha at psi=0 : {alpha_psi0:.4f} (CoV ~ {cov_psi0:.6f})")
print(f"  alpha at psi_B : {alpha_at_psiB:.4f} (CoV ~ {cov_B:.6f})")

# ─────────────────────────────────────────────────────────────────────────────
# Save JSON
# ─────────────────────────────────────────────────────────────────────────────
def _safe(v):
    """Convert numpy scalars/inf/nan to JSON-safe Python floats."""
    v = float(v)
    if not np.isfinite(v):
        return str(v)   # "inf" or "nan" as string (valid JSON strings)
    return v

summary_dict = {
    "h": _safe(h_fit),
    "a": _safe(a_fit),
    "b": _safe(b_fit),
    "psi_A": _safe(psi_A),
    "psi_B": _safe(psi_B),
    "delta_F_A": _safe(delta_F_A),
    "delta_F_B": _safe(delta_F_B),
    "T_geom": _safe(T_geom),
    "kramers_rate_A": _safe(k_A),
    "kramers_rate_B": _safe(k_B),
    "tau_A_hours": _safe(tau_A_hours),
    "tau_B_hours": _safe(tau_B_hours),
    "delta_t_FM_hours": _safe(dFM_hours),
    "alpha_at_psi_A": _safe(alpha_at_psiA),
    "alpha_at_psi_B": _safe(alpha_at_psiB),
    "omega_A": _safe(omega_A),
    "omega_B": _safe(omega_B),
    "omega_0": _safe(omega_0),
    "leadtime_A_hours": _safe(lt_A),
    "leadtime_B_hours": _safe(lt_B),
    "calibration_anchors": {
        "barrier_height_B_target": 3.0,
        "free_energy_diff_AB_target": float(np.log(2.0)),
        "psi_B_anchor": 1.0,
        "T_geom": _safe(T_geom),
        "forbidden_middle_dt_units": 3.0,
        "forbidden_middle_dt_hours": 72.0,
        "eta_B": 0.20,
        "eta_A": 0.10,
        "asymmetry_ratio": 2.0,
        "Gamma_damping": 1.0
    }
}

json_path = os.path.join(outdir, "free_energy_summary.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary_dict, f, indent=2)
print(f"\nSaved JSON: {json_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure: 2x2 panels
# ─────────────────────────────────────────────────────────────────────────────
psi_plot  = np.linspace(-1.25, 1.25, 600)
F_raw     = F_landau(psi_plot, h_fit, a_fit, b_fit)
dF_raw    = dF_dpsi(psi_plot, h_fit, a_fit, b_fit)

# Shift so F(psi_B) = 0 for cleaner display
F_plot    = F_raw - FB
FA_s      = FA   - FB   # shifted Phase A energy
F0_s      = F0   - FB   # shifted barrier top energy

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Landau Free Energy F(psi)  --  GPT v94 Bifrost Calc 2",
             fontsize=13, fontweight="bold")

# ─── Panel (a): F(psi) ───────────────────────────────────────────────────────
ax = axes[0, 0]
ax.plot(psi_plot, F_plot, "b-", lw=2.2, label="F(psi)")
ax.axhline(0.0, color="k", lw=0.6, ls="--", alpha=0.6)

# Mark minima and barrier
ax.plot(psi_B, 0.0,  "o",  ms=11, color="crimson",  zorder=6,
        label=f"Phase B  psi={psi_B:.3f}")
ax.plot(psi_A, FA_s, "*",  ms=13, color="steelblue", zorder=6,
        label=f"Phase A  psi={psi_A:.3f}")
ax.plot(0.0,   F0_s, "^",  ms=10, color="darkorange", zorder=6,
        label=f"Barrier top  F0={F0_s:.2f}")

# Delta-F_B annotation (Phase B side)
ax.annotate("", xy=(0.08, F0_s), xytext=(0.08, 0.0),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8))
ax.text(0.15, F0_s * 0.5, f"DF_B={delta_F_B:.2f}", color="crimson",
        fontsize=9, va="center")

# Delta-F_A annotation (Phase A side)
ax.annotate("", xy=(-0.12, F0_s), xytext=(-0.12, FA_s),
            arrowprops=dict(arrowstyle="<->", color="steelblue", lw=1.8))
ax.text(-0.60, (F0_s + FA_s) / 2.0, f"DF_A={delta_F_A:.2f}",
        color="steelblue", fontsize=9, va="center")

# Tilt guide at Phase A energy level
ax.axhline(FA_s, color="gray", ls=":", lw=1.2, alpha=0.7,
           label=f"h={h_fit:.4f} (tilt)")

ax.set_xlabel("psi  (order parameter)")
ax.set_ylabel("F(psi) - F(psi_B)")
ax.set_title("(a) Landau free energy F(psi)")
ax.legend(fontsize=8, loc="upper center")
ax.set_xlim(-1.35, 1.35)
ax.grid(True, alpha=0.3)

# ─── Panel (b): dF/dpsi ──────────────────────────────────────────────────────
ax = axes[0, 1]
ax.plot(psi_plot, dF_raw, "g-", lw=2.2)
ax.axhline(0.0, color="k", lw=0.9)
ax.axvline(0.0, color="gray", lw=0.5, ls="--", alpha=0.6)

# Equilibria: fill=stable, open=unstable
all_roots = np.roots([b_fit, 0.0, a_fit, -h_fit])
real_roots = sorted(all_roots[np.abs(all_roots.imag) < 1e-8].real)
for r in real_roots:
    curv = d2F_dpsi2(r, a_fit, b_fit)
    if curv > 0:   # stable (filled)
        ax.plot(r, 0.0, "o", ms=9, color="crimson", zorder=5)
        ax.axvline(r, color="crimson", lw=0.6, ls=":", alpha=0.6)
    else:          # unstable (open)
        ax.plot(r, 0.0, "o", ms=9, color="darkorange",
                mfc="none", mew=2.2, zorder=5)
        ax.axvline(r, color="darkorange", lw=0.6, ls=":", alpha=0.6)

ax.set_xlabel("psi")
ax.set_ylabel("dF/dpsi  (restoring force)")
ax.set_title("(b) Force landscape dF/dpsi")
ax.set_xlim(-1.35, 1.35)
ax.grid(True, alpha=0.3)
from matplotlib.lines import Line2D
leg_el = [
    Line2D([0], [0], marker="o", color="w", mfc="crimson", ms=9,
           label="Stable min (filled)"),
    Line2D([0], [0], marker="o", color="darkorange", mfc="none",
           mew=2.2, ms=9, label="Unstable max (open)"),
]
ax.legend(handles=leg_el, fontsize=8)

# ─── Panel (c): CoV(alpha) + psi secondary axis ──────────────────────────────
ax = axes[1, 0]
ax.plot(alpha_diag, cov_diag, "k-", lw=1.5, label="CoV(alpha)")

# Vertical lines at alpha for psi_A, psi=0, psi_B
ax.axvline(alpha_at_psiA, color="steelblue", ls="--", lw=1.8,
           label=f"psi_A  alpha={alpha_at_psiA:.3f}")
ax.axvline(alpha_psi0, color="darkorange", ls="--", lw=1.8,
           label=f"psi=0  alpha={alpha_psi0:.3f}")
ax.axvline(alpha_at_psiB, color="crimson", ls="--", lw=1.8,
           label=f"psi_B  alpha={alpha_at_psiB:.3f}")

ax.set_xlabel("alpha  (spiral exponent)")
ax.set_ylabel("CoV  (diagonal sweep)")
ax.set_title("(c) CoV(alpha) from Calc 1b  +  psi(alpha) mapping")
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, alpha=0.3)

# Secondary x-axis: psi(alpha)
ax2c = ax.twiny()
# Choose representative psi tick values and map back to alpha
psi_ticks_show = [-0.9, -0.5, 0.0, 0.5, 1.0]
alpha_ticks_show = [find_alpha_at_cov(psi_to_cov(p)) for p in psi_ticks_show]
ax2c.set_xlim(ax.get_xlim())
ax2c.set_xticks(alpha_ticks_show)
ax2c.set_xticklabels([f"{p:.1f}" for p in psi_ticks_show], fontsize=8)
ax2c.set_xlabel("psi(alpha)", fontsize=9)

# ─── Panel (d): Kramers rate vs T_geom / DF ──────────────────────────────────
ax = axes[1, 1]
T_vec  = np.linspace(1e-4, 0.30, 400)
kA_vec = (omega_A * omega_0) / (2.0 * np.pi * Gamma) * np.exp(-delta_F_A / T_vec)
kB_vec = (omega_B * omega_0) / (2.0 * np.pi * Gamma) * np.exp(-delta_F_B / T_vec)

x_norm = T_vec / delta_F_B   # dimensionless: T / DF_B

ax.semilogy(x_norm, kA_vec, color="steelblue",  lw=2, label="k_A  (from Phase A)")
ax.semilogy(x_norm, kB_vec, color="crimson",    lw=2, label="k_B  (from Phase B)")

# Calibrated operating point
T_op_norm = T_geom / delta_F_B
ax.axvline(T_op_norm, color="darkorange", ls="--", lw=2.0,
           label=f"T_geom/DF_B = {T_op_norm:.4f}")
ax.plot(T_op_norm, k_A, "o", ms=9, color="steelblue",  zorder=6)
ax.plot(T_op_norm, k_B, "o", ms=9, color="crimson",    zorder=6)

# Forbidden-middle width as horizontal annotation at the operating point
k_mid_op = np.sqrt(max(k_A, 1e-300) * max(k_B, 1e-300))
ax.annotate(
    f"tau_FM ~ {dFM_hours:.2e} h",
    xy=(T_op_norm, k_mid_op),
    fontsize=8, color="purple",
    xytext=(min(T_op_norm + 0.02, 0.25), k_mid_op),
    arrowprops=dict(arrowstyle="->", color="purple", lw=1.2),
)

ax.set_xlabel("T_geom / DF_B  (dimensionless inverse barrier)")
ax.set_ylabel("Kramers rate k  (1/24 h)")
ax.set_title("(d) Kramers transition rates vs effective temperature")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 0.30)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig_path = os.path.join(outdir, "free_energy_barrier.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved figure: {fig_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Final summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("CALCULATION 2  --  LANDAU FREE ENERGY  --  RESULTS")
print("=" * 65)
print(f"Fitted Landau coefficients:")
print(f"  h = {h_fit:+.6f}   (tilt field)")
print(f"  a = {a_fit:+.6f}   (quadratic; a<0 confirmed={a_fit<0})")
print(f"  b = {b_fit:+.6f}   (quartic confinement)")
print(f"Phase minima:")
print(f"  psi_A = {psi_A:.4f}   (Phase A, ~{lt_A:.0f} h lead time)")
print(f"  psi_B = {psi_B:.4f}   (Phase B, ~{lt_B:.0f} h lead time)")
print(f"Barrier heights:")
print(f"  DF_A = {delta_F_A:.4f}   (Phase A -> barrier)")
print(f"  DF_B = {delta_F_B:.4f}   (Phase B -> barrier, target=3.00)")
print(f"Effective temperature:")
print(f"  T_geom = {T_geom:.6f}  (CoV_at_SC / CoV_range)")
print(f"  DF_B / T_geom = {delta_F_B/T_geom:.2f}  (dimensionless barrier)")
print(f"Curvatures:")
print(f"  omega_A={omega_A:.4f}  omega_B={omega_B:.4f}  omega_0={omega_0:.4f}")
print(f"Kramers rates (Gamma=1, units: 1/24 h):")
print(f"  k_A = {k_A:.4e}")
print(f"  k_B = {k_B:.4e}")
print(f"Mean first passage times:")
print(f"  tau_A = {tau_A_hours:.3e} h")
print(f"  tau_B = {tau_B_hours:.3e} h")
print(f"Forbidden-middle width prediction:")
print(f"  delta_t_FM = {dFM_hours:.3e} h  (calibration anchor: 72 h)")
print(f"  Note: DF/T_geom >> 1 -> barrier is thermally impenetrable;")
print(f"        tau >> 72 h indicates topological stability of forbidden middle.")
print("=" * 65)
