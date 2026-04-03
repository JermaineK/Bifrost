"""
GPT v94 — Calculation 1c: 2D Sweep over (α, s) at fixed β
==========================================================
Previous Calc 1b finding: CoV(α; β, s=0.03) is monotonically decreasing
for all β tested — no interior minimum. The GPT prediction α*≈1.17 assumed
a torsion zero at δ→0 that does not exist under the correct τ formula.

This script asks: does the picture change at larger s (e.g. s≈0.95)?

Task:
  1. Fixed β = 1.17 (GPT prediction centre)
  2. 2D grid over (α, s): α ∈ [0.90, 1.30], s ∈ [0.05, 2.0]
  3. Compute CoV(α, s) on the grid
  4. Find (α*, s*) = argmin CoV
  5. Also check self-consistency: does α*(s) = β = 1.17 for any s?
  6. Plot: heatmap of CoV + CoV(α) slices at several s values
  7. JSON summary

Spiral: r(θ) = (θ^α cosθ, θ^α sinθ, s·θ^β), θ ∈ [4π, 20π]
R(θ) = (α/θ) · κ(θ)/τ(θ),  CoV = std(R)/mean(R)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import json
import warnings
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = Path("results/thor_gka_alpha_2d_sweep")
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CFG = {
    "theta_min":  4 * np.pi,
    "theta_max": 20 * np.pi,
    "n_theta":   2000,

    # Fixed β for the main 2D sweep
    "beta_fixed": 1.17,

    # α grid
    "alpha_lo":  0.90,
    "alpha_hi":  1.30,
    "n_alpha":   81,     # 81 points → step ≈ 0.005

    # s grid — centred on 0.95, spanning [0.05, 2.0]
    "s_lo":   0.05,
    "s_hi":   2.00,
    "n_s":    40,

    # Minimum δ = β - α for numerical stability
    "delta_min": 0.002,

    # Additional β values to check self-consistency
    "beta_values_sc": [1.10, 1.14, 1.16, 1.17, 1.18, 1.19, 1.22, 1.25],

    # s slices to plot CoV(α) curves
    "s_slices": [0.03, 0.10, 0.30, 0.60, 0.95, 1.20, 1.50, 1.80],
}

np.random.seed(42)

theta = np.linspace(CFG["theta_min"], CFG["theta_max"], CFG["n_theta"])


# ─────────────────────────────────────────────
# EXACT FRENET-SERRET FORMULAS
# (identical to thor_gka_alpha_selfconsistent.py)
# ─────────────────────────────────────────────

def compute_kappa_tau(theta, alpha, beta, s):
    """
    Exact κ and τ for r(θ) = (θ^α cosθ, θ^α sinθ, s·θ^β).
    Closed-form derivatives — no finite differences.
    """
    a, b = alpha, beta
    cos, sin = np.cos(theta), np.sin(theta)

    ta  = theta ** a
    ta1 = a * theta ** (a - 1)
    ta2 = a * (a - 1) * theta ** (a - 2)
    ta3 = a * (a - 1) * (a - 2) * theta ** (a - 3)

    tb1 = s * b * theta ** (b - 1)
    tb2 = s * b * (b - 1) * theta ** (b - 2)
    tb3 = s * b * (b - 1) * (b - 2) * theta ** (b - 3)

    r1 = np.column_stack([ta1*cos - ta*sin,
                          ta1*sin + ta*cos,
                          tb1])
    r2 = np.column_stack([ta2*cos - 2*ta1*sin - ta*cos,
                          ta2*sin + 2*ta1*cos - ta*sin,
                          tb2])
    r3 = np.column_stack([ta3*cos - 3*ta2*sin - 3*ta1*cos + ta*sin,
                          ta3*sin + 3*ta2*cos - 3*ta1*sin - ta*cos,
                          tb3])

    cross      = np.cross(r1, r2)
    cross_norm = np.linalg.norm(cross, axis=1)
    r1_norm    = np.linalg.norm(r1,    axis=1)

    safe  = (cross_norm > 1e-14) & (r1_norm > 1e-14)
    kappa = np.full(len(theta), np.nan)
    tau   = np.full(len(theta), np.nan)

    kappa[safe] = cross_norm[safe] / r1_norm[safe] ** 3
    dot          = np.sum(cross * r3, axis=1)
    tau[safe]   = dot[safe] / cross_norm[safe] ** 2

    return kappa, tau


def compute_CoV(alpha, beta, s, theta_arr=None):
    """CoV(R) = std(R)/mean(R). Returns inf for degenerate cases."""
    if theta_arr is None:
        theta_arr = theta

    delta = beta - alpha
    if delta <= CFG["delta_min"] or alpha <= 0.10:
        return np.inf

    kappa, tau = compute_kappa_tau(theta_arr, alpha, beta, s)
    safe = np.abs(tau) > 1e-12
    R    = np.full(len(theta_arr), np.nan)
    R[safe] = (alpha / theta_arr[safe]) * (kappa[safe] / tau[safe])

    valid = R[np.isfinite(R) & (R > 0)]
    if len(valid) < 50:
        return np.inf

    mu = np.mean(valid)
    if mu < 1e-15:
        return np.inf

    return float(np.std(valid) / mu)


# ─────────────────────────────────────────────
# 2D GRID SWEEP
# ─────────────────────────────────────────────

print("=" * 60)
print("2D sweep: alpha x s at beta = {:.3f}".format(CFG["beta_fixed"]))
print("=" * 60)

beta = CFG["beta_fixed"]
alphas = np.linspace(CFG["alpha_lo"], CFG["alpha_hi"], CFG["n_alpha"])
s_vals = np.linspace(CFG["s_lo"],    CFG["s_hi"],    CFG["n_s"])

CoV_grid = np.full((len(s_vals), len(alphas)), np.nan)

for i, s in enumerate(tqdm(s_vals, desc="s-sweep")):
    for j, a in enumerate(alphas):
        CoV_grid[i, j] = compute_CoV(a, beta, s)

# Cap for display purposes (keep finite)
CoV_finite = CoV_grid[np.isfinite(CoV_grid)]
CoV_plot   = np.where(np.isfinite(CoV_grid), CoV_grid, np.nan)

# Global minimum
flat_idx = np.nanargmin(CoV_plot)
i_min, j_min = np.unravel_index(flat_idx, CoV_plot.shape)
alpha_star_global = float(alphas[j_min])
s_star_global     = float(s_vals[i_min])
CoV_min_global    = float(CoV_plot[i_min, j_min])

print(f"\nGlobal minimum:")
print(f"  alpha* = {alpha_star_global:.4f}")
print(f"  s*     = {s_star_global:.4f}")
print(f"  CoV*   = {CoV_min_global:.6f}")
print(f"  beta   = {beta:.4f}  (alpha*=beta? {abs(alpha_star_global - beta) < 0.01})")

# α*(s): minimum of CoV over α for each s
alpha_star_of_s = []
CoV_min_of_s    = []
for i, s in enumerate(s_vals):
    row = CoV_plot[i, :]
    if np.all(np.isnan(row)):
        alpha_star_of_s.append(np.nan)
        CoV_min_of_s.append(np.nan)
        continue
    j_best = np.nanargmin(row)
    alpha_star_of_s.append(float(alphas[j_best]))
    CoV_min_of_s.append(float(row[j_best]))

alpha_star_of_s = np.array(alpha_star_of_s)
CoV_min_of_s    = np.array(CoV_min_of_s)

# Find s values where α*(s) is interior (not at grid boundary)
alpha_lo_bound = alphas[1]
alpha_hi_bound = alphas[-2]
interior_mask  = (alpha_star_of_s > alpha_lo_bound) & (alpha_star_of_s < alpha_hi_bound)

print(f"\nS values with interior alpha* minimum: {np.sum(interior_mask)} / {len(s_vals)}")
if np.any(interior_mask):
    for idx in np.where(interior_mask)[0]:
        print(f"  s={s_vals[idx]:.3f}: alpha*={alpha_star_of_s[idx]:.4f}, CoV={CoV_min_of_s[idx]:.6f}")

# Self-consistency: where does alpha*(s) ~ beta?
sc_tolerance  = 0.015  # within 1.5% of beta
sc_mask       = np.abs(alpha_star_of_s - beta) < sc_tolerance
sc_s_values   = s_vals[sc_mask & interior_mask]
sc_alpha_vals = alpha_star_of_s[sc_mask & interior_mask]

print(f"\nSelf-consistency (alpha*~beta={beta:.3f}) at interior minima:")
if len(sc_s_values) > 0:
    for sv, av in zip(sc_s_values, sc_alpha_vals):
        print(f"  s={sv:.3f}: alpha*={av:.4f}")
else:
    print("  None found (no interior minimum satisfies self-consistency)")

# ─────────────────────────────────────────────
# MULTI-β CHECK: α*(s) for several β values
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("Multi-beta self-consistency check (interior minima only)")
print("=" * 60)

sc_results = {}
for b_test in CFG["beta_values_sc"]:
    CoV_slice = np.full((len(s_vals), len(alphas)), np.nan)
    alphas_b  = np.linspace(CFG["alpha_lo"], min(CFG["alpha_hi"], b_test - CFG["delta_min"]), CFG["n_alpha"])
    for i, s in enumerate(s_vals):
        for j, a in enumerate(alphas_b):
            CoV_slice[i, j] = compute_CoV(a, b_test, s)

    astar_b = []
    for i in range(len(s_vals)):
        row = CoV_slice[i, :]
        if np.all(np.isnan(row)):
            astar_b.append(np.nan)
            continue
        j_b = np.nanargmin(row)
        astar_b.append(float(alphas_b[j_b]) if np.isfinite(row[j_b]) else np.nan)
    astar_b = np.array(astar_b)

    # interior = not stuck at alpha lower bound; upper bound is effectively
    # beta-delta_min (by compute_CoV guard), so any alpha* > alpha_lo+step is interior
    lo_b = CFG["alpha_lo"] + (CFG["alpha_hi"] - CFG["alpha_lo"]) / CFG["n_alpha"]
    int_b = np.array(astar_b) > lo_b
    sc_b  = int_b & (np.abs(astar_b - b_test) < sc_tolerance)

    n_interior = int(np.sum(int_b))
    n_sc       = int(np.sum(sc_b))
    sc_results[b_test] = {
        "n_interior_minima": n_interior,
        "n_self_consistent": n_sc,
        "sc_s_values": s_vals[sc_b].tolist(),
        "sc_alpha_stars": astar_b[sc_b].tolist(),
    }
    print(f"  beta={b_test:.3f}: interior minima={n_interior}, SC hits={n_sc}"
          + (f", s={s_vals[sc_b].tolist()}" if n_sc > 0 else ""))


# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────

# ── Fig 1: Heatmap of CoV(α, s) ──────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(10, 7))

# Clip upper tail for contrast
vmax = np.nanpercentile(CoV_plot, 95)
vmin = np.nanmin(CoV_plot)
im   = ax1.pcolormesh(alphas, s_vals, CoV_plot,
                      cmap="viridis_r",
                      norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
                      shading="auto")
plt.colorbar(im, ax=ax1, label="CoV(R) [clipped at 95th pct]")

# Mark global minimum
ax1.scatter([alpha_star_global], [s_star_global],
            color="red", s=120, zorder=5, label=f"Global min α*={alpha_star_global:.3f}, s*={s_star_global:.3f}")

# Mark β = 1.17 vertical line (self-consistency target)
ax1.axvline(beta, color="white", ls="--", lw=1.5, label=f"α = β = {beta:.2f}")

# Plot α*(s) path
valid_idx = np.isfinite(alpha_star_of_s)
ax1.plot(alpha_star_of_s[valid_idx], s_vals[valid_idx],
         "w-", lw=2, label="α*(s) trajectory")

# Mark s = 0.95
ax1.axhline(0.95, color="cyan", ls=":", lw=1.5, label="s = 0.95 (target)")

ax1.set_xlabel("α", fontsize=13)
ax1.set_ylabel("s  (axial scale)", fontsize=13)
ax1.set_title(f"CoV(R) landscape — fixed β = {beta:.3f}", fontsize=14)
ax1.legend(fontsize=9, loc="upper right")

fig1.tight_layout()
fig1.savefig(OUT / "fig1_CoV_heatmap.pdf", dpi=150)
fig1.savefig(OUT / "fig1_CoV_heatmap.png", dpi=150)
plt.close(fig1)
print("\nSaved fig1_CoV_heatmap")

# ── Fig 2: CoV(α) slices at several s values ─────────────────────────────────
fig2, axes2 = plt.subplots(2, 4, figsize=(16, 7), sharey=False)
axes2 = axes2.flatten()

for k, s_slice in enumerate(CFG["s_slices"]):
    ax = axes2[k]
    # Compute CoV(α) for this s
    cov_line = np.array([compute_CoV(a, beta, s_slice) for a in alphas])

    # Find minimum
    finite_mask = np.isfinite(cov_line)
    if np.any(finite_mask):
        j_min_k = np.nanargmin(cov_line)
        a_min_k  = alphas[j_min_k]
        c_min_k  = cov_line[j_min_k]
        is_interior = (j_min_k > 2) and (j_min_k < len(alphas) - 3)
    else:
        a_min_k = np.nan
        c_min_k = np.nan
        is_interior = False

    ax.plot(alphas[finite_mask], cov_line[finite_mask], "b-", lw=1.5)
    ax.axvline(beta, color="gray", ls="--", lw=1, label=f"β={beta:.2f}")

    if not np.isnan(a_min_k):
        marker_color = "red" if is_interior else "orange"
        ax.axvline(a_min_k, color=marker_color, ls="-", lw=1.5,
                   label=f"α*={a_min_k:.3f} ({'int' if is_interior else 'bdy'})")

    ax.set_title(f"s = {s_slice:.2f}", fontsize=11)
    ax.set_xlabel("α", fontsize=10)
    ax.set_ylabel("CoV(R)", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)

fig2.suptitle(f"CoV(α) slices at fixed β = {beta:.3f}", fontsize=14)
fig2.tight_layout()
fig2.savefig(OUT / "fig2_CoV_slices.pdf", dpi=150)
fig2.savefig(OUT / "fig2_CoV_slices.png", dpi=150)
plt.close(fig2)
print("Saved fig2_CoV_slices")

# ── Fig 3: α*(s) trajectory + CoV*(s) ────────────────────────────────────────
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 5))

valid = np.isfinite(alpha_star_of_s)
ax3a.plot(s_vals[valid], alpha_star_of_s[valid], "b-o", ms=4, lw=1.5)
ax3a.axhline(beta, color="red",  ls="--", lw=1.5, label=f"β={beta:.3f} (SC target)")
ax3a.axhline(CFG["alpha_lo"], color="gray", ls=":", lw=1, label="α lower bound")
ax3a.axvline(0.95, color="green", ls=":", lw=1.5, label="s=0.95")
ax3a.set_xlabel("s", fontsize=12)
ax3a.set_ylabel("α*(s)  [argmin CoV]", fontsize=12)
ax3a.set_title("Optimal α as function of s", fontsize=13)
ax3a.legend(fontsize=9)
ax3a.grid(True, alpha=0.3)

valid2 = valid & np.isfinite(CoV_min_of_s)
ax3b.plot(s_vals[valid2], CoV_min_of_s[valid2], "b-o", ms=4, lw=1.5)
ax3b.axvline(0.95, color="green", ls=":", lw=1.5, label="s=0.95")
ax3b.set_xlabel("s", fontsize=12)
ax3b.set_ylabel("CoV*(s)  [minimum CoV]", fontsize=12)
ax3b.set_title("Minimum achievable CoV vs s", fontsize=13)
ax3b.legend(fontsize=9)
ax3b.grid(True, alpha=0.3)

fig3.suptitle(f"α*(s) and CoV*(s) — β = {beta:.3f}", fontsize=14)
fig3.tight_layout()
fig3.savefig(OUT / "fig3_alpha_star_of_s.pdf", dpi=150)
fig3.savefig(OUT / "fig3_alpha_star_of_s.png", dpi=150)
plt.close(fig3)
print("Saved fig3_alpha_star_of_s")

# ─────────────────────────────────────────────
# JSON SUMMARY
# ─────────────────────────────────────────────

# Value at s=0.95, β=1.17
s_095_idx = int(np.argmin(np.abs(s_vals - 0.95)))
s_095     = float(s_vals[s_095_idx])
CoV_095   = float(CoV_plot[s_095_idx, :][np.nanargmin(CoV_plot[s_095_idx, :])])
astar_095 = float(alpha_star_of_s[s_095_idx])
_j095 = int(np.nanargmin(CoV_plot[s_095_idx, :]))
is_interior_095 = bool(_j095 > 2 and _j095 < len(alphas) - 3)

summary = {
    "script":  "thor_gka_alpha_2d_sweep.py",
    "beta_fixed": beta,
    "grid": {
        "alpha_range": [CFG["alpha_lo"], CFG["alpha_hi"]],
        "n_alpha": CFG["n_alpha"],
        "s_range": [CFG["s_lo"], CFG["s_hi"]],
        "n_s": CFG["n_s"],
        "theta_window": [CFG["theta_min"] / np.pi, CFG["theta_max"] / np.pi],
        "n_theta": CFG["n_theta"],
    },
    "global_minimum": {
        "alpha_star": alpha_star_global,
        "s_star": s_star_global,
        "CoV_min": CoV_min_global,
        "satisfies_selfconsistency_alpha_eq_beta": bool(abs(alpha_star_global - beta) < 0.02),
    },
    "at_s_095": {
        "s_actual": s_095,
        "alpha_star": astar_095,
        "CoV_min": CoV_095,
        "is_interior_minimum": is_interior_095,
        "alpha_star_near_beta": bool(abs(astar_095 - beta) < 0.015),
        "note": (
            "interior minimum found - self-consistency candidate"
            if is_interior_095 and abs(astar_095 - beta) < 0.015
            else (
                "interior minimum found but alpha*!=beta"
                if is_interior_095
                else "boundary minimum - no interior minimum at s=0.95"
            )
        ),
    },
    "n_s_with_interior_minimum": int(np.sum(interior_mask)),
    "interior_minimum_s_range": (
        [float(s_vals[interior_mask].min()), float(s_vals[interior_mask].max())]
        if np.any(interior_mask) else None
    ),
    "self_consistency_at_beta_117": {
        "n_s_values_satisfying": len(sc_s_values),
        "s_values": sc_s_values.tolist(),
        "alpha_stars": sc_alpha_vals.tolist(),
    },
    "multi_beta_sc_check": {
        str(b): v for b, v in sc_results.items()
    },
    "diagnosis": (
        "CoV landscape CHANGED at large s: interior minimum exists"
        if np.any(interior_mask)
        else "CoV still monotone in alpha at ALL s values - boundary minimum only"
    ),
}

with open(OUT / "alpha_2d_sweep_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nSaved alpha_2d_sweep_summary.json")
print("\n" + "=" * 60)
print("DIAGNOSIS:", summary["diagnosis"])
print(f"At s=0.95: alpha*={astar_095:.4f}, interior={is_interior_095}, alpha*~beta={abs(astar_095-beta)<0.015}")
print("=" * 60)
