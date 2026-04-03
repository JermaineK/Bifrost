import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

outdir = "results/thor_gka_persistent_twist_v2"
os.makedirs(outdir, exist_ok=True)

alpha_vals = np.linspace(0.5, 2.0, 80)
beta_vals  = np.linspace(0.5, 2.0, 80)
s = 1.0
n_theta = 800
theta = np.linspace(4 * np.pi, 20 * np.pi, n_theta)
mid_idx = n_theta // 2

# Precompute for fast linear regression
theta_mean = np.mean(theta)
theta_var  = np.var(theta)
theta_centered = theta - theta_mean

def compute_torsion(alpha, beta):
    A    = theta ** alpha
    cosT = np.cos(theta)
    sinT = np.sin(theta)

    ta1 = theta ** (alpha - 1)
    ta2 = theta ** (alpha - 2)
    ta3 = theta ** (alpha - 3)
    tb1 = theta ** (beta  - 1)
    tb2 = theta ** (beta  - 2)
    tb3 = theta ** (beta  - 3)

    # x (f) derivatives
    fp   = alpha * ta1 * cosT - A * sinT
    fpp  = alpha*(alpha-1) * ta2 * cosT  - 2*alpha * ta1 * sinT - A * cosT
    fppp = alpha*(alpha-1)*(alpha-2) * ta3 * cosT \
           - 3*alpha*(alpha-1) * ta2 * sinT \
           - 3*alpha * ta1 * cosT + A * sinT

    # y (g) derivatives
    gp   = alpha * ta1 * sinT + A * cosT
    gpp  = alpha*(alpha-1) * ta2 * sinT  + 2*alpha * ta1 * cosT - A * sinT
    gppp = alpha*(alpha-1)*(alpha-2) * ta3 * sinT \
           + 3*alpha*(alpha-1) * ta2 * cosT \
           - 3*alpha * ta1 * sinT - A * cosT

    # z (h) derivatives
    hp   = s * beta * tb1
    hpp  = s * beta * (beta-1) * tb2
    hppp = s * beta * (beta-1) * (beta-2) * tb3

    # r' x r''
    cx = gp * hpp - hp * gpp
    cy = hp * fpp - fp * hpp
    cz = fp * gpp - gp * fpp

    num   = cx * fppp + cy * gppp + cz * hppp
    denom = cx**2 + cy**2 + cz**2

    with np.errstate(invalid='ignore', divide='ignore'):
        tau = np.where(denom > 1e-280, num / denom, 0.0)
    return tau

# Output grids — index [i_alpha, i_beta]
SS = np.zeros((80, 80))
TM = np.zeros((80, 80))
TC = np.zeros((80, 80))
TD = np.zeros((80, 80))

for i, alpha in enumerate(alpha_vals):
    for j, beta in enumerate(beta_vals):
        tau = compute_torsion(alpha, beta)

        sign_mid = np.sign(tau[mid_idx])
        SS[i, j] = np.mean(np.sign(tau) == sign_mid)

        tm       = np.mean(tau)
        TM[i, j] = tm
        mean_abs = abs(tm)

        if mean_abs > 1e-20:
            slope    = np.dot(theta_centered, tau) / (theta_var * n_theta)
            TC[i, j] = np.std(tau) / mean_abs
            TD[i, j] = slope / mean_abs
        else:
            TC[i, j] = np.nan
            TD[i, j] = np.nan

    if (i + 1) % 10 == 0:
        print(f"row {i+1}/80 done")

print("Grid computation complete.")

# ------------------------------------------------------------------ #
# Reference indices
# ------------------------------------------------------------------ #
ia1 = np.argmin(np.abs(alpha_vals - 1.00))
ias = np.argmin(np.abs(alpha_vals - 1.17))
ib1 = np.argmin(np.abs(beta_vals  - 1.00))
ibs = np.argmin(np.abs(beta_vals  - 1.17))

ss_a1 = SS[ia1, ib1]
ss_as = SS[ias, ibs]
td_a1 = TD[ia1, ib1]
td_as = TD[ias, ibs]

basin_area_fraction = float(np.mean(SS >= 0.95))

# Diagonal (alpha = beta)
diag_ss  = np.array([SS[i, i] for i in range(80)])
diag_cov = np.array([TC[i, i] for i in range(80)])

# Basin boundary on diagonal: first crossing from above
basin_boundary_alpha = None
for i in range(len(diag_ss) - 1):
    if diag_ss[i] >= 0.95 and diag_ss[i+1] < 0.95:
        t = (0.95 - diag_ss[i]) / (diag_ss[i+1] - diag_ss[i])
        basin_boundary_alpha = float(alpha_vals[i] + t * (alpha_vals[i+1] - alpha_vals[i]))
        break

# Deepest basin point: highest sign_stability; among near-ties min |tau_decay|
# (min |tau_decay| = least fading, most persistent twist)
max_ss = float(np.nanmax(SS))
near_max_mask = SS >= (max_ss - 0.005)
TD_abs_cand = np.where(near_max_mask & np.isfinite(TD), np.abs(TD), np.inf)
deep_idx = np.unravel_index(np.argmin(TD_abs_cand), TD_abs_cand.shape)
deepest_alpha = float(alpha_vals[deep_idx[0]])
deepest_beta  = float(beta_vals[deep_idx[1]])

# ------------------------------------------------------------------ #
# Figure 1: 2x2 panel
# ------------------------------------------------------------------ #
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Weak-Form Persistent-Twist Basin  GPT v94 Calc 1g-v2", fontsize=13)

def add_markers(ax):
    ax.plot(1.00, 1.00, 'w*', ms=12, mec='k', zorder=5)
    ax.plot(1.17, 1.17, 'wo', ms=10, mec='k', zorder=5)

# (a) sign_stability
ax = axes[0, 0]
im = ax.pcolormesh(alpha_vals, beta_vals, SS.T, cmap='viridis',
                   vmin=0, vmax=1, shading='auto')
CS = ax.contour(alpha_vals, beta_vals, SS.T, levels=[0.95],
                colors='red', linewidths=1.5)
ax.clabel(CS, fmt='0.95', fontsize=8)
ax.plot([0.5, 2.0], [0.5, 2.0], 'w--', lw=1)
add_markers(ax)
plt.colorbar(im, ax=ax, label='sign_stability')
ax.set_xlabel('alpha'); ax.set_ylabel('beta')
ax.set_title('(a) Sign Stability')

# (b) tau_mean (symlog)
ax = axes[0, 1]
tm_data = TM.T
vmax_tm = np.nanpercentile(np.abs(tm_data[np.isfinite(tm_data)]), 95)
norm_tm = matplotlib.colors.SymLogNorm(linthresh=max(1e-6, vmax_tm*1e-3),
                                        vmin=-vmax_tm, vmax=vmax_tm)
im = ax.pcolormesh(alpha_vals, beta_vals, tm_data, norm=norm_tm,
                   cmap='RdBu_r', shading='auto')
add_markers(ax)
plt.colorbar(im, ax=ax, label='tau_mean (symlog)')
ax.set_xlabel('alpha'); ax.set_ylabel('beta')
ax.set_title('(b) Mean Torsion')

# (c) tau_decay
ax = axes[1, 0]
td_data = TD.T
finite_td = td_data[np.isfinite(td_data)]
vmax_td = np.percentile(np.abs(finite_td), 95) if len(finite_td) else 1.0
im = ax.pcolormesh(alpha_vals, beta_vals, td_data, cmap='RdBu_r',
                   vmin=-vmax_td, vmax=vmax_td, shading='auto')
add_markers(ax)
plt.colorbar(im, ax=ax, label='tau_decay (norm. slope)')
ax.set_xlabel('alpha'); ax.set_ylabel('beta')
ax.set_title('(c) Torsion Decay Rate')

# (d) tau_cov
ax = axes[1, 1]
tc_data = TC.T
finite_tc = tc_data[np.isfinite(tc_data)]
vmax_tc = np.percentile(finite_tc, 95) if len(finite_tc) else 1.0
im = ax.pcolormesh(alpha_vals, beta_vals, tc_data, cmap='plasma',
                   vmin=0, vmax=vmax_tc, shading='auto')
add_markers(ax)
plt.colorbar(im, ax=ax, label='tau_cov (std/|mean|)')
ax.set_xlabel('alpha'); ax.set_ylabel('beta')
ax.set_title('(d) Amplitude Variability (CoV)')

plt.tight_layout()
fig.savefig(os.path.join(outdir, "sign_stability_basin.png"), dpi=150)
plt.close(fig)
print("Figure 1 saved.")

# ------------------------------------------------------------------ #
# Figure 2: diagonal slice
# ------------------------------------------------------------------ #
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(alpha_vals, diag_ss, 'b-', lw=2, label='sign_stability')
ax1.axhline(0.95, color='gray', ls='--', lw=1.5, label='basin threshold (0.95)')
ax1.axvline(1.00, color='k',       ls=':', lw=1.5, label='alpha=1.0')
ax1.axvline(1.17, color='darkred', ls=':', lw=1.5, label='alpha=1.17')
ax1.set_xlabel('alpha (= beta on diagonal)')
ax1.set_ylabel('sign_stability', color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax1.set_ylim(0, 1.05); ax1.set_xlim(0.5, 2.0)
ax1.set_title('Diagonal Slice (beta = alpha): Sign Stability and Amplitude CoV')

ax2 = ax1.twinx()
ax2.plot(alpha_vals, diag_cov, 'r--', lw=2, label='tau_cov')
ax2.set_ylabel('tau_cov (std/|mean|)', color='r')
ax2.tick_params(axis='y', labelcolor='r')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper right')

plt.tight_layout()
fig.savefig(os.path.join(outdir, "basin_diagonal_slice.png"), dpi=150)
plt.close(fig)
print("Figure 2 saved.")

# ------------------------------------------------------------------ #
# JSON summary
# ------------------------------------------------------------------ #
summary = {
    "basin_area_fraction":              basin_area_fraction,
    "sign_stability_at_alpha1":         float(ss_a1),
    "sign_stability_at_alphastar":      float(ss_as),
    "tau_decay_at_alpha1":              float(td_a1) if np.isfinite(td_a1) else None,
    "tau_decay_at_alphastar":           float(td_as) if np.isfinite(td_as) else None,
    "basin_boundary_alpha_on_diagonal": basin_boundary_alpha,
    "deepest_basin_point":              [deepest_alpha, deepest_beta],
}

json_path = os.path.join(outdir, "persistent_twist_summary_v2.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("JSON saved.")

# ------------------------------------------------------------------ #
# Console report
# ------------------------------------------------------------------ #
print("")
print("=== Calc 1g-v2 Results ===")
print(f"sign_stability at alpha=beta=1.00 : {ss_a1:.4f}")
print(f"sign_stability at alpha=beta=1.17 : {ss_as:.4f}")
print(f"tau_decay      at alpha=beta=1.00 : {td_a1:.4f}")
print(f"tau_decay      at alpha=beta=1.17 : {td_as:.4f}")
print(f"basin_area_fraction               : {basin_area_fraction:.4f}")
if basin_boundary_alpha is not None:
    print(f"basin_boundary_alpha (diagonal)   : {basin_boundary_alpha:.4f}")
else:
    print("diagonal entirely within basin (no crossing below 0.95 found)")
print(f"deepest_basin_point               : alpha={deepest_alpha:.4f}, beta={deepest_beta:.4f}")
print(f"  (sign_stability={SS[deep_idx[0], deep_idx[1]]:.4f}, tau_decay={TD[deep_idx[0], deep_idx[1]]:.4f})")
