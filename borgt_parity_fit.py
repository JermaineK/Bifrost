import numpy as np
import json
import os
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_SOURCE = os.path.join(
    BASE,
    "Geometric_Kernel_Algorithm", "results",
    "weather_real_minipilot_v2", "borgt_parity_discrimination.json"
)
OUT_DIR = os.path.join(BASE, "results", "thor_gka_borgt_fit")
os.makedirs(OUT_DIR, exist_ok=True)

with open(DATA_SOURCE, encoding="utf-8") as f:
    d = json.load(f)

sub = d["sub_fits"]["eta_discrimination"]
t = np.array(sub["lead_h_values"], dtype=float)
y = np.array(sub["metric_values"], dtype=float)
n = len(t)

print("Data source:", DATA_SOURCE)
print("N points:", n)
print("Lead times (h):", t.tolist())
print("Discrimination margins:", [round(v, 6) for v in y.tolist()])

low_n_flag = n < 6

# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------

def linear_model(t_arr, a, b):
    return a + b * t_arr


def broken_linear_pred(t_arr, a, b1, t_break, b2):
    return np.where(
        t_arr < t_break,
        a + b1 * t_arr,
        a + b1 * t_break + b2 * (t_arr - t_break)
    )


# -----------------------------------------------------------------------
# OLS helpers
# -----------------------------------------------------------------------

def fit_linear_ols(t_arr, y_arr):
    """Return (a, b, rss) for y = a + b*t."""
    X = np.column_stack([np.ones_like(t_arr), t_arr])
    coeffs, res, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    pred = X @ coeffs
    rss = float(np.sum((y_arr - pred) ** 2))
    return float(coeffs[0]), float(coeffs[1]), rss


def fit_broken_linear_at_break(t_arr, y_arr, t_break):
    """Fit broken-linear with fixed t_break; return (a, b1, b2, rss)."""
    seg1 = (t_arr < t_break).astype(float)
    seg2 = np.where(t_arr < t_break, t_arr, t_break)
    seg3 = np.maximum(t_arr - t_break, 0.0)
    X = np.column_stack([np.ones_like(t_arr), seg2, seg3])
    coeffs, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    pred = X @ coeffs
    rss = float(np.sum((y_arr - pred) ** 2))
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), rss


def bic_score(rss, k, n_pts):
    """BIC = n*ln(RSS/n) + k*ln(n)"""
    if rss <= 0:
        rss = 1e-15
    return n_pts * np.log(rss / n_pts) + k * np.log(n_pts)


# -----------------------------------------------------------------------
# Fit linear
# -----------------------------------------------------------------------
a_lin, b_lin, rss_lin = fit_linear_ols(t, y)
bic_lin = bic_score(rss_lin, k=2, n_pts=n)
print(f"\n--- Linear fit ---")
print(f"  a={a_lin:.6f}  b={b_lin:.8f}  RSS={rss_lin:.6f}  BIC={bic_lin:.4f}")

# -----------------------------------------------------------------------
# Fit broken-linear: grid search over middle 60% of lead range
# -----------------------------------------------------------------------
t_min, t_max = t.min(), t.max()
t_span = t_max - t_min
t_break_lo = t_min + 0.20 * t_span
t_break_hi = t_max - 0.20 * t_span

# Fine grid
break_candidates = np.linspace(t_break_lo, t_break_hi, 500)
best_rss_brk = np.inf
best_tb = None
best_a_brk = best_b1_brk = best_b2_brk = None

for tb in break_candidates:
    a_, b1_, b2_, rss_ = fit_broken_linear_at_break(t, y, tb)
    if rss_ < best_rss_brk:
        best_rss_brk = rss_
        best_tb = tb
        best_a_brk = a_
        best_b1_brk = b1_
        best_b2_brk = b2_

bic_brk = bic_score(best_rss_brk, k=4, n_pts=n)
delta_bic = bic_brk - bic_lin   # positive => linear preferred

print(f"\n--- Broken-linear fit ---")
print(f"  a={best_a_brk:.6f}  b1={best_b1_brk:.8f}  b2={best_b2_brk:.8f}")
print(f"  t_break={best_tb:.2f}h  RSS={best_rss_brk:.6f}  BIC={bic_brk:.4f}")
print(f"\ndelta_BIC (broken - linear) = {delta_bic:.4f}")
if delta_bic < -2:
    preferred = "broken_linear"
    print("  => broken-linear preferred (delta_BIC < -2)")
elif delta_bic > 2:
    preferred = "linear"
    print("  => linear preferred (delta_BIC > +2)")
else:
    preferred = "inconclusive"
    print("  => inconclusive (|delta_BIC| < 2)")

# -----------------------------------------------------------------------
# Bootstrap: 5000 resamples
# -----------------------------------------------------------------------
N_BOOT = 5000
rng = np.random.default_rng(42)
boot_tb = []
boot_delta_bic = []

pairs = np.stack([t, y], axis=1)  # shape (n, 2)

for _ in range(N_BOOT):
    idx = rng.integers(0, n, size=n)
    t_b = pairs[idx, 0]
    y_b = pairs[idx, 1]

    # Linear
    try:
        _, _, rss_l = fit_linear_ols(t_b, y_b)
        bic_l = bic_score(rss_l, k=2, n_pts=n)
    except Exception:
        continue

    # Broken-linear
    best_r = np.inf
    best_t = t_break_lo
    for tb in break_candidates:
        _, _, _, r_ = fit_broken_linear_at_break(t_b, y_b, tb)
        if r_ < best_r:
            best_r = r_
            best_t = tb

    bic_k = bic_score(best_r, k=4, n_pts=n)
    boot_tb.append(best_t)
    boot_delta_bic.append(bic_k - bic_l)

boot_tb = np.array(boot_tb)
tb_ci_lo = float(np.percentile(boot_tb, 2.5))
tb_ci_hi = float(np.percentile(boot_tb, 97.5))
tb_mean = float(np.mean(boot_tb))

print(f"\n--- Bootstrap (N={N_BOOT}) ---")
print(f"  t_break point estimate: {best_tb:.2f}h")
print(f"  t_break 95% CI: [{tb_ci_lo:.1f}h, {tb_ci_hi:.1f}h]  (mean {tb_mean:.1f}h)")

# Does CI overlap [60, 96]h?
ci_overlaps_window = not (tb_ci_hi < 60 or tb_ci_lo > 96)
print(f"  CI overlaps [60, 96]h window: {ci_overlaps_window}")

# -----------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("BORGT Broken-Linear Fit: GKA eta-discrimination vs Lead Time", fontsize=13)

ax = axes[0]
t_fine = np.linspace(t.min(), t.max(), 400)
y_lin_fit = linear_model(t_fine, a_lin, b_lin)
y_brk_fit = broken_linear_pred(t_fine, best_a_brk, best_b1_brk, best_tb, best_b2_brk)

ax.scatter(t, y, color='steelblue', zorder=5, s=60, label='Data (n=%d)' % n)
ax.plot(t_fine, y_lin_fit, 'k--', lw=1.5, label='Linear (BIC=%.2f)' % bic_lin)
ax.plot(t_fine, y_brk_fit, 'r-', lw=2, label='Broken-linear (BIC=%.2f)' % bic_brk)
ax.axvline(best_tb, color='red', ls=':', alpha=0.6, label='t_break=%.0fh' % best_tb)
ax.axvspan(60, 96, alpha=0.12, color='green', label='[60,96]h window')
ax.set_xlabel("Lead time (h)")
ax.set_ylabel("eta-discrimination margin")
ax.set_title("Fits  |  dBIC=%.3f  =>  %s" % (delta_bic, preferred))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.hist(boot_tb, bins=40, color='coral', edgecolor='white', alpha=0.8)
ax2.axvline(best_tb, color='red', lw=2, label='Point est=%.0fh' % best_tb)
ax2.axvline(tb_ci_lo, color='darkred', ls='--', lw=1.5, label='95%% CI lo=%.0fh' % tb_ci_lo)
ax2.axvline(tb_ci_hi, color='darkred', ls='--', lw=1.5, label='95%% CI hi=%.0fh' % tb_ci_hi)
ax2.axvspan(60, 96, alpha=0.15, color='green', label='[60,96]h window')
ax2.set_xlabel("Bootstrap t_break (h)")
ax2.set_ylabel("Count")
ax2.set_title("Bootstrap t_break distribution (N=%d)" % N_BOOT)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "borgt_broken_linear_fit.png")
plt.savefig(fig_path, dpi=150)
plt.close()
print(f"\nFigure saved: {fig_path}")

# -----------------------------------------------------------------------
# Output JSON
# -----------------------------------------------------------------------
out = {
    "data_source": DATA_SOURCE,
    "n_points": n,
    "low_n_flag": low_n_flag,
    "lead_h_values": t.tolist(),
    "metric_values": y.tolist(),
    "linear_fit": {
        "a": a_lin,
        "b": b_lin,
        "rss": rss_lin,
        "bic": bic_lin,
        "k": 2
    },
    "broken_linear_fit": {
        "a": best_a_brk,
        "b1": best_b1_brk,
        "b2": best_b2_brk,
        "t_break_h": best_tb,
        "rss": best_rss_brk,
        "bic": bic_brk,
        "k": 4,
        "t_break_search_range": [t_break_lo, t_break_hi]
    },
    "delta_bic": delta_bic,
    "preferred_model": preferred,
    "bootstrap": {
        "n_resamples": N_BOOT,
        "t_break_point_est_h": best_tb,
        "t_break_ci_lo_h": tb_ci_lo,
        "t_break_ci_hi_h": tb_ci_hi,
        "t_break_mean_h": tb_mean,
        "ci_overlaps_60_96h_window": ci_overlaps_window
    }
}

json_path = os.path.join(OUT_DIR, "borgt_broken_linear_fit.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"JSON saved: {json_path}")

print("\n=== SUMMARY ===")
print(f"  Data source: weather_real_minipilot_v2 / eta_discrimination sub-fit")
print(f"  N points: {n}  {'(LOW_N flagged)' if low_n_flag else ''}")
print(f"  delta_BIC (broken - linear): {delta_bic:.4f}")
print(f"  t_break point estimate: {best_tb:.1f}h")
print(f"  t_break 95%% CI: [{tb_ci_lo:.1f}h, {tb_ci_hi:.1f}h]")
print(f"  CI overlaps [60-96]h: {ci_overlaps_window}")
print(f"  Preferred model: {preferred}")
