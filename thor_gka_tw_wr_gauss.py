"""
Bifrost/GPT v94 - Calc 1f final: Gauss writhe sweep for Archimedean helix
==========================================================================
alpha=beta=1: r(theta) = (theta*cos(theta), theta*sin(theta), s*theta)

Exact torsion:
  tau(theta, s) = s*(6+theta^2) / [ s^2*(4+theta^2) + (2+theta^2)^2 ]

Arc-length element:
  ds = |r'(theta)| dtheta = sqrt(1 + theta^2 + s^2) dtheta

Twist (total over integration range):
  Tw(s) = (1/2*pi) * integral_{4*pi}^{20*pi} tau(theta,s) * |r'(theta,s)| dtheta

Writhe (Gauss double integral, open-curve convention):
  Wr(s) = (1/4*pi) * int int [r'(t1) x r'(t2)] . [r(t1)-r(t2)] / |r(t1)-r(t2)|^3 dt1 dt2

Diagonal singularity handled by zeroing the strip |i-j| <= skip_diag.
"""

import numpy as np
from scipy.integrate import trapezoid
import json
import os
import sys

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = "C:/GKA/results/thor_gka_writhe_twist"
os.makedirs(OUT_DIR, exist_ok=True)

# ── constants ─────────────────────────────────────────────────────────────────
PI_OVER_E  = np.pi / np.e            # 1.155727
E_OVER_PI  = np.e  / np.pi           # 0.865256
PLASTIC    = 1.3247179572            # real root of x^3 = x+1
S_PLASTIC  = np.sqrt(PLASTIC**2 - 1) # 0.868837  (Lk=1 root for unit helix)
GOLDEN     = (1 + np.sqrt(5)) / 2    # 1.618034
INV_GOLDEN = 1.0 / GOLDEN            # 0.618034

print("Reference constants:")
print(f"  e/pi      = {E_OVER_PI:.8f}")
print(f"  pi/e      = {PI_OVER_E:.8f}")
print(f"  plastic s = {S_PLASTIC:.8f}  [Lk=1 for unit helix, root of x^3=x+1]")
print(f"  1.0       = 1.00000000")
print(f"  1/golden  = {INV_GOLDEN:.8f}")


# ── geometry ──────────────────────────────────────────────────────────────────

def make_curve(theta, s):
    """Returns r (n,3) and r' (n,3) for the Archimedean helix."""
    r  = np.column_stack([
        theta * np.cos(theta),
        theta * np.sin(theta),
        s * theta
    ])
    # r'(theta) = d/dtheta (theta*cos(theta), theta*sin(theta), s*theta)
    rd = np.column_stack([
        np.cos(theta) - theta * np.sin(theta),
        np.sin(theta) + theta * np.cos(theta),
        np.full(len(theta), s)
    ])
    return r, rd

def arc_speed(theta, s):
    """ds/dtheta = |r'(theta)| = sqrt(1 + theta^2 + s^2)."""
    return np.sqrt(1.0 + theta**2 + s**2)

def torsion(theta, s):
    """Exact torsion for alpha=beta=1 Archimedean helix."""
    num = s * (6.0 + theta**2)
    den = s**2 * (4.0 + theta**2) + (2.0 + theta**2)**2
    return num / den


# ── Twist ─────────────────────────────────────────────────────────────────────

def compute_Tw(theta, s):
    """
    Tw = (1/2pi) * integral tau * |r'| dtheta
    (arc-length weighted torsion integral)
    """
    integrand = torsion(theta, s) * arc_speed(theta, s)
    return trapezoid(integrand, theta) / (2.0 * np.pi)


# ── Gauss writhe ──────────────────────────────────────────────────────────────

def compute_Wr_gauss(theta, s, skip_diag=3):
    """
    Wr = (1/4pi) int int [r'(t1) x r'(t2)] . [r(t1)-r(t2)] / |r(t1)-r(t2)|^3 dt1 dt2

    Diagonal singularity: zero out |i-j| <= skip_diag rows/cols.
    Uses the vectorized trapezoidal rule.
    """
    n = len(theta)
    r, rd = make_curve(theta, s)

    # diff[i,j] = r[i] - r[j],  shape (n, n, 3)
    diff = r[:, np.newaxis, :] - r[np.newaxis, :, :]   # (n,n,3)

    # |diff|^2 and |diff|^3
    dist2 = np.einsum('ijk,ijk->ij', diff, diff)        # (n,n)

    # Mask near-diagonal to avoid singularity
    idx = np.arange(n)
    near_diag = np.abs(idx[:, None] - idx[None, :]) <= skip_diag
    dist2[near_diag] = 1.0   # will be zeroed in numerator too

    dist3 = dist2 ** 1.5

    # cross product rd[i] x rd[j],  shape (n, n, 3)
    cross = np.cross(rd[:, np.newaxis, :],
                     rd[np.newaxis, :, :])              # (n,n,3)

    # scalar triple product: (rd[i] x rd[j]) . (r[i]-r[j])
    dot = np.einsum('ijk,ijk->ij', cross, diff)         # (n,n)
    dot[near_diag] = 0.0

    integrand_2d = dot / dist3                          # (n,n)

    # Double trapezoidal rule
    wr = trapezoid(trapezoid(integrand_2d, theta, axis=1), theta) / (4.0 * np.pi)
    return wr


# ── main sweep ────────────────────────────────────────────────────────────────
print()
print("=== Main sweep: Tw and Wr_gauss vs s ===")
print("Integration range: theta in [4*pi, 20*pi]")

THETA_LO = 4.0  * np.pi
THETA_HI = 20.0 * np.pi
N_THETA  = 500          # Gauss is O(N^2); 500 -> 250k points, fast vectorized
N_SKIP   = 4            # diagonal skip half-width

theta = np.linspace(THETA_LO, THETA_HI, N_THETA)

# s sweep: 40 values in [0.1, 3.0]
s_values = np.linspace(0.10, 3.00, 40)

Tw_arr = np.zeros(len(s_values))
Wr_arr = np.zeros(len(s_values))

import time
t_start = time.time()

for k, sv in enumerate(s_values):
    Tw_arr[k] = compute_Tw(theta, sv)
    Wr_arr[k] = compute_Wr_gauss(theta, sv, skip_diag=N_SKIP)
    elapsed = time.time() - t_start
    eta = elapsed / (k + 1) * (len(s_values) - k - 1)
    print(f"  s={sv:.4f}: Tw={Tw_arr[k]:.5f}, Wr={Wr_arr[k]:.5f}, "
          f"Tw-Wr={Tw_arr[k]-Wr_arr[k]:.5f}  "
          f"[{elapsed:.1f}s elapsed, ETA {eta:.0f}s]")

print(f"\nTotal time: {time.time()-t_start:.1f}s")

diff_arr = Tw_arr - Wr_arr

# ── find crossing Tw = Wr ─────────────────────────────────────────────────────
print()
print("=== Crossing Tw = Wr ===")

crossings = []
for k in range(len(s_values) - 1):
    d0, d1 = diff_arr[k], diff_arr[k + 1]
    if d0 * d1 <= 0.0:
        # Linear interpolation
        frac = -d0 / (d1 - d0)
        s_cross = s_values[k] + frac * (s_values[k+1] - s_values[k])
        tw_cross = Tw_arr[k] + frac * (Tw_arr[k+1] - Tw_arr[k])
        wr_cross = Wr_arr[k] + frac * (Wr_arr[k+1] - Wr_arr[k])
        crossings.append({
            "s_star":   float(s_cross),
            "Tw_star":  float(tw_cross),
            "Wr_star":  float(wr_cross),
            "s_left":   float(s_values[k]),
            "s_right":  float(s_values[k+1]),
        })
        print(f"  Crossing at s* = {s_cross:.6f}")
        print(f"    Tw = Wr = {tw_cross:.5f}")
        print(f"  Natural constant proximity:")
        for val, lbl in [
            (E_OVER_PI,  "e/pi    "),
            (PI_OVER_E,  "pi/e    "),
            (1.0,        "1.0     "),
            (S_PLASTIC,  "plastic "),
            (INV_GOLDEN, "1/golden"),
        ]:
            dist = abs(s_cross - val)
            pct  = 100.0 * dist / val
            print(f"    |s* - {lbl}| = {dist:.6f}  ({pct:.4f}%)")

if not crossings:
    print("  No crossing found in s in [0.10, 3.00]")
    print(f"  Tw - Wr at s=0.10: {diff_arr[0]:.5f}")
    print(f"  Tw - Wr at s=3.00: {diff_arr[-1]:.5f}")
    print(f"  Sign: both same side ({'+' if diff_arr[0]>0 else '-'})")


# ── values at natural constants ───────────────────────────────────────────────
print()
print("=== Values at natural constants ===")
print(f"{'Label':<14} {'s':>8} {'Tw':>10} {'Wr':>10} {'Tw-Wr':>10} {'Tw/Wr':>8}")
print("-" * 64)

nat_table = []
for val, lbl in [
    (E_OVER_PI,  "e/pi"),
    (S_PLASTIC,  "plastic"),
    (1.0,        "1.0"),
    (PI_OVER_E,  "pi/e"),
    (1.5,        "1.5"),
    (INV_GOLDEN, "1/golden"),
]:
    # Interpolate from sweep
    k = np.argmin(np.abs(s_values - val))
    # Use the nearest value (grid is dense enough)
    tw = float(np.interp(val, s_values, Tw_arr))
    wr = float(np.interp(val, s_values, Wr_arr))
    ratio = tw / wr if abs(wr) > 1e-12 else float('inf')
    print(f"  {lbl:<12}  {val:8.5f}  {tw:10.5f}  {wr:10.5f}  {tw-wr:10.5f}  {ratio:8.4f}")
    nat_table.append({"label": lbl, "s": val, "Tw": tw, "Wr": wr, "diff": tw - wr, "ratio": ratio})


# ── structure of Tw and Wr separately ────────────────────────────────────────
print()
print("=== Structure of Tw and Wr vs s ===")
diff_Tw = np.diff(Tw_arr)
diff_Wr = np.diff(Wr_arr)
print(f"  Tw monotone increasing in s: {bool(np.all(diff_Tw > 0))}")
print(f"  Tw monotone decreasing in s: {bool(np.all(diff_Tw < 0))}")
print(f"  Wr monotone increasing in s: {bool(np.all(diff_Wr > 0))}")
print(f"  Wr monotone decreasing in s: {bool(np.all(diff_Wr < 0))}")
print(f"  Tw range: [{Tw_arr.min():.4f}, {Tw_arr.max():.4f}]")
print(f"  Wr range: [{Wr_arr.min():.4f}, {Wr_arr.max():.4f}]")

# Where does Wr peak (if non-monotone)?
idx_wr_max = np.argmax(Wr_arr)
idx_wr_min = np.argmin(Wr_arr)
print(f"  Wr max at s={s_values[idx_wr_max]:.4f} (Wr={Wr_arr[idx_wr_max]:.4f})")
print(f"  Wr min at s={s_values[idx_wr_min]:.4f} (Wr={Wr_arr[idx_wr_min]:.4f})")


# ── plot ──────────────────────────────────────────────────────────────────────
print()
print("=== Plotting ===")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.subplots_adjust(wspace=0.30)

# ── (a) Tw and Wr vs s ────────────────────────────────────────────────────────
ax = axes[0]
ax.plot(s_values, Tw_arr, 'b-o', lw=2, ms=4, label='Tw (twist)')
ax.plot(s_values, Wr_arr, 'r-o', lw=2, ms=4, label='Wr (Gauss writhe)')

for val, lbl, col in [
    (E_OVER_PI,  'e/pi',    'orange'),
    (S_PLASTIC,  'plastic', 'purple'),
    (PI_OVER_E,  'pi/e',    'cyan'),
    (1.0,        's=1',     'gray'),
]:
    ax.axvline(val, color=col, ls='--', lw=1.2, alpha=0.8, label=f'{lbl}={val:.4f}')

if crossings:
    for c in crossings:
        ax.axvline(c['s_star'], color='black', ls='-', lw=2.5,
                   label=f"s*={c['s_star']:.5f}")
        ax.scatter([c['s_star']], [c['Tw_star']], c='black', s=120, zorder=6)

ax.set_xlabel('s  (helix pitch parameter)')
ax.set_ylabel('Value (integrated over [4pi, 20pi])')
ax.set_title('Tw and Wr_Gauss vs s\nalpha=beta=1 Archimedean helix')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.3)


# ── (b) Tw - Wr vs s ─────────────────────────────────────────────────────────
ax = axes[1]
ax.plot(s_values, diff_arr, 'k-o', lw=2.5, ms=4, label='Tw - Wr')
ax.axhline(0.0, color='gray', ls='--', lw=1.5, label='Tw = Wr')

for val, lbl, col in [
    (E_OVER_PI,  'e/pi',    'orange'),
    (S_PLASTIC,  'plastic', 'purple'),
    (PI_OVER_E,  'pi/e',    'cyan'),
    (1.0,        's=1',     'gray'),
]:
    ax.axvline(val, color=col, ls='--', lw=1.2, alpha=0.8, label=f'{lbl}')

if crossings:
    for c in crossings:
        ax.axvline(c['s_star'], color='red', ls='-', lw=2.5,
                   label=f"s*={c['s_star']:.5f}")
        ax.scatter([c['s_star']], [0.0], c='red', s=150, zorder=6)

ax.set_xlabel('s')
ax.set_ylabel('Tw - Wr')
ax.set_title('Tw - Wr vs s\n(zero = equal partition of Lk)')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)


# ── (c) Tw/Wr vs s ───────────────────────────────────────────────────────────
ax = axes[2]
ratio_arr = Tw_arr / np.where(np.abs(Wr_arr) > 1e-12, Wr_arr, 1e-12)
ax.plot(s_values, ratio_arr, 'g-o', lw=2, ms=4, label='Tw/Wr')
ax.axhline(1.0, color='gray', ls='--', lw=1.5, label='Tw/Wr = 1')
ax.axhline(PLASTIC, color='purple', ls=':', lw=1.5,
           label=f'Plastic P={PLASTIC:.4f}')

for val, lbl, col in [
    (E_OVER_PI,  'e/pi',    'orange'),
    (S_PLASTIC,  'plastic', 'purple'),
    (PI_OVER_E,  'pi/e',    'cyan'),
    (1.0,        's=1',     'gray'),
]:
    ax.axvline(val, color=col, ls='--', lw=1.2, alpha=0.8, label=f'{lbl}')

if crossings:
    for c in crossings:
        ax.axvline(c['s_star'], color='red', ls='-', lw=2.5,
                   label=f"s*={c['s_star']:.5f}")

ax.set_xlabel('s')
ax.set_ylabel('Tw / Wr')
ax.set_title('Tw/Wr vs s\n(1.0 line = equal partition)')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)


# Supertitle
if crossings:
    s_star = crossings[0]['s_star']
    dist_eopi = abs(s_star - E_OVER_PI)
    pct_eopi  = 100.0 * dist_eopi / E_OVER_PI
    supertitle = (
        f"Bifrost/GPT v94 Calc 1f  |  Archimedean helix alpha=beta=1  |  "
        f"theta in [4pi, 20pi]  |  Gauss writhe n={N_THETA}\n"
        f"Tw=Wr at s*={s_star:.5f}   "
        f"[vs e/pi={E_OVER_PI:.5f}: diff={dist_eopi:.5f} ({pct_eopi:.3f}%)]   "
        f"[vs plastic={S_PLASTIC:.5f}: diff={abs(s_star-S_PLASTIC):.5f}]"
    )
else:
    supertitle = (
        f"Bifrost/GPT v94 Calc 1f  |  Archimedean helix alpha=beta=1  |  "
        f"theta in [4pi, 20pi]  |  n={N_THETA}\n"
        f"No Tw=Wr crossing in s=[0.10, 3.00]  |  "
        f"Tw-Wr sign = {'positive' if diff_arr[0]>0 else 'negative'} throughout"
    )
fig.suptitle(supertitle, fontsize=10, fontweight='bold')

plot_path = os.path.join(OUT_DIR, "writhe_twist_vs_s.png")
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Plot saved: {plot_path}")


# ── summary JSON ─────────────────────────────────────────────────────────────
summary = {
    "calc": "1f-gauss",
    "description": "Gauss writhe integral sweep for Archimedean helix (alpha=beta=1)",
    "helix": "r(theta) = (theta*cos(theta), theta*sin(theta), s*theta)",
    "integration": {
        "theta_lo": float(THETA_LO),
        "theta_hi": float(THETA_HI),
        "n_theta":  N_THETA,
        "diagonal_skip": N_SKIP,
    },
    "twist_formula": "Tw = (1/2*pi) * integral tau(theta,s) * |r'(theta,s)| dtheta",
    "writhe_formula": "Wr = (1/4*pi) * double_integral [r'(t1)xr'(t2)].[r(t1)-r(t2)] / |r(t1)-r(t2)|^3 dt1 dt2",
    "s_sweep": {
        "s_min": float(s_values[0]),
        "s_max": float(s_values[-1]),
        "n_s":   len(s_values),
    },
    "raw_data": {
        "s":     [float(v) for v in s_values],
        "Tw":    [float(v) for v in Tw_arr],
        "Wr":    [float(v) for v in Wr_arr],
        "TwmWr": [float(v) for v in diff_arr],
    },
    "crossings_Tw_eq_Wr": crossings,
    "natural_constant_table": nat_table,
    "natural_constants": {
        "e_over_pi":  float(E_OVER_PI),
        "pi_over_e":  float(PI_OVER_E),
        "plastic_s":  float(S_PLASTIC),
        "plastic_P":  float(PLASTIC),
        "inv_golden": float(INV_GOLDEN),
    },
    "structure": {
        "Tw_monotone_increasing": bool(np.all(diff_Tw > 0)),
        "Wr_monotone_increasing": bool(np.all(diff_Wr > 0)),
        "Wr_max_s": float(s_values[idx_wr_max]),
        "Tw_range": [float(Tw_arr.min()), float(Tw_arr.max())],
        "Wr_range": [float(Wr_arr.min()), float(Wr_arr.max())],
    },
}

if crossings:
    s_star = crossings[0]["s_star"]
    summary["key_result"] = {
        "s_star":    float(s_star),
        "Tw_star":   float(crossings[0]["Tw_star"]),
        "Wr_star":   float(crossings[0]["Wr_star"]),
        "vs_e_over_pi": {
            "e_over_pi": float(E_OVER_PI),
            "abs_diff":  float(abs(s_star - E_OVER_PI)),
            "rel_pct":   float(100.0 * abs(s_star - E_OVER_PI) / E_OVER_PI),
        },
        "vs_plastic": {
            "s_plastic": float(S_PLASTIC),
            "abs_diff":  float(abs(s_star - S_PLASTIC)),
            "rel_pct":   float(100.0 * abs(s_star - S_PLASTIC) / S_PLASTIC),
        },
        "vs_pi_over_e": {
            "pi_over_e": float(PI_OVER_E),
            "abs_diff":  float(abs(s_star - PI_OVER_E)),
        },
    }
else:
    summary["key_result"] = {
        "s_star": None,
        "no_crossing_in_range": True,
        "Tw_minus_Wr_sign_lo": float(diff_arr[0]),
        "Tw_minus_Wr_sign_hi": float(diff_arr[-1]),
    }

json_path = os.path.join(OUT_DIR, "writhe_twist_summary.json")
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print(f"JSON saved:  {json_path}")
print()
print("Done.")
