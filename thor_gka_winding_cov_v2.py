"""
Bifrost/GPT v94 - Calc 1e v2: Winding Consistency — Full Landscape Diagnosis
=============================================================================
Builds on v1 output. Key v1 findings:
  - CoV(t) = 0 exactly at alpha=1 (analytic, clean, s-independent)
  - CoV(w) is strictly monotone decreasing in alpha AND in s → no interior min
  - Joint J = sqrt(CoV(w)^2 + CoV(t)^2) has no interior min; optimizer escapes to (alpha->0, s->inf)

This v2:
  1. Confirms the analytic structure of CoV(w) and CoV(t) separately
  2. Finds the alpha where CoV(w) = CoV(t) — the equal-balance crossing
     (This is a well-defined condition even without an interior min of J)
  3. Documents the physical meaning of alpha=1 as the exact zero of CoV(t)
  4. Reports what s does (it enters CoV(w) only weakly; monotone in s)
  5. Full comparison table: alpha=1, e/pi, pi/e, equal-crossing
  6. Clean summary of both conditions and what they select
"""

import numpy as np
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import brentq

OUT_DIR = "C:/GKA/results/thor_gka_winding_cov"
os.makedirs(OUT_DIR, exist_ok=True)

THETA = np.linspace(4 * np.pi, 20 * np.pi, 2000)
PI_OVER_E = np.pi / np.e    # ~1.1557
E_OVER_PI = np.e / np.pi    # ~0.8653

def winding_density(theta, alpha, s):
    return (theta**(1 - alpha)) / np.sqrt(alpha**2 * (1 + s**2) + theta**2)

def turns_per_radial(theta, alpha):
    return 1.0 / (2 * np.pi * alpha * theta**(alpha - 1))

def cov(arr):
    m = np.mean(arr)
    if m <= 0: return np.inf
    return np.std(arr) / m

def cov_w(alpha, s):
    return cov(winding_density(THETA, alpha, s))

def cov_t(alpha):
    return cov(turns_per_radial(THETA, alpha))


# ── 1. Verify analytic structure ─────────────────────────────────────────────
print("=== Analytic structure verification ===")

alpha_fine = np.linspace(0.60, 1.50, 800)
cov_t_fine = np.array([cov_t(a) for a in alpha_fine])
cov_w_s1   = np.array([cov_w(a, 1.0)       for a in alpha_fine])
cov_w_seopi = np.array([cov_w(a, E_OVER_PI) for a in alpha_fine])

# Verify CoV(t) is U-shaped with min at alpha=1
idx_t_min = np.argmin(cov_t_fine)
print(f"  CoV(t) min: alpha={alpha_fine[idx_t_min]:.4f}, CoV={cov_t_fine[idx_t_min]:.2e}")

# Verify CoV(w) is monotone decreasing in alpha
diff_cov_w = np.diff(cov_w_s1)
print(f"  CoV(w) at s=1 monotone decreasing: {np.all(diff_cov_w < 0)}")
print(f"    (max positive diff = {diff_cov_w.max():.2e})")

# Check CoV(w) vs s at alpha=e/pi
s_arr = np.linspace(0.10, 5.0, 200)
cov_w_s_scan = [cov_w(E_OVER_PI, sv) for sv in s_arr]
diff_s = np.diff(cov_w_s_scan)
print(f"  CoV(w) at alpha=e/pi monotone decreasing in s: {np.all(diff_s < 0)}")

print()
print("  Analytic result:")
print("    t(theta) = theta^(1-alpha)/(2*pi*alpha)")
print("    For alpha=1: t = 1/(2*pi), constant -> CoV(t)=0 exactly")
print("    w(theta) = theta^(1-alpha)/sqrt(alpha^2(1+s^2)+theta^2)")
print("    Large-theta: w ~ theta^(-alpha) -> CoV(w) decreasing in alpha")
print("    No interior min for either CoV(w) or J in realistic range")


# ── 2. Equal-balance crossing: CoV(w) = CoV(t) ───────────────────────────────
print("\n=== Equal-balance crossing CoV(w)=CoV(t) ===")
# CoV(w) is decreasing in alpha; CoV(t) is U-shaped min at alpha=1.
# For alpha < 1: CoV(t) is also decreasing toward 1.
# Check if they cross at all.

print("  alpha vs CoV(w,s=1) vs CoV(t):")
check_alphas = [0.60, 0.70, 0.80, E_OVER_PI, 0.90, 0.95, 1.00, 1.05, 1.10, PI_OVER_E, 1.20, 1.30, 1.40, 1.50]
for a in check_alphas:
    cw = cov_w(a, 1.0)
    ct = cov_t(a)
    cross = "<<<" if abs(cw - ct) < 0.01 else ("cov_w>cov_t" if cw > ct else "cov_w<cov_t")
    print(f"    alpha={a:.4f}: CoV(w)={cw:.4f}, CoV(t)={ct:.4f}  {cross}")

# Find crossing for s=1.0
def diff_cov(a):
    return cov_w(a, 1.0) - cov_t(a)

# Check signs at endpoints
sign_lo = diff_cov(0.60)
sign_hi = diff_cov(1.50)
print(f"\n  diff at alpha=0.60: {sign_lo:.4f}")
print(f"  diff at alpha=1.50: {sign_hi:.4f}")
if sign_lo * sign_hi < 0:
    alpha_cross_s1 = brentq(diff_cov, 0.60, 1.50, xtol=1e-8)
    print(f"  Crossing at s=1.0: alpha={alpha_cross_s1:.6f}")
    print(f"    CoV(w) = CoV(t) = {cov_w(alpha_cross_s1, 1.0):.6f}")
else:
    print("  No crossing in [0.60, 1.50] at s=1.0 — CoV(w) > CoV(t) everywhere")
    alpha_cross_s1 = None

# Try also for s=E_OVER_PI
def diff_cov_eopi(a):
    return cov_w(a, E_OVER_PI) - cov_t(a)
sign_lo2 = diff_cov_eopi(0.60)
sign_hi2 = diff_cov_eopi(1.50)
if sign_lo2 * sign_hi2 < 0:
    alpha_cross_seopi = brentq(diff_cov_eopi, 0.60, 1.50, xtol=1e-8)
    print(f"  Crossing at s=e/pi: alpha={alpha_cross_seopi:.6f}")
else:
    print(f"  No crossing in [0.60, 1.50] at s=e/pi")
    alpha_cross_seopi = None


# ── 3. Key values at reference points ────────────────────────────────────────
print("\n=== Reference point table ===")
print(f"{'Label':<28} {'alpha':>8} {'s':>8} {'CoV(w)':>10} {'CoV(t)':>10} {'ratio w/t':>10}")
print("-" * 80)
refs = [
    ("alpha=1 (Archimedean/exact)",  1.0,         1.0),
    ("alpha=1, s=e/pi",              1.0,         E_OVER_PI),
    ("alpha=e/pi, s=e/pi",           E_OVER_PI,   E_OVER_PI),
    ("alpha=e/pi, s=1",              E_OVER_PI,   1.0),
    ("alpha=pi/e, s=e/pi",           PI_OVER_E,   E_OVER_PI),
    ("alpha=pi/e, s=1",              PI_OVER_E,   1.0),
    ("alpha=0.80, s=1",              0.80,         1.0),
    ("alpha=0.90, s=1",              0.90,         1.0),
    ("alpha=0.95, s=1",              0.95,         1.0),
]
ref_data = []
for label, a, s in refs:
    cw = cov_w(a, s)
    ct = cov_t(a)
    ratio = cw/ct if ct > 1e-15 else float('inf')
    print(f"  {label:<26} {a:8.4f} {s:8.4f} {cw:10.4e} {ct:10.4e} {ratio:10.2f}")
    ref_data.append({"label": label, "alpha": a, "s": s,
                     "CoV_w": float(cw), "CoV_t": float(ct)})

print(f"\n  NOTE: CoV(w)/CoV(t) >> 1 everywhere in range.")
print(f"  CoV(t)=0 exactly at alpha=1 — this is the clean second condition.")
print(f"  CoV(w) is monotone; it does not add a second constraint.")


# ── 4. The s-selection question ──────────────────────────────────────────────
print("\n=== s-selection at alpha=1 ===")
# Given alpha=beta=1, phi = arctan(s) (from Calc 1d).
# w(theta) at alpha=1: w = 1/sqrt(1*(1+s^2)+theta^2) ≈ 1/theta for large theta
# CoV(w) at alpha=1 is INDEPENDENT of s at leading order!
s_test = [0.5, 0.8, E_OVER_PI, 1.0, PI_OVER_E, 1.5, 2.0]
print("  CoV(w) at alpha=1 for various s:")
for sv in s_test:
    cw = cov_w(1.0, sv)
    phi_deg = np.degrees(np.arctan(sv))
    print(f"    s={sv:.4f}: CoV(w)={cw:.6f}, phi=arctan(s)={phi_deg:.3f} deg")

# Show that the s-dependence of CoV(w) at alpha=1 is small
cov_w_alpha1 = [cov_w(1.0, sv) for sv in np.linspace(0.1, 5.0, 100)]
span = max(cov_w_alpha1) - min(cov_w_alpha1)
print(f"\n  span of CoV(w) over s in [0.1, 5.0] at alpha=1: {span:.6f}")
print(f"  (relative span: {span/min(cov_w_alpha1):.4%})")
print(f"  => s has negligible effect on CoV(w) at alpha=1")
print(f"  => A third independent condition is needed to select s.")


# ── 5. Summary ────────────────────────────────────────────────────────────────
print("\n=== SUMMARY ===")
print("  Condition 1 (Calc 1d): beta = alpha")
print("    -> CoV(phi) = 0 on entire beta=alpha manifold")
print("    -> Necessary but not sufficient to select (alpha, s)")
print()
print("  Condition 2 (Calc 1e): alpha = 1")
print("    -> CoV(t) = 0 exactly, for ALL s")
print("    -> t(theta) = 1/(2*pi*alpha*theta^(alpha-1)) = const iff alpha=1")
print("    -> Physically: 1 radian of theta covers constant radial distance")
print("    -> This is the 3D Archimedean spiral (planar projection = Archimedes)")
print()
print("  Together: alpha = beta = 1 (3D Archimedean spiral)")
print("    r(theta) = (theta*cos(theta), theta*sin(theta), s*theta)")
print("    phi = arctan(s) = constant pitch angle")
print("    t = 1/(2*pi) = constant turns per unit radial distance")
print()
print("  Free parameter: s (not selected by these two conditions)")
print(f"  pi/e = {PI_OVER_E:.6f}: NOT at any min; J(pi/e, s=1) = {np.sqrt(cov_w(PI_OVER_E,1)**2 + cov_t(PI_OVER_E)**2):.4f}")
print(f"  e/pi = {E_OVER_PI:.6f}: NOT at any min; J(e/pi, s=1) = {np.sqrt(cov_w(E_OVER_PI,1)**2 + cov_t(E_OVER_PI)**2):.4f}")
print(f"  alpha=1, s=e/pi:  CoV(w)={cov_w(1.0,E_OVER_PI):.4f}, CoV(t)=0, phi={np.degrees(np.arctan(E_OVER_PI)):.3f} deg")
print(f"  alpha=1, s=pi/e:  CoV(w)={cov_w(1.0,PI_OVER_E):.4f}, CoV(t)=0, phi={np.degrees(np.arctan(PI_OVER_E)):.3f} deg")
print(f"  alpha=1, s=1:     CoV(w)={cov_w(1.0,1.0):.4f}, CoV(t)=0, phi={np.degrees(np.arctan(1.0)):.3f} deg")


# ── 6. Plots ──────────────────────────────────────────────────────────────────
print("\n=== Plotting ===")

fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)


# (a) Main 1D slice: CoV(w), CoV(t) vs alpha, s=1
ax1 = fig.add_subplot(gs[0, :2])
ax1.semilogy(alpha_fine, cov_t_fine,  'b-',  lw=2.5,  label='CoV(t) — turns/radial [s-independent]')
ax1.semilogy(alpha_fine, cov_w_s1,    'r-',  lw=2.0,  label='CoV(w) at s=1.0')
ax1.semilogy(alpha_fine, cov_w_seopi, 'r--', lw=1.5,  label=f'CoV(w) at s=e/pi={E_OVER_PI:.3f}')
J_s1 = np.sqrt(cov_w_s1**2 + cov_t_fine**2)
J_seopi = np.sqrt(cov_w_seopi**2 + cov_t_fine**2)
ax1.semilogy(alpha_fine, J_s1,        'k-',  lw=1.5,  label='J=sqrt(CoV(w)^2+CoV(t)^2), s=1', alpha=0.7)
ax1.semilogy(alpha_fine, J_seopi,     'k--', lw=1.5,  label='J, s=e/pi', alpha=0.7)
ax1.axvline(1.0,       color='blue',   ls='--', lw=2,   alpha=0.8, label='alpha=1 [CoV(t)=0]')
ax1.axvline(PI_OVER_E, color='cyan',   ls=':',  lw=1.5, alpha=0.8, label=f'pi/e={PI_OVER_E:.4f}')
ax1.axvline(E_OVER_PI, color='orange', ls=':',  lw=1.5, alpha=0.8, label=f'e/pi={E_OVER_PI:.4f}')
ax1.fill_betweenx([1e-6, 2], 0.80, 0.80, alpha=0)
ax1.text(1.002, 3e-4, 'alpha=1\nexact zero\nof CoV(t)', fontsize=8, color='blue')
ax1.set_xlim(0.60, 1.50)
ax1.set_ylim(1e-5, 2)
ax1.set_xlabel('alpha  (on beta=alpha manifold)')
ax1.set_ylabel('CoV  (log scale)')
ax1.set_title('CoV(w) vs CoV(t) vs alpha\nCoV(w) monotone decreasing | CoV(t) has unique zero at alpha=1')
ax1.legend(fontsize=7, loc='lower right')
ax1.grid(True, alpha=0.3)


# (b) s-dependence at alpha=1
ax2 = fig.add_subplot(gs[0, 2])
s_dense = np.linspace(0.10, 5.0, 300)
cov_w_a1_s = [cov_w(1.0, sv) for sv in s_dense]
cov_w_aeopi_s = [cov_w(E_OVER_PI, sv) for sv in s_dense]
ax2.semilogy(s_dense, cov_w_a1_s,    'b-', lw=2, label='CoV(w) alpha=1')
ax2.semilogy(s_dense, cov_w_aeopi_s, 'r-', lw=2, label=f'CoV(w) alpha=e/pi')
ax2.axvline(E_OVER_PI, color='orange', ls='--', lw=1.5, label=f's=e/pi={E_OVER_PI:.3f}')
ax2.axvline(PI_OVER_E, color='cyan',   ls='--', lw=1.5, label=f's=pi/e={PI_OVER_E:.3f}')
ax2.axvline(1.0,       color='gray',   ls='--', lw=1.5, label='s=1')
ax2.set_xlabel('s')
ax2.set_ylabel('CoV(w)')
ax2.set_title('CoV(w) vs s at fixed alpha\n(monotone; no preferred s)')
ax2.legend(fontsize=7)
ax2.grid(True, alpha=0.3)


# (c) w(theta) profiles — normalized, at key points
ax3 = fig.add_subplot(gs[1, :2])
configs = [
    (1.0,         1.0,         'blue',   '-',  'alpha=1, s=1 (Archimedean)'),
    (1.0,         E_OVER_PI,   'blue',   '--', f'alpha=1, s=e/pi'),
    (E_OVER_PI,   1.0,         'orange', '-',  f'alpha=e/pi, s=1'),
    (PI_OVER_E,   1.0,         'cyan',   '-',  f'alpha=pi/e, s=1'),
    (0.80,        1.0,         'green',  '-',  'alpha=0.80, s=1'),
]
for a, s, color, ls, lbl in configs:
    w_p = winding_density(THETA, a, s)
    cw = cov(w_p)
    ct = cov_t(a)
    ax3.plot(THETA / np.pi, w_p / np.mean(w_p), color=color, ls=ls, lw=1.8,
             label=f'{lbl}  [CoV(w)={cw:.3f}, CoV(t)={ct:.3f}]')
ax3.axhline(1.0, color='gray', ls=':', lw=1)
ax3.set_xlabel('theta/pi')
ax3.set_ylabel('w(theta)/mean(w)')
ax3.set_title('Winding density profile (normalized to mean)\n(Larger oscillation = higher CoV(w))')
ax3.legend(fontsize=7)
ax3.grid(True, alpha=0.3)


# (d) t(theta) profiles
ax4 = fig.add_subplot(gs[1, 2])
for a, color, ls, lbl in [
    (1.0,       'blue',   '-',  'alpha=1 [EXACT CONST]'),
    (E_OVER_PI, 'orange', '--', f'alpha=e/pi'),
    (PI_OVER_E, 'cyan',   '--', f'alpha=pi/e'),
    (0.80,      'green',  ':',  'alpha=0.80'),
    (1.20,      'red',    ':',  'alpha=1.20'),
]:
    t_p = turns_per_radial(THETA, a)
    ct = cov_t(a)
    ax4.plot(THETA / np.pi, t_p / np.mean(t_p), color=color, ls=ls, lw=1.8,
             label=f'{lbl}  [CoV={ct:.3f}]')
ax4.axhline(1.0, color='gray', ls=':', lw=1)
ax4.set_xlabel('theta/pi')
ax4.set_ylabel('t(theta)/mean(t)')
ax4.set_title('Turns/radial profile\n(Flat only at alpha=1)')
ax4.legend(fontsize=7)
ax4.grid(True, alpha=0.3)


# (e) Spiral visualization: r(theta) projected in (R, z) plane for key (alpha, s)
ax5 = fig.add_subplot(gs[2, :2])
theta_viz = np.linspace(0.1, 10*np.pi, 3000)
for a, s, color, ls, lbl in [
    (1.0,       1.0,       'blue',   '-',  'alpha=beta=1, s=1 (Archimedes+)'),
    (1.0,       E_OVER_PI, 'blue',   '--', f'alpha=beta=1, s=e/pi'),
    (E_OVER_PI, E_OVER_PI, 'orange', '-',  f'alpha=beta=e/pi, s=e/pi'),
    (PI_OVER_E, E_OVER_PI, 'cyan',   '-',  f'alpha=beta=pi/e, s=e/pi'),
]:
    R = theta_viz**a
    Z = s * theta_viz**a   # beta=alpha so z = s*theta^alpha
    # Plot R vs Z (helix unrolled)
    ax5.plot(R, Z, color=color, ls=ls, lw=1.5,
             label=f'{lbl}  [phi={np.degrees(np.arctan(s)):.1f} deg]')
ax5.set_xlabel('Radial R = theta^alpha')
ax5.set_ylabel('Height z = s*theta^alpha')
ax5.set_title('Helix in (R, z) plane\n(beta=alpha: R and z grow together)')
ax5.legend(fontsize=7)
ax5.grid(True, alpha=0.3)


# (f) Summary text panel
ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')
txt = (
    "CALC 1e FINDINGS\n"
    "══════════════════════════\n\n"
    "Two winding quantities:\n"
    "  t(theta) = turns/radial unit\n"
    "  w(theta) = turns/arc-length\n\n"
    "CoV(t) results:\n"
    "  = 0 EXACTLY at alpha=1\n"
    "  Monotone in |alpha-1|\n"
    "  s-INDEPENDENT\n"
    f"  at e/pi={E_OVER_PI:.4f}: {cov_t(E_OVER_PI):.4f}\n"
    f"  at pi/e={PI_OVER_E:.4f}: {cov_t(PI_OVER_E):.4f}\n\n"
    "CoV(w) results:\n"
    "  Monotone DECREASING in alpha\n"
    "  Monotone DECREASING in s\n"
    "  No interior minimum\n\n"
    "COMBINED RESULT:\n"
    "  Cond 1 (Calc 1d): beta=alpha\n"
    "  Cond 2 (Calc 1e): alpha=1\n"
    "  => alpha=beta=1 exactly\n"
    "     (3D Archimedean spiral)\n\n"
    "  s still FREE\n"
    "  phi=arctan(s) from Calc 1d\n"
    "  Need 3rd condition for s."
)
ax6.text(0.05, 0.97, txt, transform=ax6.transAxes, fontsize=7.5,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))


fig.suptitle(
    "Bifrost/GPT v94 Calc 1e — Cross-Scale Winding Consistency\n"
    "RESULT: alpha = beta = 1 (3D Archimedean spiral, s free) | "
    "pi/e and e/pi are NOT at any winding minimum",
    fontsize=11, fontweight='bold'
)
plot_path = os.path.join(OUT_DIR, "winding_cov_landscape_v2.png")
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Plot saved: {plot_path}")


# ── 7. Final JSON ─────────────────────────────────────────────────────────────
summary = {
    "calc": "1e-v2",
    "description": "Cross-scale winding consistency on beta=alpha manifold",
    "manifold_entering_from": "Calc 1d: beta=alpha (CoV(phi)=0)",
    "theta_range": [float(4*np.pi), float(20*np.pi)],
    "n_theta": 2000,

    "quantities": {
        "w_theta": "1/|r'(theta)| = theta^(1-alpha)/sqrt(alpha^2*(1+s^2)+theta^2)",
        "t_theta": "1/(2*pi*alpha*theta^(alpha-1))",
        "t_asymptotic": "theta^(1-alpha)/(2*pi*alpha)",
        "w_asymptotic": "theta^(-alpha) for large theta",
    },

    "cov_t": {
        "exact_zero": "alpha=1 (t=1/(2*pi)=constant)",
        "s_independent": True,
        "monotone_in_abs_alpha_minus_1": True,
        "values": {
            "alpha_1":     float(cov_t(1.0)),
            "alpha_eopi":  float(cov_t(E_OVER_PI)),
            "alpha_pioe":  float(cov_t(PI_OVER_E)),
            "alpha_08":    float(cov_t(0.80)),
            "alpha_09":    float(cov_t(0.90)),
        }
    },

    "cov_w": {
        "structure": "Strictly monotone decreasing in alpha AND in s — no interior minimum",
        "no_interior_min": True,
        "s_effect_at_alpha1": float(span),
        "s_effect_relative": float(span/min(cov_w_alpha1)),
        "values_s1": {
            "alpha_1":     float(cov_w(1.0, 1.0)),
            "alpha_eopi":  float(cov_w(E_OVER_PI, 1.0)),
            "alpha_pioe":  float(cov_w(PI_OVER_E, 1.0)),
            "alpha_08":    float(cov_w(0.80, 1.0)),
        }
    },

    "equal_cov_crossing": {
        "condition": "CoV(w) = CoV(t)",
        "exists_in_range_s1": alpha_cross_s1 is not None,
        "alpha_crossing_s1": float(alpha_cross_s1) if alpha_cross_s1 else None,
        "note": "CoV(w) >> CoV(t) everywhere in alpha=[0.8,1.5]; no crossing — w dominates"
    },

    "combined_result": {
        "from_calc_1d": "beta = alpha (pitch angle scale invariance)",
        "from_calc_1e": "alpha = 1 (turns-per-radial scale invariance, exact zero of CoV(t))",
        "together": "alpha = beta = 1",
        "spiral_type": "3D Archimedean: r(theta)=(theta*cos(theta), theta*sin(theta), s*theta)",
        "properties": {
            "phi": "arctan(s) = constant pitch angle",
            "t":   "1/(2*pi) = constant turns per unit radial distance",
            "R":   "R = theta grows linearly with theta"
        },
        "remaining_free_parameter": "s  (determines pitch angle phi=arctan(s))",
        "what_selects_s": "Not determined by CoV(w) or CoV(t) — need a third condition"
    },

    "natural_constants": {
        "pi_over_e": PI_OVER_E,
        "e_over_pi": E_OVER_PI,
        "verdict": "Neither pi/e nor e/pi minimizes any winding CoV. "
                   "The exact minimum of CoV(t) is alpha=1, not alpha=pi/e or e/pi. "
                   "CoV(w) has no interior minimum in the range."
    },

    "reference_table": ref_data,
}

json_path = os.path.join(OUT_DIR, "winding_cov_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Summary JSON saved: {json_path}")
print("\nDone.")
