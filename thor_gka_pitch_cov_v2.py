"""
Bifrost/GPT v94 - Calc 1d v2: Pitch Angle CoV — Degeneracy Diagnosis + Off-Diagonal Analysis
==============================================================================================

FINDING FROM v1: CoV(phi) = 0 exactly whenever beta = alpha, for ALL (alpha, s).
Reason: phi = arctan(s*beta*theta^0/alpha) = constant when beta=alpha.
=> The optimization landscape has a DEGENERATE 2D manifold of zeros: the entire beta=alpha surface.

This v2 report:
1. Characterizes the off-diagonal landscape (where beta != alpha)
2. Finds the structure of CoV vs delta = beta - alpha
3. Checks whether any off-diagonal point is near a natural constant ratio
4. Computes at the natural constant reference points where beta = alpha = pi/e
5. Reports whether the problem is well-posed for free optimization
"""

import numpy as np
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT_DIR = "C:/GKA/results/thor_gka_pitch_cov"
os.makedirs(OUT_DIR, exist_ok=True)

THETA = np.linspace(4 * np.pi, 20 * np.pi, 2000)
PI_OVER_E = np.pi / np.e   # ~1.1557
E_OVER_PI = np.e / np.pi   # ~0.8652


def pitch_angle(theta, alpha, beta, s):
    return np.arctan(s * beta * (theta ** (beta - alpha)) / alpha)


def cov_phi(alpha, beta, s):
    phi = pitch_angle(THETA, alpha, beta, s)
    mean_phi = np.mean(phi)
    if mean_phi <= 0:
        return np.inf
    return np.std(phi) / mean_phi


# ── 1. Degeneracy characterization ───────────────────────────────────────────
print("=== Degeneracy on beta=alpha diagonal ===")
# For any (alpha, s), when beta=alpha: phi = arctan(s*alpha/alpha) = arctan(s) = const
# CoV = 0 trivially. This is the entire 2D manifold.
print("phi(theta) when beta=alpha: arctan(s*beta*theta^0/alpha) = arctan(s)")
print("=> CoV = 0 for ALL (alpha, s) on diagonal. Problem is degenerate.")
print()

# ── 2. Off-diagonal slices: CoV vs delta = beta - alpha ─────────────────────
print("=== Off-diagonal landscape: CoV vs delta=beta-alpha ===")
deltas = np.linspace(-0.5, 0.5, 201)
alphas_to_test = [E_OVER_PI, 1.0, PI_OVER_E]
s_to_test = [E_OVER_PI, 1.0, PI_OVER_E]

# For each alpha, s: CoV vs delta
cov_delta = {}
for alpha0 in alphas_to_test:
    for s0 in s_to_test:
        key = (round(alpha0, 4), round(s0, 4))
        cov_delta[key] = [cov_phi(alpha0, alpha0 + d, s0) for d in deltas]

# ── 3. Heatmap: CoV in (alpha, delta) plane at fixed s=1.0 ──────────────────
alpha_arr = np.linspace(0.80, 1.50, 80)
delta_arr = np.linspace(-0.40, 0.40, 80)
s_fixed = 1.0

cov_ad = np.zeros((len(alpha_arr), len(delta_arr)))
for ia, a in enumerate(alpha_arr):
    for id_, d in enumerate(delta_arr):
        cov_ad[ia, id_] = cov_phi(a, a + d, s_fixed)

# ── 4. Heatmap: CoV in (delta, s) plane at alpha=1.0 ────────────────────────
s_arr = np.linspace(0.20, 3.00, 80)
delta_arr2 = np.linspace(-0.40, 0.40, 80)
alpha_fixed = 1.0

cov_ds = np.zeros((len(delta_arr2), len(s_arr)))
for id_, d in enumerate(delta_arr2):
    for is_, sv in enumerate(s_arr):
        cov_ds[id_, is_] = cov_phi(alpha_fixed, alpha_fixed + d, sv)

# ── 5. Key values at natural constant reference points ───────────────────────
print("Reference point evaluations:")
refs = {
    "(pi/e, pi/e, e/pi) [beta=alpha]":     cov_phi(PI_OVER_E, PI_OVER_E, E_OVER_PI),
    "(pi/e, pi/e, pi/e) [beta=alpha]":     cov_phi(PI_OVER_E, PI_OVER_E, PI_OVER_E),
    "(e/pi, e/pi, e/pi) [beta=alpha]":     cov_phi(E_OVER_PI, E_OVER_PI, E_OVER_PI),
    "(pi/e, e/pi, e/pi) [beta<alpha]":     cov_phi(PI_OVER_E, E_OVER_PI, E_OVER_PI),
    "(e/pi, pi/e, e/pi) [beta>alpha]":     cov_phi(E_OVER_PI, PI_OVER_E, E_OVER_PI),
    "(1.0,  1.0,  1.0)  [beta=alpha]":     cov_phi(1.0, 1.0, 1.0),
}
for label, val in refs.items():
    print(f"  CoV{label} = {val:.4e}")

# When beta != alpha, CoV grows monotonically with |delta|.
# The minimum OFF the diagonal in (alpha, beta, s) space is achieved in the limit delta->0.
# The problem has no unique interior minimum — it's a ridge along beta=alpha.

# ── 6. CoV as function of delta for fixed alpha=1.0, s=1.0 ──────────────────
# Show the CoV landscape as a function of |delta|
delta_fine = np.linspace(0.001, 1.0, 500)
cov_pos = [cov_phi(1.0, 1.0 + d, 1.0) for d in delta_fine]
cov_neg = [cov_phi(1.0, 1.0 - d, 1.0) for d in delta_fine]

# ── 7. Analytic structure: CoV(phi) in terms of delta ────────────────────────
# phi(theta) = arctan(s * beta * theta^delta / alpha)  where delta = beta-alpha
# For small delta: phi ≈ arctan(s) + (s*delta*log(theta))/(alpha*(1+(s/alpha)^2)*...)
# So phi drifts linearly in log(theta) for small delta, quadratically for moderate.
# CoV grows roughly as |delta| * (range of log theta) = |delta| * log(20pi / 4pi) ≈ |delta| * 1.609
log_ratio = np.log(20 * np.pi / (4 * np.pi))
print(f"\n  log(theta_max/theta_min) = {log_ratio:.4f}")
print(f"  Expected CoV ~ |delta| * {log_ratio:.4f} * (derivative factor)")

# ── 8. Plot ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# (a) CoV vs delta at multiple (alpha, s)
ax1 = fig.add_subplot(gs[0, :2])
colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray', 'black']
ci = 0
for alpha0 in alphas_to_test:
    for s0 in s_to_test:
        key = (round(alpha0, 4), round(s0, 4))
        label = f"α={alpha0:.3f}, s={s0:.3f}"
        ax1.semilogy(deltas, np.maximum(cov_delta[key], 1e-17), color=colors[ci % len(colors)],
                     lw=1.5, label=label)
        ci += 1
ax1.axvline(0, color='k', ls='--', lw=1, alpha=0.5, label='β=α (CoV=0)')
ax1.set_xlabel('δ = β - α')
ax1.set_ylabel('CoV(φ)')
ax1.set_title('CoV(φ) vs δ = β−α\n(All curves hit 0 at δ=0 — no unique minimum)')
ax1.legend(fontsize=6, ncol=2, loc='upper center')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(1e-5, None)

# (b) CoV vs |delta| for alpha=1, s=1 (log-log to show power law)
ax2 = fig.add_subplot(gs[0, 2])
ax2.loglog(delta_fine, cov_pos, 'b-', lw=2, label='β=α+δ (δ>0)')
ax2.loglog(delta_fine, cov_neg, 'r--', lw=2, label='β=α−δ (δ>0)')
ax2.set_xlabel('|δ|')
ax2.set_ylabel('CoV(φ)')
ax2.set_title('Power-law structure\n(α=1, s=1, log-log)')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3, which='both')

# (c) Heatmap CoV in (alpha, delta) at s=1
ax3 = fig.add_subplot(gs[1, :2])
# Clip to avoid log(0)
cov_ad_clipped = np.clip(cov_ad, 1e-12, None)
im3 = ax3.pcolormesh(delta_arr, alpha_arr, np.log10(cov_ad_clipped),
                     cmap='inferno', shading='auto', vmin=-5, vmax=0)
plt.colorbar(im3, ax=ax3, label='log₁₀ CoV(φ)')
ax3.axvline(0, color='white', ls='--', lw=1.5, label='δ=0 (β=α)')
ax3.axhline(PI_OVER_E, color='cyan',   ls='--', lw=1.5, label=f'α=π/e={PI_OVER_E:.3f}')
ax3.axhline(E_OVER_PI, color='yellow', ls='--', lw=1.5, label=f'α=e/π={E_OVER_PI:.3f}')
ax3.set_xlabel('δ = β − α')
ax3.set_ylabel('α')
ax3.set_title(f'log₁₀ CoV(φ) in (α, δ) plane  [s={s_fixed}]\nMinimum is the entire δ=0 axis — no preferred α')
ax3.legend(fontsize=7, loc='upper right')

# (d) Heatmap CoV in (delta, s) at alpha=1
ax4 = fig.add_subplot(gs[1, 2])
cov_ds_clipped = np.clip(cov_ds, 1e-12, None)
im4 = ax4.pcolormesh(s_arr, delta_arr2, np.log10(cov_ds_clipped),
                     cmap='inferno', shading='auto', vmin=-5, vmax=0)
plt.colorbar(im4, ax=ax4, label='log₁₀ CoV(φ)')
ax4.axhline(0, color='white', ls='--', lw=1.5, label='δ=0 (β=α)')
ax4.axvline(E_OVER_PI, color='yellow', ls='--', lw=1.5, label=f's=e/π')
ax4.axvline(PI_OVER_E, color='cyan',   ls='--', lw=1.5, label=f's=π/e')
ax4.set_xlabel('s')
ax4.set_ylabel('δ = β − α')
ax4.set_title(f'log₁₀ CoV(φ) in (δ, s) plane  [α={alpha_fixed}]\nMinimum is δ=0 for all s — no preferred s')
ax4.legend(fontsize=7)

# (e) phi(theta) at several reference points (beta=alpha, different alpha)
ax5 = fig.add_subplot(gs[2, 0])
for alpha0, color in zip([E_OVER_PI, 1.0, PI_OVER_E], ['blue', 'green', 'red']):
    # beta=alpha, s=e/pi
    phi_ref = np.degrees(pitch_angle(THETA, alpha0, alpha0, E_OVER_PI))
    ax5.plot(THETA / np.pi, phi_ref, color=color, lw=2,
             label=f'α=β={alpha0:.4f}, s=e/π: φ={phi_ref[0]:.2f}°')
ax5.set_xlabel('θ/π')
ax5.set_ylabel('φ (degrees)')
ax5.set_title('Constant pitch φ on β=α line\n(s=e/π, varying α)')
ax5.legend(fontsize=7)
ax5.grid(True, alpha=0.3)

# (f) phi(theta) for small off-diagonal points
ax6 = fig.add_subplot(gs[2, 1])
alpha0, s0 = 1.0, 1.0
for delta_val, color in zip([-0.10, -0.05, 0.0, 0.05, 0.10], ['blue', 'cyan', 'black', 'orange', 'red']):
    phi_d = np.degrees(pitch_angle(THETA, alpha0, alpha0 + delta_val, s0))
    cov_d = cov_phi(alpha0, alpha0 + delta_val, s0)
    ax6.plot(THETA / np.pi, phi_d, color=color, lw=1.8 if delta_val == 0 else 1.5,
             label=f'δ={delta_val:+.2f}, CoV={cov_d:.3e}')
ax6.set_xlabel('θ/π')
ax6.set_ylabel('φ (degrees)')
ax6.set_title(f'φ(θ) for various δ\n(α={alpha0}, s={s0})')
ax6.legend(fontsize=7)
ax6.grid(True, alpha=0.3)

# (g) Summary panel: text
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis('off')
summary_text = (
    "CALC 1d FINDINGS\n"
    "─────────────────────────\n"
    "OBJECTIVE: CoV(φ) where\n"
    "  φ = arctan(s·β·θ^(β−α)/α)\n\n"
    "DEGENERACY RESULT:\n"
    "  CoV(φ) = 0 exactly whenever\n"
    "  β = α, for ALL (α, s).\n\n"
    "  Reason: θ^(β−α) = θ⁰ = 1\n"
    "  → φ = arctan(s) = constant\n"
    "  → std = 0, CoV = 0\n\n"
    "LANDSCAPE STRUCTURE:\n"
    "  Minimum = entire β=α surface\n"
    "  (2D manifold of zeros)\n"
    "  No unique (α*, β*, s*)\n\n"
    "AT NATURAL CONSTANTS:\n"
    f"  (π/e, π/e, e/π): {refs['(pi/e, pi/e, e/pi) [beta=alpha]']:.2e}\n"
    f"  (e/π, e/π, e/π): {refs['(e/pi, e/pi, e/pi) [beta=alpha]']:.2e}\n\n"
    "CONCLUSION:\n"
    "  β = α is the exact self-\n"
    "  consistency condition.\n"
    "  π/e and e/π are on this\n"
    "  manifold — not preferred.\n"
    "  Need additional constraint\n"
    "  to select (α, s)."
)
ax7.text(0.05, 0.95, summary_text, transform=ax7.transAxes, fontsize=8,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle(
    "Bifrost/GPT v94 Calc 1d — Pitch CoV Landscape\n"
    "KEY FINDING: CoV(φ)=0 on entire β=α manifold — degenerate objective",
    fontsize=12, fontweight='bold'
)

plot_path = os.path.join(OUT_DIR, "pitch_cov_landscape.png")
fig.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\nPlot saved: {plot_path}")

# ── 9. Update summary JSON ────────────────────────────────────────────────────
summary = {
    "calc": "1d-v2",
    "description": "Pitch angle CoV for lifted spiral, degeneracy diagnosis",
    "objective": "CoV(phi) = std(phi)/mean(phi) where phi = arctan(s*beta*theta^(beta-alpha)/alpha)",
    "theta_range": [float(4*np.pi), float(20*np.pi)],
    "n_theta": 2000,

    "key_finding": {
        "type": "DEGENERATE_OBJECTIVE",
        "explanation": (
            "CoV(phi) = 0 exactly whenever beta = alpha, for ALL (alpha, s). "
            "When beta=alpha, phi = arctan(s*beta/alpha) = arctan(s) = constant. "
            "So std(phi)=0 and CoV=0 trivially. The minimum is the entire 2D "
            "manifold {(alpha, beta, s) : beta=alpha}. No unique interior minimum exists."
        ),
        "landscape": "Ridge along beta=alpha, CoV grows as O(|beta-alpha|) off diagonal",
        "power_law": "CoV ~ |delta| * log(theta_max/theta_min) for small delta",
        "log_ratio": float(log_ratio),
    },

    "natural_constants": {
        "pi_over_e": PI_OVER_E,
        "e_over_pi": E_OVER_PI,
        "CoV_at_pioe_pioe_eopi": float(refs["(pi/e, pi/e, e/pi) [beta=alpha]"]),
        "CoV_at_eopi_eopi_eopi": float(refs["(e/pi, e/pi, e/pi) [beta=alpha]"]),
        "CoV_at_pioe_eopi_eopi": float(refs["(pi/e, e/pi, e/pi) [beta<alpha]"]),
        "CoV_at_eopi_pioe_eopi": float(refs["(e/pi, pi/e, e/pi) [beta>alpha]"]),
        "note": "pi/e and e/pi lie on the beta=alpha manifold and achieve CoV=0, but so does every other (alpha, s)."
    },

    "pitch_angle_on_diagonal": {
        "formula": "phi = arctan(s) when beta=alpha (independent of alpha!)",
        "note": "The pitch angle when beta=alpha depends only on s, not on alpha.",
        "phi_at_s_eopi_degrees": float(np.degrees(np.arctan(E_OVER_PI))),
        "phi_at_s_pioe_degrees": float(np.degrees(np.arctan(PI_OVER_E))),
        "phi_at_s_1_degrees":    float(np.degrees(np.arctan(1.0))),
    },

    "what_next": (
        "The free CoV(phi) objective is degenerate. Options: "
        "(1) Fix beta=alpha as a constraint and optimize a different quantity over (alpha, s). "
        "(2) Use a signed CoV or variance of phi-derivative (drift rate) instead of phi itself. "
        "(3) Impose a second scale-invariance condition (on another geometric quantity) to "
        "select a preferred (alpha, s) on the beta=alpha manifold."
    )
}

json_path = os.path.join(OUT_DIR, "pitch_cov_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Summary JSON saved: {json_path}")
print("\n=== Done ===")
