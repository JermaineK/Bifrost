"""
Calc 1f v2 -- Twist-Writhe balance for Archimedean helix
r(theta) = (theta*cos(theta), theta*sin(theta), s*theta), alpha=beta=1
theta in [4*pi, 20*pi]

CORRECTED: Twist uses arc-length weighted formula Tw = (1/2pi) int tau(theta)|r'(theta)| dtheta

Analytical results:
  |r'|^2 = 1 + theta^2 + s^2
  tau = s*(6 + theta^2) / [s^2*(4 + theta^2) + (2 + theta^2)^2]
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

OUT_DIR = r'C:\GKA\results\thor_gka_writhe_twist'
os.makedirs(OUT_DIR, exist_ok=True)

THETA_MIN = 4 * np.pi
THETA_MAX = 20 * np.pi


def compute_twist(s, n_theta=800):
    theta = np.linspace(THETA_MIN, THETA_MAX, n_theta)
    tau_num = s * (6.0 + theta**2)
    tau_den = s**2 * (4.0 + theta**2) + (2.0 + theta**2)**2
    tau = tau_num / tau_den
    r_prime_mag = np.sqrt(1.0 + theta**2 + s**2)
    integrand = tau * r_prime_mag
    Tw = np.trapz(integrand, theta) / (2.0 * np.pi)
    return float(Tw)


def compute_writhe(s, n_gauss=300):
    theta = np.linspace(THETA_MIN, THETA_MAX, n_gauss)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    rx = theta * cos_t
    ry = theta * sin_t
    rz = s * theta

    rpx = cos_t - theta * sin_t
    rpy = sin_t + theta * cos_t
    rpz = np.full(n_gauss, s)

    dx = rx[:, None] - rx[None, :]
    dy = ry[:, None] - ry[None, :]
    dz = rz[:, None] - rz[None, :]

    dist2 = dx**2 + dy**2 + dz**2

    cx = rpy[:, None] * rpz[None, :] - rpz[:, None] * rpy[None, :]
    cy = rpz[:, None] * rpx[None, :] - rpx[:, None] * rpz[None, :]
    cz = rpx[:, None] * rpy[None, :] - rpy[:, None] * rpx[None, :]

    th1, th2 = np.meshgrid(theta, theta, indexing='ij')
    mask = np.abs(th1 - th2) < 0.5

    dist2_safe = np.where(mask, 1.0, dist2)
    dist3 = dist2_safe**1.5

    dot = dx * cx + dy * cy + dz * cz
    integrand = dot / dist3
    integrand[mask] = 0.0

    Wr = np.trapz(np.trapz(integrand, theta, axis=1), theta) / (4.0 * np.pi)
    return float(Wr)


# Sweep broad enough to capture the Tw=Wr crossing (~s*=18.3)
# [0.1,3.0]: Wr>>Tw throughout; crossing is at s~18.3 where helix transitions steep/shallow
s_values = np.concatenate([np.linspace(0.1, 3.0, 15), np.linspace(4.0, 30.0, 28)])
Tw_arr = np.zeros(len(s_values))
Wr_arr = np.zeros(len(s_values))

for i, s in enumerate(s_values):
    Tw = compute_twist(s, n_theta=800)
    Wr = compute_writhe(s, n_gauss=300)
    Tw_arr[i] = Tw
    Wr_arr[i] = Wr
    print(f"s={s:.2f} done  Tw={Tw:.4f}  Wr={Wr:.4f}  diff={Tw-Wr:.4f}")

diff = Tw_arr - Wr_arr

s_star = None
Tw_star = None
Wr_star = None

for i in range(len(diff) - 1):
    if diff[i] * diff[i + 1] < 0:
        s0, s1 = s_values[i], s_values[i + 1]
        d0, d1 = diff[i], diff[i + 1]
        s_star = float(s0 - d0 * (s1 - s0) / (d1 - d0))
        Tw_star = float(np.interp(s_star, s_values, Tw_arr))
        Wr_star = float(np.interp(s_star, s_values, Wr_arr))
        break

if s_star is None:
    print("\nNo zero crossing found in sweep range")
    print(f"  min diff = {diff.min():.4f} at s={s_values[np.argmin(diff)]:.3f}")
    print(f"  max diff = {diff.max():.4f} at s={s_values[np.argmax(diff)]:.3f}")
    pitch_angle_deg = None
    proximity = {}
else:
    pitch_angle_deg = float(np.degrees(np.arctan(s_star)))

    # Natural constants to check proximity (expanded for large-s regime)
    constants = {
        'e_over_pi':      np.e / np.pi,
        'sqrt_e_over_pi': np.sqrt(np.e / np.pi),
        '1.0':            1.0,
        'pi_over_e':      np.pi / np.e,
        '1_over_sqrt2':   1.0 / np.sqrt(2),
        '6*pi':           6.0 * np.pi,
        '2*pi^2':         2.0 * np.pi**2,
        'pi^2/e':         np.pi**2 / np.e,
        'e^2+pi':         np.e**2 + np.pi,
        '3*pi+e':         3.0 * np.pi + np.e,
    }
    proximity = {}
    for name, val in constants.items():
        delta = abs(s_star - val)
        proximity[name] = {
            'value':   float(val),
            'delta':   float(delta),
            'rel_err': float(delta / val),
        }

    closest_name = min(proximity, key=lambda k: proximity[k]['delta'])
    closest = proximity[closest_name]

    print(f"\n=== RESULT ===")
    print(f"s*           = {s_star:.6f}")
    print(f"Pitch angle  = {pitch_angle_deg:.4f} deg")
    print(f"Tw(s*)       = {Tw_star:.6f}")
    print(f"Wr(s*)       = {Wr_star:.6f}")
    print(f"Closest const: {closest_name} = {closest['value']:.6f}  "
          f"delta={closest['delta']:.6f}  rel={100*closest['rel_err']:.3f}%")

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(s_values, Tw_arr, 'b-o', markersize=3, label='Tw(s)')
ax1.plot(s_values, Wr_arr, 'r-o', markersize=3, label='Wr(s)')
if s_star is not None:
    ax1.axvline(s_star, color='g', linestyle='--', lw=1.5, alpha=0.8, label=f's*={s_star:.4f}')
ax1.set_ylabel('Value')
ax1.set_title(
    r'Twist Tw(s) and Writhe Wr(s) | $r(\theta)=(\theta\cos\theta,\theta\sin\theta,s\theta)$, $\theta\in[4\pi,20\pi]$'
)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2.plot(s_values, diff, 'k-o', markersize=3, label='Tw(s) - Wr(s)')
ax2.axhline(0, color='gray', lw=0.8)
if s_star is not None:
    ax2.axvline(s_star, color='g', linestyle='--', lw=1.5, alpha=0.8, label=f's* = {s_star:.4f}')
    ax2.plot(s_star, 0, 'g*', markersize=14, zorder=5)
ax2.set_xlabel('s (vertical pitch parameter)')
ax2.set_ylabel('Tw - Wr')
ax2.set_title(r'Difference Tw(s) $-$ Wr(s) (zero crossing = s*)')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(OUT_DIR, 'writhe_twist_vs_s_v2.png')
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved plot: {plot_path}")

summary = {
    's_star':          s_star,
    'Tw_at_s_star':    Tw_star,
    'Wr_at_s_star':    Wr_star,
    'pitch_angle_deg': pitch_angle_deg,
    'proximity':       proximity,
}
json_path = os.path.join(OUT_DIR, 'writhe_twist_summary_v2.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print(f"Saved JSON:  {json_path}")
