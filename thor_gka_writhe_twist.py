"""
Calc 1f: Calugarean-White-Fuller condition Tw = Wr
for the 3D Archimedean helix r(theta) = (theta*cos, theta*sin, s*theta)
with alpha = beta = 1 (established in Calcs 1d, 1e).

Sweep s in [0.1, 3.0], find s* where Tw(s) = Wr(s).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import os

OUT_DIR = "C:/GKA/results/thor_gka_writhe_twist"
os.makedirs(OUT_DIR, exist_ok=True)

# ── exact derivatives for r(theta) = (theta*cos, theta*sin, s*theta) ─────────
# f   = theta*cos(theta)   f'  = cos - theta*sin    f'' = -2sin - theta*cos   f''' = -3cos + theta*sin
# g   = theta*sin(theta)   g'  = sin + theta*cos    g'' =  2cos - theta*sin   g''' = -3sin - theta*cos
# h   = s*theta            h'  = s                  h'' = 0                   h''' = 0

def get_position(theta, s):
    """r(theta) shape (N,3)."""
    return np.column_stack([
        theta * np.cos(theta),
        theta * np.sin(theta),
        s * theta
    ])

def get_rp(theta, s):
    """r'(theta) shape (N,3)."""
    c = np.cos(theta); sn = np.sin(theta)
    return np.column_stack([
        c - theta*sn,
        sn + theta*c,
        np.full_like(theta, s)
    ])

def get_rpp(theta, s):
    """r''(theta) shape (N,3)."""
    c = np.cos(theta); sn = np.sin(theta)
    return np.column_stack([
        -2*sn - theta*c,
         2*c - theta*sn,
        np.zeros_like(theta)
    ])

def get_rppp(theta, s):
    """r'''(theta) shape (N,3)."""
    c = np.cos(theta); sn = np.sin(theta)
    return np.column_stack([
        -3*c + theta*sn,
        -3*sn - theta*c,
        np.zeros_like(theta)
    ])


# ── Twist via exact Frenet-Serret torsion ────────────────────────────────────

def compute_twist(s, n=600):
    """Tw = (1/2pi) * integral tau(theta) dtheta  over theta in [4pi, 20pi].

    Using tau = (r' x r'') . r''' / |r' x r''|^2
    This is the geodesic torsion form (torsion of the space curve).
    """
    theta = np.linspace(4*np.pi, 20*np.pi, n)

    rp   = get_rp(theta, s)
    rpp  = get_rpp(theta, s)
    rppp = get_rppp(theta, s)

    # cross product r' x r''  shape (N,3)
    cross = np.cross(rp, rpp)
    cross_sq = np.sum(cross**2, axis=1)   # |r' x r''|^2  shape (N,)

    # dot (r' x r'') . r'''
    dot = np.sum(cross * rppp, axis=1)    # shape (N,)

    tau = dot / cross_sq                  # torsion at each point

    Tw = np.trapz(tau, theta) / (2 * np.pi)
    return float(Tw)


# ── Writhe via Gauss double integral ─────────────────────────────────────────

def compute_writhe(s, n=400, eps_frac=0.04):
    """Wr = (1/4pi) iint [(r1-r2)/|r1-r2|^3] . [r'1 x r'2] dtheta1 dtheta2

    theta in [4pi, 20pi], n x n grid.
    Diagonal strip |theta1-theta2| < eps excluded to avoid singularity.
    """
    theta = np.linspace(4*np.pi, 20*np.pi, n)

    r  = get_position(theta, s)   # (n, 3)
    rp = get_rp(theta, s)         # (n, 3)

    # Pairwise position difference: diff[i,j] = r[i] - r[j]  shape (n,n,3)
    diff = r[:, np.newaxis, :] - r[np.newaxis, :, :]   # (n, n, 3)
    dist2 = np.sum(diff**2, axis=-1)                    # (n, n)

    # Exclude near-diagonal strip
    eps = eps_frac * (theta[-1] - theta[0])
    sep = np.abs(theta[:, None] - theta[None, :])       # (n, n)
    mask = sep < eps
    dist2[mask] = np.inf                                # will give 0/inf = 0

    dist3 = dist2**1.5

    # Cross product rp[i] x rp[j]  shape (n,n,3)
    cross = np.cross(rp[:, np.newaxis, :], rp[np.newaxis, :, :])

    # Dot with diff
    dot = np.sum(cross * diff, axis=-1)                 # (n, n)

    integrand = dot / dist3
    integrand[mask] = 0.0                               # zero out excluded region

    # Double trapezoidal rule
    inner = np.trapz(integrand, theta, axis=1)
    Wr    = np.trapz(inner, theta) / (4 * np.pi)
    return float(Wr)


# ── main sweep ────────────────────────────────────────────────────────────────

s_values = np.linspace(0.1, 3.0, 40)
Tw_vals  = np.zeros(len(s_values))
Wr_vals  = np.zeros(len(s_values))

print("Computing Tw and Wr for 40 values of s ...")
print("theta in [4pi, 20pi].  Tw: n=600,  Wr: Gauss n=400 x 400")
print()

for i, sv in enumerate(s_values):
    Tw_vals[i] = compute_twist(sv, n=600)
    Wr_vals[i] = compute_writhe(sv, n=400)
    print(".", end="", flush=True)

print()
print()

diff = Tw_vals - Wr_vals

# ── find zero crossing of Tw - Wr ────────────────────────────────────────────

crossings = []
for i in range(len(diff) - 1):
    if diff[i] * diff[i+1] <= 0:
        frac    = -diff[i] / (diff[i+1] - diff[i])
        s_cross = float(s_values[i] + frac * (s_values[i+1] - s_values[i]))
        crossings.append(s_cross)

if crossings:
    s_star   = crossings[0]
    Tw_star  = float(np.interp(s_star, s_values, Tw_vals))
    Wr_star  = float(np.interp(s_star, s_values, Wr_vals))
    pitch_deg = float(np.degrees(np.arctan(s_star)))
else:
    s_star = Tw_star = Wr_star = pitch_deg = float("nan")

print("=== RESULTS ===")
print(f"s* (Tw = Wr)        = {s_star:.6f}")
print(f"Tw(s*)              = {Tw_star:.6f}")
print(f"Wr(s*)              = {Wr_star:.6f}")
print(f"Pitch angle phi*    = {pitch_deg:.4f} deg")
print(f"All crossings found : {crossings}")
print()

# ── proximity to natural constants ───────────────────────────────────────────

constants = {
    "e/pi":       float(np.e / np.pi),
    "pi/e":       float(np.pi / np.e),
    "sqrt(e/pi)": float(np.sqrt(np.e / np.pi)),
    "1/sqrt2":    float(1.0 / np.sqrt(2)),
    "1.0":        1.0,
    "pi/4":       float(np.pi / 4),
    "sqrt2-1":    float(np.sqrt(2) - 1),
    "1/e":        float(1.0 / np.e),
}

proximity = {}
print("Proximity of s* to natural constants:")
print(f"{'constant':15s}  {'value':>10s}  {'|s*-val|/val':>14s}")
print("-" * 45)
for name, val in constants.items():
    if not np.isnan(s_star):
        frac_dist = abs(s_star - val) / val
    else:
        frac_dist = float("nan")
    proximity[name] = {"value": val, "frac_dist": float(frac_dist)}
    print(f"{name:15s}  {val:10.6f}  {frac_dist:14.5f}")

print()

# ── save JSON ─────────────────────────────────────────────────────────────────

summary = {
    "s_star":           s_star,
    "Tw_at_s_star":     Tw_star,
    "Wr_at_s_star":     Wr_star,
    "pitch_angle_deg":  pitch_deg,
    "all_crossings":    crossings,
    "proximity":        proximity,
    "Tw_range":         [float(Tw_vals.min()), float(Tw_vals.max())],
    "Wr_range":         [float(Wr_vals.min()), float(Wr_vals.max())],
    "diff_range":       [float(diff.min()),    float(diff.max())],
    "theta_range":      [float(4*np.pi),       float(20*np.pi)],
    "n_s_values":       len(s_values),
    "n_twist":          600,
    "n_gauss":          400,
}

json_path = os.path.join(OUT_DIR, "writhe_twist_summary.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"JSON saved to {json_path}")

# ── three-panel plot ──────────────────────────────────────────────────────────

phi_deg_arr = np.degrees(np.arctan(s_values))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Panel (a): Tw and Wr vs s
ax = axes[0]
ax.plot(s_values, Tw_vals, "b-o", ms=4, lw=1.8, label="Tw(s)")
ax.plot(s_values, Wr_vals, "r-s", ms=4, lw=1.8, label="Wr(s)")
if not np.isnan(s_star):
    ax.axvline(s_star, color="k", ls="--", lw=1.5, label=f"s*={s_star:.3f}")
ax.set_xlabel("s  (vertical gain)")
ax.set_ylabel("Twist / Writhe")
ax.set_title("(a)  Tw(s) and Wr(s)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Panel (b): Tw - Wr vs s
ax = axes[1]
ax.plot(s_values, diff, "g-o", ms=4, lw=1.8, label="Tw\u2212Wr")
ax.axhline(0, color="k", lw=1.2)
if not np.isnan(s_star):
    ax.axvline(s_star, color="k", ls="--", lw=1.5, label=f"s*={s_star:.3f}")
ax.set_xlabel("s  (vertical gain)")
ax.set_ylabel("Tw \u2212 Wr")
ax.set_title("(b)  Tw\u2212Wr  (zero = equal sharing)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Panel (c): pitch angle vs s
ax = axes[2]
ax.plot(s_values, phi_deg_arr, "m-", lw=2)
if not np.isnan(s_star):
    ax.axvline(s_star, color="k", ls="--", lw=1.5)
    ax.axhline(pitch_deg, color="gray", ls=":", lw=1.2,
               label=f"\u03c6*={pitch_deg:.2f}\u00b0")
ax.set_xlabel("s  (vertical gain)")
ax.set_ylabel("\u03c6 = arctan(s)  [deg]")
ax.set_title("(c)  Pitch angle \u03c6(s)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.suptitle(
    "Calc 1f: CWF condition Tw = Wr for 3D Archimedean helix\n"
    r"$r(\theta)=(\theta\cos\theta,\;\theta\sin\theta,\;s\theta)$, "
    r"$\theta\in[4\pi,\,20\pi]$",
    fontsize=11
)
plt.tight_layout(rect=[0, 0, 1, 0.92])

png_path = os.path.join(OUT_DIR, "writhe_twist_vs_s.png")
plt.savefig(png_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to {png_path}")
print()
print("Done.")
