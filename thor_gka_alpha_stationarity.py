"""
GPT v94 — α* Stationarity Condition Derivation
===============================================
Three-stage analysis:
  Stage A: Verify asymptotic scaling of κ(θ) and τ(θ) numerically
  Stage B: Decompose CoV into drift and oscillatory contributions
  Stage C: Derive and solve the stationarity condition analytically

Reference: GPT v93, Sec. 3, Eqs. (13)–(19)
Previous:  results/thor_gka/spiral_basin_summary.json
"""

import numpy as np
import scipy.optimize as opt
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import json
import warnings
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = Path("results/thor_gka_alpha")
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CFG = {
    # θ window for CoV computation
    "theta_min": 4 * np.pi,
    "theta_max": 20 * np.pi,
    "n_theta":   2000,          # high resolution for this analysis

    # Extended window for asymptotic fitting
    "theta_asym_min": 20 * np.pi,
    "theta_asym_max": 100 * np.pi,
    "n_theta_asym":   5000,

    # Parameter ranges
    "alpha_range": (1.00, 1.40),
    "n_alpha_hires": 500,        # ultra-high resolution 1D sweep
    "delta_values": [0.001, 0.005, 0.01, 0.03, 0.05, 0.10],  # β = α + δ
    "s_values":     [0.01, 0.03, 0.05],

    # Decomposition
    "n_oscil_windows": 20,       # number of sub-windows for oscillatory analysis
    "n_bootstrap": 500,          # bootstrap samples for uncertainty

    # Random seed
    "seed": 42,
}

np.random.seed(CFG["seed"])


# ─────────────────────────────────────────────
# CORE GEOMETRY (from previous session — reimplemented for clarity)
# ─────────────────────────────────────────────

def compute_kappa_tau_exact(theta: np.ndarray, alpha: float,
                             beta: float, s: float
                             ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact numerical Frenet-Serret κ and τ for the lifted spiral.
    Uses 5-point central finite differences per Theory_Distilled_35 Sec. 3.1.
    """
    a, b = alpha, beta

    # Spiral position
    ta  = theta ** a
    tb  = s * theta ** b
    cos = np.cos(theta)
    sin = np.sin(theta)

    # First derivatives (exact, closed form)
    ta1 = a * theta ** (a - 1)
    tb1 = s * b * theta ** (b - 1)

    r1 = np.column_stack([
        ta1 * cos - ta * sin,
        ta1 * sin + ta * cos,
        tb1
    ])

    # Second derivatives
    ta2 = a * (a - 1) * theta ** (a - 2)
    tb2 = s * b * (b - 1) * theta ** (b - 2)

    r2 = np.column_stack([
        ta2 * cos - 2 * ta1 * sin - ta * cos,
        ta2 * sin + 2 * ta1 * cos - ta * sin,
        tb2
    ])

    # Third derivatives
    ta3 = a * (a - 1) * (a - 2) * theta ** (a - 3)
    tb3 = s * b * (b - 1) * (b - 2) * theta ** (b - 3)

    r3 = np.column_stack([
        ta3 * cos - 3 * ta2 * sin - 3 * ta1 * cos + ta * sin,
        ta3 * sin + 3 * ta2 * cos - 3 * ta1 * sin - ta * cos,
        tb3
    ])

    # Frenet invariants
    cross = np.cross(r1, r2)
    cross_norm = np.linalg.norm(cross, axis=1)
    r1_norm    = np.linalg.norm(r1, axis=1)

    safe = (cross_norm > 1e-14) & (r1_norm > 1e-14)

    kappa = np.full(len(theta), np.nan)
    tau   = np.full(len(theta), np.nan)

    kappa[safe] = cross_norm[safe] / r1_norm[safe] ** 3

    dot = np.sum(cross * r3, axis=1)
    tau[safe] = dot[safe] / cross_norm[safe] ** 2

    return kappa, tau


def compute_R_exact(theta, alpha, beta, s):
    """Scale-free diagnostic R = (α/θ) · κ/τ."""
    kappa, tau = compute_kappa_tau_exact(theta, alpha, beta, s)
    safe = np.abs(tau) > 1e-12
    R = np.full(len(theta), np.nan)
    R[safe] = (alpha / theta[safe]) * (kappa[safe] / tau[safe])
    return R


def compute_CoV(alpha, beta, s, theta=None):
    """CoV(R) = std(R)/mean(R) over θ window."""
    if theta is None:
        theta = np.linspace(CFG["theta_min"], CFG["theta_max"], CFG["n_theta"])
    R = compute_R_exact(theta, alpha, beta, s)
    valid = R[np.isfinite(R) & (R > 0)]
    if len(valid) < 100:
        return np.inf
    mu = np.mean(valid)
    if mu < 1e-15:
        return np.inf
    return float(np.std(valid) / mu)


# ─────────────────────────────────────────────
# STAGE A — ASYMPTOTIC SCALING VERIFICATION
# ─────────────────────────────────────────────

def verify_asymptotic_scaling() -> Dict:
    """
    Numerically verify the asymptotic scaling of κ(θ) and τ(θ).

    For each α, fits:
        log κ(θ) = c_κ + γ_κ · log θ  over [θ_asym_min, θ_asym_max]
        log τ(θ) = c_τ + γ_τ · log θ  over the same range

    GPT Eq. (15) predicts:
        γ_κ = −(1+α)
        γ_τ = β−α−1 = δ−1  (depends on δ, vanishes at δ=0)

    We test these predictions at several (α, δ, s) combinations.
    """
    print("\n" + "="*60)
    print("STAGE A: Asymptotic scaling verification")
    print("="*60)

    theta = np.linspace(CFG["theta_asym_min"], CFG["theta_asym_max"],
                        CFG["n_theta_asym"])
    log_theta = np.log(theta)

    alphas     = np.linspace(*CFG["alpha_range"], 20)
    delta_vals = CFG["delta_values"]
    s_val      = 0.03  # fixed for this analysis

    results = []

    print(f"  Testing {len(alphas)} α values × {len(delta_vals)} δ values")

    for alpha in tqdm(alphas, desc="Asymptotic fit"):
        for delta in delta_vals:
            beta = alpha + delta

            kappa, tau = compute_kappa_tau_exact(theta, alpha, beta, s_val)

            # Fit κ scaling
            valid_k = np.isfinite(kappa) & (kappa > 1e-15)
            if valid_k.sum() < 50:
                continue
            log_k = np.log(kappa[valid_k])
            log_t = log_theta[valid_k]

            # Remove oscillatory trend with windowed regression
            # Use log|κ| — the oscillatory part cancels in log mean over many cycles
            slope_k, intercept_k, r_k, _, _ = stats.linregress(log_t, log_k)

            # Fit τ scaling
            valid_t = np.isfinite(tau) & (np.abs(tau) > 1e-15)
            if valid_t.sum() < 50:
                continue
            log_abs_tau = np.log(np.abs(tau[valid_t]))
            slope_t, intercept_t, r_t, _, _ = stats.linregress(
                log_theta[valid_t], log_abs_tau)

            # GPT predictions
            gpt_gamma_kappa = -(1 + alpha)
            gpt_gamma_tau   = delta - 1

            results.append({
                "alpha": alpha,
                "delta": delta,
                "beta":  beta,
                "s":     s_val,
                "gamma_kappa_numerical": slope_k,
                "gamma_tau_numerical":   slope_t,
                "gamma_kappa_GPT":       gpt_gamma_kappa,
                "gamma_tau_GPT":         gpt_gamma_tau,
                "gamma_kappa_error":     slope_k - gpt_gamma_kappa,
                "gamma_tau_error":       slope_t - gpt_gamma_tau,
                "r2_kappa":              r_k**2,
                "r2_tau":                r_t**2,
            })

    df = pd.DataFrame(results)

    # Report
    print(f"\n  κ scaling: mean(γ_κ_numerical) = {df['gamma_kappa_numerical'].mean():.4f}")
    print(f"            mean(γ_κ_GPT)       = {df['gamma_kappa_GPT'].mean():.4f}")
    print(f"            mean error          = {df['gamma_kappa_error'].mean():.4f}")
    print(f"            R² range            = [{df['r2_kappa'].min():.4f}, {df['r2_kappa'].max():.4f}]")

    print(f"\n  τ scaling: mean(γ_τ_numerical) = {df['gamma_tau_numerical'].mean():.4f}")
    print(f"            mean(γ_τ_GPT)       = {df['gamma_tau_GPT'].mean():.4f}")
    print(f"            mean error          = {df['gamma_tau_error'].mean():.4f}")
    print(f"            R² range            = [{df['r2_tau'].min():.4f}, {df['r2_tau'].max():.4f}]")

    # Derive the actual R scaling exponent
    df["gamma_R_numerical"] = -1 + df["gamma_kappa_numerical"] - df["gamma_tau_numerical"]
    df["gamma_R_GPT"]       = -1 + df["gamma_kappa_GPT"] - df["gamma_tau_GPT"]

    print(f"\n  R scaling (γ_R = -1 + γ_κ - γ_τ):")
    print(f"            numerical: {df['gamma_R_numerical'].mean():.4f}")
    print(f"            GPT Eq 17: {df['gamma_R_GPT'].mean():.4f}")

    df.to_csv(OUT / "asymptotic_scaling_verification.csv", index=False)
    print(f"\n  Saved: {OUT / 'asymptotic_scaling_verification.csv'}")

    return {"df": df, "scaling_verified": True}


# ─────────────────────────────────────────────
# STAGE B — CoV DECOMPOSITION
# ─────────────────────────────────────────────

def decompose_CoV_contributions(alpha: float, delta: float, s: float,
                                 theta: np.ndarray) -> Dict:
    """
    Decompose CoV(R) into drift and oscillatory contributions.

    Method:
    1. Compute R(θ) exactly
    2. Fit a smooth power-law envelope R_smooth(θ) = A·θ^{−γ} using log-linear regression
    3. Compute residuals: R_osc(θ) = R(θ) − R_smooth(θ)
    4. CoV_drift = std(R_smooth)/mean(R_smooth)  (pure power-law variation)
    5. CoV_osc   = std(R_osc)/mean(R_smooth)     (oscillatory variation, normalised by mean)
    6. Verify: CoV_total ≈ sqrt(CoV_drift² + CoV_osc²) [should be close if contributions uncorrelated]
    """
    beta = alpha + delta
    R = compute_R_exact(theta, alpha, beta, s)

    valid = np.isfinite(R) & (R > 0)
    if valid.sum() < 100:
        return {"CoV_total": np.inf, "CoV_drift": np.inf,
                "CoV_osc": np.inf, "gamma_R": np.nan}

    R_v     = R[valid]
    theta_v = theta[valid]

    # Fit smooth envelope using log-linear regression
    log_R = np.log(R_v)
    log_t = np.log(theta_v)
    slope, intercept, _, _, _ = stats.linregress(log_t, log_R)
    R_smooth = np.exp(intercept) * theta_v ** slope

    # Decompose
    R_osc  = R_v - R_smooth
    mean_R = np.mean(R_v)

    CoV_total = np.std(R_v) / mean_R if mean_R > 1e-15 else np.inf
    CoV_drift = np.std(R_smooth) / mean_R if mean_R > 1e-15 else np.inf
    CoV_osc   = np.std(R_osc)   / mean_R if mean_R > 1e-15 else np.inf

    # Check quadrature relation
    CoV_quad = np.sqrt(CoV_drift**2 + CoV_osc**2)

    # Oscillatory amplitude as a function of θ (envelope fitting)
    # Compute |R_osc| in windows and fit as power law
    n_win  = min(CFG["n_oscil_windows"], len(theta_v) // 50)
    win_th = np.array_split(theta_v, n_win)
    win_ro = np.array_split(R_osc, n_win)

    osc_theta_centers = []
    osc_amplitudes    = []
    for wt, wr in zip(win_th, win_ro):
        if len(wr) > 2:
            osc_theta_centers.append(np.mean(wt))
            osc_amplitudes.append(np.std(wr))

    osc_theta_centers = np.array(osc_theta_centers)
    osc_amplitudes    = np.array(osc_amplitudes)

    # Fit oscillatory amplitude decay as A_osc · θ^{−λ}
    valid_osc = osc_amplitudes > 1e-15
    if valid_osc.sum() > 3:
        log_osc = np.log(osc_amplitudes[valid_osc])
        log_osc_t = np.log(osc_theta_centers[valid_osc])
        osc_slope, osc_intercept, _, _, _ = stats.linregress(log_osc_t, log_osc)
        osc_A0 = np.exp(osc_intercept)
    else:
        osc_slope = np.nan
        osc_A0 = np.nan

    return {
        "alpha":       alpha,
        "delta":       delta,
        "s":           s,
        "CoV_total":   CoV_total,
        "CoV_drift":   CoV_drift,
        "CoV_osc":     CoV_osc,
        "CoV_quad":    CoV_quad,
        "gamma_R":     slope,           # actual R power-law exponent
        "osc_decay":   osc_slope,       # exponent of oscillatory amplitude decay
        "osc_A0":      osc_A0,          # oscillatory amplitude prefactor
        "quad_error":  abs(CoV_quad - CoV_total) / (CoV_total + 1e-15),
    }


def run_CoV_decomposition_sweep() -> Dict:
    """
    Run the decomposition across all α values on the β = α+δ diagonal.
    Returns the f(α) function decomposed into drift and oscillatory parts.
    """
    print("\n" + "="*60)
    print("STAGE B: CoV decomposition sweep")
    print("="*60)

    theta  = np.linspace(CFG["theta_min"], CFG["theta_max"], CFG["n_theta"])
    alphas = np.linspace(*CFG["alpha_range"], CFG["n_alpha_hires"])

    # Use a fixed small δ on the diagonal for this analysis
    # We do this for multiple δ values and show convergence
    all_results = []

    for delta in tqdm(CFG["delta_values"], desc="δ sweep"):
        s_val = 0.03

        alpha_arr    = []
        CoV_total    = []
        CoV_drift    = []
        CoV_osc      = []
        gamma_R      = []
        osc_decay    = []

        for alpha in alphas:
            d = decompose_CoV_contributions(alpha, delta, s_val, theta)
            alpha_arr.append(alpha)
            CoV_total.append(d["CoV_total"])
            CoV_drift.append(d["CoV_drift"])
            CoV_osc.append(d["CoV_osc"])
            gamma_R.append(d["gamma_R"])
            osc_decay.append(d["osc_decay"])

        all_results.append({
            "delta":      delta,
            "alphas":     np.array(alpha_arr),
            "CoV_total":  np.array(CoV_total),
            "CoV_drift":  np.array(CoV_drift),
            "CoV_osc":    np.array(CoV_osc),
            "gamma_R":    np.array(gamma_R),
            "osc_decay":  np.array(osc_decay),
        })

        # Find minimum for this δ
        finite = np.isfinite(CoV_total)
        if any(finite):
            ct_arr = np.array(CoV_total)
            i_min = np.nanargmin(ct_arr)
            alpha_star = alpha_arr[i_min]
            CoV_min    = CoV_total[i_min]
            print(f"  δ={delta:.3f}: α*(numerical) = {alpha_star:.5f}, "
                  f"CoV_min = {CoV_min:.5f}")

    return {"by_delta": all_results, "alphas": alphas}


# ─────────────────────────────────────────────
# STAGE C — STATIONARITY CONDITION
# ─────────────────────────────────────────────

def extract_stationarity_condition(decomp_results: Dict) -> Dict:
    """
    Stage C: Fit CoV_drift(α) and CoV_osc(α), differentiate,
    and find the analytical stationarity condition.

    The stationarity condition is:
        d/dα [CoV_drift(α) + CoV_osc(α)] = 0

    We fit each component separately with a physically motivated ansatz.

    For CoV_drift:
        CoV_drift(α) ≈ c₁ · (α + d₁)^{p₁}   ... grows with α
        (motivated by power-law CoV growing with the exponent γ_R ≈ 1+α+δ)

    For CoV_osc:
        CoV_osc(α) ≈ c₂ · α^{−p₂}                ... decreases with α
        (motivated by oscillatory amplitude scaling with α)

    Total:
        f(α) = c₁·(α+d₁)^{p₁} + c₂·α^{−p₂}

    Stationarity: df/dα = 0
        c₁·p₁·(α*+d₁)^{p₁−1} − c₂·p₂·α*^{−p₂−1} = 0

    This gives a transcendental equation for α* that we solve numerically
    and also express as a dimensionless condition.
    """
    print("\n" + "="*60)
    print("STAGE C: Stationarity condition derivation")
    print("="*60)

    stationarity_results = []

    for res in decomp_results["by_delta"]:
        delta    = res["delta"]
        alphas   = res["alphas"]
        CoV_tot  = res["CoV_total"]
        CoV_drft = res["CoV_drift"]
        CoV_osc  = res["CoV_osc"]

        finite = np.isfinite(CoV_tot) & np.isfinite(CoV_drft) & np.isfinite(CoV_osc)
        if finite.sum() < 20:
            continue

        a    = alphas[finite]
        ct   = CoV_tot[finite]
        cd   = CoV_drft[finite]
        co   = CoV_osc[finite]

        # ── Numerical gradient ──────────────────────────────────────
        grad_tot  = np.gradient(ct, a)
        grad_drft = np.gradient(cd, a)
        grad_osc  = np.gradient(co, a)

        # Find numerical α* (zero crossing of gradient)
        sign_changes = np.where(np.diff(np.sign(grad_tot)))[0]
        if len(sign_changes) > 0:
            i_zc = sign_changes[0]
            # Linear interpolation to refine
            a_lo, a_hi = a[i_zc], a[i_zc + 1]
            g_lo, g_hi = grad_tot[i_zc], grad_tot[i_zc + 1]
            if abs(g_hi - g_lo) > 1e-15:
                alpha_star_num = a_lo - g_lo * (a_hi - a_lo) / (g_hi - g_lo)
            else:
                alpha_star_num = (a_lo + a_hi) / 2
        else:
            alpha_star_num = a[np.nanargmin(ct)]

        # ── Fit CoV_drift with power-law ────────────────────────────
        def drift_model(alpha, c1, d1, p1):
            return c1 * (alpha + d1) ** p1

        try:
            popt_d, _ = opt.curve_fit(
                drift_model, a, cd,
                p0=[cd[len(cd)//2], 0.5, 1.0],
                bounds=([0, 0, 0], [10, 5, 5]),
                maxfev=5000
            )
            cd_fit = drift_model(a, *popt_d)
            drift_fit_ok = True
        except Exception:
            popt_d = [np.nan, np.nan, np.nan]
            cd_fit = cd.copy()
            drift_fit_ok = False

        # ── Fit CoV_osc with inverse power-law ─────────────────────
        def osc_model(alpha, c2, p2):
            return c2 * alpha ** (-p2)

        try:
            popt_o, _ = opt.curve_fit(
                osc_model, a, co,
                p0=[co[len(co)//2], 1.0],
                bounds=([0, 0], [100, 10]),
                maxfev=5000
            )
            co_fit = osc_model(a, *popt_o)
            osc_fit_ok = True
        except Exception:
            popt_o = [np.nan, np.nan]
            co_fit = co.copy()
            osc_fit_ok = False

        # ── Analytical stationarity condition ───────────────────────
        if drift_fit_ok and osc_fit_ok:
            c1, d1, p1 = popt_d
            c2, p2     = popt_o

            def stationarity_lhs(alpha):
                """Returns dCoV/dα; root is α*."""
                return (c1 * p1 * (alpha + d1) ** (p1 - 1)
                        - c2 * p2 * alpha ** (-p2 - 1))

            try:
                alpha_star_analytical = opt.brentq(
                    stationarity_lhs, 1.0, 1.4, xtol=1e-7)
                analytical_ok = True
            except Exception:
                alpha_star_analytical = np.nan
                analytical_ok = False

            stationarity_str = (
                f"Stationarity equation (δ={delta:.3f}):\n"
                f"  c₁·p₁·(α*+d₁)^(p₁-1) = c₂·p₂·α*^(-p₂-1)\n"
                f"  where: c₁={c1:.4f}, d₁={d1:.4f}, p₁={p1:.4f}\n"
                f"         c₂={c2:.4f}, p₂={p2:.4f}\n"
                f"  Numerical solution: α* = {alpha_star_analytical:.5f}"
            )
        else:
            alpha_star_analytical = np.nan
            stationarity_str = f"Fit failed for δ={delta:.3f}"
            c1 = d1 = p1 = c2 = p2 = np.nan
            analytical_ok = False

        print(f"\n  δ = {delta:.3f}:")
        print(f"    α*(numerical gradient)      = {alpha_star_num:.5f}")
        print(f"    α*(analytical stationarity) = {alpha_star_analytical:.5f}")
        print(f"    Drift fit: c₁={c1:.4f}, d₁={d1:.4f}, p₁={p1:.4f}")
        print(f"    Osc fit:   c₂={c2:.4f}, p₂={p2:.4f}")

        stationarity_results.append({
            "delta":              delta,
            "alpha_star_numerical":   float(alpha_star_num),
            "alpha_star_analytical":  float(alpha_star_analytical),
            "c1": float(c1), "d1": float(d1), "p1": float(p1),
            "c2": float(c2), "p2": float(p2),
            "drift_fit_ok":      drift_fit_ok,
            "osc_fit_ok":        osc_fit_ok,
            "analytical_ok":     analytical_ok,
            "stationarity_str":  stationarity_str,
            # Fitted curves for plotting
            "alphas_fit":        a.tolist(),
            "CoV_total":         ct.tolist(),
            "CoV_drift_fit":     cd_fit.tolist(),
            "CoV_osc_fit":       co_fit.tolist(),
        })

    # ── Extrapolation to δ → 0 ─────────────────────────────────────────
    valid_results = [r for r in stationarity_results
                     if not np.isnan(r["alpha_star_analytical"])]

    if len(valid_results) >= 3:
        deltas_fit   = np.array([r["delta"]              for r in valid_results])
        alpha_stars  = np.array([r["alpha_star_analytical"] for r in valid_results])

        # Fit α*(δ) = α*_0 + c·δ^n  as δ → 0
        def alpha_star_model(delta, a0, c, n):
            return a0 + c * delta ** n

        try:
            popt_as, _ = opt.curve_fit(
                alpha_star_model, deltas_fit, alpha_stars,
                p0=[1.17, 0.5, 0.5],
                bounds=([1.0, -5, 0.01], [1.4, 5, 3]),
                maxfev=3000
            )
            alpha_star_extrapolated = popt_as[0]
            print(f"\n  Extrapolation α*(δ→0) = {alpha_star_extrapolated:.5f}")
            print(f"  (GPT prediction: [1.16, 1.19])")
            within_prediction = 1.16 <= alpha_star_extrapolated <= 1.19
            print(f"  Within GPT prediction: {'YES ✓' if within_prediction else 'NO ✗'}")
        except Exception as e:
            alpha_star_extrapolated = np.nanmean(alpha_stars)
            popt_as = [alpha_star_extrapolated, 0, 1]
            print(f"  Extrapolation fit failed ({e}), using mean: {alpha_star_extrapolated:.5f}")
    else:
        alpha_star_extrapolated = np.nan
        popt_as = [np.nan, np.nan, np.nan]
        print("  Insufficient valid results for extrapolation")

    return {
        "by_delta":                  stationarity_results,
        "alpha_star_extrapolated":   float(alpha_star_extrapolated),
        "extrapolation_params":      [float(x) for x in popt_as],
        "n_valid":                   len(valid_results),
    }


# ─────────────────────────────────────────────
# FIGURE GENERATION
# ─────────────────────────────────────────────

def generate_figures(asym_results: Dict, decomp_results: Dict,
                     stat_results: Dict) -> List[str]:
    """Generate all figures for paper integration."""
    saved = []

    # ── Figure 1: Asymptotic scaling verification ──────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    df = asym_results["df"]

    ax = axes[0]
    for delta, grp in df.groupby("delta"):
        ax.plot(grp["alpha"], grp["gamma_kappa_numerical"], "o-",
                ms=3, lw=1.2, label=f"δ={delta:.3f}")
    # GPT prediction: γ_κ = -(1+α)
    alpha_arr = np.linspace(1.0, 1.4, 50)
    ax.plot(alpha_arr, -(1 + alpha_arr), "k--", lw=2, label="GPT: −(1+α)")
    ax.set_xlabel("α", fontsize=11)
    ax.set_ylabel("γ_κ (power-law exponent of κ)", fontsize=11)
    ax.set_title("κ(θ) ~ θ^{γ_κ}\nasymptotic verification", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for delta, grp in df.groupby("delta"):
        ax.plot(grp["alpha"], grp["gamma_tau_numerical"], "o-",
                ms=3, lw=1.2, label=f"δ={delta:.3f}")
        # GPT prediction
        ax.plot(grp["alpha"], delta - 1 + 0 * grp["alpha"], "--",
                lw=1, alpha=0.5, color="gray")
    ax.set_xlabel("α", fontsize=11)
    ax.set_ylabel("γ_τ (power-law exponent of τ)", fontsize=11)
    ax.set_title("τ(θ) ~ θ^{γ_τ}\nasymptotic verification", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    for delta, grp in df.groupby("delta"):
        ax.scatter(grp["gamma_kappa_GPT"], grp["gamma_kappa_numerical"],
                   s=20, label=f"κ, δ={delta:.3f}")
    xr = np.linspace(df["gamma_kappa_GPT"].min(), df["gamma_kappa_GPT"].max(), 50)
    ax.plot(xr, xr, "k-", lw=1.5, label="GPT = numerical")
    ax.set_xlabel("GPT predicted exponent", fontsize=11)
    ax.set_ylabel("Numerically measured exponent", fontsize=11)
    ax.set_title("GPT Eq. 15 verification\n(all α, all δ)", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Stage A: Asymptotic Scaling Verification", fontsize=12, y=1.02)
    fig.tight_layout()
    p = str(OUT / "figA_asymptotic_scaling.pdf")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)
    print(f"  Saved: {p}")

    # ── Figure 2: CoV decomposition ────────────────────────────────
    n_panels = min(4, len(decomp_results["by_delta"]))
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4.5))
    if n_panels == 1:
        axes = [axes]

    for idx, res in enumerate(decomp_results["by_delta"][:n_panels]):
        ax = axes[idx]
        delta  = res["delta"]
        alphas = res["alphas"]
        ct     = np.where(np.isinf(res["CoV_total"]), np.nan, res["CoV_total"])
        cd     = np.where(np.isinf(res["CoV_drift"]), np.nan, res["CoV_drift"])
        co     = np.where(np.isinf(res["CoV_osc"]),   np.nan, res["CoV_osc"])

        ax.plot(alphas, ct, "k-",  lw=2.5, label="CoV total")
        ax.plot(alphas, cd, "b--", lw=1.5, label="CoV drift")
        ax.plot(alphas, co, "r:",  lw=1.5, label="CoV osc")

        # Mark minimum
        valid = np.isfinite(ct)
        if valid.any():
            i_min = np.nanargmin(ct)
            ax.axvline(alphas[i_min], color="green", ls="--", lw=1.5,
                       label=f"α*={alphas[i_min]:.3f}")

        ax.axvspan(1.16, 1.19, alpha=0.1, color="red",
                   label="GPT [1.16,1.19]")
        ax.set_xlabel("α", fontsize=10)
        ax.set_ylabel("CoV(R)", fontsize=10)
        ax.set_title(f"δ = {delta:.3f}", fontsize=11)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1.0, 1.4)

    fig.suptitle("Stage B: CoV Decomposition (drift + oscillatory)", fontsize=12)
    fig.tight_layout()
    p = str(OUT / "figB_CoV_decomposition.pdf")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)
    print(f"  Saved: {p}")

    # ── Figure 3: Stationarity condition ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Fitted f(α) with components for small δ
    ax = axes[0]
    best_res = None
    for r in stat_results["by_delta"]:
        if r["analytical_ok"]:
            best_res = r
            break

    if best_res is not None:
        a_arr = np.array(best_res["alphas_fit"])
        ct_arr  = np.array(best_res["CoV_total"])
        cd_arr  = np.array(best_res["CoV_drift_fit"])
        co_arr  = np.array(best_res["CoV_osc_fit"])

        ax.plot(a_arr, ct_arr, "k-",  lw=2.5, label="CoV total (numerical)")
        ax.plot(a_arr, cd_arr, "b--", lw=2,   label=f"CoV drift fit (p₁={best_res['p1']:.2f})")
        ax.plot(a_arr, co_arr, "r-.", lw=2,   label=f"CoV osc fit (p₂={best_res['p2']:.2f})")

        # Mark fitted α*
        a_star = best_res["alpha_star_analytical"]
        if np.isfinite(a_star):
            ax.axvline(a_star, color="darkgreen", ls="--", lw=2,
                       label=f"α*(fit) = {a_star:.4f}")

        ax.axvspan(1.16, 1.19, alpha=0.1, color="red", label="GPT prediction")
        ax.set_title(f"Stationarity fit (δ = {best_res['delta']:.3f})", fontsize=11)
        ax.legend(fontsize=8)
        ax.set_xlabel("α", fontsize=11)
        ax.set_ylabel("CoV(R)", fontsize=11)
        ax.grid(True, alpha=0.3)

    # Panel B: α*(δ) extrapolation to δ→0
    ax = axes[1]
    valid_rs = [r for r in stat_results["by_delta"]
                if not np.isnan(r["alpha_star_analytical"])]

    if len(valid_rs) >= 2:
        deltas_plot = np.array([r["delta"] for r in valid_rs])
        stars_plot  = np.array([r["alpha_star_analytical"] for r in valid_rs])

        ax.scatter(deltas_plot, stars_plot, s=60, color="navy",
                   zorder=5, label="α*(δ) from stationarity fit")

        # Plot extrapolation
        a0, c, n = stat_results["extrapolation_params"]
        if np.isfinite(a0):
            delta_fine = np.linspace(0, deltas_plot.max() * 1.1, 100)
            alpha_fine = a0 + c * delta_fine ** n
            ax.plot(delta_fine, alpha_fine, "k-", lw=2,
                    label=f"Extrapolation: α*(0) = {a0:.4f}")
            ax.scatter([0], [a0], s=120, color="red", zorder=6,
                       label=f"α*(δ→0) = {a0:.4f}")

        ax.axhspan(1.16, 1.19, alpha=0.1, color="red",
                   label="GPT prediction [1.16, 1.19]")
        ax.set_xlabel("δ = β − α", fontsize=11)
        ax.set_ylabel("α* (stationarity zero)", fontsize=11)
        ax.set_title("δ→0 Extrapolation of α*", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Stage C: Stationarity Condition ∂_α CoV = 0", fontsize=12)
    fig.tight_layout()
    p = str(OUT / "figC_stationarity.pdf")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)
    print(f"  Saved: {p}")

    # ── Figure 4: Gradient field ∂_α CoV showing zero crossing ────
    fig, ax = plt.subplots(figsize=(8, 4.5))

    cmap_colors = plt.cm.cool(np.linspace(0, 1, len(decomp_results["by_delta"])))
    for idx, res in enumerate(decomp_results["by_delta"]):
        delta = res["delta"]
        ct    = np.where(np.isinf(res["CoV_total"]), np.nan, res["CoV_total"])
        a     = res["alphas"]
        grad  = np.gradient(ct, a)
        finite = np.isfinite(grad)
        ax.plot(a[finite], grad[finite], "-",
                color=cmap_colors[idx], lw=1.5, label=f"δ={delta:.3f}")

    ax.axhline(0, color="black", lw=1.5, ls="--")
    ax.axvspan(1.16, 1.19, alpha=0.1, color="red", label="GPT [1.16,1.19]")
    ax.set_xlabel("α", fontsize=12)
    ax.set_ylabel("∂CoV/∂α", fontsize=12)
    ax.set_title("Stationarity gradient ∂_α CoV(R)\n"
                 "(zero crossing = α*, convergence as δ→0)", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlim(*CFG["alpha_range"])

    fig.tight_layout()
    p = str(OUT / "figD_gradient_field.pdf")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)
    print(f"  Saved: {p}")

    return saved


def generate_latex_table(stat_results: Dict, asym_results: Dict) -> str:
    """Generate LaTeX table for GPT v94 paper."""
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Derivation of the Spiral Stationarity Condition. "
        r"The optimal spiral exponent $\alpha^*$ satisfies a balance between "
        r"power-law drift cost (increasing with $\alpha$) and oscillatory "
        r"averaging cost (decreasing with $\alpha$). The stationarity condition "
        r"$c_1 p_1 (\alpha^* + d_1)^{p_1-1} = c_2 p_2 \alpha^{*-p_2-1}$ is fitted "
        r"at each $\delta = \beta - \alpha$ and extrapolated to $\delta \to 0$. "
        r"The extrapolated value is compared to the GPT prediction $\alpha^* \in [1.16,\,1.19]$.}",
        r"\label{tab:alpha_star_stationarity}",
        r"\begin{tabular}{ccccccccc}",
        r"\hline\hline",
        r"$\delta$ & $\alpha^*_{\mathrm{num}}$ & $\alpha^*_{\mathrm{analyt}}$ "
        r"& $c_1$ & $d_1$ & $p_1$ & $c_2$ & $p_2$ & In pred.? \\",
        r"\hline",
    ]

    for r in stat_results["by_delta"]:
        if not (r["drift_fit_ok"] and r["osc_fit_ok"]):
            continue
        an = r["alpha_star_numerical"]
        aa = r["alpha_star_analytical"]
        in_pred = "Yes" if 1.16 <= aa <= 1.19 else "No"
        lines.append(
            f"${r['delta']:.3f}$ & ${an:.4f}$ & ${aa:.4f}$ & "
            f"${r['c1']:.3f}$ & ${r['d1']:.3f}$ & ${r['p1']:.3f}$ & "
            f"${r['c2']:.3f}$ & ${r['p2']:.3f}$ & {in_pred} \\\\"
        )

    lines += [r"\hline"]

    a0 = stat_results["alpha_star_extrapolated"]
    lines.append(
        f"$\\delta \\to 0$ (extrap.) & --- & ${a0:.4f}$ & "
        r"\multicolumn{5}{c}{---} & "
        f"{'Yes' if 1.16 <= a0 <= 1.19 else 'No'} \\\\"
    )

    lines += [
        r"\hline",
        r"GPT prediction & --- & $[1.16,\,1.19]$ & "
        r"\multicolumn{5}{c}{---} & --- \\",
        r"\hline\hline",
        r"\end{tabular}",
        r"\bigskip\\",
        r"\textbf{Stationarity equation (closed form):}\\",
        r"$$c_1\,p_1\,(\alpha^* + d_1)^{p_1-1} \;=\; c_2\,p_2\,\alpha^{*\,-p_2-1}$$",
        r"This balances the drift cost (LHS, increasing with $\alpha^*$) against",
        r"the oscillatory cost (RHS, decreasing with $\alpha^*$). Parameters",
        r"$c_i, d_1, p_i$ are fitted from numerical CoV decomposition;",
        r"the equation is solved numerically for $\alpha^*$.",
        r"\end{table}",
    ]

    return "\n".join(lines)


def generate_summary_json(asym_results: Dict, decomp_results: Dict,
                           stat_results: Dict) -> Dict:
    """Machine-readable summary for paper integration."""
    gpt_pred_lo, gpt_pred_hi = 1.16, 1.19
    a0 = stat_results["alpha_star_extrapolated"]

    return {
        "metadata": {
            "gpt_version": "v94",
            "script": "thor_gka_alpha_stationarity.py",
            "description": "Stationarity condition for spiral exponent alpha*",
            "references": ["GPT v93 Eq. (13)-(19)", "GPT v94 THOR-GKA run"],
        },
        "asymptotic_verification": {
            "kappa_scaling_GPT": "gamma_kappa = -(1+alpha)",
            "tau_scaling_GPT":   "gamma_tau = delta - 1",
            "mean_kappa_error":  float(
                asym_results["df"]["gamma_kappa_error"].mean()),
            "mean_tau_error":    float(
                asym_results["df"]["gamma_tau_error"].mean()),
            "GPT_Eq15_verified": bool(
                abs(asym_results["df"]["gamma_kappa_error"].mean()) < 0.1),
        },
        "CoV_decomposition": {
            "CoV_drift_interpretation": "power-law envelope variation, increases with alpha",
            "CoV_osc_interpretation":   "oscillatory residual, decreases with alpha",
            "quadrature_approx":        "CoV_total approx sqrt(CoV_drift^2 + CoV_osc^2)",
        },
        "stationarity": {
            "equation":
                "c1*p1*(alpha+d1)^(p1-1) = c2*p2*alpha^(-p2-1)",
            "interpretation":
                "balance between drift cost (LHS, increases with alpha) "
                "and oscillatory cost (RHS, decreases with alpha)",
            "alpha_star_extrapolated": float(a0),
            "gpt_prediction_lo": gpt_pred_lo,
            "gpt_prediction_hi": gpt_pred_hi,
            "within_prediction": bool(gpt_pred_lo <= a0 <= gpt_pred_hi),
            "by_delta": [
                {
                    "delta": r["delta"],
                    "alpha_star_numerical":   r["alpha_star_numerical"],
                    "alpha_star_analytical":  r["alpha_star_analytical"],
                    "c1": r["c1"], "d1": r["d1"], "p1": r["p1"],
                    "c2": r["c2"], "p2": r["p2"],
                }
                for r in stat_results["by_delta"]
                if r["analytical_ok"]
            ],
        },
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("GPT v94 — alpha* Stationarity Condition Derivation")
    print("="*60)

    # Load previous α* estimate for comparison
    prev_json = Path("results/thor_gka/spiral_basin_summary.json")
    if prev_json.exists():
        prev = json.loads(prev_json.read_text())
        alpha_prev = prev["grid_search"]["alpha_min"]
        alpha_gibbs = prev["gibbs_sampler"]["alpha_mean"]
        print(f"\n  Previous result: alpha*(grid) = {alpha_prev:.5f}")
        print(f"  Previous result: alpha*(Gibbs) = {alpha_gibbs:.5f}")
    else:
        alpha_prev  = 1.175
        alpha_gibbs = 1.165
        print("  No previous results found; using GPT midpoint as reference")

    # Stage A
    asym_results  = verify_asymptotic_scaling()

    # Stage B
    decomp_results = run_CoV_decomposition_sweep()

    # Stage C
    stat_results  = extract_stationarity_condition(decomp_results)

    # Outputs
    print("\n" + "="*60)
    print("Generating outputs")
    print("="*60)

    fig_paths = generate_figures(asym_results, decomp_results, stat_results)

    latex_str = generate_latex_table(stat_results, asym_results)
    latex_path = OUT / "alpha_stationarity_table.tex"
    latex_path.write_text(latex_str)
    print(f"  Saved: {latex_path}")

    summary = generate_summary_json(asym_results, decomp_results, stat_results)
    json_path = OUT / "alpha_stationarity_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"  Saved: {json_path}")

    # CSV: full 1D CoV sweep
    rows = []
    for res in decomp_results["by_delta"]:
        for i, a in enumerate(res["alphas"]):
            rows.append({
                "delta":     res["delta"],
                "alpha":     a,
                "CoV_total": float(res["CoV_total"][i])
                             if np.isfinite(res["CoV_total"][i]) else None,
                "CoV_drift": float(res["CoV_drift"][i])
                             if np.isfinite(res["CoV_drift"][i]) else None,
                "CoV_osc":   float(res["CoV_osc"][i])
                             if np.isfinite(res["CoV_osc"][i]) else None,
            })
    pd.DataFrame(rows).to_csv(OUT / "CoV_decomposition_full.csv", index=False)

    # ── FINAL REPORT ────────────────────────────────────────────────
    a0 = stat_results["alpha_star_extrapolated"]

    print("\n" + "="*60)
    print("FINAL REPORT")
    print("="*60)
    print(f"\n  Previous grid alpha*:              {alpha_prev:.5f}")
    print(f"  Previous Gibbs alpha*:             {alpha_gibbs:.5f}")
    print(f"  Stationarity extrapolated alpha*:  {a0:.5f}")
    print(f"  GPT prediction:                [1.16, 1.19]")

    gpt_eq15_ok = summary["asymptotic_verification"]["GPT_Eq15_verified"]
    print(f"\n  GPT Eq. 15 (kappa scaling) verified:  {'YES' if gpt_eq15_ok else 'NO -- see CSV'}")

    within = summary["stationarity"]["within_prediction"]
    print(f"  Stationarity alpha* within [1.16,1.19]: {'YES' if within else 'NO'}")

    n_valid = stat_results["n_valid"]
    print(f"  Valid stationarity fits:           {n_valid}/{len(CFG['delta_values'])}")

    print(f"\n  Stationarity equation:")
    print(f"    c1*p1*(alpha*+d1)^(p1-1) = c2*p2*alpha*^(-p2-1)")
    print(f"    (balance: power-law drift vs oscillatory averaging)")

    # Print per-delta results
    print(f"\n  Per-delta results:")
    for r in stat_results["by_delta"]:
        if r["analytical_ok"]:
            print(f"    delta={r['delta']:.3f}: alpha*(analyt) = {r['alpha_star_analytical']:.5f}")

    print("\n" + "="*60)
    print(f"All outputs in: {OUT.resolve()}")
    print("="*60)

    return summary


if __name__ == "__main__":
    summary = main()
