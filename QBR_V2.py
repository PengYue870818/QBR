import os
import csv
import copy
import json
import traceback
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HBAR = 1.054571817e-34
K_B = 1.380649e-23
M_RB = 1.4431609e-25

plt.rcParams.update({
    "figure.max_open_warning": 0,
    "font.family": ["Times New Roman", "DejaVu Serif"],
    "font.size": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "mathtext.fontset": "stix",
    "text.usetex": False,
    "axes.unicode_minus": False,
})

PENDING_FIGS = []

def ensure_dir(directory):
    if directory:
        os.makedirs(directory, exist_ok=True)
    return directory

def fig_prefix(outdir, tag):
    return os.path.join(outdir, tag)

def trapz(y, x, axis=-1):
    function = getattr(np, "trapezoid", None)
    if function is None:
        function = np.trapz
    return function(
        np.asarray(y),
        np.asarray(x, dtype=float),
        axis=axis,
    )

def integrate2d(f, x, y):
    f = np.asarray(f, dtype=float)
    if f.shape != (len(y), len(x)):
        raise ValueError("Phase-space array must have shape (len(eta), len(xi))")
    return float(trapz(trapz(f, x, axis=1), y, axis=0))

def cumulative_trapezoid(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.ndim != 1 or y.shape != x.shape or len(x) < 2:
        raise ValueError("Invalid cumulative quadrature arrays")
    return np.concatenate((
        [0.0],
        np.cumsum(0.5 * (y[:-1] + y[1:]) * np.diff(x)),
    ))

def quadrature_weights(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Quadrature grid must be strictly increasing")
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights

def save_csv(path, headers, columns):
    if len(headers) != len(columns):
        raise ValueError("Header and column counts differ")
    ensure_dir(os.path.dirname(path))
    arrays = [
        np.asarray(column, dtype=object).reshape(-1)
        for column in columns
    ]
    n_rows = max((len(array) for array in arrays), default=0)
    expanded = []
    for array in arrays:
        if len(array) == n_rows:
            expanded.append(array)
        elif len(array) == 1:
            expanded.append(np.repeat(array, n_rows))
        else:
            raise ValueError("CSV column length mismatch")
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in zip(*expanded):
            writer.writerow([
                value.item() if isinstance(value, np.generic) else value
                for value in row
            ])

def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value

def save_json(path, data):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            json_safe(data),
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

def save_summary(cfg, tag, data):
    save_csv(
        fig_prefix(cfg.outdir, tag + ".csv"),
        ["quantity", "value"],
        [list(data.keys()), list(data.values())],
    )
    save_json(fig_prefix(cfg.outdir, tag + ".json"), data)

def queue_fig(fig, path):
    ensure_dir(os.path.dirname(path))
    PENDING_FIGS.append((fig, path))

def flush_all_figs():
    failures = []
    while PENDING_FIGS:
        fig, path = PENDING_FIGS.pop(0)
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        except Exception as error:
            failure_path = path + ".error.txt"
            try:
                with open(failure_path, "w", encoding="utf-8") as handle:
                    handle.write(traceback.format_exc())
            except Exception:
                pass
            failures.append((path, error))
        finally:
            plt.close(fig)
    if failures:
        message = "\n".join(
            f"{path}: {type(error).__name__}: {error}"
            for path, error in failures
        )
        raise RuntimeError("Figure export failed:\n" + message)

def style_axes(ax):
    ax.tick_params(direction="in", length=5, width=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

def safe_div(a, b):
    if not np.isfinite(a) or not np.isfinite(b) or b == 0.0:
        return np.nan
    return float(a / b)

def relative_error(a, b):
    if not np.isfinite(a) or not np.isfinite(b):
        return np.inf
    if b == 0.0:
        return 0.0 if a == 0.0 else np.inf
    return float(abs(a - b) / abs(b))

def relative_array_error(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Array shapes differ")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.inf
    scale = float(np.max(np.abs(b)))
    error = float(np.max(np.abs(a - b)))
    return error / scale if scale > 0 else (0.0 if error == 0 else np.inf)

def signed_normalize(values, denominator):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(denominator) or denominator == 0.0:
        return np.full_like(values, np.nan)
    return values / denominator

def linear_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("At least three paired samples are required")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Non-finite linear-fit input")
    x_mean = float(np.mean(x))
    x_scale = float(np.max(np.abs(x - x_mean)))
    y_scale = float(np.max(np.abs(y)))
    if x_scale == 0:
        raise ValueError("Constant independent variable")
    if y_scale == 0:
        return 0.0, 0.0, np.nan, 0.0, np.zeros_like(y)
    xs = (x - x_mean) / x_scale
    ys = y / y_scale
    matrix = np.column_stack((xs, np.ones_like(xs)))
    coefficients = np.linalg.lstsq(matrix, ys, rcond=None)[0]
    fitted_scaled = matrix @ coefficients
    residual_sum = float(np.sum((ys - fitted_scaled) ** 2))
    total_sum = float(np.sum((ys - np.mean(ys)) ** 2))
    slope = float(coefficients[0] * y_scale / x_scale)
    intercept = float(coefficients[1] * y_scale - slope * x_mean)
    r_squared = (
        1.0 - residual_sum / total_sum
        if total_sum > 0 else np.nan
    )
    variance = residual_sum / (len(x) - 2)
    slope_se = np.sqrt(variance / np.sum(xs ** 2)) * y_scale / x_scale
    ci95 = float(1.96 * slope_se)
    return slope, intercept, r_squared, ci95, fitted_scaled * y_scale

def filter_rectangular_double_sided(omega, delta_tau):
    omega = np.asarray(omega, dtype=float)
    return (
        float(delta_tau) ** 2
        * np.sinc(omega * float(delta_tau) / (2.0 * np.pi)) ** 2
    )

@dataclass
class TheoryConfig:
    T: float = 200e-9
    m: float = M_RB
    L_v: float = 10e-6
    v_loc: float = 2.0e-3
    v_group: float = 0.0
    delta_t: float = 3.0e-3
    psf_width: float = 0.2e-6
    V0_J: float = K_B * 0.39e-6
    x0: float = 5.0e-6
    Dpp_bg: float = 0.0
    Dxx_bg: float = 0.0
    Gamma_phi_bg: float = 1.0
    gamma_diss: float = 0.0
    alpha_coll: float = 2.0
    lambda_opt: float = 780e-9
    Gamma_s_const: float = 10.0
    kappa_phi_sq: float = 1.0
    omega_sys: float = np.nan
    c_kappa: float = np.nan
    sigma_G_phys_max_calibrated: float = np.nan
    band_limits_calibrated: bool = False
    v_eff_mode: str = "loc"
    J_n_eta: int = 8192
    J_eta_max: float = 14.0
    J_n_t: int = 4097
    g_mode: str = "zero"
    g_value: float = 0.0
    chi_use_total: bool = True
    kernel_sigma_xx_factor: float = 2.0
    psf_matched: bool = True
    density_mode: str = "normalized_gaussian"
    density_sigma_factor: float = 1.0
    potential_mode: str = "cubic"
    cubic_gamma: float = 27.68
    baseline_gaussian_A_eff: bool = True
    geometry_n: int = 5001
    geometry_aperture_sigma: float = 5.0
    geometry_rel_accept: float = 1e-5
    K_nonzero_threshold: float = 1e-12
    N_windows: int = 1
    gap_time: float = 0.0
    tau_mem: float = 0.1e-3
    c_rel_rate: float = 10.0
    sigmaG_rel_rate: float = 0.0
    rho_perp_L2: float = np.nan
    W0_L2_sup: float = np.nan
    W0_proj0_L2: float = np.nan
    N_xi_sup: float = np.nan
    kappa_eta_IR: float = 1.0
    n0_change_L2_sup: float = np.nan
    C_proj: float = np.nan
    C_adj: float = np.nan
    C_shape: float = np.nan
    C_freeze: float = np.nan
    E_chi_bound_dimless: float = np.nan
    finite_window_bound_dimless: float = np.nan
    finite_window_bound_source: str = ""
    enable_remainder_proxy: bool = False
    remainder_proxy_source: str = ""
    measured_delta_eta_total: float = np.nan
    calibrated_delta_eta0: float = np.nan
    classical_baseline_source: str = ""
    outdir: str = "figs_qbr_dimensionless"
    seed: int = 0
    slope_thresh: float = 4.0
    flatness_accept: float = 0.10
    flatness_g_accept: float = 0.10
    remainder_accept: float = 0.05
    fit_R2_accept: float = 0.98
    fit_slope_rel_accept: float = 0.10
    algebraic_slope_rel_accept: float = 1e-10
    env_K_rel_accept: float = 1e-12
    env_reduced_rel_accept: float = 1e-10
    chi_series_rel_accept: float = 0.15
    kernel_abs_accept: float = 1e-9
    direct_linearity_accept: float = 8e-3
    direct_mass_accept: float = 8e-3
    convergence_accept: float = 5e-3
    psf_norm_mode: str = "L2"
    scan_delta_points: int = 31
    scan_eps2_points: int = 31
    scan_K_points: int = 31
    delta_scan_min: float = 2.8e-4
    delta_scan_max: float = 2.0e-1
    eps2_scan_factor_min: float = 0.39
    eps2_scan_factor_max: float = 2.78
    K_scan_factor_min: float = 0.1
    K_scan_factor_max: float = 2.0
    K_scan_reference: float = np.nan
    K_scan_mode: str = "calibrated"
    env_scan_points: int = 13
    env_scan_factor_min: float = 0.15
    env_scan_factor_max: float = 3.0
    regime_delta_points: int = 28
    regime_env_points: int = 28
    regime_delta_min: float = 1.0e-3
    regime_delta_max: float = 8.0e-3
    target_snr: float = 1.0
    auto_adjust_band: bool = False
    direct_verify: bool = True
    direct_convergence: bool = True
    direct_mode: str = "independent_reduced"
    run_pde_diagnostic: bool = False
    independent_n_eta: int = 2001
    independent_eta_max: float = 14.0
    independent_n_t: int = 1025
    independent_gh_n: int = 64
    independent_K_legendre_n: int = 256
    independent_rel_accept: float = 5e-3
    pde_n_xi: int = 301
    pde_n_eta: int = 128
    pde_xi_half_width: float = 25.0
    pde_eta_max: float = 8.0
    pde_cfl: float = 0.04
    pde_max_steps: int = 200000
    pde_min_sigma_cells: float = 3.0
    pde_boundary_accept: float = 1e-5
    pde_domain_check: bool = True
    pde_source_tests: bool = True
    pde_refinement_factor: float = 4.0
    pde_refinement_radius_sigma: float = 6.0
    pde_source_filter_strength: float = 36.0
    pde_source_filter_power: int = 16
    pde_source_filter_sensitivity: tuple = (18.0, 36.0, 72.0)
    pde_convergence_levels: int = 3
    pde_domain_factor: float = 1.25
    omega_min: float = np.nan
    omega_max: float = np.nan
    precompute_band: bool = True
    precompute_band_use_manual: bool = False
    precompute_band_verbose: bool = True
    precompute_band_n_omega: int = 1201
    spectral_block_size: int = 128
    spectral_convention: str = "finite_window_even_extension"
    diagnostic_Omega_min: float = 1.11
    diagnostic_Omega_max: float = 424.67
    active_band: str = "conditioned_subband"
    conditioned_band_min_span: float = 0.10
    conditioned_band_scan_points: int = 31
    conditioned_band_start_points: int = 31
    conditioned_band_prefer_widest: bool = True
    subband_points: int = 17
    run_subband_scan: bool = True
    memory_ratio_accept: float = 0.1
    friction_proxy_accept: float = 0.1
    psf_ref_width_factor: float = 1.0

def validate_config(cfg):
    for name in (
        "T", "m", "L_v", "v_loc", "delta_t", "psf_width",
        "lambda_opt", "density_sigma_factor", "geometry_aperture_sigma",
        "J_eta_max", "independent_eta_max", "target_snr",
        "pde_xi_half_width", "pde_eta_max", "pde_refinement_factor",
        "pde_refinement_radius_sigma", "pde_domain_factor",
    ):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in (
        "Dpp_bg", "Dxx_bg", "Gamma_phi_bg", "gamma_diss",
        "alpha_coll", "Gamma_s_const", "kappa_phi_sq",
        "tau_mem", "c_rel_rate", "sigmaG_rel_rate",
    ):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if cfg.auto_adjust_band:
        raise ValueError("Automatic modification of physical inputs is disabled")
    if cfg.K_scan_mode != "calibrated":
        raise ValueError("This revision uses calibrated K in all scans")
    if cfg.psf_norm_mode not in ("L1", "L2"):
        raise ValueError("psf_norm_mode must be L1 or L2")
    if cfg.g_mode not in ("zero", "value", "auto_psf"):
        raise ValueError("Unknown g_mode")
    if cfg.direct_mode not in ("independent_reduced", "factorized", "raw_pde"):
        raise ValueError("Unknown direct_mode")
    if cfg.active_band not in (
        "diagnostic",
        "candidate",
        "operational",
        "conditioned_subband",
    ):
        raise ValueError("Unknown active_band")
    if cfg.spectral_convention != "finite_window_even_extension":
        raise ValueError("Unsupported spectral convention")
    if not 0 < cfg.diagnostic_Omega_min < cfg.diagnostic_Omega_max:
        raise ValueError("Invalid diagnostic band")
    if cfg.independent_gh_n < 8 or cfg.independent_gh_n > 100:
        raise ValueError("independent_gh_n must lie between 8 and 100")
    if cfg.pde_source_filter_strength < 0:
        raise ValueError("pde_source_filter_strength must be nonnegative")
    if cfg.pde_source_filter_power < 1:
        raise ValueError("pde_source_filter_power must be a positive integer")
    if cfg.pde_convergence_levels < 2:
        raise ValueError("pde_convergence_levels must be at least two")
    if cfg.pde_domain_factor <= 1:
        raise ValueError("pde_domain_factor must exceed one")
    if cfg.pde_refinement_factor < 1:
        raise ValueError("pde_refinement_factor must be at least one")
    if cfg.pde_refinement_radius_sigma < 1:
        raise ValueError("pde_refinement_radius_sigma must be at least one")
    minimums = {
        "J_n_eta": 64,
        "J_n_t": 17,
        "geometry_n": 101,
        "independent_n_eta": 101,
        "independent_n_t": 17,
        "independent_K_legendre_n": 16,
        "precompute_band_n_omega": 65,
        "spectral_block_size": 1,
        "scan_delta_points": 3,
        "scan_eps2_points": 3,
        "scan_K_points": 3,
        "env_scan_points": 3,
        "subband_points": 3,
        "pde_n_xi": 33,
        "pde_n_eta": 64,
        "pde_max_steps": 1,
        "conditioned_band_scan_points": 3,
        "conditioned_band_start_points": 3,
    }
    for name, minimum in minimums.items():
        value = getattr(cfg, name)
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if cfg.conditioned_band_min_span <= 0:
        raise ValueError("conditioned_band_min_span must be positive")
    if np.isfinite(cfg.finite_window_bound_dimless):
        if cfg.finite_window_bound_dimless < 0 or not cfg.finite_window_bound_source:
            raise ValueError("A finite-window bound requires a documented source")
    if cfg.enable_remainder_proxy and not cfg.remainder_proxy_source:
        raise ValueError("Remainder proxies require a source or assumption description")
    if np.isfinite(cfg.calibrated_delta_eta0) and not cfg.classical_baseline_source:
        raise ValueError("Classical baseline requires a source")
    if cfg.N_windows < 1 or cfg.gap_time < 0:
        raise ValueError("Invalid multi-window configuration")

def basic_scales(cfg):
    p_th = float(np.sqrt(cfg.m * K_B * cfg.T))
    v_th = p_th / cfg.m
    epsilon = HBAR / (cfg.L_v * p_th)
    tau0 = cfg.L_v / cfg.v_loc
    beta = cfg.v_loc / v_th
    tau_int = cfg.delta_t / tau0
    return v_th, p_th, epsilon, beta, tau0, tau_int

def Lambda_coll(cfg):
    return (
        cfg.alpha_coll
        * (2.0 * np.pi / cfg.lambda_opt) ** 2
        * cfg.Gamma_s_const
        * cfg.kappa_phi_sq
    )

def Dpp_total(cfg):
    return cfg.Dpp_bg + 0.5 * HBAR ** 2 * Lambda_coll(cfg)

def Dxx_total(cfg):
    return cfg.Dxx_bg

def a_xx_a_pp_profiles(cfg, tau0, p_th, use_total=True):
    Dpp = Dpp_total(cfg) if use_total else cfg.Dpp_bg
    Dxx = Dxx_total(cfg)
    a_pp = Dpp * tau0 / p_th ** 2
    a_xx = Dxx * tau0 / cfg.L_v ** 2
    return lambda tau: float(a_xx), lambda tau: float(a_pp)

def sigma_diff2_profile(
    tau_int,
    beta,
    a_xx_tau,
    a_pp_tau,
    n_steps=800,
    coeff_xx=2.0,
):
    taus = np.linspace(0.0, tau_int, max(2, int(n_steps)))
    axx = np.array([a_xx_tau(tau) for tau in taus])
    app = np.array([a_pp_tau(tau) for tau in taus])
    result = np.zeros_like(taus)
    for index in range(1, len(taus)):
        earlier = taus[:index + 1]
        result[index] = (
            coeff_xx * trapz(axx[:index + 1], earlier)
            + 2.0 / beta ** 2
            * trapz((taus[index] - earlier) ** 2 * app[:index + 1], earlier)
        )
    return taus, result

def _psf_profile(xi, mu, sigma, mode):
    xi = np.asarray(xi, dtype=float)
    gaussian = np.exp(-0.5 * ((xi - mu) / sigma) ** 2)
    if mode == "L1":
        return gaussian / (np.sqrt(2.0 * np.pi) * sigma)
    return gaussian / (np.pi ** 0.25 * np.sqrt(sigma))

def psf_profile(cfg, xi, mu, sigma):
    return _psf_profile(xi, mu, sigma, cfg.psf_norm_mode)

def matched_gaussian_density(xi, mu, sigma):
    xi = np.asarray(xi, dtype=float)
    return np.exp(-0.5 * ((xi - mu) / sigma) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma
    )

def build_potential(cfg, p_th):
    xi0 = cfg.x0 / cfg.L_v
    if cfg.potential_mode == "cubic":
        gamma = float(cfg.cubic_gamma)

        def d1Vtilde(xi):
            x = np.asarray(xi, dtype=float)
            return 0.5 * gamma * x ** 2

        def d3Vtilde(xi):
            return np.full_like(np.asarray(xi, dtype=float), gamma)

        return xi0, d1Vtilde, d3Vtilde, gamma

    if cfg.potential_mode != "gaussian":
        raise ValueError("Unknown potential_mode")

    if cfg.baseline_gaussian_A_eff:
        length = np.sqrt(cfg.L_v ** 2 + cfg.psf_width ** 2)
        amplitude = cfg.L_v / length * cfg.V0_J / (p_th * cfg.v_loc)
        scale = 1.0
    else:
        amplitude = cfg.V0_J / (p_th * cfg.v_loc * np.sqrt(np.pi))
        scale = cfg.L_v / cfg.psf_width

    def d1Vtilde(xi):
        x = np.asarray(xi, dtype=float)
        return -2.0 * amplitude * scale ** 2 * x * np.exp(-scale ** 2 * x ** 2)

    def d3Vtilde(xi):
        x = np.asarray(xi, dtype=float)
        return amplitude * (
            12.0 * scale ** 4 * x - 8.0 * scale ** 6 * x ** 3
        ) * np.exp(-scale ** 2 * x ** 2)

    return xi0, d1Vtilde, d3Vtilde, amplitude

def initial_density_sigma(cfg, epsilon):
    if cfg.density_mode == "epsilon_gaussian":
        return float(epsilon)
    if cfg.density_mode in ("normalized_gaussian", "psf"):
        return float(
            cfg.psf_width / cfg.L_v * cfg.density_sigma_factor
        )
    raise ValueError("Unknown initial density mode")

def density_profile(cfg, xi, xi0, epsilon, sigma_psf):
    if cfg.density_mode in ("normalized_gaussian", "psf"):
        sigma = sigma_psf * cfg.density_sigma_factor
    elif cfg.density_mode == "epsilon_gaussian":
        sigma = epsilon
    else:
        raise ValueError("Unknown density_mode")
    return matched_gaussian_density(xi, xi0, sigma)

def geometry_aperture(cfg, xi0, sigma_psf):
    radius = cfg.geometry_aperture_sigma * sigma_psf
    return xi0 - radius, xi0 + radius

def geometry_from_samples(cfg, epsilon, xi0, xi, weights, d3Vtilde):
    C_K = 1.0 / (8.0 * np.sqrt(np.pi))
    sigma = cfg.psf_width / cfg.L_v
    G = psf_profile(cfg, xi, xi0, sigma)
    norm = float(np.dot(weights, G ** 2))
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Invalid PSF normalization")
    G = G / np.sqrt(norm)
    n0 = density_profile(cfg, xi, xi0, epsilon, sigma)
    d3 = d3Vtilde(xi)
    G_L2 = float(np.dot(weights, G ** 2))
    overlap = float(np.dot(weights, G * n0))
    A0 = (15.0 / 48.0) * overlap / G_L2
    S = float(np.dot(weights, G * d3))
    rho = (15.0 / 48.0) * n0 - A0 * G
    left, right = geometry_aperture(cfg, xi0, sigma)
    return {
        "C_K": float(C_K),
        "A0": float(A0),
        "S": S,
        "K": float(C_K * A0 * S),
        "xi_grid": xi,
        "weights": weights,
        "G": G,
        "n0": n0,
        "d3_vals": d3,
        "rho_perp": rho,
        "rho_perp_L2": float(np.sqrt(np.dot(weights, rho ** 2))),
        "rho_perp_orthogonality": float(np.dot(weights, rho * G)),
        "V3L2": float(np.sqrt(np.dot(weights, d3 ** 2))),
        "G_L2": G_L2,
        "integral_G_n0": overlap,
        "density_aperture_mass": float(np.dot(weights, n0)),
        "aperture_min": float(left),
        "aperture_max": float(right),
    }

def compute_geometry(cfg, epsilon, xi0, d3Vtilde):
    sigma = cfg.psf_width / cfg.L_v
    left, right = geometry_aperture(cfg, xi0, sigma)
    xi = np.linspace(left, right, cfg.geometry_n)
    return geometry_from_samples(
        cfg, epsilon, xi0, xi, quadrature_weights(xi), d3Vtilde
    )

def compute_K_independent_legendre(cfg, epsilon, xi0, d3Vtilde):
    sigma = cfg.psf_width / cfg.L_v
    left, right = geometry_aperture(cfg, xi0, sigma)
    nodes, weights = np.polynomial.legendre.leggauss(
        cfg.independent_K_legendre_n
    )
    xi = 0.5 * (right - left) * nodes + 0.5 * (left + right)
    weights = 0.5 * (right - left) * weights
    return geometry_from_samples(
        cfg, epsilon, xi0, xi, weights, d3Vtilde
    )

def geometry_convergence(cfg, epsilon, xi0, d3Vtilde, geometry):
    fine_cfg = copy.deepcopy(cfg)
    fine_cfg.geometry_n = 2 * cfg.geometry_n - 1
    fine = compute_geometry(fine_cfg, epsilon, xi0, d3Vtilde)
    wide_cfg = copy.deepcopy(cfg)
    wide_cfg.geometry_aperture_sigma += 2.0
    wide_cfg.geometry_n = int(np.ceil(
        cfg.geometry_n * wide_cfg.geometry_aperture_sigma
        / cfg.geometry_aperture_sigma
    ))
    wide = compute_geometry(wide_cfg, epsilon, xi0, d3Vtilde)
    grid_error = relative_error(fine["K"], geometry["K"])
    domain_error = relative_error(wide["K"], geometry["K"])
    analytic = np.nan
    if cfg.potential_mode == "cubic":
        sigma = cfg.psf_width / cfg.L_v
        sigma_n = (
            epsilon if cfg.density_mode == "epsilon_gaussian"
            else sigma * cfg.density_sigma_factor
        )
        analytic = (
            5.0 * np.sqrt(2.0) * cfg.cubic_gamma
            / (128.0 * np.sqrt(np.pi))
            / (sigma_n * np.sqrt(sigma ** -2 + sigma_n ** -2))
        )
    result = {
        "K_calibrated": geometry["K"],
        "K_grid_refined": fine["K"],
        "K_aperture_extended": wide["K"],
        "K_infinite_aperture": analytic,
        "grid_relative_change": grid_error,
        "aperture_relative_change": domain_error,
        "geometry_pass": bool(
            grid_error <= cfg.geometry_rel_accept
            and domain_error <= cfg.geometry_rel_accept
            and abs(geometry["G_L2"] - 1.0) <= 1e-10
        ),
    }
    save_summary(cfg, "22_geometry_convergence", result)
    return result

def psf_transfer(cfg, geometry):
    factor = cfg.psf_ref_width_factor
    if factor <= 0:
        raise ValueError("psf_ref_width_factor must be positive")
    x = geometry["xi_grid"]
    weights = geometry["weights"]
    center = cfg.x0 / cfg.L_v
    sigma = factor * cfg.psf_width / cfg.L_v
    Gref = _psf_profile(x, center, sigma, "L2")
    Gref /= np.sqrt(np.dot(weights, Gref ** 2))
    Aref = (15.0 / 48.0) * np.dot(weights, Gref * geometry["n0"])
    Sref = np.dot(weights, Gref * geometry["d3_vals"])
    Kref = geometry["C_K"] * Aref * Sref
    nondegenerate = abs(geometry["K"]) > cfg.K_nonzero_threshold
    return {
        "K_reference_PSF": float(Kref),
        "Lambda_PSF_transfer": (
            float(Kref / geometry["K"]) if nondegenerate else np.nan
        ),
        "transfer_non_degenerate": nondegenerate,
        "transfer_uses_same_calibrated_aperture": True,
    }

def estimate_g_psf_weighted(xi_grid, G, d1_values):
    denominator = float(trapz(G, xi_grid))
    if denominator == 0:
        raise FloatingPointError("Singular PSF force average")
    return float(trapz(G * d1_values, xi_grid) / denominator)

def compute_band(cfg, sigma_G_phys_max, v_th):
    _, _, _, _, tau0, tau_int = basic_scales(cfg)
    v_eff = cfg.v_loc if cfg.v_eff_mode == "loc" else v_th
    lower = max(1.0 / tau_int, v_eff / cfg.v_loc)
    valid_inputs = (
        cfg.band_limits_calibrated
        and np.isfinite(cfg.omega_sys)
        and cfg.omega_sys > 0
        and np.isfinite(cfg.c_kappa)
        and cfg.c_kappa > 0
        and np.isfinite(sigma_G_phys_max)
        and sigma_G_phys_max > 0
    )
    if not valid_inputs:
        return float(lower), np.nan, np.nan, False, float(v_eff / cfg.v_loc)
    upper = min(
        cfg.omega_sys * tau0,
        cfg.c_kappa / tau_int,
        v_eff * tau0 / sigma_G_phys_max,
    )
    valid = upper > lower
    span = np.log(upper / lower) if valid else np.nan
    return float(lower), float(upper), float(span), bool(valid), float(v_eff / cfg.v_loc)

def auto_adjust_band_if_needed(cfg, sigma_G_phys_max, v_th):
    if cfg.auto_adjust_band:
        raise ValueError("Physical inputs must not be adjusted automatically")
    return compute_band(cfg, sigma_G_phys_max, v_th)

def hermite_objects(n, eta_max):
    spacing = 2.0 * float(eta_max) / int(n)
    eta = -eta_max + np.arange(int(n)) * spacing
    k = 2.0 * np.pi * np.fft.fftfreq(int(n), d=spacing)
    phi = np.exp(-0.5 * eta ** 2) / np.sqrt(2.0 * np.pi)
    he3 = eta ** 3 - 3.0 * eta
    return eta, k, phi, he3, phi * he3

def chi_from_fft(cfg, taus, a_pp, g_dimless):
    if a_pp < 0:
        raise ValueError("Negative diffusion")
    taus = np.asarray(taus, dtype=float)
    if np.any(taus < 0):
        raise ValueError("Negative time separation")
    eta, k, phi, he3, w = hermite_objects(cfg.J_n_eta, cfg.J_eta_max)
    derivative_hat = (1j * k) ** 3 * np.fft.fft(w)
    d3w = np.fft.ifft(derivative_hat).real
    denominator = float(trapz(phi * d3w, eta))
    if not np.isfinite(denominator) or abs(denominator) < 1e-14:
        raise FloatingPointError("Singular Hermite reference denominator")
    values = np.zeros_like(taus)
    for index, u in enumerate(taus):
        multiplier = np.expm1(-a_pp * u * k ** 2 - 1j * g_dimless * u * k)
        increment = np.fft.ifft(multiplier * derivative_hat).real
        values[index] = trapz(phi * increment, eta) / denominator
    return values, denominator, eta, phi, he3, w, d3w

def qbr_precompute_chi_base(cfg, tau0, tau_int, a_pp, g_dimless):
    taus = np.linspace(0.0, tau_int, cfg.J_n_t)
    chi, denominator, eta, phi, he3, w, d3w = chi_from_fft(
        cfg, taus, a_pp, g_dimless
    )
    reference = 15.0 / (16.0 * np.sqrt(np.pi))
    leverage = float(trapz((tau_int - taus) * chi, taus))
    return {
        "taus": taus,
        "chi_t": chi,
        "tau_int": float(tau_int),
        "Tchi_dimless": leverage,
        "norm_deta3_w": float(np.sqrt(trapz(d3w ** 2, eta))),
        "denom": denominator,
        "denom_ref": reference,
        "denom_rel_err": relative_error(denominator, reference),
        "eta": eta,
        "phi": phi,
        "he3": he3,
        "w": w,
        "d3w": d3w,
    }

def analytic_diffusion_lever(a_pp, delta_tau):
    z = a_pp * delta_tau
    if a_pp == 0:
        return 0.0
    if abs(z) < 0.1:
        coefficient = 1.0
        total = 0.0
        for n in range(1, 100):
            coefficient *= -(n + 2.5) / n
            term = coefficient * z ** n / ((n + 1) * (n + 2))
            total += term
            if abs(term) < 1e-16 * max(abs(total), 1e-300):
                break
        return float(delta_tau ** 2 * total)
    return float(
        2.0 * delta_tau / (5.0 * a_pp)
        + 4.0 * np.expm1(-1.5 * np.log1p(z)) / (15.0 * a_pp ** 2)
        - 0.5 * delta_tau ** 2
    )

def kernel_numerical_checks(cfg, base, a_pp, g_dimless):
    tau_int = base["tau_int"]
    fine_cfg = copy.deepcopy(cfg)
    fine_cfg.J_n_t = 2 * cfg.J_n_t - 1
    fine = qbr_precompute_chi_base(fine_cfg, 1.0, tau_int, a_pp, g_dimless)
    eta_cfg = copy.deepcopy(cfg)
    eta_cfg.J_n_eta *= 2
    refined_eta = chi_from_fft(
        eta_cfg, base["taus"], a_pp, g_dimless
    )[0]
    wide_cfg = copy.deepcopy(cfg)
    wide_cfg.J_eta_max *= 1.25
    wide_cfg.J_n_eta = int(np.ceil(cfg.J_n_eta * 1.25))
    expanded_eta = chi_from_fft(
        wide_cfg, base["taus"], a_pp, g_dimless
    )[0]
    time_error = relative_error(fine["Tchi_dimless"], base["Tchi_dimless"])
    eta_error = relative_array_error(refined_eta, base["chi_t"])
    domain_error = relative_array_error(expanded_eta, base["chi_t"])
    analytic = np.nan
    analytic_error = np.nan
    if g_dimless == 0.0:
        analytic = analytic_diffusion_lever(a_pp, tau_int)
        analytic_error = relative_error(base["Tchi_dimless"], analytic)
    result = {
        "chi_zero_absolute": float(abs(base["chi_t"][0])),
        "denominator_relative_error": base["denom_rel_err"],
        "time_refinement_relative_change": time_error,
        "eta_refinement_relative_change": eta_error,
        "eta_domain_relative_change": domain_error,
        "Tchi_analytic_diffusion": analytic,
        "Tchi_analytic_relative_error": analytic_error,
        "kernel_numerical_pass": bool(
            abs(base["chi_t"][0]) <= cfg.kernel_abs_accept
            and base["denom_rel_err"] <= cfg.kernel_abs_accept
            and time_error <= cfg.convergence_accept
            and eta_error <= cfg.convergence_accept
            and domain_error <= cfg.convergence_accept
            and (
                g_dimless != 0.0
                or analytic_error <= cfg.convergence_accept
            )
        ),
    }
    save_summary(cfg, "23_kernel_convergence", result)
    return result

def qbr_eval_band_from_chi_base(
    cfg,
    chi_base,
    omega_min,
    omega_max,
    delta_tau=None,
):
    result = dict(chi_base)
    if not (
        np.isfinite(omega_min)
        and np.isfinite(omega_max)
        and 0 < omega_min < omega_max
    ):
        result.update({
            "valid_band": False,
            "J": np.nan,
            "J_realchi": np.nan,
            "J_F": np.nan,
            "chi_avg_weighted": np.nan,
            "flatness": np.inf,
            "flatness_g": np.inf,
            "omega_grid": None,
            "chi_hat_vals_pos": None,
            "chi_hat_vals_neg": None,
            "J_consistency_rel_err": np.inf,
            "Tchi_from_band": np.nan,
            "E_band": np.nan,
            "Tchi_band_rel_err": np.nan,
            "Delta_meas": np.nan,
            "slopeF_sup": np.inf,
        })
        return result

    taus = result["taus"]
    chi = result["chi_t"]
    duration = result["tau_int"]

    if delta_tau is not None and not np.isclose(delta_tau, duration):
        raise ValueError("Spectral ruler and kernel windows must agree")

    log_omega = np.linspace(
        np.log(omega_min),
        np.log(omega_max),
        cfg.precompute_band_n_omega,
    )
    omega = np.exp(log_omega)
    weighted_chi = quadrature_weights(taus) * chi
    even_transform = np.empty_like(omega)
    block = cfg.spectral_block_size

    for start in range(0, len(omega), block):
        stop = min(start + block, len(omega))
        even_transform[start:stop] = 2.0 * (
            np.cos(np.outer(omega[start:stop], taus)) @ weighted_chi
        )

    F = filter_rectangular_double_sided(omega, duration)
    omegaF = omega * F
    product = omegaF * even_transform
    span = float(np.log(omega_max / omega_min))
    integral_filter = float(trapz(omegaF, log_omega))
    integral_product = float(trapz(product, log_omega))
    J_F = integral_filter / (2.0 * np.pi * span)
    J = integral_product / (2.0 * np.pi * span)
    average = safe_div(integral_product, integral_filter)
    mean_product = integral_product / span
    normalized_transform = signed_normalize(even_transform, average)
    normalized_product = signed_normalize(product, mean_product)

    flat = (
        float(np.max(np.abs(normalized_transform - 1.0)))
        if np.all(np.isfinite(normalized_transform)) else np.inf
    )
    flatg = (
        float(np.max(np.abs(normalized_product - 1.0)))
        if np.all(np.isfinite(normalized_product)) else np.inf
    )

    x = 0.5 * omega * duration
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = 2.0 * x / np.tan(x) - 1.0

    first_zero = max(1, int(np.ceil(x[0] / np.pi)))
    zero_in_band = first_zero * np.pi <= x[-1]
    slope_sup = np.inf if zero_in_band else float(np.max(np.abs(slope)))

    band = J * span
    result.update({
        "valid_band": True,
        "J": float(J),
        "J_realchi": float(J),
        "J_F": float(J_F),
        "chi_avg_weighted": float(average),
        "flatness": flat,
        "flatness_g": flatg,
        "omega_grid": omega,
        "chi_hat_vals_pos": even_transform.astype(complex),
        "chi_hat_vals_neg": even_transform.astype(complex),
        "J_consistency_rel_err": relative_error(J, J_F * average),
        "Tchi_from_band": float(band),
        "E_band": float(result["Tchi_dimless"] - band),
        "Tchi_band_rel_err": relative_error(band, result["Tchi_dimless"]),
        "Delta_meas": span,
        "log_omega": log_omega,
        "filter_values": F,
        "omega_filter": omegaF,
        "normalized_transform": normalized_transform,
        "normalized_product": normalized_product,
        "ruler_slope": slope,
        "slopeF_sup": slope_sup,
        "spectral_convention": cfg.spectral_convention,
    })
    return result

def spectral_sign_diagnostics(Jres):
    omega = Jres.get("omega_grid")
    transform = Jres.get("chi_hat_vals_pos")
    product = Jres.get("normalized_product")

    if omega is None or transform is None or product is None:
        return {
            "available": False,
            "chi_hat_min": np.nan,
            "chi_hat_max": np.nan,
            "product_min": np.nan,
            "product_max": np.nan,
            "chi_hat_zero_crossings": np.nan,
            "product_zero_crossings": np.nan,
            "transform_sign_constant": False,
            "product_sign_constant": False,
        }

    transform = np.asarray(transform).real
    product = np.asarray(product, dtype=float)

    def count_zero_crossings(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            return np.nan
        signs = np.sign(values)
        signs[signs == 0.0] = 1.0
        return int(np.count_nonzero(np.diff(signs)))

    transform_crossings = count_zero_crossings(transform)
    product_crossings = count_zero_crossings(product)
    finite_transform = np.isfinite(transform)
    finite_product = np.isfinite(product)

    transform_sign_constant = bool(
        np.all(transform[finite_transform] >= 0.0)
        or np.all(transform[finite_transform] <= 0.0)
    ) if np.any(finite_transform) else False

    product_sign_constant = bool(
        np.all(product[finite_product] >= 0.0)
        or np.all(product[finite_product] <= 0.0)
    ) if np.any(finite_product) else False

    return {
        "available": True,
        "chi_hat_min": float(np.nanmin(transform)),
        "chi_hat_max": float(np.nanmax(transform)),
        "product_min": float(np.nanmin(product)),
        "product_max": float(np.nanmax(product)),
        "chi_hat_zero_crossings": transform_crossings,
        "product_zero_crossings": product_crossings,
        "transform_sign_constant": transform_sign_constant,
        "product_sign_constant": product_sign_constant,
    }

def band_conditioning_report(cfg, report):
    if report is None or not report.get("valid_band", False):
        return {
            "conditioned": False,
            "valid_band": False,
            "flatness_pass": False,
            "product_flatness_pass": False,
            "slope_pass": False,
            "consistency_pass": False,
            "grid_pass": False,
            "sign_pass": False,
            "sign_report": spectral_sign_diagnostics({}),
        }

    sign_report = spectral_sign_diagnostics(report)
    flatness_pass = bool(
        np.isfinite(report["flatness"])
        and report["flatness"] <= cfg.flatness_accept
    )
    product_flatness_pass = bool(
        np.isfinite(report["flatness_g"])
        and report["flatness_g"] <= cfg.flatness_g_accept
    )
    slope_pass = bool(
        np.isfinite(report["slopeF_sup"])
        and report["slopeF_sup"] <= cfg.slope_thresh
    )
    consistency_pass = bool(
        np.isfinite(report["J_consistency_rel_err"])
        and report["J_consistency_rel_err"] <= 1e-10
    )
    grid_change = report.get("frequency_grid_relative_change", np.nan)
    grid_pass = bool(
        np.isfinite(grid_change)
        and grid_change <= cfg.convergence_accept
    )
    sign_pass = bool(
        sign_report["available"]
        and sign_report["transform_sign_constant"]
        and sign_report["product_sign_constant"]
        and sign_report["chi_hat_zero_crossings"] == 0
        and sign_report["product_zero_crossings"] == 0
    )

    return {
        "conditioned": bool(
            flatness_pass
            and product_flatness_pass
            and slope_pass
            and consistency_pass
            and grid_pass
            and sign_pass
        ),
        "valid_band": True,
        "flatness_pass": flatness_pass,
        "product_flatness_pass": product_flatness_pass,
        "slope_pass": slope_pass,
        "consistency_pass": consistency_pass,
        "grid_pass": grid_pass,
        "sign_pass": sign_pass,
        "sign_report": sign_report,
    }

def search_conditioned_subband(cfg, base, lower, upper):
    if not (
        np.isfinite(lower)
        and np.isfinite(upper)
        and 0.0 < lower < upper
    ):
        return {
            "status": "invalid_parent_band",
            "found": False,
            "omega_min": np.nan,
            "omega_max": np.nan,
            "Delta_log": np.nan,
            "report": None,
            "conditioning": None,
        }

    full_span = float(np.log(upper / lower))
    if full_span <= 0.0:
        return {
            "status": "empty_parent_band",
            "found": False,
            "omega_min": np.nan,
            "omega_max": np.nan,
            "Delta_log": np.nan,
            "report": None,
            "conditioning": None,
        }

    minimum_span = min(
        float(cfg.conditioned_band_min_span),
        full_span,
    )
    spans = np.linspace(
        full_span,
        minimum_span,
        cfg.conditioned_band_scan_points,
    )
    candidates = []

    for span in spans:
        if span <= 0.0:
            continue
        start_values = np.linspace(
            0.0,
            full_span - span,
            cfg.conditioned_band_start_points,
        )

        for start in start_values:
            omega_min = lower * np.exp(start)
            omega_max = omega_min * np.exp(span)
            report = qbr_eval_band_from_chi_base(
                cfg,
                base,
                omega_min,
                omega_max,
                base["tau_int"],
            )
            if not report["valid_band"]:
                continue

            fine_cfg = copy.deepcopy(cfg)
            fine_cfg.precompute_band_n_omega = (
                2 * cfg.precompute_band_n_omega - 1
            )
            refined = qbr_eval_band_from_chi_base(
                fine_cfg,
                base,
                omega_min,
                omega_max,
                base["tau_int"],
            )
            report["frequency_grid_relative_change"] = relative_error(
                refined["Tchi_from_band"],
                report["Tchi_from_band"],
            )

            conditioning = band_conditioning_report(cfg, report)
            if conditioning["conditioned"]:
                candidates.append({
                    "omega_min": float(omega_min),
                    "omega_max": float(omega_max),
                    "Delta_log": float(span),
                    "report": report,
                    "conditioning": conditioning,
                })

    if not candidates:
        return {
            "status": "no_conditioned_subband_found",
            "found": False,
            "omega_min": np.nan,
            "omega_max": np.nan,
            "Delta_log": np.nan,
            "report": None,
            "conditioning": None,
        }

    if cfg.conditioned_band_prefer_widest:
        selected = max(candidates, key=lambda item: item["Delta_log"])
    else:
        selected = min(candidates, key=lambda item: item["Delta_log"])

    selected = dict(selected)
    selected["status"] = "conditioned_subband_found"
    selected["found"] = True
    return selected

def save_spectral_sign_report(cfg, report):
    sign_report = spectral_sign_diagnostics(report)
    save_summary(cfg, "25_spectral_sign_diagnostics", sign_report)
    return sign_report

def qbr_precompute_best_band(
    cfg,
    omega_min_default,
    omega_max_default,
    chi_base,
):
    if cfg.precompute_band_use_manual:
        lower = cfg.omega_min
        upper = cfg.omega_max
        mode = "manual_dimensionless"
    else:
        lower = omega_min_default
        upper = omega_max_default
        mode = cfg.active_band
    result = qbr_eval_band_from_chi_base(
        cfg, chi_base, lower, upper, chi_base["tau_int"]
    )
    return lower, upper, result["Delta_meas"], result, {"mode": mode}

def compute_chi_and_J(
    cfg,
    tau0,
    tau_int,
    a_pp,
    g_dimless,
    omega_min,
    omega_max,
    delta_tau=None,
):
    base = qbr_precompute_chi_base(cfg, tau0, tau_int, a_pp, g_dimless)
    return qbr_eval_band_from_chi_base(
        cfg, base, omega_min, omega_max, tau_int
    )

def compute_all_bands(cfg, v_th, tau0, base):
    diagnostic = (
        cfg.diagnostic_Omega_min * tau0,
        cfg.diagnostic_Omega_max * tau0,
    )
    v_ratio = 1.0 if cfg.v_eff_mode == "loc" else v_th / cfg.v_loc
    candidate = (
        max(1.0 / base["tau_int"], v_ratio),
        diagnostic[1],
    )
    op_min, op_max, op_span, op_valid, _ = compute_band(
        cfg, cfg.sigma_G_phys_max_calibrated, v_th
    )
    definitions = {
        "diagnostic": diagnostic,
        "candidate": candidate,
        "operational": (op_min, op_max),
    }
    outputs = {}

    for name, edges in definitions.items():
        output = qbr_eval_band_from_chi_base(cfg, base, *edges)
        outputs[name] = output
        conditioning = band_conditioning_report(cfg, output)
        sign_report = spectral_sign_diagnostics(output)

        report = {
            "omega_min": edges[0],
            "omega_max": edges[1],
            "Delta_log": output["Delta_meas"],
            "J_meas": output["J_realchi"],
            "J_F": output["J_F"],
            "chi_average": output["chi_avg_weighted"],
            "Tchi_band": output["Tchi_from_band"],
            "E_band": output["E_band"],
            "flatness": output["flatness"],
            "flatness_g": output["flatness_g"],
            "ruler_slope_sup": output["slopeF_sup"],
            "nonempty": output["valid_band"],
            "conditioning_pass": conditioning["conditioned"],
            "flatness_pass": conditioning["flatness_pass"],
            "product_flatness_pass": conditioning["product_flatness_pass"],
            "slope_pass": conditioning["slope_pass"],
            "consistency_pass": conditioning["consistency_pass"],
            "sign_pass": conditioning["sign_pass"],
            "chi_hat_zero_crossings": sign_report[
                "chi_hat_zero_crossings"
            ],
            "product_zero_crossings": sign_report[
                "product_zero_crossings"
            ],
            "operational_constraints_verified": bool(
                name == "operational" and op_valid
            ),
            "transform_convention": cfg.spectral_convention,
        }

        if output["valid_band"]:
            finer_cfg = copy.deepcopy(cfg)
            finer_cfg.precompute_band_n_omega = (
                2 * cfg.precompute_band_n_omega - 1
            )
            finer = qbr_eval_band_from_chi_base(
                finer_cfg,
                base,
                *edges,
            )
            output["frequency_grid_relative_change"] = relative_error(
                finer["Tchi_from_band"],
                output["Tchi_from_band"],
            )
            report["frequency_grid_relative_change"] = output[
                "frequency_grid_relative_change"
            ]

        sign_report = spectral_sign_diagnostics(output)
        report.update({
            "chi_hat_min": sign_report["chi_hat_min"],
            "chi_hat_max": sign_report["chi_hat_max"],
            "product_min": sign_report["product_min"],
            "product_max": sign_report["product_max"],
            "transform_sign_constant": sign_report[
                "transform_sign_constant"
            ],
            "product_sign_constant": sign_report[
                "product_sign_constant"
            ],
        })

        save_summary(cfg, "24_band_" + name, report)

    return definitions, outputs

def compute_remainders(
    cfg,
    p_th,
    epsilon,
    delta_tau,
    geom,
    Jres,
    lambda_eta,
):
    result = {
        "E_p": np.nan,
        "E_a": np.nan,
        "E_s": np.nan,
        "E_f": np.nan,
        "E_chi": np.nan,
        "E_total_proxy": np.nan,
        "E_total_bound": cfg.finite_window_bound_dimless,
        "bound_available": bool(np.isfinite(cfg.finite_window_bound_dimless)),
        "proxy_available": False,
        "proxy_is_certified_bound": False,
    }

    if not cfg.enable_remainder_proxy:
        return result

    names = (
        "C_proj", "C_adj", "C_shape", "C_freeze",
        "W0_L2_sup", "W0_proj0_L2", "N_xi_sup",
        "n0_change_L2_sup", "E_chi_bound_dimless",
    )
    if not all(
        np.isfinite(getattr(cfg, name))
        and getattr(cfg, name) >= 0
        for name in names
    ):
        raise ValueError("Complete nonnegative remainder-proxy inputs are required")

    rho = geom["rho_perp_L2"] if np.isnan(cfg.rho_perp_L2) else cfg.rho_perp_L2
    V3 = geom["V3L2"]
    Tchi = abs(Jres["Tchi_dimless"])

    E_p = epsilon ** 2 * cfg.C_proj * geom["C_K"] * Tchi * rho * V3
    E_a = (
        epsilon ** 2 * cfg.C_adj / 24.0
        * (4.0 / 15.0 * delta_tau ** 2.5 + delta_tau ** 3 / 6.0)
        * cfg.W0_L2_sup * V3
    )

    if cfg.W0_proj0_L2 == 0:
        initial_shape = 0.0
    elif lambda_eta > 0:
        initial_shape = delta_tau * cfg.W0_proj0_L2 / lambda_eta
    else:
        raise ValueError("Positive damping scale required for nonzero initial residual")

    E_s = (
        epsilon ** 2 / 24.0 * Jres["norm_deta3_w"]
        * (
            initial_shape
            + 0.5 * cfg.C_shape * delta_tau ** 2.5 * cfg.N_xi_sup
        )
        * V3
    )
    E_f = (
        epsilon ** 2 * cfg.C_freeze * delta_tau * Tchi
        * (V3 + cfg.n0_change_L2_sup)
    )

    result.update({
        "E_p": float(E_p),
        "E_a": float(E_a),
        "E_s": float(E_s),
        "E_f": float(E_f),
        "E_chi": float(cfg.E_chi_bound_dimless),
        "E_total_proxy": float(
            E_p + E_a + E_s + E_f + cfg.E_chi_bound_dimless
        ),
        "proxy_available": True,
    })
    return result

def compute_virtual_environment_response(
    cfg,
    p_th,
    epsilon,
    K,
    Jres,
    remainder,
    delta_eta1_observed=np.nan,
    observation_source="not_available",
):
    denominator = epsilon ** 2 * K
    nondegenerate = abs(K) > cfg.K_nonzero_threshold
    Ttime = Jres["Tchi_dimless"]
    Tband = Jres["Tchi_from_band"]
    bound = remainder["E_total_bound"]
    effective = (
        -delta_eta1_observed / denominator
        if nondegenerate and np.isfinite(delta_eta1_observed)
        else np.nan
    )
    output = {
        "Tchi_time": Ttime,
        "Tchi_band": Tband,
        "E_band_lever": Jres["E_band"],
        "E_band_response": -denominator * Jres["E_band"],
        "delta_eta1_main_time": -denominator * Ttime,
        "delta_eta1_main_band": -denominator * Tband,
        "T_eff_observed": effective,
        "Tvirt_observed_vs_time": effective - Ttime,
        "Tvirt_observed_vs_band": effective - Tband,
        "observation_source": observation_source,
        "nondegenerate": nondegenerate,
        "Tvirt_total_bound": (
            bound / abs(denominator)
            if nondegenerate and np.isfinite(bound) else np.nan
        ),
    }

    for name, key in (
        ("p", "E_p"),
        ("a", "E_a"),
        ("s", "E_s"),
        ("f", "E_f"),
        ("chi", "E_chi"),
    ):
        output["Tvirt_" + name + "_proxy"] = (
            remainder[key] / abs(denominator)
            if nondegenerate and np.isfinite(remainder[key])
            else np.nan
        )

    return output

def validity_checks(
    cfg,
    epsilon,
    gamma_tot_dt,
    tau_mem_ratio,
    c_rel_dt,
    sigma_rel_dt,
    a_pp_value,
    a_xx_value,
    Jres,
    slopeF_sup,
    rem_ratio_time,
):
    values = [
        ("P1_epsilon", epsilon, 0.2),
        ("P2_Gamma_dt", gamma_tot_dt, 0.1),
        ("P3_memory_ratio", tau_mem_ratio, cfg.memory_ratio_accept),
        ("P4_coefficient_proxy", c_rel_dt, 0.1),
        ("P4_PSF_proxy", sigma_rel_dt, 0.1),
        ("M3_a_pp", a_pp_value, 0.5),
        ("M3_a_xx", a_xx_value, 0.5),
        ("ruler_slope", slopeF_sup, cfg.slope_thresh),
        ("J_consistency", Jres["J_consistency_rel_err"], 1e-10),
        ("spectral_flatness", Jres["flatness"], cfg.flatness_accept),
        ("product_flatness", Jres["flatness_g"], cfg.flatness_g_accept),
    ]

    checks = [
        (
            name,
            bool(np.isfinite(value) and 0 <= value <= threshold),
            value,
            threshold,
        )
        for name, value, threshold in values
    ]

    checks.append((
        "remainder_bound",
        bool(rem_ratio_time <= cfg.remainder_accept)
        if np.isfinite(rem_ratio_time) else None,
        rem_ratio_time,
        cfg.remainder_accept,
    ))

    sign_report = spectral_sign_diagnostics(Jres)
    checks.extend([
        (
            "spectral_transform_sign",
            (
                sign_report["transform_sign_constant"]
                and sign_report["chi_hat_zero_crossings"] == 0
            )
            if sign_report["available"] else None,
            sign_report["chi_hat_zero_crossings"],
            0,
        ),
        (
            "spectral_product_sign",
            (
                sign_report["product_sign_constant"]
                and sign_report["product_zero_crossings"] == 0
            )
            if sign_report["available"] else None,
            sign_report["product_zero_crossings"],
            0,
        ),
    ])

    return checks

def chi_series_validation(cfg, a_pp, g_dimless, tau_int):
    u_max = min(
        0.02 * tau_int,
        0.005 / max(a_pp, 1e-12),
        0.01 / max(abs(g_dimless), 1e-12),
    )
    us = np.linspace(0.0, u_max, 33)
    numeric = chi_from_fft(cfg, us, a_pp, g_dimless)[0]
    z = us / u_max
    matrix = np.column_stack((z, z ** 2, z ** 3))
    coefficients = np.linalg.lstsq(matrix, numeric, rcond=None)[0]
    c1_fit = coefficients[0] / u_max
    c2_fit = coefficients[1] / u_max ** 2
    c1 = -3.5 * a_pp
    c2 = 63.0 * a_pp ** 2 / 8.0 - 7.0 * g_dimless ** 2 / 4.0
    quadratic = c1 * us + c2 * us ** 2
    fitted = matrix @ coefficients
    c1_error = abs(c1_fit - c1) / max(abs(c1), 1e-10)
    c2_error = abs(c2_fit - c2) / max(abs(c2), 1e-8)
    series_error = relative_array_error(quadratic, numeric)
    passed = bool(
        c1_error <= cfg.chi_series_rel_accept
        and c2_error <= cfg.chi_series_rel_accept
        and series_error <= cfg.chi_series_rel_accept
    )

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(us, numeric, "o", ms=4, label=r"$\chi_{\mathrm{FFT}}$")
    ax.plot(us, fitted, "-", lw=2, label=r"$\chi_{\mathrm{fit}}$")
    ax.plot(us, quadratic, "--", lw=2, label=r"$\chi_{\mathrm{series}}$")
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$\chi(u)$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "08_chi_series_validation.png"))

    save_csv(
        fig_prefix(cfg.outdir, "08_chi_series_validation.csv"),
        ["u", "chi_fft", "chi_fit", "chi_series"],
        [us, numeric, fitted, quadratic],
    )

    return {
        "chi_series_pass": passed,
        "c1_fit": float(c1_fit),
        "c2_fit": float(c2_fit),
        "c1_theory": float(c1),
        "c2_theory": float(c2),
        "c1_rel_err": float(c1_error),
        "c2_rel_err": float(c2_error),
        "series_max_rel_err": series_error,
    }

def unavailable_plot(cfg, tag, message):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        wrap=True,
        fontsize=14,
    )
    queue_fig(fig, fig_prefix(cfg.outdir, tag + ".png"))

def plot_geometry(cfg, geom):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    xi = geom["xi_grid"]

    for values, label in (
        (geom["G"], r"$\mathcal{G}$"),
        (geom["n0"], r"$n_0$"),
        (geom["d3_vals"], r"$\partial_\xi^3\widetilde V$"),
        (geom["G"] * geom["d3_vals"], r"$\mathcal{G}\partial_\xi^3\widetilde V$"),
    ):
        ax.plot(xi, values, lw=2, label=label)

    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\mathcal{G},\ n_0,\ \partial_\xi^3\widetilde V$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "01_geometry_locking.png"))

    save_csv(
        fig_prefix(cfg.outdir, "01_geometry_locking.csv"),
        ["xi", "G", "n0", "d3Vtilde", "G_d3Vtilde", "rho_perp"],
        [
            xi,
            geom["G"],
            geom["n0"],
            geom["d3_vals"],
            geom["G"] * geom["d3_vals"],
            geom["rho_perp"],
        ],
    )

def plot_time_kernel(cfg, Jres):
    tau = Jres["taus"]
    chi = Jres["chi_t"]
    folded = (Jres["tau_int"] - tau) * chi
    cumulative = cumulative_trapezoid(folded, tau)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(tau, chi, lw=2, label=r"$\chi(u)$")
    ax.plot(tau, folded, lw=2, label=r"$(\Delta\tau-u)\chi(u)$")
    ax.plot(
        tau,
        cumulative,
        lw=2,
        label=r"$\int_0^u(\Delta\tau-s)\chi(s)\,ds$",
    )
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$\chi,\ (\Delta\tau-u)\chi,\ \mathcal{T}_{\chi}(u)$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "02_time_kernel.png"))

    save_csv(
        fig_prefix(cfg.outdir, "02_time_kernel.csv"),
        ["u", "chi", "folded_chi", "cumulative_Tchi"],
        [tau, chi, folded, cumulative],
    )

def plot_spectral(cfg, omega_min, omega_max, Jres):
    if Jres["omega_grid"] is None:
        unavailable_plot(cfg, "03_spectral_ruler", "Selected band unavailable")
        return

    omega = Jres["omega_grid"]
    span = Jres["Delta_meas"]
    weight = Jres["omega_filter"]
    mean_weight = trapz(weight, Jres["log_omega"]) / span
    weight_normalized = signed_normalize(weight, mean_weight)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.semilogx(
        omega,
        weight_normalized,
        lw=2,
        label=r"$\omega F/\langle\omega F\rangle_{\log}$",
    )
    ax.semilogx(
        omega,
        Jres["normalized_transform"],
        lw=2,
        label=r"$\widehat\chi_{\rm R}/\langle\widehat\chi_{\rm R}\rangle_{\omega F}$",
    )
    ax.semilogx(
        omega,
        Jres["normalized_product"],
        lw=2,
        label=r"$g(\omega)$",
    )
    ax.set_xlabel(r"$\omega=\Omega\tau_0$")
    ax.set_ylabel(r"$q(\omega)/\langle q\rangle$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "03_spectral_ruler.png"))

    save_csv(
        fig_prefix(cfg.outdir, "03_spectral_ruler.csv"),
        ["omega", "F", "omegaF", "chi_hat_even",
         "chi_hat_normalized", "weight_norm", "product_norm"],
        [omega, Jres["filter_values"], weight,
         Jres["chi_hat_vals_pos"].real,
         Jres["normalized_transform"],
         weight_normalized,
         Jres["normalized_product"]],
    )

def plot_band_consistency(cfg, omega_min, omega_max, Jres):
    if Jres["omega_grid"] is None:
        unavailable_plot(cfg, "04_band_cumulative", "Selected band unavailable")
        return

    product = Jres["omega_filter"] * Jres["chi_hat_vals_pos"].real
    cumulative = cumulative_trapezoid(
        product,
        Jres["log_omega"],
    ) / (2.0 * np.pi)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.semilogx(Jres["omega_grid"], cumulative, lw=2)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\mathcal{T}_{\chi}^{\mathrm{band}}(\omega)$")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "04_band_cumulative.png"))

    save_csv(
        fig_prefix(cfg.outdir, "04_band_cumulative.csv"),
        ["omega", "Tchi_band_cumulative"],
        [Jres["omega_grid"], cumulative],
    )

def plot_log_slope_omegaF(cfg, omega_min, omega_max):
    if not np.isfinite(omega_max) or not 0 < omega_min < omega_max:
        unavailable_plot(cfg, "05_ruler_slope", "Selected band unavailable")
        return np.inf

    tau_int = basic_scales(cfg)[5]
    omega = np.geomspace(omega_min, omega_max, 1001)
    x = 0.5 * omega * tau_int

    with np.errstate(divide="ignore", invalid="ignore"):
        slope = 2.0 * x / np.tan(x) - 1.0

    first_zero = max(1, int(np.ceil(x[0] / np.pi)))
    has_zero = first_zero * np.pi <= x[-1]
    maximum = np.inf if has_zero else float(np.max(np.abs(slope)))

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.semilogx(omega, slope, lw=2)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\partial_{\log\omega}\log(\omega F)$")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "05_ruler_slope.png"))

    save_csv(
        fig_prefix(cfg.outdir, "05_ruler_slope.csv"),
        ["omega", "slope"],
        [omega, slope],
    )
    return maximum

def plot_window_filter(cfg, omega_min, omega_max):
    tau_int = basic_scales(cfg)[5]

    if not np.isfinite(omega_max) or not 0 < omega_min < omega_max:
        unavailable_plot(cfg, "06_window_filter", "Selected band unavailable")
        return

    omega = np.geomspace(
        max(omega_min / 10.0, 1e-6),
        max(omega_max * 10.0, 10.0 / tau_int),
        1601,
    )
    F = filter_rectangular_double_sided(omega, tau_int)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.loglog(omega, F, lw=2)
    ax.axvline(omega_min, c="k", ls="--")
    ax.axvline(omega_max, c="k", ls="--")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$F_{\Delta\tau}(\omega)$")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "06_window_filter.png"))

    save_csv(
        fig_prefix(cfg.outdir, "06_window_filter.csv"),
        ["omega", "F"],
        [omega, F],
    )

def plot_hermite_basis(cfg):
    eta, _, phi, he3, w = hermite_objects(cfg.J_n_eta, cfg.J_eta_max)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(eta, phi, lw=2, label=r"$\phi$")
    ax.plot(eta, he3, lw=2, label=r"$\mathrm{He}_3$")
    ax.plot(eta, w, lw=2, label=r"$w$")
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$\phi,\ \mathrm{He}_3,\ w$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "07_hermite_basis.png"))

    save_csv(
        fig_prefix(cfg.outdir, "07_hermite_basis.csv"),
        ["eta", "phi", "He3", "w"],
        [eta, phi, he3, w],
    )

def plot_remainders(cfg, remainder, main_abs_time, main_abs_band):
    keys = ["E_p", "E_a", "E_s", "E_f", "E_chi"]
    values = np.array([remainder[key] for key in keys])
    rel_time = np.array([
        safe_div(value, main_abs_time)
        for value in values
    ])
    rel_band = np.array([
        safe_div(value, main_abs_band)
        for value in values
    ])

    save_csv(
        fig_prefix(cfg.outdir, "09_remainder_budget.csv"),
        ["channel", "E_over_pth_proxy", "relative_time", "relative_band"],
        [keys, values, rel_time, rel_band],
    )

    if not np.any(np.isfinite(values)):
        unavailable_plot(
            cfg,
            "09_remainder_budget",
            "Finite-window component bounds are unavailable.\n"
            "Reduced-channel agreement is not a physical remainder bound.",
        )
        return

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(keys))
    ax.bar(
        x - 0.18,
        rel_time,
        0.36,
        label=r"$\mathcal{E}_j/|\delta\eta_{\rm time}|$",
    )
    ax.bar(
        x + 0.18,
        rel_band,
        0.36,
        label=r"$\mathcal{E}_j/|\delta\eta_{\rm band}|$",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([r"$p$", r"$a$", r"$s$", r"$f$", r"$\chi$"])
    ax.set_ylabel(r"$R_{\mathcal{E}}^{\mathrm{proxy}}$")
    ax.set_title("Assumption-dependent proxy")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "09_remainder_budget.png"))

def plot_virtual_environment(cfg, virtual):
    keys = [
        "Tchi_time",
        "Tchi_band",
        "Tvirt_total_bound",
        "T_eff_observed",
    ]
    labels = [
        r"$\mathcal{T}_{\chi}$",
        r"$\mathcal{T}_{\chi}^{\rm band}$",
        r"$B_{\delta\mathcal{T}}$",
        r"$\mathcal{T}_{\rm eff}$",
    ]
    values = np.array([virtual[key] for key in keys])

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    finite = np.isfinite(values)
    positions = np.arange(len(values))
    ax.bar(positions[finite], values[finite])

    for index in positions[~finite]:
        ax.text(
            index,
            0.02,
            "N/A",
            transform=ax.get_xaxis_transform(),
            ha="center",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\mathcal{T}$")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "10_virtual_environment.png"))

    save_csv(
        fig_prefix(cfg.outdir, "10_virtual_environment.csv"),
        ["quantity", "value"],
        [keys, values],
    )

def plot_virtual_breakdown(cfg, virtual):
    names = ["p", "a", "s", "f", "chi"]
    values = np.array([
        virtual["Tvirt_" + name + "_proxy"]
        for name in names
    ])

    save_csv(
        fig_prefix(cfg.outdir, "11_virtual_breakdown.csv"),
        ["channel", "Tvirt_proxy"],
        [names, values],
    )

    if not np.any(np.isfinite(values)):
        unavailable_plot(
            cfg,
            "11_virtual_breakdown",
            "Virtual-response component estimates are unavailable.",
        )
        return

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.bar(np.arange(len(values)), values)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels([r"$p$", r"$a$", r"$s$", r"$f$", r"$\chi$"])
    ax.set_ylabel(r"$|\delta\mathcal{T}_j|_{\rm proxy}$")
    ax.set_title("Assumption-dependent proxy")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "11_virtual_breakdown.png"))

def plot_validity(cfg, checks):
    names = [check[0] for check in checks]
    statuses = [
        "unknown" if check[1] is None
        else ("pass" if check[1] else "fail")
        for check in checks
    ]
    values = [
        0.5 if check[1] is None else float(check[1])
        for check in checks
    ]
    colors = [
        "gray" if check[1] is None
        else ("tab:green" if check[1] else "tab:red")
        for check in checks
    ]

    fig, ax = plt.subplots(figsize=(9.2, 7.0))
    ax.barh(np.arange(len(names)), values, color=colors)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(r"$P_{\mathrm{check}}$")

    for index, status in enumerate(statuses):
        ax.text(0.02, index, status, va="center", fontsize=10)

    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "12_validity.png"))

    save_csv(
        fig_prefix(cfg.outdir, "12_validity.csv"),
        ["name", "status", "value", "threshold"],
        [
            names,
            statuses,
            [check[2] for check in checks],
            [check[3] for check in checks],
        ],
    )

def plot_linear_scan(cfg, tag, x, response, theory_slope, xlabel, K_ref):
    slope, intercept, R2, ci95, fitted = linear_fit(x, response)
    slope_error = relative_error(slope, theory_slope)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(x, response, "o", ms=4)
    ax.plot(x, fitted, "-", lw=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\delta\eta_1=\delta p_1/p_{\mathrm{th}}$")
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, tag + ".png"))

    save_csv(
        fig_prefix(cfg.outdir, tag + ".csv"),
        [
            "x",
            "delta_eta1",
            "fit",
            "slope",
            "intercept",
            "R2",
            "CI95_normal_halfwidth",
            "theory_slope",
            "relative_slope_error",
            "K_calibrated",
        ],
        [
            x,
            response,
            fitted,
            slope,
            intercept,
            R2,
            ci95,
            theory_slope,
            slope_error,
            K_ref,
        ],
    )

    return {
        "slope": slope,
        "intercept": intercept,
        "R2": R2,
        "CI95": ci95,
        "theory": theory_slope,
        "rel_slope_error": slope_error,
        "scope": "algebraic_implementation_check",
        "K_reference": K_ref,
    }

def plot_scan_delta(cfg, p_th, eps2, K, Tchi_ref):
    values = np.linspace(
        cfg.delta_scan_min,
        cfg.delta_scan_max,
        cfg.scan_delta_points,
    )
    slope = -eps2 * K * Tchi_ref
    return plot_linear_scan(
        cfg,
        "13_scan_delta",
        values,
        slope * values,
        slope,
        r"$\lambda_{\mathrm{rep}}$",
        K,
    )

def plot_scan_eps2(cfg, p_th, eps2_ref, K, Tchi_ref):
    values = eps2_ref * np.linspace(
        cfg.eps2_scan_factor_min,
        cfg.eps2_scan_factor_max,
        cfg.scan_eps2_points,
    )
    slope = -K * Tchi_ref
    return plot_linear_scan(
        cfg,
        "14_scan_eps2",
        values,
        slope * values,
        slope,
        r"$\epsilon^2$",
        K,
    )

def plot_scan_K(cfg, p_th, eps2, K_ref, Tchi_ref):
    values = K_ref * np.linspace(
        cfg.K_scan_factor_min,
        cfg.K_scan_factor_max,
        cfg.scan_K_points,
    )
    slope = -eps2 * Tchi_ref
    return plot_linear_scan(
        cfg,
        "15_scan_K",
        values,
        slope * values,
        slope,
        r"$K$",
        K_ref,
    )

def attenuation_weights(cfg):
    ell = min(HBAR / np.sqrt(cfg.m * K_B * cfg.T), cfg.L_v)
    rate = cfg.Gamma_phi_bg + 0.5 * Lambda_coll(cfg) * ell ** 2
    indices = np.arange(1, cfg.N_windows + 1)
    exponents = (
        indices * rate * cfg.delta_t
        + (indices - 1) * cfg.Gamma_phi_bg * cfg.gap_time
    )
    weights = np.exp(-exponents)
    return weights, float(np.sum(weights)), float(np.sum(weights ** 2))

def recover_environment_K_values(
    response,
    lever,
    epsilon,
    K_reference,
    cfg,
):
    response = np.asarray(response, dtype=float)
    lever = np.asarray(lever, dtype=float)

    threshold = max(
        cfg.recovery_lever_abs_floor
        if hasattr(cfg, "recovery_lever_abs_floor")
        else 1e-14,
        (
            cfg.recovery_lever_rel_floor
            if hasattr(cfg, "recovery_lever_rel_floor")
            else 1e-10
        ) * max(float(np.max(np.abs(lever))), 1e-300),
    )

    valid = (
        np.isfinite(response)
        & np.isfinite(lever)
        & (np.abs(lever) > threshold)
    )
    recovered = np.full_like(response, np.nan, dtype=float)
    recovered[valid] = (
        -response[valid]
        / (float(epsilon) ** 2 * lever[valid])
    )
    return recovered, valid, threshold

def environment_factorization_scan(
    cfg,
    base_geometry,
    p_th,
    epsilon,
    tau0,
    tau_int,
    beta,
    g_dimless,
    omega_min,
    omega_max,
):
    factors = np.geomspace(
        cfg.env_scan_factor_min,
        cfg.env_scan_factor_max,
        cfg.env_scan_points,
    )
    xi0, _, d3, _ = build_potential(cfg, p_th)
    rows = []

    for factor in factors:
        trial = copy.deepcopy(cfg)
        trial.Gamma_s_const = cfg.Gamma_s_const * factor
        _, app = a_xx_a_pp_profiles(
            trial,
            tau0,
            p_th,
            trial.chi_use_total,
        )
        snapshot = compute_geometry(trial, epsilon, xi0, d3)
        result = compute_chi_and_J(
            trial,
            tau0,
            tau_int,
            app(0),
            g_dimless,
            omega_min,
            omega_max,
            tau_int,
        )
        K = snapshot["K"]
        leverage = result["Tchi_dimless"]
        response = -epsilon ** 2 * K * leverage
        recovered = safe_div(-response, epsilon ** 2 * leverage)

        rows.append([
            factor,
            app(0),
            K,
            leverage,
            result["Tchi_from_band"],
            response,
            recovered,
        ])

    data = np.asarray(rows)
    K_ref = float(base_geometry["K"])
    K_trial_error = relative_array_error(
        data[:, 2],
        np.full(len(data), K_ref),
    )

    recovered_values, recovery_valid, recovery_threshold = (
        recover_environment_K_values(
            data[:, 5],
            data[:, 3],
            epsilon,
            K_ref,
            cfg,
        )
    )
    data[:, 6] = recovered_values

    recovered_error = (
        relative_array_error(
            data[recovery_valid, 6],
            np.full(np.count_nonzero(recovery_valid), K_ref),
        )
        if np.any(recovery_valid)
        else np.inf
    )

    slope, intercept, R2, ci95, fitted = linear_fit(
        data[:, 3],
        data[:, 5],
    )
    theory = -epsilon ** 2 * K_ref
    slope_error = relative_error(slope, theory)

    independent_K = compute_K_independent_legendre(
        cfg,
        epsilon,
        base_geometry["xi_grid"][
            len(base_geometry["xi_grid"]) // 2
        ],
        build_potential(cfg, p_th)[2],
    )["K"]
    independent_K_error = relative_error(independent_K, K_ref)

    passed = bool(
        K_trial_error <= cfg.env_K_rel_accept
        and recovered_error <= cfg.env_reduced_rel_accept
        and independent_K_error <= cfg.env_reduced_rel_accept
        and R2 >= cfg.fit_R2_accept
        and slope_error <= cfg.algebraic_slope_rel_accept
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    axes = axes.ravel()
    axes[0].semilogx(data[:, 1], data[:, 2] / K_ref, "o-")
    axes[1].semilogx(data[:, 1], data[:, 3], "o-")
    axes[2].semilogx(data[:, 1], data[:, 5], "o-")
    axes[3].semilogx(data[:, 1], data[:, 6], "o-")

    labels = [
        r"$K/K_{\mathrm{cal}}$",
        r"$\mathcal{T}_{\chi}$",
        r"$\delta\eta_1$",
        r"$K_{\mathrm{rec}}$",
    ]

    for ax, ylabel in zip(axes, labels):
        ax.set_xlabel(r"$\widetilde a_{pp}$")
        ax.set_ylabel(ylabel)
        style_axes(ax)

    try:
        fig.tight_layout()
    except Exception:
        fig.subplots_adjust(
            left=0.10,
            right=0.97,
            bottom=0.10,
            top=0.95,
            wspace=0.30,
            hspace=0.30,
        )

    queue_fig(fig, fig_prefix(cfg.outdir, "16_environment_scan.png"))

    save_csv(
        fig_prefix(cfg.outdir, "16_environment_scan.csv"),
        [
            "factor",
            "a_pp",
            "K_calibrated",
            "Tchi",
            "Tchi_band",
            "delta_eta1",
            "K_recovered",
            "fit",
        ],
        list(data.T) + [fitted],
    )

    return {
        "env_factorization_pass": passed,
        "env_K_rel_span": K_trial_error,
        "env_reduced_K_rel_span": recovered_error,
        "env_independent_K": independent_K,
        "env_independent_K_rel_err": independent_K_error,
        "env_recovery_threshold": recovery_threshold,
        "env_recovery_valid_fraction": (
            float(np.mean(recovery_valid))
            if recovery_valid.size else 0.0
        ),
        "env_slope": slope,
        "env_slope_theory": theory,
        "env_slope_rel_err": slope_error,
        "env_R2": R2,
        "env_CI95": ci95,
        "env_K_reference": K_ref,
        "scope": "reduced_channel_with_independent_K_check",
    }

def approximate_Tchi_dimensionless(tau_int, a_pp, g_dimless):
    c1 = -3.5 * a_pp
    c2 = 63.0 * a_pp ** 2 / 8.0 - 7.0 * g_dimless ** 2 / 4.0
    return c1 * tau_int ** 3 / 6.0 + c2 * tau_int ** 4 / 12.0

def plot_regime_diagram(cfg, geom, p_th, epsilon, g_dimless):
    if not cfg.enable_remainder_proxy:
        unavailable_plot(
            cfg,
            "17_regime_diagram",
            "A physical remainder regime map is not available.\n"
            "No certified finite-window remainder model was supplied.",
        )
        save_csv(
            fig_prefix(cfg.outdir, "17_regime_diagram.csv"),
            ["status"],
            [["not_available_without_remainder_model"]],
        )
        return

    tau0 = basic_scales(cfg)[4]
    physical_durations = np.linspace(
        cfg.regime_delta_min,
        cfg.regime_delta_max,
        cfg.regime_delta_points,
    )
    durations = physical_durations / tau0
    factors = np.geomspace(
        cfg.env_scan_factor_min,
        cfg.env_scan_factor_max,
        cfg.regime_env_points,
    )
    ratios = np.full((len(factors), len(durations)), np.nan)

    for i, factor in enumerate(factors):
        trial = copy.deepcopy(cfg)
        trial.Gamma_s_const = cfg.Gamma_s_const * factor
        _, app = a_xx_a_pp_profiles(
            trial,
            tau0,
            p_th,
            trial.chi_use_total,
        )

        for j, duration in enumerate(durations):
            base = qbr_precompute_chi_base(
                trial,
                tau0,
                duration,
                app(0),
                g_dimless,
            )
            remainder = compute_remainders(
                trial,
                p_th,
                epsilon,
                duration,
                geom,
                base,
                app(0) * cfg.kappa_eta_IR ** 2,
            )
            main = abs(
                epsilon ** 2
                * geom["K"]
                * base["Tchi_dimless"]
            )
            ratios[i, j] = safe_div(
                remainder["E_total_proxy"],
                main,
            )

    X, Y = np.meshgrid(durations, factors)
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    image = ax.pcolormesh(
        X,
        Y,
        np.log10(np.maximum(ratios, 1e-300)),
        shading="auto",
    )
    fig.colorbar(image, ax=ax).set_label(
        r"$\log_{10}R_{\mathcal{E}}^{\mathrm{proxy}}$"
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta\tau$")
    ax.set_ylabel(r"$\Gamma_s/\Gamma_{s0}$")
    ax.set_title(
        "Assumption-dependent proxy, not a certified regime boundary"
    )
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "17_regime_diagram.png"))

    save_csv(
        fig_prefix(cfg.outdir, "17_regime_diagram.csv"),
        ["Delta_tau", "factor", "E_proxy_over_main"],
        [X.ravel(), Y.ravel(), ratios.ravel()],
    )

def spectral_subband_scan(cfg, epsilon, K, base, lower, upper, calibrated):
    if not (
        np.isfinite(lower)
        and np.isfinite(upper)
        and 0 < lower < upper
    ):
        result = {
            "status": "empty_or_unavailable_band",
            "physical_validation": False,
        }
        save_summary(cfg, "25_subband_summary", result)
        return result

    maximum_span = np.log(upper / lower)
    spans = np.linspace(
        0.1 * maximum_span,
        maximum_span,
        cfg.subband_points,
    )
    rows = []

    for span in spans:
        report = qbr_eval_band_from_chi_base(
            cfg,
            base,
            lower,
            lower * np.exp(span),
        )
        response = -epsilon ** 2 * K * report["Tchi_from_band"]
        conditioning = band_conditioning_report(cfg, report)

        rows.append([
            span,
            report["J_realchi"],
            report["Tchi_from_band"],
            response,
            report["flatness"],
            report["flatness_g"],
            float(conditioning["conditioned"]),
        ])

    data = np.asarray(rows)
    slope, intercept, R2, ci95, fitted = linear_fit(
        data[:, 0],
        data[:, 3],
    )
    gain = data[-1, 1]
    theory = -epsilon ** 2 * K * gain
    gain_variation = relative_array_error(
        data[:, 1],
        np.full(len(data), gain),
    )
    slope_error = relative_error(slope, theory)

    result = {
        "status": "recomputed_reduced_subbands",
        "J_reference": gain,
        "gain_relative_variation": gain_variation,
        "slope": slope,
        "theory_slope_at_reference_gain": theory,
        "relative_slope_error": slope_error,
        "R2": R2,
        "CI95_normal_halfwidth": ci95,
        "all_subbands_conditioned": bool(np.all(data[:, 6] == 1)),
        "operational_band_calibrated": bool(calibrated),
        "numerical_bare_bandwidth_linearity_pass": bool(
            np.all(data[:, 6] == 1)
            and R2 >= cfg.fit_R2_accept
            and slope_error <= cfg.fit_slope_rel_accept
            and gain_variation <= cfg.fit_slope_rel_accept
        ),
        "physical_validation": False,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    axes[0].plot(data[:, 0], data[:, 3], "o")
    axes[0].plot(data[:, 0], fitted, "-")
    axes[0].set_xlabel(r"$\Delta_{\log}$")
    axes[0].set_ylabel(r"$\delta\eta_1^{\mathrm{band}}$")
    axes[1].plot(data[:, 0], data[:, 1], "o-")
    axes[1].set_xlabel(r"$\Delta_{\log}$")
    axes[1].set_ylabel(r"$J_{\mathrm{meas}}$")

    for ax in axes:
        style_axes(ax)

    queue_fig(fig, fig_prefix(cfg.outdir, "25_subband_scan.png"))

    save_csv(
        fig_prefix(cfg.outdir, "25_subband_scan.csv"),
        [
            "Delta_log",
            "J_meas",
            "Tchi_band",
            "delta_eta1_band",
            "flatness",
            "flatness_g",
            "conditioned",
        ],
        list(data.T),
    )
    save_summary(cfg, "25_subband_summary", result)
    return result

def make_local_xi_edges(
    xi_min,
    xi_max,
    n_xi,
    center,
    sigma,
    refinement_factor,
    refinement_radius_sigma,
):
    if xi_max <= xi_min:
        raise ValueError("Invalid spatial domain")
    if n_xi < 33:
        raise ValueError("Spatial cell count must be at least 33")
    if sigma <= 0 or refinement_factor < 1:
        raise ValueError("Invalid local refinement parameters")

    base_edges = np.linspace(xi_min, xi_max, int(n_xi) + 1)
    if refinement_factor <= 1:
        return base_edges

    radius = refinement_radius_sigma * sigma
    inner_left = max(xi_min, center - radius)
    inner_right = min(xi_max, center + radius)

    if inner_right <= inner_left:
        return base_edges

    base_dx = (xi_max - xi_min) / int(n_xi)
    target_dx = base_dx / refinement_factor
    pieces = [np.array([xi_min])]

    if inner_left > xi_min:
        n_left = max(1, int(np.ceil((inner_left - xi_min) / base_dx)))
        pieces.append(np.linspace(xi_min, inner_left, n_left + 1)[1:])

    n_inner = max(2, int(np.ceil((inner_right - inner_left) / target_dx)))
    pieces.append(np.linspace(inner_left, inner_right, n_inner + 1)[1:])

    if inner_right < xi_max:
        n_right = max(1, int(np.ceil((xi_max - inner_right) / base_dx)))
        pieces.append(np.linspace(inner_right, xi_max, n_right + 1)[1:])

    edges = np.unique(np.concatenate(pieces))
    if edges[0] != xi_min:
        edges = np.insert(edges, 0, xi_min)
    if edges[-1] != xi_max:
        edges = np.append(edges, xi_max)
    if np.any(np.diff(edges) <= 0):
        raise FloatingPointError("Generated spatial cell edges are not increasing")
    return edges

def finite_volume_cell_geometry(edges):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Cell edges must be strictly increasing")
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, widths

def finite_volume_integral_1d(values, widths):
    values = np.asarray(values, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if values.shape[-1] != widths.shape[0]:
        raise ValueError("Finite-volume values and cell widths differ")
    return np.sum(values * widths, axis=-1)

def finite_volume_integral_2d(values, dx, deta):
    values = np.asarray(values, dtype=float)
    dx = np.asarray(dx, dtype=float)
    if values.ndim != 2 or values.shape != (len(deta), len(dx)):
        raise ValueError("Invalid finite-volume phase-space array shape")
    return float(np.sum(values * deta[:, None] * dx[None, :]))

def finite_volume_aperture_weights(edges, aperture_min, aperture_max):
    edges = np.asarray(edges, dtype=float)
    if not aperture_min < aperture_max:
        raise ValueError("Invalid aperture interval")
    return np.maximum(
        0.0,
        np.minimum(edges[1:], aperture_max)
        - np.maximum(edges[:-1], aperture_min),
    )

def finite_volume_gaussian_mass(xi, dx, mu, sigma):
    density = matched_gaussian_density(xi, mu, sigma)
    return float(np.dot(density, dx))

def finite_volume_normalize(W, dx, deta):
    W = np.asarray(W, dtype=float)
    dx = np.asarray(dx, dtype=float)
    deta = np.asarray(deta, dtype=float)
    if W.shape != (len(deta), len(dx)):
        raise ValueError("Invalid finite-volume density shape")
    mass = finite_volume_integral_2d(W, dx, deta)
    if not np.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Invalid finite-volume initial mass")
    return W / mass, float(mass)

def direct_force_integrand_fv(
    W,
    xi,
    dx,
    eta,
    deta,
    d1V_values_xi,
    aperture_weights,
):
    W = np.asarray(W, dtype=float)
    xi = np.asarray(xi, dtype=float)
    dx = np.asarray(dx, dtype=float)
    eta = np.asarray(eta, dtype=float)
    deta = np.asarray(deta, dtype=float)
    force = np.asarray(d1V_values_xi, dtype=float)
    aperture_weights = np.asarray(aperture_weights, dtype=float)

    if W.shape != (len(eta), len(xi)):
        raise ValueError("Invalid finite-volume force-pairing density")
    if force.shape != xi.shape or aperture_weights.shape != xi.shape:
        raise ValueError("Invalid finite-volume force or aperture weights")
    if deta.shape != eta.shape or dx.shape != xi.shape:
        raise ValueError("Invalid finite-volume quadrature weights")

    density_xi = np.sum(W * deta[:, None], axis=0)
    value = float(np.dot(aperture_weights, force * density_xi))
    if not np.isfinite(value):
        raise FloatingPointError("Non-finite aperture force pairing")
    return value

def pde_transport_rhs_fv(
    W,
    velocity_x,
    velocity_eta,
    edges_xi,
    centers_xi,
    widths_xi,
    eta,
    delta_eta,
    a_xx,
    a_pp,
):
    W = np.asarray(W, dtype=float)
    edges_xi = np.asarray(edges_xi, dtype=float)
    centers_xi = np.asarray(centers_xi, dtype=float)
    widths_xi = np.asarray(widths_xi, dtype=float)
    eta = np.asarray(eta, dtype=float)

    n_eta, n_xi = W.shape
    if W.shape != (len(eta), len(centers_xi)):
        raise ValueError("Invalid finite-volume state shape")
    if len(widths_xi) != n_xi or len(edges_xi) != n_xi + 1:
        raise ValueError("Invalid finite-volume spatial grid")
    if np.any(widths_xi <= 0):
        raise ValueError("Spatial cell widths must be positive")

    flux_x = np.empty((n_eta, n_xi + 1), dtype=float)
    positive_x = np.maximum(velocity_x, 0.0)[:, None]
    negative_x = np.minimum(velocity_x, 0.0)[:, None]

    if n_xi > 1:
        center_distances = np.diff(centers_xi)
        flux_x[:, 1:-1] = (
            positive_x * W[:, :-1]
            + negative_x * W[:, 1:]
            - a_xx * (W[:, 1:] - W[:, :-1]) / center_distances[None, :]
        )

    left_distance = centers_xi[0] - edges_xi[0]
    right_distance = edges_xi[-1] - centers_xi[-1]
    if left_distance <= 0 or right_distance <= 0:
        raise ValueError("Invalid boundary-cell center distances")

    flux_x[:, 0] = (
        np.minimum(velocity_x, 0.0) * W[:, 0]
        - a_xx * W[:, 0] / left_distance
    )
    flux_x[:, -1] = (
        np.maximum(velocity_x, 0.0) * W[:, -1]
        + a_xx * W[:, -1] / right_distance
    )

    next_eta = np.roll(W, -1, axis=0)
    positive_eta = np.maximum(velocity_eta, 0.0)[None, :]
    negative_eta = np.minimum(velocity_eta, 0.0)[None, :]
    flux_eta = (
        positive_eta * W
        + negative_eta * next_eta
        - a_pp * (next_eta - W) / delta_eta
    )

    divergence_x = (
        flux_x[:, 1:] - flux_x[:, :-1]
    ) / widths_xi[None, :]
    divergence_eta = (
        flux_eta - np.roll(flux_eta, 1, axis=0)
    ) / delta_eta

    return -divergence_x - divergence_eta

def spectral_derivative_multiplier(
    n_eta,
    delta_eta,
    filter_strength,
    filter_power,
):
    k = 2.0 * np.pi * np.fft.fftfreq(n_eta, d=delta_eta)

    if filter_strength is None or filter_strength <= 0:
        spectral_filter = np.ones_like(k)
    else:
        kmax = float(np.max(np.abs(k)))
        if kmax == 0:
            spectral_filter = np.ones_like(k)
        else:
            spectral_filter = np.exp(
                -float(filter_strength)
                * (np.abs(k) / kmax) ** int(filter_power)
            )

    return ((1j * k) ** 3 * spectral_filter)[:, None], spectral_filter

def estimate_fv_cfl_rate(
    velocity_x,
    velocity_eta,
    dx,
    delta_eta,
    a_xx,
    a_pp,
):
    dx = np.asarray(dx, dtype=float)
    if np.any(dx <= 0):
        raise ValueError("Spatial cell widths must be positive")

    advection_x = float(np.max(np.abs(velocity_x) / dx))
    advection_eta = float(np.max(np.abs(velocity_eta)) / delta_eta)
    diffusion_x = float(4.0 * a_xx / np.min(dx) ** 2)
    diffusion_eta = float(2.0 * a_pp / delta_eta ** 2)
    return advection_x + advection_eta + diffusion_x + diffusion_eta

def solve_w0_w2_direct(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx_value,
    a_pp_value,
    xi0,
    d1Vtilde,
    d3Vtilde,
    source_amp=1.0,
    enable_W2=True,
    max_cfl=0.40,
    filter_d3=True,
    source_filter_strength=None,
    spatial_n_xi=None,
    momentum_n_eta=None,
    xi_half_width=None,
    eta_max=None,
    dt_multiplier=1.0,
    refinement_factor=None,
    refinement_radius_sigma=None,
):
    if cfg.gamma_diss != 0.0:
        raise ValueError(
            "The PDE diagnostic implements the frictionless reference model only"
        )
    if not 0 < cfg.pde_cfl <= 0.5:
        raise ValueError("pde_cfl must lie in (0, 0.5]")
    if a_xx_value < 0 or a_pp_value < 0:
        raise ValueError("Diffusion coefficients must be nonnegative")
    if tau_int <= 0:
        raise ValueError("PDE duration must be positive")
    if dt_multiplier <= 0:
        raise ValueError("dt_multiplier must be positive")

    n_xi = int(cfg.pde_n_xi if spatial_n_xi is None else spatial_n_xi)
    n_eta = int(cfg.pde_n_eta if momentum_n_eta is None else momentum_n_eta)
    half_width = float(
        cfg.pde_xi_half_width if xi_half_width is None else xi_half_width
    )
    eta_limit = float(cfg.pde_eta_max if eta_max is None else eta_max)
    refine_factor = float(
        cfg.pde_refinement_factor
        if refinement_factor is None else refinement_factor
    )
    refine_radius = float(
        cfg.pde_refinement_radius_sigma
        if refinement_radius_sigma is None else refinement_radius_sigma
    )

    if n_xi < 33 or n_eta < 64:
        raise ValueError("PDE grid is too small")
    if n_xi * n_eta > 4_000_000:
        raise ValueError("PDE grid exceeds the allocation safety limit")
    if half_width <= 0 or eta_limit <= 0:
        raise ValueError("PDE domain half-widths must be positive")
    if refine_factor < 1 or refine_radius < 1:
        raise ValueError("Invalid local refinement parameters")

    sigma_x = initial_density_sigma(cfg, epsilon)
    if sigma_x < 0.5 * epsilon:
        raise ValueError(
            "The uncorrelated Gaussian initialization violates its uncertainty constraint"
        )

    xi_min = xi0 - half_width
    xi_max = xi0 + half_width
    edges_xi = make_local_xi_edges(
        xi_min,
        xi_max,
        n_xi,
        xi0,
        sigma_x,
        refine_factor,
        refine_radius,
    )
    xi, dx = finite_volume_cell_geometry(edges_xi)

    if len(xi) * n_eta > 4_000_000:
        raise ValueError("Refined PDE grid exceeds the allocation safety limit")

    delta_eta = 2.0 * eta_limit / n_eta
    eta_edges = np.linspace(-eta_limit, eta_limit, n_eta + 1)
    eta = 0.5 * (eta_edges[:-1] + eta_edges[1:])
    deta = np.full(n_eta, delta_eta, dtype=float)

    aperture_min, aperture_max = geometry_aperture(
        cfg,
        xi0,
        cfg.psf_width / cfg.L_v,
    )
    if not edges_xi[0] < aperture_min < aperture_max < edges_xi[-1]:
        raise ValueError("PDE domain must contain the measurement aperture")

    aperture_weights = finite_volume_aperture_weights(
        edges_xi,
        aperture_min,
        aperture_max,
    )
    if not np.any(aperture_weights > 0):
        raise ValueError("Spatial grid does not resolve the measurement aperture")

    d1x = np.asarray(d1Vtilde(xi), dtype=float)
    d3x = np.asarray(d3Vtilde(xi), dtype=float)
    if d1x.shape != xi.shape or d3x.shape != xi.shape:
        raise ValueError("Potential derivatives must match spatial cell centers")

    velocity_x = eta / beta
    velocity_eta = -d1x

    total_rate = estimate_fv_cfl_rate(
        velocity_x,
        velocity_eta,
        dx,
        delta_eta,
        a_xx_value,
        a_pp_value,
    )
    dt_safe = min(cfg.pde_cfl, max_cfl) / max(total_rate, 1e-12)
    dt_safe *= dt_multiplier
    n_t = max(1, int(np.ceil(tau_int / dt_safe)))

    if n_t > cfg.pde_max_steps:
        raise RuntimeError(
            f"PDE requires {n_t} steps, exceeding pde_max_steps={cfg.pde_max_steps}"
        )

    taus = np.linspace(0.0, tau_int, n_t + 1)
    dt = float(taus[1] - taus[0])
    eta_mean = cfg.m * cfg.v_group / p_th

    raw_initial = (
        matched_gaussian_density(eta, eta_mean, 1.0)[:, None]
        * matched_gaussian_density(xi, xi0, sigma_x)[None, :]
    )
    raw_initial_mass = finite_volume_integral_2d(
        raw_initial,
        dx,
        deta,
    )

    if not np.isfinite(raw_initial_mass) or raw_initial_mass <= 0:
        raise FloatingPointError("Invalid initial finite-volume mass")
    if abs(raw_initial_mass - 1.0) > cfg.direct_mass_accept:
        raise ValueError("PDE domain truncates excessive initial probability")

    W0, normalized_initial_mass = finite_volume_normalize(
        raw_initial,
        dx,
        deta,
    )
    W2 = np.zeros_like(W0)

    mass0 = np.empty(n_t + 1)
    mass2 = np.empty(n_t + 1)
    force0 = np.empty(n_t + 1)
    force2 = np.empty(n_t + 1)
    force_total = np.empty(n_t + 1)
    aperture_mass = np.empty(n_t + 1)
    eta_edge0 = np.empty(n_t + 1)
    eta_edge2 = np.empty(n_t + 1)
    xi_edge0 = np.empty(n_t + 1)
    xi_edge2 = np.empty(n_t + 1)
    mean_eta0 = np.empty(n_t + 1)

    if source_filter_strength is None:
        source_filter_strength = (
            cfg.pde_source_filter_strength if filter_d3 else 0.0
        )

    derivative_multiplier, spectral_filter = spectral_derivative_multiplier(
        n_eta,
        delta_eta,
        source_filter_strength,
        cfg.pde_source_filter_power,
    )

    def rhs(state0, state2):
        rhs0 = pde_transport_rhs_fv(
            state0,
            velocity_x,
            velocity_eta,
            edges_xi,
            xi,
            dx,
            eta,
            delta_eta,
            a_xx_value,
            a_pp_value,
        )

        if not enable_W2:
            return rhs0, np.zeros_like(state2)

        rhs2 = pde_transport_rhs_fv(
            state2,
            velocity_x,
            velocity_eta,
            edges_xi,
            xi,
            dx,
            eta,
            delta_eta,
            a_xx_value,
            a_pp_value,
        )

        if source_amp != 0.0:
            third = np.fft.ifft(
                derivative_multiplier
                * np.fft.fft(state0, axis=0),
                axis=0,
            ).real
            rhs2 -= source_amp * d3x[None, :] * third / 24.0

        return rhs0, rhs2

    def edge_mass_eta(state):
        count = min(2, state.shape[0] // 2)
        edge_values = np.sum(
            np.abs(state[:count, :]) * deta[:count, None]
        )
        edge_values += np.sum(
            np.abs(state[-count:, :]) * deta[-count:, None]
        )
        return float(np.sum(edge_values * dx))

    def edge_mass_xi(state):
        count = min(2, state.shape[1] // 2)
        left_mass = np.sum(
            np.abs(state[:, :count])
            * deta[:, None]
            * dx[None, :count]
        )
        right_mass = np.sum(
            np.abs(state[:, -count:])
            * deta[:, None]
            * dx[None, -count:]
        )
        return float(left_mass + right_mass)

    def record(index):
        mass0[index] = finite_volume_integral_2d(W0, dx, deta)
        mass2[index] = finite_volume_integral_2d(W2, dx, deta)
        force0[index] = direct_force_integrand_fv(
            W0,
            xi,
            dx,
            eta,
            deta,
            d1x,
            aperture_weights,
        )
        force2[index] = direct_force_integrand_fv(
            W2,
            xi,
            dx,
            eta,
            deta,
            d1x,
            aperture_weights,
        )
        force_total[index] = direct_force_integrand_fv(
            W0 + epsilon ** 2 * W2,
            xi,
            dx,
            eta,
            deta,
            d1x,
            aperture_weights,
        )
        density0 = np.sum(W0 * deta[:, None], axis=0)
        aperture_mass[index] = float(
            np.dot(aperture_weights, density0)
        )
        eta_edge0[index] = edge_mass_eta(W0)
        eta_edge2[index] = edge_mass_eta(W2)
        xi_edge0[index] = edge_mass_xi(W0)
        xi_edge2[index] = edge_mass_xi(W2)
        mean_eta0[index] = float(
            np.sum(eta[:, None] * W0 * deta[:, None] * dx[None, :])
        )

    record(0)

    for step in range(n_t):
        rhs0, rhs2 = rhs(W0, W2)
        stage0 = W0 + dt * rhs0
        stage2 = W2 + dt * rhs2
        rhs0_stage, rhs2_stage = rhs(stage0, stage2)
        W0 = 0.5 * W0 + 0.5 * (stage0 + dt * rhs0_stage)
        W2 = 0.5 * W2 + 0.5 * (stage2 + dt * rhs2_stage)

        if not np.all(np.isfinite(W0)) or not np.all(np.isfinite(W2)):
            raise FloatingPointError(
                f"Non-finite PDE solution at step {step + 1}"
            )

        record(step + 1)

    delta_eta0 = float(-trapz(force0, taus))
    delta_eta1 = float(-epsilon ** 2 * trapz(force2, taus))
    delta_eta_total = float(-trapz(force_total, taus))
    delta_eta_subtracted = float(delta_eta_total - delta_eta0)
    dx_min = float(np.min(dx))
    dx_max = float(np.max(dx))
    sigma_cells_min = float(sigma_x / dx_max)
    sigma_cells_local = float(sigma_x / dx_min)

    return {
        "solver_kind": "raw_pde_transport_diagnostic",
        "xi": xi,
        "xi_edges": edges_xi,
        "dx": dx,
        "eta": eta,
        "deta": deta,
        "W0_final": W0,
        "W2_final": W2,
        "taus": taus,
        "integrand_t": force2,
        "classical_integrand_t": force0,
        "total_integrand_t": force_total,
        "delta_eta0": delta_eta0,
        "delta_eta1_num": delta_eta1,
        "delta_eta_total_truncated": delta_eta_total,
        "delta_eta1_subtracted": delta_eta_subtracted,
        "subtraction_relative_error": relative_error(
            delta_eta_subtracted,
            delta_eta1,
        ),
        "W0_mass_hist": mass0,
        "W2_mass_hist": mass2,
        "aperture_mass_hist": aperture_mass,
        "W0_mass_drift": float(np.max(np.abs(mass0 - mass0[0]))),
        "W2_mass_drift": float(np.max(np.abs(mass2 - mass2[0]))),
        "eta_edge0_max": float(np.max(eta_edge0)),
        "eta_edge2_max": float(np.max(eta_edge2)),
        "xi_edge0_max": float(np.max(xi_edge0)),
        "xi_edge2_max": float(np.max(xi_edge2)),
        "mean_eta0_hist": mean_eta0,
        "n_t_used": n_t,
        "dt_used": dt,
        "delta_xi_min": dx_min,
        "delta_xi_max": dx_max,
        "delta_eta": delta_eta,
        "spatial_cell_count": len(xi),
        "momentum_cell_count": len(eta),
        "initial_sigma_cells_min_spacing": sigma_cells_min,
        "initial_sigma_cells_local_spacing": sigma_cells_local,
        "initial_raw_mass": raw_initial_mass,
        "normalized_initial_mass": normalized_initial_mass,
        "initial_uncertainty_ratio": float(2.0 * sigma_x / epsilon),
        "aperture_min": aperture_min,
        "aperture_max": aperture_max,
        "boundary_convention": "absorbing_xi_periodic_eta",
        "spatial_grid_convention": "locally_refined_cell_centered_finite_volume",
        "spatial_quadrature": "finite_volume_cell_widths",
        "observable": "fixed_aperture_force_impulse",
        "spectral_source_filter_enabled": bool(source_filter_strength > 0),
        "spectral_source_filter_strength": float(source_filter_strength),
        "spectral_source_filter_power": int(cfg.pde_source_filter_power),
        "spectral_filter_minimum": float(np.min(spectral_filter)),
        "full_physical_validation": False,
    }

def w_d3_analytic_eta(x):
    x = np.asarray(x, dtype=float)
    x2 = x * x
    he6 = ((x2 - 15.0) * x2 + 45.0) * x2 - 15.0
    phi = np.exp(-0.5 * x2) / np.sqrt(2.0 * np.pi)
    return -he6 * phi

def chi_from_gauss_hermite_independent(
    cfg,
    taus,
    a_pp,
    g_dimless,
):
    if a_pp < 0:
        raise ValueError("Independent kernel requires nonnegative diffusion")

    taus = np.asarray(taus, dtype=float)
    if np.any(taus < 0):
        raise ValueError("Negative time separation")

    eta = np.linspace(
        -cfg.independent_eta_max,
        cfg.independent_eta_max,
        cfg.independent_n_eta,
    )
    phi = np.exp(-0.5 * eta ** 2) / np.sqrt(2.0 * np.pi)
    d3w = w_d3_analytic_eta(eta)
    projection_weights = quadrature_weights(eta) * phi
    denominator = float(np.dot(projection_weights, d3w))
    reference = 15.0 / (16.0 * np.sqrt(np.pi))

    if not np.isfinite(denominator) or abs(denominator) < 1e-14:
        raise FloatingPointError("Singular independent Hermite denominator")

    nodes, weights = np.polynomial.hermite.hermgauss(
        cfg.independent_gh_n
    )
    weights = weights / np.sqrt(np.pi)
    values = np.zeros_like(taus)

    for index, tau in enumerate(taus):
        if tau == 0.0:
            continue

        shifted = (
            eta[:, None]
            - g_dimless * tau
            + 2.0 * np.sqrt(a_pp * tau) * nodes[None, :]
        )
        evolved = np.sum(
            w_d3_analytic_eta(shifted) * weights[None, :],
            axis=1,
        )
        values[index] = np.dot(
            projection_weights,
            evolved - d3w,
        ) / denominator

    return {
        "taus": taus,
        "chi_t": values,
        "eta": eta,
        "phi": phi,
        "d3w": d3w,
        "denom": denominator,
        "denom_ref": reference,
        "denom_rel_err": relative_error(denominator, reference),
    }

def solve_independent_reduced_direct(
    cfg,
    p_th,
    epsilon,
    tau0,
    tau_int,
    xi0,
    d3Vtilde,
    a_pp,
    g_dimless,
):
    taus = np.linspace(0.0, tau_int, cfg.independent_n_t)
    geometry = compute_K_independent_legendre(
        cfg,
        epsilon,
        xi0,
        d3Vtilde,
    )
    chi_result = chi_from_gauss_hermite_independent(
        cfg,
        taus,
        a_pp,
        g_dimless,
    )
    chi = chi_result["chi_t"]
    leverage = float(trapz((tau_int - taus) * chi, taus))
    integrand = geometry["K"] * (tau_int - taus) * chi
    response = float(-epsilon ** 2 * trapz(integrand, taus))

    return {
        "solver_kind": "independent_reduced",
        "taus": taus,
        "integrand_t": integrand,
        "chi_independent": chi,
        "K_independent": geometry["K"],
        "A0_independent": geometry["A0"],
        "S_independent": geometry["S"],
        "G_L2_independent": geometry["G_L2"],
        "Tchi_dimless_independent": leverage,
        "delta_eta1_num": response,
        "chi_denom_independent": chi_result["denom"],
        "chi_denom_ref_independent": chi_result["denom_ref"],
        "chi_denom_rel_err_independent": chi_result["denom_rel_err"],
        "n_t_used": len(taus) - 1,
        "dt_used": float(taus[1] - taus[0]),
        "W0_mass_drift": np.nan,
        "W2_mass_drift": np.nan,
        "mass_test_applicable": False,
        "source_linearity_test_applicable": False,
        "full_physical_validation": False,
    }

def run_independent_reduced_convergence(
    cfg,
    p_th,
    epsilon,
    tau0,
    tau_int,
    xi0,
    d3Vtilde,
    a_pp,
    g_dimless,
    high_result=None,
):
    if not cfg.direct_convergence:
        return {
            "status": "not_run",
            "convergence_pass": None,
            "convergence_rel_change": np.nan,
        }

    low_cfg = copy.deepcopy(cfg)
    low_cfg.independent_n_eta = max(
        101,
        (cfg.independent_n_eta + 1) // 2,
    )
    low_cfg.independent_n_t = max(
        17,
        (cfg.independent_n_t + 1) // 2,
    )
    low_cfg.independent_gh_n = max(
        8,
        cfg.independent_gh_n // 2,
    )
    low_cfg.independent_K_legendre_n = max(
        16,
        cfg.independent_K_legendre_n // 2,
    )

    low = solve_independent_reduced_direct(
        low_cfg,
        p_th,
        epsilon,
        tau0,
        tau_int,
        xi0,
        d3Vtilde,
        a_pp,
        g_dimless,
    )

    high = high_result
    if high is None:
        high = solve_independent_reduced_direct(
            cfg,
            p_th,
            epsilon,
            tau0,
            tau_int,
            xi0,
            d3Vtilde,
            a_pp,
            g_dimless,
        )

    response_error = relative_error(
        low["delta_eta1_num"],
        high["delta_eta1_num"],
    )
    K_error = relative_error(
        low["K_independent"],
        high["K_independent"],
    )
    leverage_error = relative_error(
        low["Tchi_dimless_independent"],
        high["Tchi_dimless_independent"],
    )

    labels = [
        (
            f"{low_cfg.independent_n_eta},"
            f"{low_cfg.independent_n_t},"
            f"{low_cfg.independent_gh_n}"
        ),
        (
            f"{cfg.independent_n_eta},"
            f"{cfg.independent_n_t},"
            f"{cfg.independent_gh_n}"
        ),
    ]
    responses = [
        low["delta_eta1_num"],
        high["delta_eta1_num"],
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot([0, 1], responses, "o-", lw=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_xlabel(r"$(N_\eta,N_\tau,N_{\mathrm{GH}})$")
    ax.set_ylabel(r"$\delta\eta_1$")
    style_axes(ax)
    queue_fig(
        fig,
        fig_prefix(cfg.outdir, "20_independent_reduced_convergence.png"),
    )

    save_csv(
        fig_prefix(cfg.outdir, "20_independent_reduced_convergence.csv"),
        ["resolution", "delta_eta1", "K_independent", "Tchi_independent"],
        [
            labels,
            responses,
            [low["K_independent"], high["K_independent"]],
            [
                low["Tchi_dimless_independent"],
                high["Tchi_dimless_independent"],
            ],
        ],
    )

    return {
        "status": "low_high_quadrature_comparison",
        "convergence_pass": bool(
            response_error <= cfg.convergence_accept
            and K_error <= cfg.convergence_accept
            and leverage_error <= cfg.convergence_accept
        ),
        "convergence_rel_change": response_error,
        "K_convergence_rel_change": K_error,
        "Tchi_convergence_rel_change": leverage_error,
    }

def solve_factorized_direct_from_chi(
    cfg,
    p_th,
    epsilon,
    tau0,
    tau_int,
    K,
    Jres,
):
    taus = np.asarray(Jres["taus"], dtype=float)
    chi = np.asarray(Jres["chi_t"], dtype=float)

    if taus.shape != chi.shape or len(taus) < 2:
        raise ValueError("Invalid factorized reconstruction arrays")

    integrand = K * (tau_int - taus) * chi

    return {
        "solver_kind": "factorized_reconstruction",
        "taus": taus,
        "integrand_t": integrand,
        "delta_eta1_num": float(-epsilon ** 2 * trapz(integrand, taus)),
        "n_t_used": len(taus) - 1,
        "dt_used": float(taus[1] - taus[0]),
        "W0_mass_drift": np.nan,
        "W2_mass_drift": np.nan,
        "mass_test_applicable": False,
        "source_linearity_test_applicable": False,
        "independent_validation": False,
        "full_physical_validation": False,
    }

def run_direct_strict_suite(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx_value,
    a_pp_value,
    xi0,
    d1Vtilde,
    d3Vtilde,
):
    arguments = (
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx_value,
        a_pp_value,
        xi0,
        d1Vtilde,
        d3Vtilde,
    )
    main = solve_w0_w2_direct(*arguments)
    results = [main]
    source_zero = None
    w0_only = None
    half = None
    twice = None
    linearity_error = np.nan
    zero_relative_error = np.nan
    w0_consistency = np.nan

    if cfg.pde_source_tests:
        w0_only = solve_w0_w2_direct(
            *arguments,
            source_amp=0.0,
            enable_W2=False,
        )
        source_zero = solve_w0_w2_direct(
            *arguments,
            source_amp=0.0,
            enable_W2=True,
        )
        half = solve_w0_w2_direct(
            *arguments,
            source_amp=0.5,
            enable_W2=True,
        )
        twice = solve_w0_w2_direct(
            *arguments,
            source_amp=2.0,
            enable_W2=True,
        )
        results.extend([w0_only, source_zero, half, twice])

        response = main["delta_eta1_num"]
        scale = abs(response)

        if scale > 0:
            linearity_error = max(
                abs(half["delta_eta1_num"] - 0.5 * response) / scale,
                abs(twice["delta_eta1_num"] - 2.0 * response) / scale,
            )
            zero_relative_error = (
                abs(source_zero["delta_eta1_num"]) / scale
            )
        else:
            linearity_error = np.nan
            zero_relative_error = (
                0.0
                if source_zero["delta_eta1_num"] == 0
                else np.inf
            )

        w0_consistency = relative_array_error(
            w0_only["W0_final"],
            main["W0_final"],
        )

    maximum_mass_drift = max(
        item["W0_mass_drift"]
        for item in results
    )
    maximum_eta_edge = max(
        item["eta_edge0_max"]
        for item in results
    )
    maximum_xi_edge = max(
        item["xi_edge0_max"]
        for item in results
    )

    summary = {
        "scope": "optional_PDE_discretization_diagnostic",
        "delta_eta0": main["delta_eta0"],
        "delta_eta1": main["delta_eta1_num"],
        "delta_eta_total_truncated": main["delta_eta_total_truncated"],
        "delta_eta1_subtracted": main["delta_eta1_subtracted"],
        "subtraction_relative_error": main["subtraction_relative_error"],
        "source_tests_run": cfg.pde_source_tests,
        "source_linearity_relative_error": linearity_error,
        "source_zero_relative_error": zero_relative_error,
        "W0_source_independence_relative_error": w0_consistency,
        "maximum_W0_mass_drift": maximum_mass_drift,
        "maximum_eta_edge_mass": maximum_eta_edge,
        "maximum_xi_edge_mass": maximum_xi_edge,
        "direct_strict_pass": bool(
            cfg.pde_source_tests
            and linearity_error <= cfg.direct_linearity_accept
            and zero_relative_error <= cfg.direct_linearity_accept
            and w0_consistency <= cfg.direct_linearity_accept
            and maximum_mass_drift <= cfg.direct_mass_accept
            and maximum_eta_edge <= cfg.pde_boundary_accept
            and maximum_xi_edge <= cfg.pde_boundary_accept
        ),
        "full_physical_validation": False,
    }

    if cfg.pde_source_tests:
        save_csv(
            fig_prefix(cfg.outdir, "28_pde_source_linearity.csv"),
            ["source_amplitude", "delta_eta1"],
            [
                [0.0, 0.5, 1.0, 2.0],
                [
                    source_zero["delta_eta1_num"],
                    half["delta_eta1_num"],
                    main["delta_eta1_num"],
                    twice["delta_eta1_num"],
                ],
            ],
        )

    return {
        "main": main,
        "summary": summary,
        "linear": [half, main, twice],
        "source_0": source_zero,
        "w0_only": w0_only,
    }

def convergence_relative_difference(a, b):
    if not np.isfinite(a) or not np.isfinite(b):
        return np.inf
    scale = max(abs(a), abs(b), 1e-14)
    return float(abs(a - b) / scale)

def run_pde_convergence_study(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx_value,
    a_pp_value,
    xi0,
    d1Vtilde,
    d3Vtilde,
    base_result=None,
):
    if not cfg.direct_convergence:
        return {
            "status": "not_run",
            "convergence_pass": None,
            "spatial_convergence_pass": None,
            "momentum_convergence_pass": None,
            "time_convergence_pass": None,
            "domain_check_pass": None,
            "source_filter_sensitivity_pass": None,
        }

    base = base_result
    if base is None:
        base = solve_w0_w2_direct(
            cfg,
            p_th,
            epsilon,
            beta,
            tau0,
            tau_int,
            a_xx_value,
            a_pp_value,
            xi0,
            d1Vtilde,
            d3Vtilde,
        )

    spatial_results = [base]

    for level in range(1, cfg.pde_convergence_levels):
        multiplier = 2 ** level
        result = solve_w0_w2_direct(
            cfg,
            p_th,
            epsilon,
            beta,
            tau0,
            tau_int,
            a_xx_value,
            a_pp_value,
            xi0,
            d1Vtilde,
            d3Vtilde,
            spatial_n_xi=cfg.pde_n_xi * multiplier,
            momentum_n_eta=cfg.pde_n_eta,
        )
        spatial_results.append(result)

    spatial_changes = [
        convergence_relative_difference(
            spatial_results[index]["delta_eta1_num"],
            spatial_results[index - 1]["delta_eta1_num"],
        )
        for index in range(1, len(spatial_results))
    ]
    spatial_classical_changes = [
        convergence_relative_difference(
            spatial_results[index]["delta_eta0"],
            spatial_results[index - 1]["delta_eta0"],
        )
        for index in range(1, len(spatial_results))
    ]
    spatial_pass = bool(
        spatial_changes[-1] <= cfg.convergence_accept
        and spatial_classical_changes[-1] <= cfg.convergence_accept
    )

    momentum_results = [base]

    for level in range(1, cfg.pde_convergence_levels):
        multiplier = 2 ** level
        momentum_results.append(
            solve_w0_w2_direct(
                cfg,
                p_th,
                epsilon,
                beta,
                tau0,
                tau_int,
                a_xx_value,
                a_pp_value,
                xi0,
                d1Vtilde,
                d3Vtilde,
                spatial_n_xi=cfg.pde_n_xi,
                momentum_n_eta=cfg.pde_n_eta * multiplier,
            )
        )

    momentum_changes = [
        convergence_relative_difference(
            momentum_results[index]["delta_eta1_num"],
            momentum_results[index - 1]["delta_eta1_num"],
        )
        for index in range(1, len(momentum_results))
    ]
    momentum_pass = bool(
        momentum_changes[-1] <= cfg.convergence_accept
    )

    time_result = solve_w0_w2_direct(
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx_value,
        a_pp_value,
        xi0,
        d1Vtilde,
        d3Vtilde,
        spatial_n_xi=cfg.pde_n_xi,
        momentum_n_eta=cfg.pde_n_eta,
        dt_multiplier=0.5,
    )
    time_change = convergence_relative_difference(
        time_result["delta_eta1_num"],
        base["delta_eta1_num"],
    )
    time_classical_change = convergence_relative_difference(
        time_result["delta_eta0"],
        base["delta_eta0"],
    )
    time_pass = bool(
        time_change <= cfg.convergence_accept
        and time_classical_change <= cfg.convergence_accept
    )

    domain_result = None
    domain_change = np.nan
    domain_classical_change = np.nan
    domain_pass = None

    if cfg.pde_domain_check:
        domain_result = solve_w0_w2_direct(
            cfg,
            p_th,
            epsilon,
            beta,
            tau0,
            tau_int,
            a_xx_value,
            a_pp_value,
            xi0,
            d1Vtilde,
            d3Vtilde,
            spatial_n_xi=int(np.ceil(
                cfg.pde_n_xi * cfg.pde_domain_factor
            )),
            momentum_n_eta=int(np.ceil(
                cfg.pde_n_eta * cfg.pde_domain_factor
            )),
            xi_half_width=(
                cfg.pde_xi_half_width * cfg.pde_domain_factor
            ),
            eta_max=cfg.pde_eta_max * cfg.pde_domain_factor,
        )
        domain_change = convergence_relative_difference(
            domain_result["delta_eta1_num"],
            base["delta_eta1_num"],
        )
        domain_classical_change = convergence_relative_difference(
            domain_result["delta_eta0"],
            base["delta_eta0"],
        )
        domain_pass = bool(
            domain_change <= cfg.convergence_accept
            and domain_classical_change <= cfg.convergence_accept
        )

    filter_results = []

    for strength in cfg.pde_source_filter_sensitivity:
        filter_results.append(
            solve_w0_w2_direct(
                cfg,
                p_th,
                epsilon,
                beta,
                tau0,
                tau_int,
                a_xx_value,
                a_pp_value,
                xi0,
                d1Vtilde,
                d3Vtilde,
                source_filter_strength=float(strength),
            )
        )

    filter_responses = np.array([
        item["delta_eta1_num"]
        for item in filter_results
    ])
    filter_scale = max(
        float(np.max(np.abs(filter_responses))),
        abs(base["delta_eta1_num"]),
        1e-14,
    )
    filter_spread = float(
        (np.max(filter_responses) - np.min(filter_responses))
        / filter_scale
    )
    filter_pass = bool(filter_spread <= cfg.convergence_accept)

    convergence_pass = bool(
        spatial_pass
        and momentum_pass
        and time_pass
        and (domain_pass is True or domain_pass is None)
        and filter_pass
    )

    save_csv(
        fig_prefix(cfg.outdir, "20_pde_convergence.csv"),
        [
            "study",
            "level",
            "delta_eta1",
            "delta_eta0",
            "relative_change_vs_previous",
        ],
        [
            (
                ["spatial"] * len(spatial_results)
                + ["momentum"] * len(momentum_results)
                + ["time", "base"]
                + (["domain"] if domain_result is not None else [])
                + ["filter"] * len(filter_results)
            ),
            (
                list(range(len(spatial_results)))
                + list(range(len(momentum_results)))
                + [1, 0]
                + ([1] if domain_result is not None else [])
                + list(range(len(filter_results)))
            ),
            (
                [item["delta_eta1_num"] for item in spatial_results]
                + [item["delta_eta1_num"] for item in momentum_results]
                + [
                    time_result["delta_eta1_num"],
                    base["delta_eta1_num"],
                ]
                + (
                    [domain_result["delta_eta1_num"]]
                    if domain_result is not None else []
                )
                + [item["delta_eta1_num"] for item in filter_results]
            ),
            (
                [item["delta_eta0"] for item in spatial_results]
                + [item["delta_eta0"] for item in momentum_results]
                + [
                    time_result["delta_eta0"],
                    base["delta_eta0"],
                ]
                + (
                    [domain_result["delta_eta0"]]
                    if domain_result is not None else []
                )
                + [item["delta_eta0"] for item in filter_results]
            ),
            (
                [np.nan] + spatial_changes
                + [np.nan] + momentum_changes
                + [time_change, 0.0]
                + ([domain_change] if domain_result is not None else [])
                + [np.nan] * len(filter_results)
            ),
        ],
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    spatial_n = np.array([
        item["spatial_cell_count"]
        for item in spatial_results
    ])
    axes[0, 0].loglog(
        spatial_n,
        np.abs([
            item["delta_eta1_num"]
            for item in spatial_results
        ]),
        "o-",
    )

    momentum_n = np.array([
        item["momentum_cell_count"]
        for item in momentum_results
    ])
    axes[0, 1].loglog(
        momentum_n,
        np.abs([
            item["delta_eta1_num"]
            for item in momentum_results
        ]),
        "o-",
    )
    axes[1, 0].plot(
        [0.5, 1.0],
        [
            time_result["delta_eta1_num"],
            base["delta_eta1_num"],
        ],
        "o-",
    )
    axes[1, 1].plot(
        [
            item["spectral_source_filter_strength"]
            for item in filter_results
        ],
        [
            item["delta_eta1_num"]
            for item in filter_results
        ],
        "o-",
    )

    axes[0, 0].set_xlabel(r"$N_\xi$")
    axes[0, 0].set_ylabel(r"$|\delta\eta_1|$")
    axes[0, 1].set_xlabel(r"$N_\eta$")
    axes[0, 1].set_ylabel(r"$|\delta\eta_1|$")
    axes[1, 0].set_xlabel("time-step multiplier")
    axes[1, 0].set_ylabel(r"$\delta\eta_1$")
    axes[1, 1].set_xlabel("source-filter strength")
    axes[1, 1].set_ylabel(r"$\delta\eta_1$")

    for ax in axes.ravel():
        style_axes(ax)

    fig.tight_layout()
    queue_fig(fig, fig_prefix(cfg.outdir, "20_pde_convergence.png"))

    return {
        "status": "separate_spatial_momentum_time_domain_filter_studies",
        "convergence_pass": convergence_pass,
        "convergence_rel_change": spatial_changes[-1],
        "spatial_convergence_pass": spatial_pass,
        "spatial_relative_changes": spatial_changes,
        "spatial_classical_relative_changes": spatial_classical_changes,
        "momentum_convergence_pass": momentum_pass,
        "momentum_relative_changes": momentum_changes,
        "time_convergence_pass": time_pass,
        "time_quantum_relative_change": time_change,
        "time_classical_relative_change": time_classical_change,
        "domain_check_pass": domain_pass,
        "domain_quantum_rel_change": domain_change,
        "domain_classical_rel_change": domain_classical_change,
        "source_filter_sensitivity_pass": filter_pass,
        "source_filter_relative_spread": filter_spread,
        "source_filter_strengths": list(cfg.pde_source_filter_sensitivity),
        "base_delta_eta1": base["delta_eta1_num"],
        "base_delta_eta0": base["delta_eta0"],
        "spatial_fine_delta_eta1": spatial_results[-1]["delta_eta1_num"],
        "momentum_fine_delta_eta1": momentum_results[-1]["delta_eta1_num"],
        "time_refined_delta_eta1": time_result["delta_eta1_num"],
        "domain_expanded_delta_eta1": (
            domain_result["delta_eta1_num"]
            if domain_result is not None else np.nan
        ),
        "full_physical_validation": False,
    }

def run_direct_convergence(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx_value,
    a_pp_value,
    xi0,
    d1Vtilde,
    d3Vtilde,
    base_result=None,
):
    return run_pde_convergence_study(
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx_value,
        a_pp_value,
        xi0,
        d1Vtilde,
        d3Vtilde,
        base_result=base_result,
    )

def plot_direct_verification(
    cfg,
    direct_result,
    delta_eta1_time,
    delta_eta1_band,
    Jres=None,
):
    kind = direct_result["solver_kind"]
    taus = direct_result["taus"]
    integrand = direct_result["integrand_t"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))

    if kind == "raw_pde_transport_diagnostic":
        image0 = axes[0, 0].pcolormesh(
            direct_result["xi_edges"],
            direct_result["eta"],
            direct_result["W0_final"],
            shading="auto",
        )
        fig.colorbar(image0, ax=axes[0, 0]).set_label(r"$W_0$")

        image2 = axes[0, 1].pcolormesh(
            direct_result["xi_edges"],
            direct_result["eta"],
            direct_result["W2_final"],
            shading="auto",
        )
        fig.colorbar(image2, ax=axes[0, 1]).set_label(r"$W_2$")
        axes[0, 0].set_xlabel(r"$\xi$")
        axes[0, 0].set_ylabel(r"$\eta$")
        axes[0, 1].set_xlabel(r"$\xi$")
        axes[0, 1].set_ylabel(r"$\eta$")
    else:
        if Jres is not None:
            axes[0, 0].plot(
                Jres["taus"],
                Jres["chi_t"],
                lw=2,
                label=r"$\chi_{\mathrm{FFT}}$",
            )

        if "chi_independent" in direct_result:
            axes[0, 0].plot(
                taus,
                direct_result["chi_independent"],
                "--",
                lw=2,
                label=r"$\chi_{\mathrm{GH}}$",
            )

        axes[0, 0].set_xlabel(r"$u$")
        axes[0, 0].set_ylabel(r"$\chi(u)$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            axes[0, 0].legend(frameon=False)

        axes[0, 1].axis("off")
        scope = (
            "Independent quadrature of the reduced channel"
            if kind == "independent_reduced"
            else "Algebraic reconstruction using the same reduced inputs"
        )
        axes[0, 1].text(
            0.5,
            0.5,
            scope + "\nNo two-dimensional Wigner state was computed.",
            transform=axes[0, 1].transAxes,
            ha="center",
            va="center",
            wrap=True,
            fontsize=13,
        )

    axes[1, 0].plot(taus, integrand, lw=2)
    axes[1, 0].set_xlabel(r"$\tau$")
    axes[1, 0].set_ylabel(r"$I(\tau)$")

    values = [
        delta_eta1_time,
        delta_eta1_band,
        direct_result["delta_eta1_num"],
    ]
    labels = [
        r"$\delta\eta_{\mathrm{time}}$",
        r"$\delta\eta_{\mathrm{band}}$",
        r"$\delta\eta_{\mathrm{num}}$",
    ]
    finite = np.isfinite(values)
    positions = np.arange(3)
    axes[1, 1].bar(
        positions[finite],
        np.asarray(values)[finite],
    )
    axes[1, 1].set_xticks(positions)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylabel(r"$\delta\eta_1$")

    for ax in axes.ravel():
        style_axes(ax)

    try:
        fig.tight_layout()
    except Exception:
        fig.subplots_adjust(
            left=0.08,
            right=0.97,
            bottom=0.10,
            top=0.96,
            wspace=0.28,
            hspace=0.28,
        )

    queue_fig(fig, fig_prefix(cfg.outdir, "18_direct_verification.png"))

    save_csv(
        fig_prefix(cfg.outdir, "18_direct_integrand.csv"),
        ["tau", "integrand"],
        [taus, integrand],
    )
    save_csv(
        fig_prefix(cfg.outdir, "18_direct_compare.csv"),
        ["quantity", "delta_eta1"],
        [["time_reference", "band_reference", kind], values],
    )

def plot_direct_mass_drift(cfg, direct_result):
    if "W0_mass_hist" not in direct_result:
        unavailable_plot(
            cfg,
            "19_W0_mass",
            "Not applicable: the reduced solver does not evolve W0 or W2.",
        )
        save_csv(
            fig_prefix(cfg.outdir, "19_W0_mass.csv"),
            ["status"],
            [["not_applicable_to_reduced_reconstruction"]],
        )
        return

    taus = direct_result["taus"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(
        taus,
        direct_result["W0_mass_hist"],
        lw=2,
        label=r"$\int_{\Omega_{\mathrm{comp}}}\int W_0\,d\eta\,d\xi$",
    )
    ax.plot(
        taus,
        direct_result["aperture_mass_hist"],
        lw=2,
        label=r"$\int_{\Omega_\xi}\int W_0\,d\eta\,d\xi$",
    )
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$M_0(\tau)$")
    ax.legend(frameon=False)
    style_axes(ax)
    queue_fig(fig, fig_prefix(cfg.outdir, "19_W0_mass.png"))

    save_csv(
        fig_prefix(cfg.outdir, "19_W0_mass.csv"),
        ["tau", "W0_domain_mass", "W2_domain_mass", "W0_aperture_mass"],
        [
            taus,
            direct_result["W0_mass_hist"],
            direct_result["W2_mass_hist"],
            direct_result["aperture_mass_hist"],
        ],
    )

def plot_pde_force_channels(cfg, direct_result):
    taus = direct_result["taus"]
    epsilon = basic_scales(cfg)[2]
    classical = -cumulative_trapezoid(
        direct_result["classical_integrand_t"],
        taus,
    )
    quantum = -epsilon ** 2 * cumulative_trapezoid(
        direct_result["integrand_t"],
        taus,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    axes[0].plot(taus, classical, lw=2)
    axes[1].plot(taus, quantum, lw=2)
    axes[0].set_ylabel(r"$\delta\eta_0(\tau)$")
    axes[1].set_ylabel(r"$\delta\eta_1(\tau)$")

    for ax in axes:
        ax.set_xlabel(r"$\tau$")
        style_axes(ax)

    queue_fig(
        fig,
        fig_prefix(cfg.outdir, "27_classical_quantum_impulses.png"),
    )

    save_csv(
        fig_prefix(cfg.outdir, "27_classical_quantum_impulses.csv"),
        [
            "tau",
            "classical_force_pairing",
            "W2_force_pairing",
            "delta_eta0_cumulative",
            "delta_eta1_cumulative",
        ],
        [
            taus,
            direct_result["classical_integrand_t"],
            direct_result["integrand_t"],
            classical,
            quantum,
        ],
    )

    np.savez_compressed(
        fig_prefix(cfg.outdir, "28_pde_final_state.npz"),
        xi=direct_result["xi"],
        xi_edges=direct_result["xi_edges"],
        dx=direct_result["dx"],
        eta=direct_result["eta"],
        deta=direct_result["deta"],
        W0=direct_result["W0_final"],
        W2=direct_result["W2_final"],
        taus=taus,
        W0_mass=direct_result["W0_mass_hist"],
        W2_mass=direct_result["W2_mass_hist"],
        mean_eta0=direct_result["mean_eta0_hist"],
    )

def classical_and_visibility_diagnostics(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    geometry,
    d1Vtilde,
    delta_eta1_reference,
):
    xi = geometry["xi_grid"]
    weights = geometry["weights"]
    n0 = geometry["n0"]
    initial_force_average = float(
        np.dot(weights, d1Vtilde(xi) * n0)
    )
    frozen_impulse = -tau_int * initial_force_average
    eta_mean = cfg.m * cfg.v_group / p_th
    sigma_x = initial_density_sigma(cfg, epsilon)
    group_translation = cfg.v_group * cfg.delta_t / cfg.L_v
    thermal_ballistic_spread = tau_int / beta
    sigma_psf = cfg.psf_width / cfg.L_v
    relative_signal = abs(delta_eta1_reference)

    if relative_signal == 0:
        required_N = np.inf
    else:
        log_N = 2.0 * (
            np.log(cfg.target_snr) - np.log(relative_signal)
        )
        required_N = (
            float(np.exp(log_N))
            if log_N < np.log(np.finfo(float).max)
            else np.inf
        )

    initial_drag_estimate = (
        cfg.gamma_diss * cfg.delta_t * abs(eta_mean)
    )
    measured_subtracted = np.nan

    if (
        np.isfinite(cfg.measured_delta_eta_total)
        and np.isfinite(cfg.calibrated_delta_eta0)
    ):
        measured_subtracted = (
            cfg.measured_delta_eta_total
            - cfg.calibrated_delta_eta0
        )

    result = {
        "initial_force_aperture_pairing": initial_force_average,
        "delta_eta0_frozen_snapshot_estimate": float(frozen_impulse),
        "frozen_snapshot_estimate_is_dynamic_baseline": False,
        "quantum_to_frozen_classical_ratio": safe_div(
            relative_signal,
            abs(frozen_impulse),
        ),
        "eta_group_initial": float(eta_mean),
        "group_translation_dimensionless": float(group_translation),
        "group_translation_over_PSF": float(
            abs(group_translation) / sigma_psf
        ),
        "free_thermal_ballistic_spread_dimensionless": float(
            thermal_ballistic_spread
        ),
        "free_thermal_ballistic_spread_over_initial_width": float(
            thermal_ballistic_spread / sigma_x
        ),
        "free_spreading_estimate_is_actual_density_evolution": False,
        "zero_group_velocity_proves_frozen_density": False,
        "initial_gaussian_uncertainty_ratio": float(
            2.0 * sigma_x / epsilon
        ),
        "initial_gaussian_uncertainty_condition": bool(
            2.0 * sigma_x >= epsilon
        ),
        "friction_action_over_epsilon_squared": float(
            cfg.gamma_diss * cfg.delta_t / epsilon ** 2
        ),
        "initial_mean_drag_proxy": float(initial_drag_estimate),
        "initial_mean_drag_over_reference_signal": safe_div(
            initial_drag_estimate,
            relative_signal,
        ),
        "initial_zero_mean_proves_negligible_dynamic_drag": False,
        "frictionless_reference_model": bool(cfg.gamma_diss == 0.0),
        "relative_single_particle_signal": float(relative_signal),
        "target_snr": cfg.target_snr,
        "projection_noise_N_required": required_N,
        "noise_estimate_includes_technical_noise": False,
        "measured_delta_eta_total": cfg.measured_delta_eta_total,
        "calibrated_delta_eta0": cfg.calibrated_delta_eta0,
        "measured_delta_eta1_subtracted": measured_subtracted,
        "classical_baseline_source": cfg.classical_baseline_source,
    }

    save_summary(cfg, "26_classical_and_visibility", result)
    return result

def classify_regime(
    cfg,
    structure_pass,
    spectral_conditioning_pass,
    selected_operational_verified,
    rem_ratio_time,
    Tchi_band_relative_error,
    direct_strict_pass,
    convergence_pass,
):
    bound_known = np.isfinite(rem_ratio_time)

    dominance = (
        bool(
            structure_pass
            and spectral_conditioning_pass
            and selected_operational_verified
            and rem_ratio_time <= cfg.remainder_accept
        )
        if bound_known else None
    )

    band_mismatch = bool(
        np.isfinite(Tchi_band_relative_error)
        and Tchi_band_relative_error > cfg.remainder_accept
    )

    if not structure_pass:
        regime = "reduced_numerical_validation_not_established"
    elif not spectral_conditioning_pass:
        regime = "reduced_channel_verified_selected_band_unconditioned"
    elif not selected_operational_verified:
        regime = "reduced_channel_verified_operational_band_unverified"
    elif not bound_known:
        regime = (
            "reduced_channel_verified_band_complement_present_remainder_unknown"
            if band_mismatch
            else "reduced_channel_verified_physical_remainder_unknown"
        )
    elif dominance:
        regime = "reference_dominance_conditional_on_supplied_remainder_bound"
    else:
        regime = "supplied_bound_insufficient_to_establish_reference_dominance"

    return {
        "regime": regime,
        "reduced_channel_structure_pass": bool(structure_pass),
        "spectral_conditioning_pass": bool(spectral_conditioning_pass),
        "selected_operational_verified": bool(
            selected_operational_verified
        ),
        "finite_window_bound_available": bool(bound_known),
        "dominance_supported_by_supplied_bound": dominance,
        "band_complement_non_negligible": band_mismatch,
        "large_bound_proves_large_actual_remainder": False,
        "virtual_environment_needed": None,
        "full_physical_validation": False,
    }

def independent_validation_report(
    cfg,
    direct_result,
    geometry,
    Jres,
    epsilon,
    convergence,
):
    reference = -epsilon ** 2 * geometry["K"] * Jres["Tchi_dimless"]
    response_error = relative_error(
        direct_result["delta_eta1_num"],
        reference,
    )
    K_error = relative_error(
        direct_result["K_independent"],
        geometry["K"],
    )
    leverage_error = relative_error(
        direct_result["Tchi_dimless_independent"],
        Jres["Tchi_dimless"],
    )

    passed = bool(
        response_error <= cfg.independent_rel_accept
        and K_error <= cfg.independent_rel_accept
        and leverage_error <= cfg.independent_rel_accept
        and direct_result["chi_denom_rel_err_independent"]
        <= cfg.kernel_abs_accept
        and convergence["convergence_pass"] is True
    )

    return {
        "scope": "independent_reduced_channel_quadrature",
        "direct_mode": "independent_reduced",
        "independent_reduced_pass": passed,
        "direct_strict_pass": passed,
        "delta_eta1_independent": direct_result["delta_eta1_num"],
        "K_independent": direct_result["K_independent"],
        "K_calibrated": geometry["K"],
        "Tchi_independent": direct_result[
            "Tchi_dimless_independent"
        ],
        "Tchi_main": Jres["Tchi_dimless"],
        "response_relative_error": response_error,
        "K_relative_error": K_error,
        "Tchi_relative_error": leverage_error,
        "denominator_relative_error": direct_result[
            "chi_denom_rel_err_independent"
        ],
        "convergence_pass": convergence["convergence_pass"],
        "convergence_relative_change": convergence[
            "convergence_rel_change"
        ],
        "W0_mass_test": "not_applicable",
        "W2_mass_test": "not_applicable",
        "source_linearity_test": "not_applicable",
        "physical_remainder_estimated": False,
        "full_physical_validation": False,
    }

def save_dimensionless_configuration(
    cfg,
    v_th,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx,
    a_pp,
):
    dimensionless = {
        "epsilon": epsilon,
        "epsilon_squared": epsilon ** 2,
        "beta": beta,
        "Delta_tau": tau_int,
        "sigma_PSF": cfg.psf_width / cfg.L_v,
        "sigma_density": initial_density_sigma(cfg, epsilon),
        "xi0": cfg.x0 / cfg.L_v,
        "eta_group": cfg.m * cfg.v_group / p_th,
        "a_xx": a_xx,
        "a_pp": a_pp,
        "Gamma_phi_tau0": cfg.Gamma_phi_bg * tau0,
        "gamma_diss_tau0": cfg.gamma_diss * tau0,
        "tau_memory_dimensionless": cfg.tau_mem / tau0,
        "coefficient_relative_rate_dimensionless": cfg.c_rel_rate * tau0,
        "PSF_relative_rate_dimensionless": cfg.sigmaG_rel_rate * tau0,
        "diagnostic_omega_min": cfg.diagnostic_Omega_min * tau0,
        "diagnostic_omega_max": cfg.diagnostic_Omega_max * tau0,
        "reference_velocity_over_thermal_velocity": beta,
        "group_velocity_over_reference_velocity": cfg.v_group / cfg.v_loc,
        "potential_mode": cfg.potential_mode,
        "cubic_gamma": cfg.cubic_gamma,
        "K_scan_mode": cfg.K_scan_mode,
        "spectral_convention": cfg.spectral_convention,
        "response_convention": "delta_eta1_equals_delta_p1_over_pth",
    }

    save_summary(cfg, "00_dimensionless_configuration", dimensionless)
    save_json(
        fig_prefix(cfg.outdir, "00_input_configuration.json"),
        asdict(cfg),
    )
    save_json(
        fig_prefix(cfg.outdir, "00_physical_conversion_scales.json"),
        {
            "p_th_kg_m_per_s": p_th,
            "tau0_seconds": tau0,
            "length_scale_meters": cfg.L_v,
            "v_th_meters_per_second": v_th,
            "momentum_conversion": "delta_p1=p_th*delta_eta1",
            "time_conversion": "t=tau0*tau",
            "frequency_conversion": "Omega=omega/tau0",
            "ruler_conversion": "Tchi_ruler=tau0**2*Tchi",
            "ruler_conversion_is_not_applied_to_delta_eta1": True,
        },
    )

def run_optional_pde(
    cfg,
    p_th,
    epsilon,
    beta,
    tau0,
    tau_int,
    a_xx,
    a_pp,
    xi0,
    d1,
    d3,
    reference_response,
):
    suite = run_direct_strict_suite(
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx,
        a_pp,
        xi0,
        d1,
        d3,
    )
    main = suite["main"]
    convergence = run_direct_convergence(
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx,
        a_pp,
        xi0,
        d1,
        d3,
        base_result=main,
    )

    finite_window_residual = (
        main["delta_eta1_num"] - reference_response
    )
    residual_is_numerically_resolved = bool(
        convergence["convergence_pass"] is True
        and convergence.get("domain_check_pass") is True
        and convergence.get("source_filter_sensitivity_pass") is True
    )

    summary = dict(suite["summary"])
    summary.update({
        "grid_convergence_pass": convergence["convergence_pass"],
        "grid_quantum_relative_change": convergence[
            "convergence_rel_change"
        ],
        "spatial_convergence_pass": convergence.get(
            "spatial_convergence_pass"
        ),
        "momentum_convergence_pass": convergence.get(
            "momentum_convergence_pass"
        ),
        "time_convergence_pass": convergence.get(
            "time_convergence_pass"
        ),
        "domain_check_pass": convergence["domain_check_pass"],
        "domain_quantum_relative_change": convergence.get(
            "domain_quantum_rel_change",
            np.nan,
        ),
        "source_filter_sensitivity_pass": convergence.get(
            "source_filter_sensitivity_pass"
        ),
        "source_filter_relative_spread": convergence.get(
            "source_filter_relative_spread",
            np.nan,
        ),
        "reference_delta_eta1": reference_response,
        "PDE_reference_relative_difference": relative_error(
            main["delta_eta1_num"],
            reference_response,
        ),
        "finite_window_residual_numerical_estimate": (
            finite_window_residual
        ),
        "finite_window_residual_is_numerically_resolved": (
            residual_is_numerically_resolved
        ),
        "finite_window_residual_is_certified_bound": False,
        "observed_residual_is_certified_bound": False,
        "numerical_diagnostics_pass": bool(
            suite["summary"]["direct_strict_pass"]
            and convergence["convergence_pass"] is True
            and convergence["domain_check_pass"] is True
            and convergence.get("source_filter_sensitivity_pass") is True
        ),
        "boundary_convention_matches_manuscript_proved": False,
        "source_filter_convergence_certified": False,
        "full_physical_validation": False,
    })

    plot_pde_force_channels(cfg, main)
    save_summary(cfg, "28_pde_diagnostic_summary", summary)
    return main, summary, convergence

def run_strict_verification(cfg):
    validate_config(cfg)
    ensure_dir(cfg.outdir)
    np.random.seed(cfg.seed)

    v_th, p_th, epsilon, beta, tau0, tau_int = basic_scales(cfg)
    a_xx_tau, a_pp_tau = a_xx_a_pp_profiles(
        cfg,
        tau0,
        p_th,
        use_total=cfg.chi_use_total,
    )
    a_xx = a_xx_tau(0.0)
    a_pp = a_pp_tau(0.0)

    save_dimensionless_configuration(
        cfg,
        v_th,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        a_xx,
        a_pp,
    )

    xi0, d1, d3, potential_amplitude = build_potential(cfg, p_th)
    geometry = compute_geometry(cfg, epsilon, xi0, d3)
    geometry_report = geometry_convergence(
        cfg,
        epsilon,
        xi0,
        d3,
        geometry,
    )
    transfer_report = psf_transfer(cfg, geometry)
    save_summary(cfg, "22_PSF_transfer", transfer_report)

    K = geometry["K"]

    if not np.isfinite(K):
        raise FloatingPointError("Non-finite calibrated K")

    if abs(K) <= cfg.K_nonzero_threshold:
        save_summary(
            cfg,
            "99_summary",
            {
                "status": "degenerate_reference_channel",
                "K": K,
                "K_threshold": cfg.K_nonzero_threshold,
                "virtual_response_available": False,
                "full_physical_validation": False,
            },
        )
        plot_geometry(cfg, geometry)
        flush_all_figs()
        raise ValueError(
            "K is zero or nearly zero; recovery and virtual-response ratios are ill-conditioned"
        )

    if cfg.g_mode == "zero":
        g_dimless = 0.0
    elif cfg.g_mode == "value":
        g_dimless = float(cfg.g_value)
    else:
        g_dimless = estimate_g_psf_weighted(
            geometry["xi_grid"],
            geometry["G"],
            d1(geometry["xi_grid"]),
        )

    base = qbr_precompute_chi_base(
        cfg,
        tau0,
        tau_int,
        a_pp,
        g_dimless,
    )
    kernel_report = kernel_numerical_checks(
        cfg,
        base,
        a_pp,
        g_dimless,
    )
    series_report = chi_series_validation(
        cfg,
        a_pp,
        g_dimless,
        tau_int,
    )

    definitions, band_results = compute_all_bands(
        cfg,
        v_th,
        tau0,
        base,
    )

    conditioned_search = None

    if cfg.precompute_band_use_manual:
        selected_mode = "manual_dimensionless"
        omega_min = cfg.omega_min
        omega_max = cfg.omega_max
        Jres = qbr_eval_band_from_chi_base(
            cfg,
            base,
            omega_min,
            omega_max,
            base["tau_int"],
        )
        delta_log = Jres["Delta_meas"]

    elif cfg.active_band == "conditioned_subband":
        parent_lower, parent_upper = definitions["diagnostic"]
        conditioned_search = search_conditioned_subband(
            cfg,
            base,
            parent_lower,
            parent_upper,
        )

        if conditioned_search["found"]:
            selected_mode = "conditioned_subband"
            omega_min = conditioned_search["omega_min"]
            omega_max = conditioned_search["omega_max"]
            delta_log = conditioned_search["Delta_log"]
            Jres = conditioned_search["report"]
        else:
            selected_mode = "diagnostic"
            omega_min, omega_max = definitions["diagnostic"]
            Jres = band_results["diagnostic"]
            delta_log = Jres["Delta_meas"]

        save_summary(
            cfg,
            "25_conditioned_subband_search",
            {
                "status": conditioned_search["status"],
                "found": conditioned_search["found"],
                "omega_min": conditioned_search["omega_min"],
                "omega_max": conditioned_search["omega_max"],
                "Delta_log": conditioned_search["Delta_log"],
            },
        )

    else:
        selected_mode = cfg.active_band
        omega_min, omega_max = definitions[selected_mode]
        Jres = band_results[selected_mode]
        delta_log = Jres["Delta_meas"]

    if Jres["valid_band"]:
        fine_cfg = copy.deepcopy(cfg)
        fine_cfg.precompute_band_n_omega = (
            2 * cfg.precompute_band_n_omega - 1
        )
        refined_band = qbr_eval_band_from_chi_base(
            fine_cfg,
            base,
            omega_min,
            omega_max,
            base["tau_int"],
        )
        Jres["frequency_grid_relative_change"] = relative_error(
            refined_band["Tchi_from_band"],
            Jres["Tchi_from_band"],
        )

    sign_report = save_spectral_sign_report(cfg, Jres)

    delta_eta1_time = float(
        -epsilon ** 2 * K * base["Tchi_dimless"]
    )
    delta_eta1_band = float(
        -epsilon ** 2 * K * Jres["Tchi_from_band"]
    )
    delta_eta_band_complement = float(
        -epsilon ** 2 * K * Jres["E_band"]
    )

    finite_geometry = all(
        np.isfinite(geometry[name])
        for name in (
            "K",
            "A0",
            "S",
            "C_K",
            "G_L2",
            "rho_perp_L2",
            "V3L2",
        )
    )
    if not finite_geometry:
        raise FloatingPointError("Non-finite geometry scalar")
    if not np.all(np.isfinite(base["chi_t"])):
        raise FloatingPointError("Non-finite time kernel")

    plot_geometry(cfg, geometry)
    plot_time_kernel(cfg, Jres)
    plot_spectral(cfg, omega_min, omega_max, Jres)
    plot_band_consistency(cfg, omega_min, omega_max, Jres)
    slope_sup = plot_log_slope_omegaF(cfg, omega_min, omega_max)
    plot_window_filter(cfg, omega_min, omega_max)
    plot_hermite_basis(cfg)

    fit_delta = plot_scan_delta(
        cfg,
        p_th,
        epsilon ** 2,
        K,
        base["Tchi_dimless"],
    )
    fit_eps2 = plot_scan_eps2(
        cfg,
        p_th,
        epsilon ** 2,
        K,
        base["Tchi_dimless"],
    )
    fit_K = plot_scan_K(
        cfg,
        p_th,
        epsilon ** 2,
        K,
        base["Tchi_dimless"],
    )

    environment_report = environment_factorization_scan(
        cfg,
        geometry,
        p_th,
        epsilon,
        tau0,
        tau_int,
        beta,
        g_dimless,
        omega_min,
        omega_max,
    )

    fits = [fit_delta, fit_eps2, fit_K]
    scaling_pass = bool(all(
        np.isfinite(item["R2"])
        and item["R2"] >= cfg.fit_R2_accept
        and item["rel_slope_error"]
        <= cfg.algebraic_slope_rel_accept
        for item in fits
    ))

    algebraic_report = {
        "K_calibrated": K,
        "K_used_in_reporting_multiplier_scan": K,
        "K_used_in_epsilon_squared_scan": K,
        "K_center_of_spatial_scan": K,
        "K_used_in_environment_scan": K,
        "K_scan_reference_input": cfg.K_scan_reference,
        "K_scan_reference_input_is_used": False,
        "K_scan_convention": "all_scans_use_calibrated_geometry",
        "scaling_pass": scaling_pass,
        "reporting_multiplier_is_logarithmic_bandwidth": False,
        "scope": "algebraic_implementation_checks",
    }

    for prefix, result in (
        ("reporting_multiplier", fit_delta),
        ("epsilon_squared", fit_eps2),
        ("K", fit_K),
    ):
        for key in (
            "slope",
            "intercept",
            "R2",
            "CI95",
            "theory",
            "rel_slope_error",
        ):
            algebraic_report[prefix + "_" + key] = result[key]

    save_summary(cfg, "15_algebraic_scaling_summary", algebraic_report)
    save_summary(cfg, "16_environment_scan_summary", environment_report)

    subband_report = {
        "status": "not_run",
        "physical_validation": False,
    }

    if cfg.run_subband_scan:
        operational_available = band_results["operational"]["valid_band"]
        subband_name = (
            "operational"
            if operational_available
            else "candidate"
        )
        lower, upper = definitions[subband_name]
        subband_report = spectral_subband_scan(
            cfg,
            epsilon,
            K,
            base,
            lower,
            upper,
            calibrated=bool(
                operational_available
                and cfg.band_limits_calibrated
            ),
        )

    lambda_eta = a_pp * cfg.kappa_eta_IR ** 2
    remainder = compute_remainders(
        cfg,
        p_th,
        epsilon,
        tau_int,
        geometry,
        Jres,
        lambda_eta,
    )

    remainder_ratio = safe_div(
        remainder["E_total_bound"],
        abs(delta_eta1_time),
    )
    band_remainder_ratio = safe_div(
        remainder["E_total_bound"],
        abs(delta_eta1_band),
    )

    plot_remainders(
        cfg,
        remainder,
        abs(delta_eta1_time),
        abs(delta_eta1_band),
    )
    plot_regime_diagram(
        cfg,
        geometry,
        p_th,
        epsilon,
        g_dimless,
    )

    classical_report = classical_and_visibility_diagnostics(
        cfg,
        p_th,
        epsilon,
        beta,
        tau0,
        tau_int,
        geometry,
        d1,
        delta_eta1_time,
    )

    direct_result = None
    pde_result = None
    pde_report = None
    direct_report = {
        "status": "not_run",
        "direct_strict_pass": None,
        "independent_reduced_pass": None,
        "full_physical_validation": False,
    }
    convergence = {
        "status": "not_run",
        "convergence_pass": None,
        "convergence_rel_change": np.nan,
    }

    if cfg.direct_verify:
        if cfg.direct_mode == "independent_reduced":
            direct_result = solve_independent_reduced_direct(
                cfg,
                p_th,
                epsilon,
                tau0,
                tau_int,
                xi0,
                d3,
                a_pp,
                g_dimless,
            )
            convergence = run_independent_reduced_convergence(
                cfg,
                p_th,
                epsilon,
                tau0,
                tau_int,
                xi0,
                d3,
                a_pp,
                g_dimless,
                high_result=direct_result,
            )
            direct_report = independent_validation_report(
                cfg,
                direct_result,
                geometry,
                Jres,
                epsilon,
                convergence,
            )

        elif cfg.direct_mode == "factorized":
            direct_result = solve_factorized_direct_from_chi(
                cfg,
                p_th,
                epsilon,
                tau0,
                tau_int,
                K,
                Jres,
            )
            reconstruction_error = relative_error(
                direct_result["delta_eta1_num"],
                delta_eta1_time,
            )
            direct_report = {
                "scope": "same_input_algebraic_reconstruction",
                "reconstruction_relative_error": reconstruction_error,
                "algebraic_reconstruction_pass": bool(
                    reconstruction_error
                    <= cfg.algebraic_slope_rel_accept
                ),
                "direct_strict_pass": None,
                "independent_reduced_pass": None,
                "mass_test": "not_applicable",
                "source_linearity_test": "not_applicable",
                "physical_remainder_estimated": False,
                "full_physical_validation": False,
            }

        else:
            pde_result, pde_report, convergence = run_optional_pde(
                cfg,
                p_th,
                epsilon,
                beta,
                tau0,
                tau_int,
                a_xx,
                a_pp,
                xi0,
                d1,
                d3,
                delta_eta1_time,
            )
            direct_result = pde_result
            direct_report = dict(pde_report)
            direct_report["independent_reduced_pass"] = None

    if cfg.run_pde_diagnostic and pde_result is None:
        pde_result, pde_report, pde_convergence = run_optional_pde(
            cfg,
            p_th,
            epsilon,
            beta,
            tau0,
            tau_int,
            a_xx,
            a_pp,
            xi0,
            d1,
            d3,
            delta_eta1_time,
        )
        if direct_result is None:
            direct_result = pde_result

    if direct_result is not None:
        plot_direct_verification(
            cfg,
            direct_result,
            delta_eta1_time,
            delta_eta1_band,
            Jres=Jres,
        )
        plot_direct_mass_drift(cfg, direct_result)
    else:
        unavailable_plot(
            cfg,
            "18_direct_verification",
            "Direct numerical verification was not requested.",
        )
        unavailable_plot(
            cfg,
            "19_W0_mass",
            "No Wigner evolution was computed.",
        )

    save_summary(cfg, "21_direct_strict_suite", direct_report)
    save_summary(cfg, "20_convergence_summary", convergence)

    observed_delta_eta1 = classical_report[
        "measured_delta_eta1_subtracted"
    ]
    observation_source = "not_available"

    if np.isfinite(observed_delta_eta1):
        observation_source = (
            "measured_total_minus_calibrated_classical_baseline"
        )
    elif pde_result is not None:
        observed_delta_eta1 = pde_result["delta_eta1_num"]
        observation_source = (
            "optional_PDE_aperture_diagnostic_not_certified"
        )

    virtual = compute_virtual_environment_response(
        cfg,
        p_th,
        epsilon,
        K,
        Jres,
        remainder,
        delta_eta1_observed=observed_delta_eta1,
        observation_source=observation_source,
    )
    plot_virtual_environment(cfg, virtual)
    plot_virtual_breakdown(cfg, virtual)

    ell_eff = min(HBAR / p_th, cfg.L_v)
    gamma_action = (
        cfg.Gamma_phi_bg
        + 0.5 * Lambda_coll(cfg) * ell_eff ** 2
    ) * cfg.delta_t
    memory_ratio = cfg.tau_mem / cfg.delta_t
    coefficient_proxy = cfg.c_rel_rate * cfg.delta_t
    psf_proxy = cfg.sigmaG_rel_rate * cfg.delta_t
    friction_proxy = cfg.gamma_diss * cfg.delta_t / epsilon ** 2

    checks = validity_checks(
        cfg,
        epsilon,
        gamma_action,
        memory_ratio,
        coefficient_proxy,
        psf_proxy,
        a_pp,
        a_xx,
        Jres,
        slope_sup,
        remainder_ratio,
    )

    checks.extend([
        (
            "geometry_convergence",
            geometry_report["geometry_pass"],
            max(
                geometry_report["grid_relative_change"],
                geometry_report["aperture_relative_change"],
            ),
            cfg.geometry_rel_accept,
        ),
        (
            "kernel_convergence",
            kernel_report["kernel_numerical_pass"],
            max(
                kernel_report["time_refinement_relative_change"],
                kernel_report["eta_refinement_relative_change"],
                kernel_report["eta_domain_relative_change"],
            ),
            cfg.convergence_accept,
        ),
        (
            "initial_Gaussian_uncertainty",
            classical_report["initial_gaussian_uncertainty_condition"],
            classical_report["initial_gaussian_uncertainty_ratio"],
            1.0,
        ),
        (
            "friction_action_proxy",
            bool(friction_proxy <= cfg.friction_proxy_accept),
            friction_proxy,
            cfg.friction_proxy_accept,
        ),
        (
            "frictionless_reference",
            bool(cfg.gamma_diss == 0.0),
            cfg.gamma_diss * tau0,
            0.0,
        ),
        (
            "measured_channel_closure",
            None,
            np.nan,
            np.nan,
        ),
    ])

    plot_validity(cfg, checks)

    physical_proxy_pass = bool(
        epsilon <= 0.2
        and gamma_action <= 0.1
        and memory_ratio <= cfg.memory_ratio_accept
        and coefficient_proxy <= 0.1
        and psf_proxy <= 0.1
        and 0 <= a_pp <= 0.5
        and 0 <= a_xx <= 0.5
        and cfg.gamma_diss == 0.0
        and classical_report["initial_gaussian_uncertainty_condition"]
    )

    conditioning = band_conditioning_report(cfg, Jres)
    spectral_conditioning_pass = bool(
        Jres["valid_band"]
        and np.isfinite(Jres["J_realchi"])
        and np.isfinite(Jres["J_F"])
        and Jres["J_F"] > 0.0
        and conditioning["conditioned"]
    )

    implementation_pass = bool(
        geometry_report["geometry_pass"]
        and kernel_report["kernel_numerical_pass"]
        and series_report["chi_series_pass"]
        and scaling_pass
        and environment_report["env_factorization_pass"]
    )
    independent_pass = (
        direct_report.get("independent_reduced_pass") is True
    )
    reduced_numerical_pass = bool(
        implementation_pass and independent_pass
    )

    selected_operational_verified = False
    operational = band_results["operational"]

    if operational["valid_band"] and Jres["valid_band"]:
        op_lower, op_upper = definitions["operational"]
        tolerance = 1e-12
        selected_operational_verified = bool(
            cfg.band_limits_calibrated
            and omega_min >= op_lower * (1.0 - tolerance)
            and omega_max <= op_upper * (1.0 + tolerance)
        )

    calibrated_reporting_pass = bool(
        reduced_numerical_pass
        and physical_proxy_pass
        and spectral_conditioning_pass
        and selected_operational_verified
    )

    if not reduced_numerical_pass:
        verification_level = "numerical_validation_failed"
    elif not spectral_conditioning_pass:
        verification_level = "reduced_channel_numerical_validation_only"
    elif not selected_operational_verified:
        verification_level = (
            "conditioned_reduced_channel_operational_band_unverified"
        )
    elif not remainder["bound_available"]:
        verification_level = (
            "conditioned_reduced_channel_physical_remainder_unknown"
        )
    elif not calibrated_reporting_pass:
        verification_level = "reduced_channel_calibration_incomplete"
    else:
        verification_level = "full_physical_validation"

    regime = classify_regime(
        cfg,
        reduced_numerical_pass,
        spectral_conditioning_pass,
        selected_operational_verified,
        remainder_ratio,
        Jres["Tchi_band_rel_err"],
        direct_report.get("direct_strict_pass"),
        convergence.get("convergence_pass"),
    )

    weights, N_eff, N_eff2 = attenuation_weights(cfg)
    save_csv(
        fig_prefix(cfg.outdir, "29_window_weights.csv"),
        ["window_index", "attenuation_weight", "weighted_delta_eta1"],
        [
            np.arange(1, cfg.N_windows + 1),
            weights,
            weights * delta_eta1_time,
        ],
    )

    direct_response = (
        direct_result["delta_eta1_num"]
        if direct_result is not None
        else np.nan
    )

    combined_bound = (
        remainder["E_total_bound"] + abs(delta_eta_band_complement)
        if (
            np.isfinite(remainder["E_total_bound"])
            and np.isfinite(delta_eta_band_complement)
        )
        else np.nan
    )

    delta_eta_fw_observed = (
        observed_delta_eta1 - delta_eta1_time
        if np.isfinite(observed_delta_eta1)
        else np.nan
    )

    delta_eta_spectral_residual_observed = (
        observed_delta_eta1 - delta_eta1_band
        if (
            np.isfinite(observed_delta_eta1)
            and np.isfinite(delta_eta1_band)
        )
        else np.nan
    )

    summary = {
        "response_convention": "delta_eta1=delta_p1/p_th",
        "frequency_convention": "omega=Omega*tau0",
        "time_convention": "tau=t/tau0",
        "spectral_convention": cfg.spectral_convention,
        "positive_frequency_spectral_prefactor": "1/(2*pi)",
        "tau0_squared_applied_to_response": False,
        "implementation_checks_pass": implementation_pass,
        "independent_reduced_pass": independent_pass,
        "reduced_numerical_validation_pass": reduced_numerical_pass,
        "physical_proxy_checks_pass": physical_proxy_pass,
        "selected_band_conditioning_pass": spectral_conditioning_pass,
        "selected_operational_constraints_verified": (
            selected_operational_verified
        ),
        "calibrated_reporting_checks_pass": calibrated_reporting_pass,
        "measured_channel_closure_verified": None,
        "full_physical_validation": False,
        "verification_level": verification_level,
        "spectral_sign_diagnostics_available": sign_report["available"],
        "spectral_chi_hat_zero_crossings": sign_report[
            "chi_hat_zero_crossings"
        ],
        "spectral_product_zero_crossings": sign_report[
            "product_zero_crossings"
        ],
        "spectral_transform_sign_constant": sign_report[
            "transform_sign_constant"
        ],
        "spectral_product_sign_constant": sign_report[
            "product_sign_constant"
        ],
        "regime": regime["regime"],
        "finite_window_bound_available": remainder["bound_available"],
        "dominance_supported_by_supplied_bound": regime[
            "dominance_supported_by_supplied_bound"
        ],
        "band_complement_non_negligible": regime[
            "band_complement_non_negligible"
        ],
        "epsilon": epsilon,
        "epsilon_squared": epsilon ** 2,
        "beta": beta,
        "Delta_tau": tau_int,
        "xi0": xi0,
        "sigma_PSF": cfg.psf_width / cfg.L_v,
        "sigma_density": initial_density_sigma(cfg, epsilon),
        "potential_mode": cfg.potential_mode,
        "potential_amplitude_dimensionless": potential_amplitude,
        "cubic_gamma": cfg.cubic_gamma,
        "density_mode": cfg.density_mode,
        "g_dimensionless": g_dimless,
        "g_zero_means_zero_physical_force": False,
        "a_pp": a_pp,
        "a_xx": a_xx,
        "A0": geometry["A0"],
        "S": geometry["S"],
        "C_K": geometry["C_K"],
        "K_calibrated": K,
        "K_scan_reference_actual": K,
        "K_scan_mode": cfg.K_scan_mode,
        "G_L2": geometry["G_L2"],
        "integral_G_n0": geometry["integral_G_n0"],
        "rho_perp_L2": geometry["rho_perp_L2"],
        "rho_perp_orthogonality": geometry["rho_perp_orthogonality"],
        "V3L2": geometry["V3L2"],
        "density_aperture_mass": geometry["density_aperture_mass"],
        "aperture_min": geometry["aperture_min"],
        "aperture_max": geometry["aperture_max"],
        "selected_band": selected_mode,
        "omega_min": omega_min,
        "omega_max": omega_max,
        "Delta_log": delta_log,
        "J_meas": Jres["J_realchi"],
        "J_F": Jres["J_F"],
        "chi_hat_weighted_average": Jres["chi_avg_weighted"],
        "flatness": Jres["flatness"],
        "flatness_g": Jres["flatness_g"],
        "ruler_slope_sup": Jres["slopeF_sup"],
        "J_consistency_relative_error": Jres[
            "J_consistency_rel_err"
        ],
        "spectral_grid_relative_change": Jres.get(
            "frequency_grid_relative_change",
            np.nan,
        ),
        "Tchi": base["Tchi_dimless"],
        "Tchi_band": Jres["Tchi_from_band"],
        "E_band_lever": Jres["E_band"],
        "relative_band_complement": Jres["Tchi_band_rel_err"],
        "delta_eta1_time": delta_eta1_time,
        "delta_eta1_band": delta_eta1_band,
        "delta_eta_band_complement": delta_eta_band_complement,
        "band_decomposition_absolute_error": (
            abs(
                delta_eta1_time
                - delta_eta1_band
                - delta_eta_band_complement
            )
            if np.isfinite(delta_eta1_band)
            else np.nan
        ),
        "delta_eta1_direct": direct_response,
        "direct_relative_error_vs_time": (
            relative_error(direct_response, delta_eta1_time)
            if np.isfinite(direct_response)
            else np.nan
        ),
        "direct_mode": cfg.direct_mode,
        "direct_convergence_pass": convergence.get(
            "convergence_pass"
        ),
        "direct_convergence_relative_change": convergence.get(
            "convergence_rel_change",
            np.nan,
        ),
        "delta_eta1_observed_or_diagnostic": observed_delta_eta1,
        "observation_source": observation_source,
        "finite_window_residual_observed": delta_eta_fw_observed,
        "spectral_residual_observed": (
            delta_eta_spectral_residual_observed
        ),
        "finite_window_bound_dimensionless": (
            remainder["E_total_bound"]
        ),
        "finite_window_bound_source": cfg.finite_window_bound_source,
        "finite_window_bound_over_main_time": remainder_ratio,
        "finite_window_bound_over_main_band": band_remainder_ratio,
        "combined_spectral_bound_dimensionless": combined_bound,
        "remainder_proxy_enabled": cfg.enable_remainder_proxy,
        "remainder_proxy_source": cfg.remainder_proxy_source,
        "E_total_proxy": remainder["E_total_proxy"],
        "E_p_proxy": remainder["E_p"],
        "E_a_proxy": remainder["E_a"],
        "E_s_proxy": remainder["E_s"],
        "E_f_proxy": remainder["E_f"],
        "E_chi_proxy": remainder["E_chi"],
        "T_eff_observed": virtual["T_eff_observed"],
        "Tvirt_observed_vs_time": virtual[
            "Tvirt_observed_vs_time"
        ],
        "Tvirt_observed_vs_band": virtual[
            "Tvirt_observed_vs_band"
        ],
        "Tvirt_total_bound": virtual["Tvirt_total_bound"],
        "Gamma_tot_Delta_t": gamma_action,
        "memory_ratio": memory_ratio,
        "coefficient_variation_proxy": coefficient_proxy,
        "PSF_variation_proxy": psf_proxy,
        "friction_action_over_epsilon_squared": friction_proxy,
        "N_windows": cfg.N_windows,
        "N_eff": N_eff,
        "N_eff2": N_eff2,
        "delta_eta_coherent_weighted_sum": N_eff * delta_eta1_time,
        "delta_eta_rms_magnitude": (
            np.sqrt(N_eff2) * abs(delta_eta1_time)
        ),
        "multiwindow_weights_are_assumed_model": True,
        "initial_force_aperture_pairing": classical_report[
            "initial_force_aperture_pairing"
        ],
        "delta_eta0_frozen_snapshot_estimate": classical_report[
            "delta_eta0_frozen_snapshot_estimate"
        ],
        "eta_group_initial": classical_report["eta_group_initial"],
        "group_translation_over_PSF": classical_report[
            "group_translation_over_PSF"
        ],
        "free_thermal_ballistic_spread_over_initial_width": (
            classical_report[
                "free_thermal_ballistic_spread_over_initial_width"
            ]
        ),
        "initial_gaussian_uncertainty_ratio": classical_report[
            "initial_gaussian_uncertainty_ratio"
        ],
        "projection_noise_N_required": classical_report[
            "projection_noise_N_required"
        ],
        "target_snr": cfg.target_snr,
        "optional_PDE_run": pde_result is not None,
        "optional_PDE_numerical_diagnostics_pass": (
            pde_report["numerical_diagnostics_pass"]
            if pde_report is not None
            else None
        ),
        "pde_nonuniform_finite_volume_enabled": True,
        "pde_source_filter_strength": cfg.pde_source_filter_strength,
        "pde_source_filter_sensitivity_values": list(
            cfg.pde_source_filter_sensitivity
        ),
    }

    for name, report in (
        ("geometry", geometry_report),
        ("kernel", kernel_report),
        ("series", series_report),
        ("environment", environment_report),
        ("transfer", transfer_report),
    ):
        for key, value in report.items():
            if np.isscalar(value) or value is None:
                summary[name + "_" + key] = value

    save_summary(cfg, "30_regime_classification", regime)
    save_summary(cfg, "31_virtual_response", virtual)
    save_summary(cfg, "32_remainder_report", remainder)
    save_summary(cfg, "99_summary", summary)

    np.savez_compressed(
        fig_prefix(cfg.outdir, "99_dimensionless_arrays.npz"),
        xi=geometry["xi_grid"],
        G=geometry["G"],
        n0=geometry["n0"],
        d3Vtilde=geometry["d3_vals"],
        rho_perp=geometry["rho_perp"],
        tau=base["taus"],
        chi=base["chi_t"],
        folded_integrand=(
            tau_int - base["taus"]
        ) * base["chi_t"],
        omega=(
            Jres["omega_grid"]
            if Jres["omega_grid"] is not None
            else np.array([])
        ),
        chi_hat_even=(
            Jres["chi_hat_vals_pos"].real
            if Jres["omega_grid"] is not None
            else np.array([])
        ),
        F=(
            Jres["filter_values"]
            if Jres["omega_grid"] is not None
            else np.array([])
        ),
    )

    print("=" * 100)
    print("Dimensionless MMSS-QBR reduced-channel verification")
    print("=" * 100)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("=" * 100)
    print("Failed or unresolved checks")

    for name, passed, value, threshold in checks:
        if passed is not True:
            status = "unknown" if passed is None else "failed"
            print(
                f"{name}: {status}; value={value}; threshold={threshold}"
            )

    if not spectral_conditioning_pass:
        print(
            "The selected spectral band failed conditioning checks. "
            "The time-domain reduced result remains the primary result."
        )
    elif selected_mode == "conditioned_subband":
        print(
            "A conditioned numerical subband was found. "
            "It is not an operational band unless physical cutoffs are calibrated."
        )

    if not selected_operational_verified:
        print(
            "The selected band is not certified by all operational cutoff constraints."
        )

    if not remainder["bound_available"]:
        print(
            "No quantitative finite-window remainder bound was supplied. "
            "Physical dominance is not certified."
        )

    if pde_result is None:
        print(
            "No PDE-derived classical impulse was computed. "
            "The frozen-snapshot classical estimate is not a dynamic subtraction."
        )

    print("Verification level: " + verification_level)
    print(
        "Inspect 99_summary.csv and the diagnostic reports before interpreting the figures."
    )
    print("=" * 100)

    flush_all_figs()
    return summary

def main():
    config = TheoryConfig(
        T=200e-9,
        m=M_RB,
        L_v=10e-6,
        v_loc=2.0e-3,
        v_group=0.0,
        delta_t=3.0e-3,
        psf_width=0.2e-6,
        x0=5.0e-6,
        potential_mode="cubic",
        cubic_gamma=27.68,
        density_mode="normalized_gaussian",
        density_sigma_factor=1.0,
        psf_norm_mode="L2",
        geometry_aperture_sigma=5.0,
        geometry_n=5001,
        geometry_rel_accept=1e-5,
        g_mode="zero",
        g_value=0.0,
        gamma_diss=0.0,
        chi_use_total=True,
        auto_adjust_band=False,
        K_scan_mode="calibrated",
        K_scan_reference=np.nan,
        active_band="conditioned_subband",
        conditioned_band_min_span=0.10,
        conditioned_band_scan_points=31,
        conditioned_band_start_points=31,
        conditioned_band_prefer_widest=True,
        diagnostic_Omega_min=1.11,
        diagnostic_Omega_max=424.67,
        omega_sys=np.nan,
        c_kappa=np.nan,
        sigma_G_phys_max_calibrated=np.nan,
        band_limits_calibrated=False,
        precompute_band=True,
        precompute_band_use_manual=False,
        precompute_band_verbose=True,
        precompute_band_n_omega=1201,
        spectral_block_size=128,
        spectral_convention="finite_window_even_extension",
        flatness_accept=0.10,
        flatness_g_accept=0.10,
        slope_thresh=4.0,
        direct_verify=True,
        direct_convergence=True,
        direct_mode="independent_reduced",
        run_pde_diagnostic=False,
        independent_n_eta=2001,
        independent_eta_max=14.0,
        independent_n_t=1025,
        independent_gh_n=64,
        independent_K_legendre_n=256,
        independent_rel_accept=5e-3,
        convergence_accept=5e-3,
        J_n_eta=8192,
        J_eta_max=14.0,
        J_n_t=4097,
        run_subband_scan=True,
        subband_points=17,
        enable_remainder_proxy=False,
        finite_window_bound_dimless=np.nan,
        finite_window_bound_source="",
        measured_delta_eta_total=np.nan,
        calibrated_delta_eta0=np.nan,
        classical_baseline_source="",
        c_rel_rate=10.0,
        sigmaG_rel_rate=0.0,
        tau_mem=0.1e-3,
        memory_ratio_accept=0.1,
        fit_R2_accept=0.98,
        fit_slope_rel_accept=0.10,
        algebraic_slope_rel_accept=1e-10,
        pde_n_xi=301,
        pde_n_eta=128,
        pde_xi_half_width=25.0,
        pde_eta_max=8.0,
        pde_cfl=0.04,
        pde_max_steps=200000,
        pde_min_sigma_cells=3.0,
        pde_domain_check=True,
        pde_source_tests=True,
        pde_refinement_factor=4.0,
        pde_refinement_radius_sigma=6.0,
        pde_source_filter_strength=36.0,
        pde_source_filter_power=16,
        pde_source_filter_sensitivity=(18.0, 36.0, 72.0),
        pde_convergence_levels=3,
        pde_domain_factor=1.25,
        N_windows=1,
        gap_time=0.0,
        target_snr=1.0,
        outdir="figs_qbr_dimensionless",
    )

    try:
        run_strict_verification(config)
    except Exception as error:
        ensure_dir(config.outdir)
        traceback_text = traceback.format_exc()

        with open(
            fig_prefix(config.outdir, "00_execution_error.txt"),
            "w",
            encoding="utf-8",
        ) as handle:
            handle.write(traceback_text)

        print(traceback_text)

        try:
            flush_all_figs()
        except Exception:
            print(traceback.format_exc())

        raise SystemExit(1) from error
    finally:
        plt.close("all")

if __name__ == "__main__":
    main()