"""
Vesicle and Liposome Light Scattering and Spectroturbidimetry Calculator

Based on the published paper:
"Rayleigh and Rayleigh-Debye-Gans light scattering intensities and spectroturbidimetry
 of dispersions of unilamellar vesicles and multilamellar liposomes"
Authors: An-Hsuan Hsieh, David S. Corti, Elias I. Franses
Journal of Colloid and Interface Science, 578 (2020), 471-483.
DOI: 10.1016/j.jcis.2020.05.085
"""

import argparse
from functools import lru_cache
import math
import sys
import numpy as np
from scipy import optimize


@lru_cache(maxsize=32)
def _gauss_legendre_u(n_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cached Gauss-Legendre quadrature nodes and weights on u = sin(theta/2) in [0, 1].
    Returns (u, ang_weights, wexp_weights):
      - ang_weights  = 4*pi * [1 + (1 - 2*u^2)^2] * u * du   (for specific turbidity tau**)
      - wexp_weights = 16*pi * (1 - 2*u^4) * u * du          (for analytical wavelength exponent n)
    """
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u = 0.5 * (x + 1.0)
    cos_theta = 1.0 - 2.0 * u * u
    ang_weights = 0.5 * w * 4.0 * np.pi * (1.0 + cos_theta * cos_theta) * u
    wexp_weights = 0.5 * w * 16.0 * np.pi * (1.0 - 2.0 * (u ** 4)) * u
    return u, ang_weights, wexp_weights


# Exact Taylor coefficients for Phi(x) = 3*j_1(x)/x = sum_{n=0}^inf (-1)^n * 6*(n+1) / (2n+3)! * x^(2n)
# 10 terms (n = 0..9) achieve full IEEE-754 double precision (< 1e-17) across |x| < 1.0
_BESSEL_TAYLOR_COEFFS_REV = tuple(
    ((-1) ** n) * 6.0 * (n + 1) / math.factorial(2 * n + 3) for n in range(9, -1, -1)
)


def hybrid_bessel_modified(x_array):
    """
    Computes Phi(x) = 3*j_1(x)/x = 3*(sin(x) - x*cos(x)) / x^3 to full double precision.
    Handles x -> 0 smoothly using an exact 10-term Taylor expansion (Horner's method)
    for |x| < 1.0, and switches seamlessly to the analytical closed-form for |x| >= 1.0.

    Supports both single scalar inputs and NumPy arrays.
    """
    if np.isscalar(x_array):
        xf = float(x_array)
        if abs(xf) < 1.0:
            x2 = xf * xf
            s = 0.0
            for coeff in _BESSEL_TAYLOR_COEFFS_REV:
                s = s * x2 + coeff
            return s
        return 3.0 * (math.sin(xf) - xf * math.cos(xf)) / (xf * xf * xf)

    x = np.asarray(x_array, dtype=float)
    result = np.empty_like(x, dtype=float)

    taylor_mask = np.abs(x) < 1.0
    closed_mask = ~taylor_mask

    if np.any(taylor_mask):
        x2 = x[taylor_mask] ** 2
        s = np.zeros_like(x2)
        for coeff in _BESSEL_TAYLOR_COEFFS_REV:
            s = s * x2 + coeff
        result[taylor_mask] = s

    if np.any(closed_mask):
        x_c = x[closed_mask]
        result[closed_mask] = 3.0 * (np.sin(x_c) - x_c * np.cos(x_c)) / (x_c ** 3)

    return result

def form_factor_sphere_sq(q: np.ndarray | float, a_m: float) -> np.ndarray | float:
    """Form factor f(qa) for a solid homogeneous sphere of radius a (in meters)."""
    f_s = hybrid_bessel_modified(q * a_m)
    return f_s ** 2


def form_factor_vesicle_sq(q: np.ndarray | float, a_m: float, d_b_m: float) -> np.ndarray | float:
    """
    Form factor f(qa) for a spherical shell (unilamellar vesicle).
    Outer radius: a_m (in meters)
    Bilayer thickness: d_b_m (in meters)
    Inner radius: r_i = max(0, a_m - d_b_m)
    """
    r_o = a_m
    r_i = max(0.0, a_m - d_b_m)
    if r_i <= 0.0:
        return form_factor_sphere_sq(q, a_m)

    f_v_o = hybrid_bessel_modified(q * r_o)
    f_v_i = hybrid_bessel_modified(q * r_i)
    f_v = (r_o ** 3 * f_v_o - r_i ** 3 * f_v_i) / (r_o ** 3 - r_i ** 3)
    return f_v ** 2

 
def max_mlv_layers(a_m: float, d_b_m: float, d_w_m: float) -> int:
    """
    Computes the maximum number of concentric bilayer shells that can
    physically fit inside a particle of outer radius a_m.
    Repeat distance: D = d_b_m + d_w_m
    """
    d = d_b_m + d_w_m
    if d <= 0 or a_m <= 0:
        return 1
    if a_m < d_b_m:
        return 1
    # Bilayer k fits if r_i = a_m - k*d - d_b_m >= 0 => k <= (a_m - d_b_m) / d
    max_k = int(np.floor((a_m - d_b_m) / d))
    return max(1, max_k + 1)


def get_effective_mlv_layers(
    a_m: float, d_b_m: float, d_w_m: float, n_layers: int | None = None
) -> int:
    """
    Returns the effective number of layers used for MLV given a_m, d_b_m, d_w_m,
    and optional user-specified n_layers.
    If n_layers is None, defaults to full concentric liposome: max(1, floor(a / D)).
    If specified, it is clamped to [1, max_mlv_layers(a_m, d_b_m, d_w_m)].
    """
    d = d_b_m + d_w_m
    if n_layers is None:
        return max(1, int(np.floor(a_m / d)))
    max_possible = max_mlv_layers(a_m, d_b_m, d_w_m)
    return max(1, min(int(n_layers), max_possible))


def form_factor_mlv_sq(
    q: np.ndarray | float,
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    n_layers: int | None = None,
) -> np.ndarray | float:
    """
    Form factor f(qa) for a multilamellar liposome (MLV).
    Outer radius: a_m (in meters)
    Bilayer thickness: d_b_m (in meters)
    Aqueous spacing: d_w_m (in meters)
    Repeat distance: D = d_b_m + d_w_m
    n_layers: Number of concentric lipid bilayer shells. If None, defaults to
              full concentric liposome (floor(a / D)).
    """
    d = d_b_m + d_w_m
    eff_n_layers = get_effective_mlv_layers(a_m, d_b_m, d_w_m, n_layers)

    q_arr = np.asarray(q, dtype=float)
    scalar_input = q_arr.ndim == 0
    q_flat = np.atleast_1d(q_arr).ravel()

    k = np.arange(eff_n_layers, dtype=float)
    r_o = a_m - k * d
    r_o = r_o[r_o > 0.0]

    if r_o.size == 0:
        res = np.ones_like(q_flat)
    else:
        r_i = np.maximum(0.0, r_o - d_b_m)
        r_o3 = r_o ** 3
        r_i3 = r_i ** 3
        den = float(np.sum(r_o3 - r_i3))
        if den <= 0.0:
            res = np.ones_like(q_flat)
        else:
            # Vectorized evaluation across all (q, layer) pairs
            phi_o = hybrid_bessel_modified(q_flat[:, None] * r_o[None, :])
            phi_i = hybrid_bessel_modified(q_flat[:, None] * r_i[None, :])
            num = phi_o @ r_o3 - phi_i @ r_i3
            res = (num / den) ** 2

    if scalar_input:
        return float(res[0])
    return res.reshape(q_arr.shape)


def bilayer_volume(
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    morphology: str = "vesicle",
    n_layers: int | None = None,
) -> float:
    """Calculates total lipid/surfactant bilayer volume per particle (in m^3)."""
    if morphology == "sphere":
        return (4.0 * np.pi / 3.0) * a_m ** 3
    elif morphology == "vesicle":
        r_i = max(0.0, a_m - d_b_m)
        return (4.0 * np.pi / 3.0) * (a_m ** 3 - r_i ** 3)
    elif morphology == "mlv":
        d = d_b_m + d_w_m
        eff_n_layers = get_effective_mlv_layers(a_m, d_b_m, d_w_m, n_layers)
        k = np.arange(eff_n_layers, dtype=float)
        r_o = a_m - k * d
        r_o = r_o[r_o > 0.0]
        r_i = np.maximum(0.0, r_o - d_b_m)
        return float((4.0 * np.pi / 3.0) * np.sum(r_o ** 3 - r_i ** 3))
    else:
        raise ValueError(f"Unknown morphology: {morphology}")


def lipid_volume_fraction(
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    morphology: str = "vesicle",
    n_layers: int | None = None,
) -> float:
    """Calculates volume fraction of surfactant/lipid within total particle envelope volume."""
    v_total_envelope = (4.0 * np.pi / 3.0) * a_m ** 3
    v_lip = bilayer_volume(a_m, d_b_m, d_w_m, morphology, n_layers=n_layers)
    return min(1.0, v_lip / v_total_envelope) if v_total_envelope > 0 else 1.0


def water_refractive_index(lambda_nm: float) -> float:
    """
    Dispersion formula for water refractive index at 20-25 C.
    Cauchy approximation: n(lambda) = 1.324 + 3046 / (lambda_nm^2)
    """
    return 1.324 + 3046.0 / (lambda_nm ** 2)


def get_form_factor_func(
    morphology: str,
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    n_layers: int | None = None,
):
    """Returns the form factor callable P(q) for given morphology and parameters."""
    if morphology == "vesicle":
        return lambda q: form_factor_vesicle_sq(q, a_m, d_b_m)
    elif morphology == "mlv":
        return lambda q: form_factor_mlv_sq(q, a_m, d_b_m, d_w_m, n_layers=n_layers)
    elif morphology == "sphere":
        return lambda q: form_factor_sphere_sq(q, a_m)
    else:
        raise ValueError(f"Unknown morphology: {morphology}")


def rayleigh_ratio(
    theta_rad: np.ndarray | float,
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    n_m: float = 1.333,
    n_b: float = 1.466,
    rho_kg_m3: float = 1000.0,
    morphology: str = "vesicle",
    model: str = "rdg",
    n_layers: int | None = None,
    rho_disp_kg_m3: float = 1000.0,
    rho_g_cm3: float | None = None,
) -> np.ndarray | float:
    """
    Computes Specific Rayleigh Ratio R**(theta) = R(theta) / w in SI units (m^-1),
    where concentration is defined as the dimensionless surfactant/lipid weight fraction w
    (Hsieh, Corti, & Franses 2020, JCIS 578:471-483).

    For single, independent scattering of unpolarized incident light:
      R**(theta) = (9 * pi^2 * n_m^4 / lambda_0^4) * M_s^2
                   * V_lipid * (rho_disp / rho_lipid) * ((1 + cos^2 theta) / 2) * P(q)
      where m = round(n_b / n_m, 2) (e.g. m = 1.1 for n_b = 1.466, n_m = 1.333)
      and M_s = (m^2 - 1) / (m^2 + 2).

    Units:
      - All quantities in SI: lambda_0 in m, V_lipid in m^3, R**(theta) in m^-1.

    theta_rad: scattering angle in radians (scalar or array).
    a_nm: particle outer radius in nm.
    d_b_nm: lipid bilayer thickness in nm (default: 2.4 nm).
    d_w_nm: water layer thickness in nm for MLV (default: 50.0 nm).
    lambda_nm: vacuum wavelength in nm (default: 350.0 nm).
    n_m: medium refractive index (default: 1.333).
    n_b: lipid bilayer refractive index (default: 1.466).
    rho_kg_m3: lipid bilayer density in kg/m^3 (default: 1000.0 kg/m^3).
    morphology: 'vesicle', 'mlv', or 'sphere'.
    model: 'rdg' or 'rayleigh'.
    n_layers: optional number of concentric lipid bilayer shells for MLV.
    rho_disp_kg_m3: dispersion medium density in kg/m^3 (default: 1000.0 kg/m^3).
    """
    if rho_g_cm3 is not None:
        rho_kg_m3 = rho_g_cm3 * 1e3

    a_m = a_nm * 1e-9
    d_b_m = d_b_nm * 1e-9
    d_w_m = d_w_nm * 1e-9
    wavelength_m = lambda_nm * 1e-9

    m = round(n_b / n_m, 2)
    m_s = (m ** 2 - 1.0) / (m ** 2 + 2.0)
    m_factor = m_s ** 2
    v_lip = bilayer_volume(a_m, d_b_m, d_w_m, morphology, n_layers=n_layers)

    # Optical prefactor in SI (m^-4): (9 * pi^2 * n_m^4 / lambda_0^4) * M_s^2
    k0 = 9.0 * (np.pi ** 2) * (n_m ** 4) / (wavelength_m ** 4) * m_factor

    # Ratio of dispersion medium density (~1000 kg/m^3) to surfactant bilayer density
    rho_ratio = rho_disp_kg_m3 / rho_kg_m3 if rho_kg_m3 > 0 else 1.0

    theta_arr = np.asarray(theta_rad, dtype=float)
    polarization = (1.0 + np.cos(theta_arr) ** 2) / 2.0

    if model.lower() == "rayleigh":
        pq = np.ones_like(theta_arr)
    else:
        q = (4.0 * np.pi * n_m / wavelength_m) * np.sin(theta_arr / 2.0)
        ff_func = get_form_factor_func(morphology, a_m, d_b_m, d_w_m, n_layers=n_layers)
        pq = ff_func(q)

    # Specific Rayleigh ratio R(theta)/w in SI (m^-1)
    r_theta_w = k0 * v_lip * rho_ratio * polarization * pq

    if np.ndim(theta_rad) == 0:
        return float(r_theta_w)
    return r_theta_w


def specific_turbidity(
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    n_m: float | None = 1.333,
    n_b: float = 1.466,
    rho_kg_m3: float = 1000.0,
    morphology: str = "vesicle",
    model: str = "rdg",
    n_layers: int | None = None,
    rho_disp_kg_m3: float = 1000.0,
    rho_g_cm3: float | None = None,
) -> dict[str, float | int]:
    """
    Calculates Specific Turbidity tau** = tau / w in SI units (m^-1),
    normalized by the dimensionless surfactant/lipid weight fraction w
    (Hsieh, Corti, & Franses 2020, JCIS 578:471-483).

    Returns dictionary with:
      - 'tau_star_star': m^-1 (SI)
      - 'tau_star_star_rayleigh': m^-1 (SI)
      - 'rdg_to_rayleigh_ratio': ratio (dimensionless)
      - 'v_lipid_m3': lipid volume per particle in m^3 (SI)
      - 'v_lipid_nm3': lipid volume per particle in nm^3
      - 'lipid_volume_fraction': phi_lipid (dimensionless)
      - 'n_layers': effective number of concentric lipid bilayer shells
    """
    if rho_g_cm3 is not None:
        rho_kg_m3 = rho_g_cm3 * 1e3

    if n_m is None:
        n_m = water_refractive_index(lambda_nm)

    a_m = a_nm * 1e-9
    d_b_m = d_b_nm * 1e-9
    d_w_m = d_w_nm * 1e-9
    wavelength_m = lambda_nm * 1e-9

    m = round(n_b / n_m, 2)
    m_s = (m ** 2 - 1.0) / (m ** 2 + 2.0)
    m_factor = m_s ** 2
    v_lip = bilayer_volume(a_m, d_b_m, d_w_m, morphology, n_layers=n_layers)

    # Optical prefactor in SI (m^-4): (9 * pi^2 * n_m^4 / lambda_0^4) * M_s^2
    k0 = 9.0 * (np.pi ** 2) * (n_m ** 4) / (wavelength_m ** 4) * m_factor

    # Ratio of dispersion medium density (~1000 kg/m^3) to surfactant bilayer density
    rho_ratio = rho_disp_kg_m3 / rho_kg_m3 if rho_kg_m3 > 0 else 1.0

    # Rayleigh specific turbidity tau** in SI (m^-1): integral of pi * (1 + cos^2 theta) * sin(theta) is 8*pi/3
    tau_star_star_ray = k0 * v_lip * rho_ratio * (8.0 * np.pi / 3.0)

    if model.lower() == "rayleigh":
        tau_star_star = tau_star_star_ray
        wavelength_exp_n = 4.0
    else:
        # RDG: vectorized Gauss-Legendre quadrature over u = sin(theta/2) in [0, 1]
        ff_func = get_form_factor_func(morphology, a_m, d_b_m, d_w_m, n_layers=n_layers)
        q_max = 4.0 * np.pi * n_m / wavelength_m
        # Scale quadrature order with q_max * a_m (rounded to multiples of 64 for caching)
        n_quad = max(64, int(math.ceil((2.5 * q_max * a_m + 32.0) / 64.0)) * 64)
        u_nodes, ang_weights, wexp_weights = _gauss_legendre_u(n_quad)
        ff_vals = ff_func(q_max * u_nodes)
        integral = float(np.dot(ff_vals, ang_weights))
        tau_star_star = k0 * v_lip * rho_ratio * integral

        # Exact analytical wavelength exponent n = -d(ln tau**)/d(ln lambda) via Leibniz rule:
        #   n = [8*pi*P(q_max) + 16*pi * int_0^1 P(q_max*u)*(1 - 2*u^4)*u du] / integral
        if integral > 0.0:
            p_pi = float(ff_func(q_max))
            wavelength_exp_n = (8.0 * np.pi * p_pi + float(np.dot(ff_vals, wexp_weights))) / integral
        else:
            wavelength_exp_n = 0.0

    ratio = (tau_star_star / tau_star_star_ray) if tau_star_star_ray > 0 else 1.0
    phi_b = lipid_volume_fraction(a_m, d_b_m, d_w_m, morphology, n_layers=n_layers)

    if morphology == "mlv":
        actual_layers = get_effective_mlv_layers(a_m, d_b_m, d_w_m, n_layers)
    elif morphology == "vesicle":
        actual_layers = 1
    else:
        actual_layers = 0

    return {
        "tau_star_star": tau_star_star,
        "tau_star_star_rayleigh": tau_star_star_ray,
        "tau_star": tau_star_star,
        "tau_star_rayleigh": tau_star_star_ray,
        "wavelength_exponent_n": wavelength_exp_n,
        "rdg_to_rayleigh_ratio": ratio,
        "v_lipid_m3": v_lip,
        "v_lipid_nm3": v_lip * 1e27,
        "lipid_volume_fraction": phi_b,
        "n_layers": actual_layers,
    }


def compute_wavelength_exponent_n(
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    morphology: str = "vesicle",
    n_layers: int | None = None,
    rho_kg_m3: float = 1000.0,
    rho_g_cm3: float | None = None,
    n_m: float | None = 1.333,
    n_b: float = 1.466,
    model: str = "rdg",
) -> float:
    """
    Computes the exact analytical wavelength exponent n = -d(ln tau**)/d(ln lambda)
    directly from the RDG scattering integral (no numerical finite difference):
      n = [8*pi*P(theta=pi) + pi * int_0^pi P(q(theta)) * (4 - 2*(1 - cos theta)^2) * sin(theta) dtheta]
          / [pi * int_0^pi P(q(theta)) * (1 + cos^2 theta) * sin(theta) dtheta]
    Transitions from 4.0 in the Rayleigh limit down toward ~2.0 for large particles.
    """
    res = specific_turbidity(
        a_nm,
        d_b_nm,
        d_w_nm,
        lambda_nm,
        n_m=n_m,
        n_b=n_b,
        rho_kg_m3=rho_kg_m3,
        morphology=morphology,
        model=model,
        n_layers=n_layers,
        rho_g_cm3=rho_g_cm3,
    )
    return float(res["wavelength_exponent_n"])


def compute_scaling_exponent_n(
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    morphology: str = "vesicle",
    delta_frac: float = 0.02,
    n_layers: int | None = None,
    rho_kg_m3: float = 1000.0,
    rho_g_cm3: float | None = None,
    n_m: float | None = 1.333,
    n_b: float = 1.466,
) -> float:
    """
    Computes local radius scaling exponent d(ln tau**)/d(ln a).
    """
    if rho_g_cm3 is not None:
        rho_kg_m3 = rho_g_cm3 * 1e3

    a1 = a_nm * (1.0 - delta_frac)
    a2 = a_nm * (1.0 + delta_frac)
    res1 = specific_turbidity(a1, d_b_nm, d_w_nm, lambda_nm, n_m=n_m, n_b=n_b, morphology=morphology, n_layers=n_layers, rho_kg_m3=rho_kg_m3)
    res2 = specific_turbidity(a2, d_b_nm, d_w_nm, lambda_nm, n_m=n_m, n_b=n_b, morphology=morphology, n_layers=n_layers, rho_kg_m3=rho_kg_m3)
    tau1 = res1["tau_star_star"]
    tau2 = res2["tau_star_star"]
    if tau1 <= 0 or tau2 <= 0:
        return 0.0
    return float((np.log(tau2) - np.log(tau1)) / (np.log(a2) - np.log(a1)))


def compute_broadband_wavelength_exponent_n(
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    wave_min_nm: float = 350.0,
    wave_max_nm: float = 700.0,
    n_waves: int = 15,
    morphology: str = "vesicle",
    n_layers: int | None = None,
    rho_kg_m3: float = 1000.0,
    n_m: float = 1.333,
    n_b: float = 1.466,
    use_dispersion: bool = False,
) -> float:
    """
    Computes the apparent broadband wavelength exponent n = -d(ln tau**)/d(ln lambda)
    by linear regression of ln(tau**) vs ln(lambda) across [wave_min_nm, wave_max_nm].
    Matches experimental UV-Vis spectroturbidimetry and averages out single-wavelength
    thin-shell interference ripples.
    """
    wave_grid = np.linspace(wave_min_nm, wave_max_nm, n_waves)
    _, _, beta = spectroturbidimetry_sweep(
        wave_grid,
        a_nm,
        d_b_nm,
        d_w_nm,
        n_b=n_b,
        rho_kg_m3=rho_kg_m3,
        morphology=morphology,
        use_dispersion=use_dispersion,
        n_layers=n_layers,
        n_m_const=n_m,
    )
    return float(beta)


def discrete_mlv_size_scaling(
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    n_m: float | None = 1.333,
    n_b: float = 1.466,
    rho_kg_m3: float = 1000.0,
    a_max_nm: float = 1000.0,
) -> dict[str, np.ndarray]:
    """
    Computes specific turbidity tau** and exact analytical wavelength exponent
    n = -d(ln tau**)/d(ln lambda) for full concentric multilamellar liposomes (MLVs)
    at their discrete physical outer radii:
        a(N_L) = N_L * (d_b + d_w),  N_L = 1, 2, ..., floor(a_max_nm / (d_b + d_w))
    where the innermost aqueous core has radius d_w and each concentric repeat adds D = d_b + d_w.
    """
    d_repeat = d_b_nm + d_w_nm
    n_max = max(1, int(np.floor(a_max_nm / d_repeat))) if d_repeat > 0 else 1
    n_layers_arr = np.arange(1, n_max + 1, dtype=int)
    radii_nm = n_layers_arr.astype(float) * d_repeat

    tau_rdg = np.empty(n_max, dtype=float)
    tau_ray = np.empty(n_max, dtype=float)
    n_exp = np.empty(n_max, dtype=float)
    for idx, (nl, a_val) in enumerate(zip(n_layers_arr, radii_nm)):
        rm = specific_turbidity(
            float(a_val),
            d_b_nm,
            d_w_nm,
            lambda_nm,
            n_m=n_m,
            n_b=n_b,
            rho_kg_m3=rho_kg_m3,
            morphology="mlv",
            n_layers=int(nl),
        )
        tau_rdg[idx] = rm["tau_star_star"]
        tau_ray[idx] = rm["tau_star_star_rayleigh"]
        n_exp[idx] = rm["wavelength_exponent_n"]

    return {
        "n_layers": n_layers_arr,
        "radii_nm": radii_nm,
        "tau_rdg": tau_rdg,
        "tau_rayleigh": tau_ray,
        "exponent_n": n_exp,
    }


def spectroturbidimetry_sweep(
    lambda_list: np.ndarray | list[float],
    a_nm: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    n_b: float = 1.466,
    rho_kg_m3: float = 1000.0,
    morphology: str = "vesicle",
    use_dispersion: bool = False,
    n_layers: int | None = None,
    rho_g_cm3: float | None = None,
    n_m_const: float = 1.333,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Calculates specific turbidity tau**(lambda) across wavelength range in SI (m^-1).
    Returns wavelengths, tau_star_stars (m^-1) array, and fitted wavelength exponent beta (-d ln tau / d ln lambda).
    """
    if rho_g_cm3 is not None:
        rho_kg_m3 = rho_g_cm3 * 1e3

    lambdas = np.asarray(lambda_list, dtype=float)
    wavelengths_m = lambdas * 1e-9
    nm_arr = water_refractive_index(lambdas) if use_dispersion else np.full_like(lambdas, n_m_const, dtype=float)

    a_m = a_nm * 1e-9
    d_b_m = d_b_nm * 1e-9
    d_w_m = d_w_nm * 1e-9

    m_arr = np.round(n_b / nm_arr, 2)
    m_s = (m_arr ** 2 - 1.0) / (m_arr ** 2 + 2.0)
    k0_arr = 9.0 * (np.pi ** 2) * (nm_arr ** 4) / (wavelengths_m ** 4) * (m_s ** 2)

    v_lip = bilayer_volume(a_m, d_b_m, d_w_m, morphology, n_layers=n_layers)
    rho_ratio = 1000.0 / rho_kg_m3 if rho_kg_m3 > 0 else 1.0

    # Vectorized Gauss-Legendre integration across all wavelengths at once
    q_max_arr = 4.0 * np.pi * nm_arr / wavelengths_m
    max_qa = float(np.max(q_max_arr) * a_m) if q_max_arr.size > 0 else 0.0
    n_quad = max(64, int(math.ceil((2.5 * max_qa + 32.0) / 64.0)) * 64)
    u_nodes, ang_weights, _ = _gauss_legendre_u(n_quad)

    ff_func = get_form_factor_func(morphology, a_m, d_b_m, d_w_m, n_layers=n_layers)
    q_grid = q_max_arr[:, None] * u_nodes[None, :]
    ff_grid = ff_func(q_grid)
    integrals = ff_grid @ ang_weights
    tau_stars = k0_arr * v_lip * rho_ratio * integrals

    # Fit log(tau**) = -beta * log(lambda) + const
    log_l = np.log(lambdas)
    log_t = np.log(tau_stars)
    poly = np.polyfit(log_l, log_t, 1)
    beta = -poly[0]

    return lambdas, tau_stars, float(beta)


def estimate_radius_from_tau(
    target_tau_star_star: float,
    d_b_nm: float = 2.4,
    d_w_nm: float = 50.0,
    lambda_nm: float = 350.0,
    n_b: float = 1.466,
    rho_kg_m3: float = 1000.0,
    morphology: str = "vesicle",
    a_min_nm: float = 5.0,
    a_max_nm: float = 2000.0,
    n_layers: int | None = None,
    rho_g_cm3: float | None = None,
    target_tau_star: float | None = None,
    target_tau_star_cgs: float | None = None,
    n_m: float | None = 1.333,
) -> float | None:
    """Inverts target specific turbidity tau** (in m^-1, SI) to solve for particle radius a (nm)."""
    if target_tau_star is not None:
        target_tau_star_star = target_tau_star
    elif target_tau_star_cgs is not None:
        target_tau_star_star = target_tau_star_cgs * 100.0  # cm^-1 to m^-1

    if rho_g_cm3 is not None:
        rho_kg_m3 = rho_g_cm3 * 1e3

    def obj(a):
        res = specific_turbidity(
            a,
            d_b_nm,
            d_w_nm,
            lambda_nm,
            n_m=n_m,
            n_b=n_b,
            rho_kg_m3=rho_kg_m3,
            morphology=morphology,
            n_layers=n_layers,
        )
        return res["tau_star_star"] - target_tau_star_star

    f_min = obj(a_min_nm)
    f_max = obj(a_max_nm)
    if f_min * f_max > 0:
        return None

    try:
        sol = optimize.brentq(obj, a_min_nm, a_max_nm, xtol=1e-2)
        return float(sol)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Light Scattering and Spectroturbidimetry Calculator (Hsieh et al. 2020) [SI Units]"
    )
    parser.add_argument(
        "--radius",
        "-r",
        type=float,
        default=50.0,
        help="Particle radius a in nm (default: 50 nm)",
    )
    parser.add_argument(
        "--morphology",
        "-m",
        choices=["vesicle", "mlv", "sphere"],
        default="vesicle",
        help="Morphology type (default: vesicle)",
    )
    parser.add_argument(
        "--db",
        type=float,
        default=2.4,
        help="Bilayer thickness d_b in nm (default: 2.4 nm)",
    )
    parser.add_argument(
        "--dw",
        type=float,
        default=50.0,
        help="Water layer thickness d_w in nm for MLV (default: 50.0 nm)",
    )
    parser.add_argument(
        "--wavelength",
        "-w",
        type=float,
        default=350.0,
        help="Wavelength in nm (default: 350 nm)",
    )
    parser.add_argument(
        "--nb",
        type=float,
        default=1.466,
        help="Lipid refractive index (default: 1.466)",
    )
    parser.add_argument(
        "--nm",
        type=float,
        default=1.333,
        help="Medium refractive index (default: 1.333)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=1000.0,
        help="Lipid density in kg/m^3 (default: 1000.0)",
    )
    parser.add_argument(
        "--n-layers",
        "-nl",
        type=int,
        default=None,
        help="Number of concentric lipid bilayers for MLV (default: None for full concentric)",
    )
    args = parser.parse_args()

    print(
        "=" * 70
        + "\nLight Scattering & Spectroturbidimetry Calculator (JCIS 2020, 578:471) [SI Units]\n"
        + "=" * 70
    )
    print(
        f"Parameters: Radius={args.radius} nm | Bilayer={args.db} nm | Morphology={args.morphology}"
    )
    if args.morphology == "mlv":
        layer_desc = f"{args.n_layers} (custom)" if args.n_layers is not None else "Auto (full concentric)"
        print(f"MLV Bilayer Repeat D={args.db + args.dw} nm | Configured Layers: {layer_desc}")
    print(
        f"Wavelength={args.wavelength} nm | Lipid n_b={args.nb} | Medium n_m={args.nm:.4f} (m={round(args.nb / args.nm, 2):.2f})"
    )
    print("-" * 70)

    res = specific_turbidity(
        args.radius,
        args.db,
        args.dw,
        args.wavelength,
        n_m=args.nm,
        n_b=args.nb,
        rho_kg_m3=args.rho,
        morphology=args.morphology,
        n_layers=args.n_layers,
    )
    n_exp = compute_wavelength_exponent_n(
        args.radius,
        args.db,
        args.dw,
        args.wavelength,
        morphology=args.morphology,
        n_layers=args.n_layers,
        rho_kg_m3=args.rho,
        n_m=args.nm,
        n_b=args.nb,
    )

    print(f"Specific Turbidity tau** (RDG, SI)   : {res['tau_star_star']:.4e} m^-1")
    print(f"Specific Turbidity tau** (Rayleigh)  : {res['tau_star_star_rayleigh']:.4e} m^-1")
    print(f"RDG / Rayleigh Ratio                 : {res['rdg_to_rayleigh_ratio']:.4f}")
    print(f"Wavelength Exponent n = -dln(tau**)/dln(lam): {n_exp:.3f}")
    print(f"Bilayer Volume Fraction (phi_b)      : {res['lipid_volume_fraction']:.4f}")
    print(f"Bilayer Volume per particle          : {res['v_lipid_m3']:.2e} m^3 ({res['v_lipid_nm3']:.2e} nm^3)")
    if args.morphology == "mlv":
        print(f"MLV Concentric Layers           : {res['n_layers']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
