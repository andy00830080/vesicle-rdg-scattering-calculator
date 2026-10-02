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
import sys
import numpy as np
from scipy import integrate, optimize


def sphere_phi(u: np.ndarray | float) -> np.ndarray | float:
    """
    Rayleigh-Debye-Gans scattering amplitude factor for a homogeneous sphere:
    Phi(u) = (3 / u^3) * (sin(u) - u * cos(u))
    Handles u -> 0 via Taylor series to avoid numerical instability.
    """
    u_arr = np.asarray(u, dtype=float)
    scalar_input = u_arr.ndim == 0
    u_flat = np.atleast_1d(u_arr)
    res = np.empty_like(u_flat, dtype=float)

    small = np.abs(u_flat) < 1e-4
    # Taylor expansion: 1 - u^2/10 + u^4/280 - u^6/15120
    res[small] = 1.0 - (u_flat[small] ** 2) / 10.0 + (u_flat[small] ** 4) / 280.0
    u_big = u_flat[~small]
    res[~small] = 3.0 / (u_big**3) * (np.sin(u_big) - u_big * np.cos(u_big))

    if scalar_input:
        return float(res[0])
    return res.reshape(u_arr.shape)


def form_factor_sphere(q: np.ndarray | float, a_m: float) -> np.ndarray | float:
    """Form factor P(q) for a solid homogeneous sphere of radius a (m)."""
    phi = sphere_phi(q * a_m)
    return phi**2


def form_factor_vesicle(
    q: np.ndarray | float, a_m: float, d_b_m: float
) -> np.ndarray | float:
    """
    Form factor P(q) for a spherical shell (unilamellar vesicle).
    Outer radius: a_m
    Bilayer thickness: d_b_m
    Inner radius: r_i = max(0, a_m - d_b_m)
    """
    r_o = a_m
    r_i = max(0.0, a_m - d_b_m)
    if r_i <= 0.0:
        return form_factor_sphere(q, a_m)

    v_o = r_o**3
    v_i = r_i**3
    v_shell = v_o - v_i

    phi_o = sphere_phi(q * r_o)
    phi_i = sphere_phi(q * r_i)
    f_q = (v_o * phi_o - v_i * phi_i) / v_shell
    return f_q**2


def form_factor_mlv(
    q: np.ndarray | float,
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    n_layers: int | None = None,
) -> np.ndarray | float:
    """
    Form factor P(q) for a multilamellar liposome (MLV).
    Outer radius: a_m
    Bilayer thickness: d_b_m
    Aqueous spacing: d_w_m
    Repeat distance: D = d_b_m + d_w_m
    """
    d = d_b_m + d_w_m
    if n_layers is None:
        n_layers = max(1, int(np.floor(a_m / d)))

    q_arr = np.asarray(q, dtype=float)
    scalar_input = q_arr.ndim == 0
    q_flat = np.atleast_1d(q_arr)

    num = np.zeros_like(q_flat, dtype=float)
    den = 0.0

    for k in range(n_layers):
        r_o = a_m - k * d
        r_i = max(0.0, r_o - d_b_m)
        if r_o <= 0:
            break
        v_o = r_o**3
        v_i = r_i**3
        v_shell = v_o - v_i
        den += v_shell
        num += v_o * sphere_phi(q_flat * r_o) - v_i * sphere_phi(q_flat * r_i)

    if den <= 0.0:
        res = np.ones_like(q_flat)
    else:
        res = (num / den) ** 2

    if scalar_input:
        return float(res[0])
    return res.reshape(q_arr.shape)


def lipid_volume(
    a_m: float,
    d_b_m: float,
    d_w_m: float,
    morphology: str = "vesicle",
    n_layers: int | None = None,
) -> float:
    """Calculates total lipid/surfactant volume per particle (in m^3)."""
    if morphology == "vesicle":
        r_i = max(0.0, a_m - d_b_m)
        return (4.0 * np.pi / 3.0) * (a_m**3 - r_i**3)
    elif morphology == "mlv":
        d = d_b_m + d_w_m
        if n_layers is None:
            n_layers = max(1, int(np.floor(a_m / d)))
        v_tot = 0.0
        for k in range(n_layers):
            r_o = a_m - k * d
            r_i = max(0.0, r_o - d_b_m)
            if r_o <= 0:
                break
            v_tot += (4.0 * np.pi / 3.0) * (r_o**3 - r_i**3)
        return v_tot
    elif morphology == "sphere":
        return (4.0 * np.pi / 3.0) * a_m**3
    else:
        raise ValueError(f"Unknown morphology: {morphology}")


def lipid_volume_fraction(
    a_m: float, d_b_m: float, d_w_m: float, morphology: str = "vesicle"
) -> float:
    """Calculates volume fraction of surfactant/lipid within total particle envelope volume."""
    v_total_envelope = (4.0 * np.pi / 3.0) * a_m**3
    v_lip = lipid_volume(a_m, d_b_m, d_w_m, morphology)
    return min(1.0, v_lip / v_total_envelope) if v_total_envelope > 0 else 1.0


def water_refractive_index(lambda_nm: float) -> float:
    """
    Dispersion formula for water refractive index at 20-25 C.
    Cauchy approximation: n(lambda) = 1.324 + 3046 / (lambda_nm^2)
    """
    return 1.324 + 3046.0 / (lambda_nm**2)


def get_form_factor_func(
    morphology: str, a_m: float, d_b_m: float, d_w_m: float, n_layers: int | None = None
):
    """Returns the form factor callable P(q) for given morphology and parameters."""
    if morphology == "vesicle":
        return lambda q: form_factor_vesicle(q, a_m, d_b_m)
    elif morphology == "mlv":
        return lambda q: form_factor_mlv(q, a_m, d_b_m, d_w_m, n_layers)
    elif morphology == "sphere":
        return lambda q: form_factor_sphere(q, a_m)
    else:
        raise ValueError(f"Unknown morphology: {morphology}")


def rayleigh_ratio(
    theta_rad: np.ndarray | float,
    a_nm: float,
    d_b_nm: float = 3.4,
    d_w_nm: float = 3.0,
    lambda_nm: float = 500.0,
    n_m: float = 1.333,
    n_b: float = 1.46,
    rho_g_cm3: float = 1.0,
    morphology: str = "vesicle",
    model: str = "rdg",
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """
    Computes Specific Rayleigh Ratio R(theta)/C in cm^2/g and m^2/kg.
    theta_rad: scattering angle in radians.
    model: 'rdg' or 'rayleigh'
    """
    a_m = a_nm * 1e-9
    d_b_m = d_b_nm * 1e-9
    d_w_m = d_w_nm * 1e-9
    wavelength_m = lambda_nm * 1e-9
    rho_kg_m3 = rho_g_cm3 * 1e3

    m = n_b / n_m
    m_factor = ((m**2 - 1.0) / (m**2 + 2.0)) ** 2
    v_lip = lipid_volume(a_m, d_b_m, d_w_m, morphology)

    k0 = 8.0 * (np.pi**4) * (n_m**4) / (wavelength_m**4 * rho_kg_m3) * m_factor

    theta_arr = np.asarray(theta_rad, dtype=float)
    polarization = (1.0 + np.cos(theta_arr) ** 2) / 2.0

    if model.lower() == "rayleigh":
        pq = np.ones_like(theta_arr)
    else:
        q = (4.0 * np.pi * n_m / wavelength_m) * np.sin(theta_arr / 2.0)
        ff_func = get_form_factor_func(morphology, a_m, d_b_m, d_w_m)
        pq = ff_func(q)

    # Specific Rayleigh ratio in SI (m^2/kg)
    r_theta_c_si = k0 * v_lip * polarization * pq
    # Convert to CGS (cm^2/g): 1 m^2/kg = 10 cm^2/g
    r_theta_c_cgs = r_theta_c_si * 10.0

    return r_theta_c_cgs, r_theta_c_si


def specific_turbidity(
    a_nm: float,
    d_b_nm: float = 3.4,
    d_w_nm: float = 3.0,
    lambda_nm: float = 500.0,
    n_m: float | None = None,
    n_b: float = 1.46,
    rho_g_cm3: float = 1.0,
    morphology: str = "vesicle",
    model: str = "rdg",
) -> dict[str, float]:
    """
    Calculates Specific Turbidity tau* = tau / C.
    Returns dictionary with:
      - 'tau_star_cgs': cm^2/g (cm^-1 / (g/cm^3))
      - 'tau_star_si': m^2/kg
      - 'tau_star_rayleigh_cgs': cm^2/g
      - 'rdg_to_rayleigh_ratio': ratio
      - 'v_lipid_nm3': lipid volume in nm^3
      - 'lipid_volume_fraction': phi_lipid
    """
    if n_m is None:
        n_m = water_refractive_index(lambda_nm)

    a_m = a_nm * 1e-9
    d_b_m = d_b_nm * 1e-9
    d_w_m = d_w_nm * 1e-9
    wavelength_m = lambda_nm * 1e-9
    rho_kg_m3 = rho_g_cm3 * 1e3

    m = n_b / n_m
    m_factor = ((m**2 - 1.0) / (m**2 + 2.0)) ** 2
    v_lip = lipid_volume(a_m, d_b_m, d_w_m, morphology)

    k0 = 8.0 * (np.pi**4) * (n_m**4) / (wavelength_m**4 * rho_kg_m3) * m_factor

    # Rayleigh specific turbidity: integral of pi * (1 + cos^2 theta) * sin(theta) is 8*pi/3
    tau_star_ray_si = k0 * v_lip * (8.0 * np.pi / 3.0)
    tau_star_ray_cgs = tau_star_ray_si * 10.0

    if model.lower() == "rayleigh":
        tau_star_si = tau_star_ray_si
        tau_star_cgs = tau_star_ray_cgs
    else:
        # RDG: numerical quadrature over theta in [0, pi]
        ff_func = get_form_factor_func(morphology, a_m, d_b_m, d_w_m)

        def integrand(theta):
            q = (4.0 * np.pi * n_m / wavelength_m) * np.sin(theta / 2.0)
            ff = ff_func(q)
            return ff * (1.0 + np.cos(theta) ** 2) * np.sin(theta) * np.pi

        integral, _ = integrate.quad(integrand, 0.0, np.pi, limit=120)
        tau_star_si = k0 * v_lip * integral
        tau_star_cgs = tau_star_si * 10.0

    ratio = (tau_star_cgs / tau_star_ray_cgs) if tau_star_ray_cgs > 0 else 1.0
    phi_b = lipid_volume_fraction(a_m, d_b_m, d_w_m, morphology)

    return {
        "tau_star_cgs": tau_star_cgs,
        "tau_star_si": tau_star_si,
        "tau_star_rayleigh_cgs": tau_star_ray_cgs,
        "tau_star_rayleigh_si": tau_star_ray_si,
        "rdg_to_rayleigh_ratio": ratio,
        "v_lipid_nm3": v_lip * 1e27,
        "lipid_volume_fraction": phi_b,
    }


def compute_scaling_exponent_n(
    a_nm: float,
    d_b_nm: float = 3.4,
    d_w_nm: float = 3.0,
    lambda_nm: float = 500.0,
    morphology: str = "vesicle",
    delta_frac: float = 0.02,
) -> float:
    """
    Computes local scaling exponent n = d(ln tau*)/d(ln a).
    Shows how n transitions:
      - Vesicle: n = 2.0 (small) -> ~0.4 (large)
      - MLV: n = 2.0 -> ~1.1
      - Sphere: n = 3.0 -> ~1.0
    """
    a1 = a_nm * (1.0 - delta_frac)
    a2 = a_nm * (1.0 + delta_frac)
    res1 = specific_turbidity(a1, d_b_nm, d_w_nm, lambda_nm, morphology=morphology)
    res2 = specific_turbidity(a2, d_b_nm, d_w_nm, lambda_nm, morphology=morphology)
    tau1 = res1["tau_star_cgs"]
    tau2 = res2["tau_star_cgs"]
    if tau1 <= 0 or tau2 <= 0:
        return 0.0
    return float((np.log(tau2) - np.log(tau1)) / (np.log(a2) - np.log(a1)))


def spectroturbidimetry_sweep(
    lambda_list: np.ndarray | list[float],
    a_nm: float,
    d_b_nm: float = 3.4,
    d_w_nm: float = 3.0,
    n_b: float = 1.46,
    rho_g_cm3: float = 1.0,
    morphology: str = "vesicle",
    use_dispersion: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Calculates specific turbidity tau*(lambda) across wavelength range.
    Returns wavelengths, tau_star_cgs array, and fitted wavelength exponent beta (-d ln tau / d ln lambda).
    """
    lambdas = np.asarray(lambda_list, dtype=float)
    tau_stars = np.empty_like(lambdas)

    for i, lam in enumerate(lambdas):
        nm_val = water_refractive_index(lam) if use_dispersion else 1.333
        res = specific_turbidity(
            a_nm,
            d_b_nm,
            d_w_nm,
            lambda_nm=lam,
            n_m=nm_val,
            n_b=n_b,
            rho_g_cm3=rho_g_cm3,
            morphology=morphology,
        )
        tau_stars[i] = res["tau_star_cgs"]

    # Fit log(tau*) = -beta * log(lambda) + const
    log_l = np.log(lambdas)
    log_t = np.log(tau_stars)
    poly = np.polyfit(log_l, log_t, 1)
    beta = -poly[0]

    return lambdas, tau_stars, float(beta)


def estimate_radius_from_tau(
    target_tau_star_cgs: float,
    d_b_nm: float = 3.4,
    d_w_nm: float = 3.0,
    lambda_nm: float = 500.0,
    n_b: float = 1.46,
    rho_g_cm3: float = 1.0,
    morphology: str = "vesicle",
    a_min_nm: float = 5.0,
    a_max_nm: float = 2000.0,
) -> float | None:
    """Inverts target specific turbidity to solve for particle radius a (nm)."""
    def obj(a):
        res = specific_turbidity(
            a,
            d_b_nm,
            d_w_nm,
            lambda_nm,
            n_b=n_b,
            rho_g_cm3=rho_g_cm3,
            morphology=morphology,
        )
        return res["tau_star_cgs"] - target_tau_star_cgs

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
        description="Light Scattering and Spectroturbidimetry Calculator (Hsieh et al. 2020)"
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
        default=3.4,
        help="Bilayer thickness d_b in nm (default: 3.4 nm)",
    )
    parser.add_argument(
        "--dw",
        type=float,
        default=3.0,
        help="Water layer thickness d_w in nm for MLV (default: 3.0 nm)",
    )
    parser.add_argument(
        "--wavelength",
        "-w",
        type=float,
        default=500.0,
        help="Wavelength in nm (default: 500 nm)",
    )
    parser.add_argument(
        "--nb",
        type=float,
        default=1.46,
        help="Lipid refractive index (default: 1.46)",
    )
    args = parser.parse_args()

    print(
        "=" * 70
        + "\nLight Scattering & Spectroturbidimetry Calculator (JCIS 2020, 578:471)\n"
        + "=" * 70
    )
    print(
        f"Parameters: Radius={args.radius} nm | Bilayer={args.db} nm | Morphology={args.morphology}"
    )
    print(
        f"Wavelength={args.wavelength} nm | Lipid n={args.nb} | Water n={water_refractive_index(args.wavelength):.4f}"
    )
    print("-" * 70)

    res = specific_turbidity(
        args.radius,
        args.db,
        args.dw,
        args.wavelength,
        n_b=args.nb,
        morphology=args.morphology,
    )
    n_exp = compute_scaling_exponent_n(
        args.radius,
        args.db,
        args.dw,
        args.wavelength,
        morphology=args.morphology,
    )

    print(f"Specific Turbidity (RDG, CGS)   : {res['tau_star_cgs']:.4e} cm^2/g")
    print(f"Specific Turbidity (Rayleigh)   : {res['tau_star_rayleigh_cgs']:.4e} cm^2/g")
    print(f"RDG / Rayleigh Ratio            : {res['rdg_to_rayleigh_ratio']:.4f}")
    print(f"Scaling Exponent n = dln(t)/dlna: {n_exp:.3f}")
    print(f"Lipid Volume Fraction (phi_b)   : {res['lipid_volume_fraction']:.4f}")
    print(f"Lipid Volume per particle       : {res['v_lipid_nm3']:.2e} nm^3")
    print("=" * 70)


if __name__ == "__main__":
    main()
