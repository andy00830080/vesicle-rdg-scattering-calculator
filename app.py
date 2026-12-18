"""
Streamlit Web Application: Vesicle and Liposome Light Scattering Calculator
Based on Hsieh, Corti, & Franses (2020), J. Colloid Interface Sci. 578:471-483
DOI: 10.1016/j.jcis.2020.05.085
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import vesicle_scattering as vs

_SUPERSCRIPT_MAP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def fmt_sci_unicode(val: float, decimals: int = 2) -> str:
    """Format a number in scientific symbol notation with Unicode superscripts (e.g. 2.10 × 10⁴)."""
    if val == 0.0 or not np.isfinite(val):
        return f"{val:.{decimals}f}"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(abs(mant), decimals) >= 10.0:
        mant /= 10.0
        exp += 1
    exp_str = str(exp).translate(_SUPERSCRIPT_MAP)
    return f"{mant:.{decimals}f} × 10{exp_str}"


def fmt_sci_latex(val: float, decimals: int = 2) -> str:
    """Format a number in LaTeX scientific notation without outer $ delimiters (e.g. 2.10 \\times 10^{4})."""
    if val == 0.0 or not np.isfinite(val):
        return f"{val:.{decimals}f}"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(abs(mant), decimals) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{decimals}f} \\times 10^{{{exp}}}"

# Page configuration
st.set_page_config(
    page_title="Vesicle & Liposome Scattering Calculator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4b5563;
        margin-bottom: 1.2rem;
    }
    .citation-box {
        background-color: #f0fdf4;
        border-left: 5px solid #16a34a;
        padding: 0.9rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1.5rem;
        font-size: 0.95rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Section
st.markdown(
    '<div class="main-header">🔬 Vesicle & Liposome Light Scattering Calculator</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Analytical Rayleigh & Rayleigh-Debye-Gans (RDG) Scattering Intensities and Spectroturbidimetry</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="citation-box">
        <strong>Reference Publication:</strong><br>
        An-Hsuan Hsieh, David S. Corti, and Elias I. Franses (2020).<br>
        <em>"Rayleigh and Rayleigh-Debye-Gans light scattering intensities and spectroturbidimetry of dispersions of unilamellar vesicles and multilamellar liposomes."</em><br>
        <strong>Journal of Colloid and Interface Science</strong>, 578, 471–483.
        <a href="https://doi.org/10.1016/j.jcis.2020.05.085" target="_blank" style="margin-left: 10px; font-weight: bold; color: #16a34a;">DOI: 10.1016/j.jcis.2020.05.085 ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar: Parameters & Presets
st.sidebar.header("⚙️ Particle & Optical Parameters")

preset = st.sidebar.selectbox(
    "Surfactant / Lipid Preset",
    ["DDAB (Surfactant Vesicles)", "POPC / DPPC (Phospholipids)", "Custom"],
    index=0,
)

if preset == "DDAB (Surfactant Vesicles)":
    default_db = 2.4
    default_dw = 50.0
    default_nb = 1.466
    default_rho = 1000.0
elif preset == "POPC / DPPC (Phospholipids)":
    default_db = 4.0
    default_dw = 2.5
    default_nb = 1.470
    default_rho = 1020.0
else:
    default_db = 2.4
    default_dw = 50.0
    default_nb = 1.466
    default_rho = 1000.0

col_sb1, col_sb2 = st.sidebar.columns(2)
with col_sb1:
    radius_nm = st.number_input("Radius $a$ (nm)", min_value=5.0, max_value=2000.0, value=50.0, step=5.0)
with col_sb2:
    lambda_nm = float(st.number_input("Wavelength $\\lambda$ (nm)", min_value=350, max_value=700, value=350, step=1))

col_sb3, col_sb4 = st.sidebar.columns(2)
with col_sb3:
    db_nm = st.number_input("Bilayer $d_b$ (nm)", min_value=0.5, max_value=20.0, value=default_db, step=0.1)
with col_sb4:
    dw_nm = st.number_input("Water $d_w$ (nm)", min_value=0.5, max_value=500.0, value=default_dw, step=0.5)

# MLV Layers Input Section
st.sidebar.markdown("---")
st.sidebar.subheader("🧅 Multilamellar Liposome (MLV)")

max_possible_layers = vs.max_mlv_layers(radius_nm * 1e-9, db_nm * 1e-9, dw_nm * 1e-9)
auto_layers = max(1, int(np.floor(radius_nm / (db_nm + dw_nm))))

mlv_layer_mode = st.sidebar.radio(
    "MLV Layers Mode",
    ["Auto (Full Liposome)", "Custom Number of Layers"],
    index=0,
    help="Select whether MLV is completely filled with concentric bilayers to the core or has a user-specified number of layers.",
)

if mlv_layer_mode == "Custom Number of Layers":
    if "mlv_custom_n_layers" not in st.session_state:
        st.session_state.mlv_custom_n_layers = min(3, max(1, max_possible_layers))
    elif st.session_state.mlv_custom_n_layers > max_possible_layers:
        st.session_state.mlv_custom_n_layers = max(1, max_possible_layers)

    user_layers_input = st.sidebar.number_input(
        f"Layers Count $N_L$ (Max: {max_possible_layers})",
        min_value=1,
        max_value=1000,
        value=st.session_state.mlv_custom_n_layers,
        step=1,
        key="mlv_custom_n_layers",
        help=f"Number of concentric lipid bilayers. Up to {max_possible_layers} complete bilayers can physically fit within radius a = {radius_nm:.1f} nm.",
    )
    n_layers_selected = min(int(user_layers_input), max_possible_layers)
    if user_layers_input > max_possible_layers:
        st.sidebar.warning(f"⚠️ Capped at {max_possible_layers} layers (maximum physically fitting in radius $a = {radius_nm:.1f}$ nm).")
    else:
        st.sidebar.caption(f"Using **{n_layers_selected} layers** ($a = {radius_nm:.1f}$ nm, $D = {db_nm + dw_nm:.1f}$ nm)")
else:
    n_layers_selected = None
    st.sidebar.caption(f"Auto mode: **{auto_layers} concentric layers** fit inside radius $a = {radius_nm:.1f}$ nm")

st.sidebar.markdown("---")

col_sb5, col_sb6 = st.sidebar.columns(2)
with col_sb5:
    nb = st.number_input("Lipid index $n_b$", min_value=1.30, max_value=1.80, value=default_nb, step=0.005, format="%.3f")
with col_sb6:
    rho_val = st.number_input("Density $\\rho$ ($\\text{kg/m}^3$)", min_value=500.0, max_value=2500.0, value=default_rho, step=10.0)

use_dispersion = st.sidebar.checkbox("Apply Water Cauchy Dispersion $n_m(\\lambda)$", value=False)
if use_dispersion:
    nm_val = vs.water_refractive_index(lambda_nm)
    st.sidebar.caption(f"Calculated Water index: $n_m = {nm_val:.4f}$")
else:
    nm_val = st.sidebar.number_input("Medium index $n_m$", min_value=1.0, max_value=2.0, value=1.333, step=0.001, format="%.3f")

# Main Application Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Single Calculation & Comparison",
    "📈 Size Scaling ($\\tau^{**}$ vs Radius $a$)",
    "📐 Angular Scattering $R^{**}(\\theta)$ & $P(\\theta)$",
    "🌈 Spectroturbidimetry & Size Inversion",
    "📖 Theory & Equations",
])

# -------------------------------------------------------------
# TAB 1: Single Calculation & Comparison
# -------------------------------------------------------------
with tab1:
    st.subheader(f"Particle Analysis at Radius $a = {radius_nm:.1f}$ nm, $\\lambda = {lambda_nm:.0f}$ nm")

    # Compute values for all 3 morphologies
    res_vesicle = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
    res_mlv = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "mlv", n_layers=n_layers_selected)
    res_sphere = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "sphere")

    n_vesicle = res_vesicle["wavelength_exponent_n"]
    n_mlv = res_mlv["wavelength_exponent_n"]
    n_sphere = res_sphere["wavelength_exponent_n"]

    # KPI Metrics for Vesicle & MLV
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Vesicle RDG $\\tau^{**}$", f"{fmt_sci_unicode(res_vesicle['tau_star_star'], 2)} m⁻¹", help="Specific Turbidity normalized by dimensionless weight fraction w under RDG theory (SI, m⁻¹)")
    with m2:
        st.metric("Vesicle Rayleigh $\\tau^{**}$", f"{fmt_sci_unicode(res_vesicle['tau_star_star_rayleigh'], 2)} m⁻¹", help="Rayleigh scattering limit (small particles, m⁻¹)")
    with m3:
        st.metric("RDG / Rayleigh Ratio", f"{res_vesicle['rdg_to_rayleigh_ratio']:.3f}", help="Turbidity reduction factor due to intraparticle interference")
    with m4:
        st.metric("Wavelength Exponent $n$", f"{n_vesicle:.2f}", help="Analytical wavelength exponent n = -d(ln τ**)/d(ln λ); transitions from 4.0 in the Rayleigh limit down to ~2.0–2.4 for large particles")
    with m5:
        st.metric("Bilayer Vol Fraction $\\phi_b$", f"{res_vesicle['lipid_volume_fraction']*100:.1f} %", help="Fraction of vesicle envelope occupied by surfactant bilayer")

    st.write("---")

    # Comparison Table
    st.markdown("#### Comparison Across Particle Morphologies (SI Units: $\\text{m}^{-1}$)")
    layer_word = "layer" if res_mlv["n_layers"] == 1 else "layers"
    mlv_row_label = (
        f"Multilamellar Liposome (MLV, $N_L = {res_mlv['n_layers']}$ {layer_word})"
        if n_layers_selected is not None
        else f"Multilamellar Liposome (MLV, full: $N_L = {res_mlv['n_layers']}$ {layer_word})"
    )
    comp_rows = [
        (
            "Unilamellar Vesicle (ULV)",
            f"{res_vesicle['lipid_volume_fraction']:.3f}",
            f"${fmt_sci_latex(res_vesicle['v_lipid_m3'], 2)}$",
            f"${fmt_sci_latex(res_vesicle['tau_star_star'], 3)}$",
            f"${fmt_sci_latex(res_vesicle['tau_star_star_rayleigh'], 3)}$",
            f"{res_vesicle['rdg_to_rayleigh_ratio']:.4f}",
            f"{n_vesicle:.2f}",
        ),
        (
            mlv_row_label,
            f"{res_mlv['lipid_volume_fraction']:.3f}",
            f"${fmt_sci_latex(res_mlv['v_lipid_m3'], 2)}$",
            f"${fmt_sci_latex(res_mlv['tau_star_star'], 3)}$",
            f"${fmt_sci_latex(res_mlv['tau_star_star_rayleigh'], 3)}$",
            f"{res_mlv['rdg_to_rayleigh_ratio']:.4f}",
            f"{n_mlv:.2f}",
        ),
        (
            "Solid Homogeneous Sphere (Ref)",
            "1.000",
            f"${fmt_sci_latex(res_sphere['v_lipid_m3'], 2)}$",
            f"${fmt_sci_latex(res_sphere['tau_star_star'], 3)}$",
            f"${fmt_sci_latex(res_sphere['tau_star_star_rayleigh'], 3)}$",
            f"{res_sphere['rdg_to_rayleigh_ratio']:.4f}",
            f"{n_sphere:.2f}",
        ),
    ]
    comp_table_md = "\n".join(
        [
            "| Morphology | Bilayer Vol Fraction ($\\phi_b$) | Bilayer Volume / particle ($\\text{m}^3$) | RDG Specific Turbidity $\\tau^{**}$ ($\\text{m}^{-1}$) | Rayleigh Limit $\\tau^{**}$ ($\\text{m}^{-1}$) | RDG / Rayleigh Ratio | Wavelength Exponent ($n$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            *[f"| {' | '.join(row)} |" for row in comp_rows],
        ]
    )
    st.markdown(comp_table_md)

    # Contextual insight
    if n_layers_selected == 1:
        st.info(
            f"💡 **Key Insight:** When configured with **$N_L = 1$ layer**, the multilamellar liposome "
            f"reduces identically to a unilamellar vesicle (ULV) with identical lipid volume "
            f"(${fmt_sci_latex(res_mlv['v_lipid_m3'], 2)}\\text{{ m}}^3$) "
            f"and identical specific turbidity (${fmt_sci_latex(res_mlv['tau_star_star'], 2)}\\text{{ m}}^{{-1}}$)."
        )
    elif n_layers_selected is not None:
        st.info(
            f"💡 **MLV Layer Insight:** Modeling an oligolamellar / multilamellar liposome with **{res_mlv['n_layers']} concentric bilayers** "
            f"(bilayer $d_b = {db_nm:.1f}$ nm, water layer $d_w = {dw_nm:.1f}$ nm, repeat $D = {db_nm+dw_nm:.1f}$ nm). "
            f"The remaining interior core inside layer {res_mlv['n_layers']} is aqueous. Its lipid volume fraction is **{res_mlv['lipid_volume_fraction']*100:.1f}%**, "
            f"giving a specific turbidity of **${fmt_sci_latex(res_mlv['tau_star_star'], 3)}\\text{{ m}}^{{-1}}$**."
        )
    else:
        st.info(
            f"💡 **Key Paper Insight (Hsieh et al. 2020):** Because the surfactant bilayer volume fraction "
            f"for vesicles is **{res_vesicle['lipid_volume_fraction']*100:.1f}%** (significantly less than 1), "
            f"vesicles scatter far less light per unit surfactant mass than solid spheres of the same radius "
            f"(by a factor of ~{res_sphere['tau_star_star']/res_vesicle['tau_star_star']:.1f}× at this radius). "
            f"In the Rayleigh regime, vesicle turbidity scales as **$a^2 \\cdot d_b$** rather than **$a^3$**."
        )

@st.cache_data(show_spinner=False)
def compute_size_scaling_curves(
    radius_step_nm: int,
    db_nm: float,
    dw_nm: float,
    lambda_nm: float,
    nm_val: float,
    nb: float,
    rho_val: float,
    curve_n_layers: int | None,
):
    a_grid = np.arange(10.0, 1000.0 + 0.5 * radius_step_nm, float(radius_step_nm))
    tau_ves_rdg, tau_ves_ray = [], []
    tau_sph_rdg, tau_sph_ray = [], []
    n_ves_list, n_sph_list = [], []

    for a_val in a_grid:
        rv = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
        rs = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "sphere")

        tau_ves_rdg.append(rv["tau_star_star"])
        tau_ves_ray.append(rv["tau_star_star_rayleigh"])
        tau_sph_rdg.append(rs["tau_star_star"])
        tau_sph_ray.append(rs["tau_star_star_rayleigh"])

        n_ves_list.append(rv["wavelength_exponent_n"])
        n_sph_list.append(rs["wavelength_exponent_n"])

    if curve_n_layers is None:
        # Discrete physical MLV radii: a(N_L) = N_L * (d_b + d_w) up to ~1000 nm
        mlv_disc = vs.discrete_mlv_size_scaling(
            db_nm,
            dw_nm,
            lambda_nm,
            n_m=nm_val,
            n_b=nb,
            rho_kg_m3=rho_val,
            a_max_nm=1000.0,
        )
        a_mlv = mlv_disc["radii_nm"]
        mlv_n_layers_arr = mlv_disc["n_layers"]
        tau_mlv_rdg = mlv_disc["tau_rdg"]
        tau_mlv_ray = mlv_disc["tau_rayleigh"]
        n_mlv_list = mlv_disc["exponent_n"]
    else:
        a_mlv = a_grid
        mlv_n_layers_arr = np.array([
            vs.get_effective_mlv_layers(a_val * 1e-9, db_nm * 1e-9, dw_nm * 1e-9, curve_n_layers)
            for a_val in a_grid
        ])
        tau_mlv_rdg, tau_mlv_ray, n_mlv_list = [], [], []
        for a_val in a_grid:
            rm = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "mlv", n_layers=curve_n_layers)
            tau_mlv_rdg.append(rm["tau_star_star"])
            tau_mlv_ray.append(rm["tau_star_star_rayleigh"])
            n_mlv_list.append(rm["wavelength_exponent_n"])
        tau_mlv_rdg = np.asarray(tau_mlv_rdg)
        tau_mlv_ray = np.asarray(tau_mlv_ray)
        n_mlv_list = np.asarray(n_mlv_list)

    return (
        a_grid,
        tau_ves_rdg,
        tau_ves_ray,
        a_mlv,
        mlv_n_layers_arr,
        tau_mlv_rdg,
        tau_mlv_ray,
        tau_sph_rdg,
        tau_sph_ray,
        n_ves_list,
        n_mlv_list,
        n_sph_list,
    )


# -------------------------------------------------------------
# TAB 2: Size Scaling (tau** vs Radius a)
# -------------------------------------------------------------
with tab2:
    st.subheader("Specific Turbidity $\\tau^{**}$ vs Particle Radius $a$ (Scaling Curves)")
    st.markdown(
        f"Reproduces the core theoretical scaling curves from Hsieh et al. (2020) over particle radii from **10 nm to 1000 nm** at **$\\lambda = {lambda_nm:.0f}$ nm**."
    )

    col_t2_ctrl1, col_t2_ctrl2, col_t2_ctrl3 = st.columns(3)
    with col_t2_ctrl1:
        show_rayleigh = st.checkbox("Show Rayleigh Limits (dashed curves)", value=True)
    with col_t2_ctrl2:
        radius_step_nm = st.select_slider("Radius Step $\\Delta a$ (nm)", options=[1, 2, 5, 10], value=1)
    with col_t2_ctrl3:
        if n_layers_selected is not None:
            scaling_mlv_mode = st.selectbox(
                "MLV Curve Mode",
                [f"Fixed {n_layers_selected} layers", "Full Concentric (Auto)"],
                index=0,
                help="Compare fixed layer MLV vs full concentric MLV across the size range.",
            )
            curve_n_layers = n_layers_selected if "Fixed" in scaling_mlv_mode else None
        else:
            curve_n_layers = None
            st.caption(
                f"MLV Curve: **Discrete Full Concentric** ($a = N_L (d_b + d_w)$, $D = {db_nm + dw_nm:.1f}$ nm)"
            )

    with st.spinner("Calculating scaling curves..."):
        (
            a_grid,
            tau_ves_rdg,
            tau_ves_ray,
            a_mlv,
            mlv_n_layers_arr,
            tau_mlv_rdg,
            tau_mlv_ray,
            tau_sph_rdg,
            tau_sph_ray,
            n_ves_list,
            n_mlv_list,
            n_sph_list,
        ) = compute_size_scaling_curves(
            radius_step_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, curve_n_layers
        )

    # Plot 1: Turbidity vs Radius
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    is_discrete_mlv = curve_n_layers is None
    mlv_fmt = "g--o" if is_discrete_mlv else "g-"
    mlv_ms = (5 if len(a_mlv) <= 40 else 3) if is_discrete_mlv else 0
    mlv_rdg_label = (
        f"MLV (RDG, discrete $N_L$=1–{len(a_mlv)})"
        if is_discrete_mlv
        else f"MLV (RDG, {curve_n_layers} layers)"
    )
    mlv_ray_label = (
        f"MLV (Rayleigh, discrete $N_L$=1–{len(a_mlv)})"
        if is_discrete_mlv
        else f"MLV (Rayleigh, {curve_n_layers} layers)"
    )

    ax1.loglog(a_grid, tau_ves_rdg, "b-", lw=2.2, label="Unilamellar Vesicle (RDG)")
    ax1.loglog(a_mlv, tau_mlv_rdg, mlv_fmt, lw=2.0, markersize=mlv_ms, label=mlv_rdg_label)
    ax1.loglog(a_grid, tau_sph_rdg, "r-", lw=2.2, label="Solid Sphere (RDG)")

    if show_rayleigh:
        ax1.loglog(a_grid, tau_ves_ray, "b--", alpha=0.6, label=r"Vesicle (Rayleigh, $\propto a^2$)")
        ax1.loglog(a_mlv, tau_mlv_ray, "g--", alpha=0.6, label=mlv_ray_label)
        ax1.loglog(a_grid, tau_sph_ray, "r--", alpha=0.6, label=r"Sphere (Rayleigh, $\propto a^3$)")

    ax1.set_xlabel(r"Particle Radius $a$ (nm)", fontsize=11)
    ax1.set_ylabel(r"Specific Turbidity $\tau^{**}$ ($\mathrm{m}^{-1}$)", fontsize=11)
    ax1.set_title(r"Specific Turbidity $\tau^{**}$ vs Radius $a$ (SI: $\mathrm{m}^{-1}$)", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper left")

    # Plot 2: Analytical Wavelength exponent n vs Radius
    mlv_n_label = (
        f"MLV (discrete $N_L$=1–{len(a_mlv)})"
        if is_discrete_mlv
        else f"MLV ({curve_n_layers} layers)"
    )
    ax2.semilogx(a_grid, n_ves_list, "b-", lw=2.2, label="Unilamellar Vesicle")
    ax2.semilogx(a_mlv, n_mlv_list, mlv_fmt, lw=2.0, markersize=mlv_ms, label=mlv_n_label)
    ax2.semilogx(a_grid, n_sph_list, "r-", lw=2.2, label="Solid Sphere")
    ax2.axhline(4.0, color="gray", linestyle=":", alpha=0.5)
    ax2.axhline(2.0, color="blue", linestyle=":", alpha=0.3)
    ax2.set_xlabel(r"Particle Radius $a$ (nm)", fontsize=11)
    ax2.set_ylabel(r"Wavelength Exponent $n = -\mathrm{d}(\ln \tau^{**})/\mathrm{d}(\ln \lambda)$", fontsize=11)
    ax2.set_title(rf"Analytical Wavelength Exponent $n$ vs Radius $a$ ($\lambda = {lambda_nm:.0f}$ nm)", fontsize=12, fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    st.pyplot(fig)

    if is_discrete_mlv:
        st.caption(
            f"Full concentric MLV evaluated at **{len(a_mlv)} discrete radii** "
            f"$a(N_L) = N_L (d_b + d_w)$ from **{a_mlv[0]:.1f} nm** ($N_L = 1$) to **{a_mlv[-1]:.1f} nm** ($N_L = {len(a_mlv)}$), "
            f"with innermost aqueous core radius $d_w = {dw_nm:.1f}$ nm and bilayer thickness $d_b = {db_nm:.1f}$ nm."
        )

    # Data export
    if is_discrete_mlv:
        df_ves_sph = pd.DataFrame({
            "Radius_nm": a_grid,
            "Vesicle_RDG_m_inv": tau_ves_rdg,
            "Vesicle_Rayleigh_m_inv": tau_ves_ray,
            "Vesicle_Wavelength_Exponent_n": n_ves_list,
            "Sphere_RDG_m_inv": tau_sph_rdg,
            "Sphere_Rayleigh_m_inv": tau_sph_ray,
            "Sphere_Wavelength_Exponent_n": n_sph_list,
        })
        df_mlv_disc = pd.DataFrame({
            "N_Layers": mlv_n_layers_arr,
            "Radius_nm": a_mlv,
            "MLV_RDG_m_inv": tau_mlv_rdg,
            "MLV_Rayleigh_m_inv": tau_mlv_ray,
            "MLV_Wavelength_Exponent_n": n_mlv_list,
        })
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "📥 Download Vesicle & Sphere Data (CSV)",
                data=df_ves_sph.to_csv(index=False),
                file_name=f"vesicle_sphere_size_scaling_lambda_{lambda_nm:.0f}nm.csv",
                mime="text/csv",
            )
        with col_dl2:
            st.download_button(
                "📥 Download Discrete MLV Data (CSV)",
                data=df_mlv_disc.to_csv(index=False),
                file_name=f"mlv_discrete_size_scaling_lambda_{lambda_nm:.0f}nm.csv",
                mime="text/csv",
            )
    else:
        mlv_col_name = f"MLV_{curve_n_layers}_Layers_RDG_m_inv"
        df_curves = pd.DataFrame({
            "Radius_nm": a_grid,
            "Vesicle_RDG_m_inv": tau_ves_rdg,
            "Vesicle_Rayleigh_m_inv": tau_ves_ray,
            "Vesicle_Wavelength_Exponent_n": n_ves_list,
            mlv_col_name: tau_mlv_rdg,
            "MLV_Rayleigh_m_inv": tau_mlv_ray,
            "MLV_Wavelength_Exponent_n": n_mlv_list,
            "Sphere_RDG_m_inv": tau_sph_rdg,
            "Sphere_Rayleigh_m_inv": tau_sph_ray,
            "Sphere_Wavelength_Exponent_n": n_sph_list,
        })
        st.download_button(
            "📥 Download Size-Scaling Data (CSV)",
            data=df_curves.to_csv(index=False),
            file_name=f"vesicle_size_scaling_tau_star_star_lambda_{lambda_nm:.0f}nm.csv",
            mime="text/csv",
        )

# -------------------------------------------------------------
# TAB 3: Angular Scattering R**(theta) & P(theta)
# -------------------------------------------------------------
with tab3:
    st.subheader("Angular Scattering Intensity $R^{**}(\\theta)$ & Form Factors $P(\\theta)$")
    st.markdown("Examine the differential angular scattering profile and intraparticle interference form factors.")

    c_ang1, c_ang2, c_ang3 = st.columns([1.5, 1.5, 1.0])
    with c_ang1:
        morph_display = st.selectbox(
            "Morphology to Plot",
            [
                "Multilamellar Liposome (MLV)",
                "Unilamellar Vesicle (ULV)",
                "Solid Homogeneous Sphere",
                "Compare All Morphologies at Radius a",
            ],
            index=0,
        )
    with c_ang2:
        selected_radii = st.multiselect(
            "Compare Radii (nm)",
            options=[20, 50, 100, 200, 400],
            default=[50, 100, 200],
        )
    with c_ang3:
        log_scale_ang = st.checkbox("Logarithmic Intensity Scale", value=True)

    if len(selected_radii) == 0:
        selected_radii = [radius_nm]

    theta_deg = np.linspace(1.0, 179.0, 180)
    theta_rad = np.radians(theta_deg)

    fig_ang, (ax_ang1, ax_ang2) = plt.subplots(1, 2, figsize=(13, 5))

    if morph_display == "Compare All Morphologies at Radius a":
        # Compare ULV, MLV (with n_layers_selected), and Sphere at current radius a
        r_m = radius_nm * 1e-9
        q_arr = (4.0 * np.pi * nm_val / (lambda_nm * 1e-9)) * np.sin(theta_rad / 2.0)

        # ULV
        r_si_v = vs.rayleigh_ratio(theta_rad, radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
        p_q_v = vs.form_factor_vesicle_sq(q_arr, r_m, db_nm * 1e-9)

        # MLV
        r_si_m = vs.rayleigh_ratio(theta_rad, radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "mlv", n_layers=n_layers_selected)
        p_q_m = vs.form_factor_mlv_sq(q_arr, r_m, db_nm * 1e-9, dw_nm * 1e-9, n_layers=n_layers_selected)
        mlv_tag = f"MLV ({res_mlv['n_layers']} layers)"

        # Sphere
        r_si_s = vs.rayleigh_ratio(theta_rad, radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "sphere")
        p_q_s = vs.form_factor_sphere_sq(q_arr, r_m)

        plot_fn = ax_ang1.semilogy if log_scale_ang else ax_ang1.plot
        plot_fn2 = ax_ang2.semilogy if log_scale_ang else ax_ang2.plot

        plot_fn(theta_deg, r_si_v, "b-", lw=2.0, label="Unilamellar Vesicle")
        plot_fn(theta_deg, r_si_m, "g-", lw=2.0, label=mlv_tag)
        plot_fn(theta_deg, r_si_s, "r-", lw=2.0, label="Solid Sphere")

        plot_fn2(theta_deg, p_q_v, "b-", lw=2.0, label="Unilamellar Vesicle")
        plot_fn2(theta_deg, p_q_m, "g-", lw=2.0, label=mlv_tag)
        plot_fn2(theta_deg, p_q_s, "r-", lw=2.0, label="Solid Sphere")

    else:
        # Plot single morphology across selected radii
        if morph_display == "Multilamellar Liposome (MLV)":
            m_code = "mlv"
        elif morph_display == "Unilamellar Vesicle (ULV)":
            m_code = "vesicle"
        else:
            m_code = "sphere"

        for r_sel in selected_radii:
            r_m = r_sel * 1e-9
            q_arr = (4.0 * np.pi * nm_val / (lambda_nm * 1e-9)) * np.sin(theta_rad / 2.0)

            r_si = vs.rayleigh_ratio(
                theta_rad, r_sel, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, m_code, n_layers=n_layers_selected
            )
            ff_f = vs.get_form_factor_func(m_code, r_m, db_nm * 1e-9, dw_nm * 1e-9, n_layers=n_layers_selected)
            p_q = ff_f(q_arr)

            lbl = rf"$a = {r_sel}$ nm"
            if m_code == "mlv":
                eff_l = vs.get_effective_mlv_layers(r_m, db_nm * 1e-9, dw_nm * 1e-9, n_layers_selected)
                lbl += f" ({eff_l} layers)"

            if log_scale_ang:
                ax_ang1.semilogy(theta_deg, r_si, lw=2.0, label=lbl)
                ax_ang2.semilogy(theta_deg, p_q, lw=2.0, label=lbl)
            else:
                ax_ang1.plot(theta_deg, r_si, lw=2.0, label=lbl)
                ax_ang2.plot(theta_deg, p_q, lw=2.0, label=lbl)

    if not log_scale_ang:
        ax_ang1.ticklabel_format(style="sci", axis="y", scilimits=(-2, 3), useMathText=True)
    ax_ang1.set_xlabel(r"Scattering Angle $\theta$ (degrees)", fontsize=11)
    ax_ang1.set_ylabel(r"Specific Rayleigh Ratio $R^{**}(\theta)$ ($\mathrm{m}^{-1}$)", fontsize=11)
    ax_ang1.set_title(r"Angular Scattering Intensity $R^{**}(\theta)$ ($\mathrm{m}^{-1}$)", fontsize=12, fontweight="bold")
    ax_ang1.grid(True, which="both", ls=":", alpha=0.5)
    ax_ang1.legend(fontsize=9)

    ax_ang2.set_xlabel(r"Scattering Angle $\theta$ (degrees)", fontsize=11)
    ax_ang2.set_ylabel(r"Form Factor $P(\theta)$", fontsize=11)
    ax_ang2.set_title(r"Form Factor $P(\theta)$", fontsize=12, fontweight="bold")
    ax_ang2.grid(True, which="both", ls=":", alpha=0.5)
    ax_ang2.legend(fontsize=9)

    plt.tight_layout()
    st.pyplot(fig_ang)

# -------------------------------------------------------------
# TAB 4: Spectroturbidimetry & Size Inversion
# -------------------------------------------------------------
with tab4:
    st.subheader("Spectroturbidimetry & Size Estimation")
    st.markdown(
        "Simulate the turbidity spectrum $\\tau^{**}(\\lambda)$ across the UV-visible range (350–800 nm), "
        "calculate the apparent wavelength exponent $\\beta = -\\frac{d \\ln \\tau}{d \\ln \\lambda}$, "
        "or **invert experimental data** to determine vesicle size."
    )

    col_st1, col_st2 = st.columns([1.2, 1.0])

    with col_st1:
        st.markdown("##### 1. Forward Spectrum Simulation")
        spec_morph = st.selectbox(
            "Particle Morphology for Spectrum",
            ["vesicle", "mlv", "sphere"],
            index=1 if n_layers_selected is not None else 0,
            help="Select particle morphology to model across the wavelength range.",
        )
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            wave_min = st.slider("Min Wavelength (nm)", 300, 500, 350, 10)
        with col_w2:
            wave_max = st.slider("Max Wavelength (nm)", 600, 1000, 800, 10)
        wave_grid = np.linspace(wave_min, wave_max, 25)

        lam_arr, tau_spec, fitted_beta = vs.spectroturbidimetry_sweep(
            wave_grid,
            radius_nm,
            db_nm,
            dw_nm,
            nb,
            rho_val,
            spec_morph,
            use_dispersion,
            n_layers=n_layers_selected,
            n_m_const=nm_val,
        )

        fig_spec, ax_spec = plt.subplots(figsize=(6, 4))
        curve_desc = f"{spec_morph.upper()}"
        if spec_morph == "mlv":
            curve_desc += f" ({res_mlv['n_layers']} layers)"
        ax_spec.plot(lam_arr, tau_spec, "b.-", lw=2, markersize=8, label=rf"{curve_desc} RDG $\tau^{{**}}(\lambda)$")
        ax_spec.ticklabel_format(style="sci", axis="y", scilimits=(-2, 3), useMathText=True)
        ax_spec.set_xlabel(r"Wavelength $\lambda$ (nm)", fontsize=10)
        ax_spec.set_ylabel(r"Specific Turbidity $\tau^{**}$ ($\mathrm{m}^{-1}$)", fontsize=10)
        ax_spec.set_title(rf"Spectroturbidimetry ($a = {radius_nm:.0f}$ nm) | Fitted $\beta = {fitted_beta:.2f}$", fontsize=11)
        ax_spec.grid(True, ls=":", alpha=0.5)
        ax_spec.legend()
        plt.tight_layout()
        st.pyplot(fig_spec)
        st.metric("Apparent Wavelength Exponent $\\beta$", f"{fitted_beta:.2f}", help="Fitted from τ** ∝ λ^(-β)")

    with col_st2:
        st.markdown("##### 2. Experimental Data Inversion Tool")
        st.markdown(
            "Enter your experimental specific turbidity $\\tau^{**}$ (in $\\text{m}^{-1}$, SI) measured at a specific wavelength, "
            "and the solver will find the corresponding vesicle or liposome radius $a$."
        )

        inv_morph = st.selectbox("Particle Morphology for Inversion", ["vesicle", "mlv"], index=0)
        inv_n_layers = None
        if inv_morph == "mlv":
            inv_layers_input = st.number_input(
                "Known MLV Layers $N_L$ (0 = Auto/Full concentric)",
                min_value=0,
                max_value=100,
                value=(n_layers_selected or 0),
                step=1,
                help="Set to 0 to invert assuming full concentric liposome, or enter fixed layer count.",
            )
            inv_n_layers = int(inv_layers_input) if inv_layers_input > 0 else None

        default_exp_tau = float(res_mlv["tau_star_star"] if inv_morph == "mlv" else res_vesicle["tau_star_star"])
        exp_tau = st.number_input(
            "Measured Specific Turbidity $\\tau^{**}$ ($\\text{m}^{-1}$)",
            min_value=1.0,
            max_value=1e8,
            value=default_exp_tau,
            step=100.0,
            format="%.2e",
        )
        inv_lambda = st.number_input("Measurement Wavelength $\\lambda$ (nm)", min_value=300.0, max_value=1000.0, value=lambda_nm)

        if st.button("🔍 Invert & Estimate Particle Radius", type="primary"):
            with st.spinner("Solving inverse scattering equation..."):
                inv_nm = vs.water_refractive_index(inv_lambda) if use_dispersion else nm_val
                est_a = vs.estimate_radius_from_tau(
                    exp_tau, db_nm, dw_nm, inv_lambda, nb, rho_val, inv_morph, n_layers=inv_n_layers, n_m=inv_nm
                )
                if est_a is not None:
                    st.success(f"**Estimated Particle Radius $a = {est_a:.1f}$ nm** (Diameter $= {est_a*2:.1f}$ nm)")
                    chk = vs.specific_turbidity(
                        est_a, db_nm, dw_nm, inv_lambda, n_m=inv_nm, n_b=nb, rho_kg_m3=rho_val, morphology=inv_morph, n_layers=inv_n_layers
                    )
                    layers_note = f" with {chk['n_layers']} layers" if inv_morph == "mlv" else ""
                    st.caption(
                        f"Verification: Calculated $\\tau^{{**}}$ at $a = {est_a:.1f}$ nm{layers_note} is "
                        f"${fmt_sci_latex(chk['tau_star_star'], 2)}\\text{{ m}}^{{-1}}$"
                    )
                else:
                    st.error("No valid radius found within 5–2000 nm matching this specific turbidity value.")

# -------------------------------------------------------------
# TAB 5: Theory & Paper Summary
# -------------------------------------------------------------
with tab5:
    st.subheader("Theoretical Framework (Hsieh, Corti, & Franses 2020)")
    st.markdown(
        r"""
        ### 1. Structural Models
        - **Unilamellar Vesicle (ULV):** Spherical shell with outer radius $a$, bilayer thickness $d_b$, and inner radius $r_i = a - d_b$.
          Surfactant volume:
          $$V_{s} = \frac{4\pi}{3} [a^3 - (a - d_b)^3] \approx 4\pi a^2 d_b \quad (\text{for } d_b \ll a)$$
          Volume fraction:
          $$\phi_b = 1 - \left(1 - \frac{d_b}{a}\right)^3 \approx \frac{3 d_b}{a}$$

        - **Multilamellar Liposome (MLV):** Concentric bilayers of thickness $d_b$ separated by aqueous layers of thickness $d_w$ (repeat distance $D = d_b + d_w$).
          For a particle with $N_L$ concentric bilayers, the $k$-th bilayer ($k = 0, 1, \dots, N_L - 1$) has:
          $$r_{o,k} = a - k D, \quad r_{i,k} = \max(0, r_{o,k} - d_b)$$
          Total surfactant lipid volume:
          $$V_{\text{lipid}} = \frac{4\pi}{3} \sum_{k=0}^{N_L - 1} \left( r_{o,k}^3 - r_{i,k}^3 \right)$$
          - **Oligolamellar / User-Specified $N_L$:** When $N_L$ is specified, only $N_L$ concentric bilayers are populated, leaving an aqueous interior core.
          - **Special Case $N_L = 1$:** The MLV formulation reduces **identically** to the unilamellar vesicle (ULV).
          - **Full Concentric MLV:** With innermost aqueous core radius $d_w$, full concentric liposomes occur at discrete outer radii $a(N_L) = N_L (d_b + d_w) = N_L D$ for $N_L = 1, 2, 3, \dots$, and for $a \gg D$:
            $$\phi_b \approx \frac{d_b}{d_b + d_w}$$

        ---

        ### 2. Rayleigh Scattering Regime ($2\pi a / \lambda \ll 1$)
        In the Rayleigh limit without intraparticle interference ($P(q) = 1$):
        $$\tau^{**}_{\text{Rayleigh}} = \frac{\tau}{w} = \frac{24\pi^3 n_m^4}{\lambda_0^4} \left(\frac{\rho_m}{\rho_b}\right) M_s^2 V_{\text{lipid}} \quad [\text{m}^{-1}]$$
        where $M_s = \frac{m^2-1}{m^2+2}$ (with $m = n_b / n_m$, e.g. $m = 1.1$ for $n_b = 1.466$ and $n_m = 1.333$) and $w = C/\rho_m$ is the dimensionless surfactant weight fraction ($\rho_m / \rho_b \approx 1$ for dilute aqueous dispersions of lipids with $\rho_m \approx \rho_b = 1000\text{ kg/m}^3$).

        - **Solid Sphere:** $V_{\text{lipid}} \propto a^3 \implies \tau^{**} \propto a^3$
        - **Unilamellar Vesicle:** $V_{\text{lipid}} \approx 4\pi a^2 d_b \implies \tau^{**} \propto a^2 d_b$
        - **Full Multilamellar Liposome:** $V_{\text{lipid}} \approx \frac{4\pi}{3} a^3 \frac{d_b}{d_b + d_w} \implies \tau^{**} \propto a^3 \frac{d_b}{d_b + d_w}$

        ---

        ### 3. Rayleigh-Debye-Gans (RDG) Scattering Regime
        For optically soft particles ($|m-1| \ll 1$), intraparticle interference is captured by the form factor $P(q)$:
        $$\tau^{**} = \frac{\tau}{w} = \frac{9\pi^2 n_m^4}{\lambda_0^4} \left(\frac{\rho_m}{\rho_b}\right) M_s^2 V_{\text{lipid}} \cdot \pi \int_0^\pi (1 + \cos^2\theta) P(q(\theta)) \sin\theta \, d\theta \quad [\text{m}^{-1}]$$
        and the differential Specific Rayleigh Ratio:
        $$R^{**}(\theta) = \frac{R(\theta)}{w} = \frac{9\pi^2 n_m^4}{\lambda_0^4} \left(\frac{\rho_m}{\rho_b}\right) M_s^2 V_{\text{lipid}} \cdot \frac{1 + \cos^2\theta}{2} P(q(\theta)) \quad [\text{m}^{-1}]$$
        where the scattering vector is $q = \frac{4\pi n_m}{\lambda_0} \sin(\theta/2)$. Notice that $\tau^{**} = 2\pi \int_0^\pi R^{**}(\theta) \sin\theta \, d\theta$, giving both quantities the identical SI unit $\text{m}^{-1}$.

        - **Vesicle Form Factor:**
          $$F(q) = \frac{a^3 \Phi(q a) - r_i^3 \Phi(q r_i)}{a^3 - r_i^3}, \quad P(q) = [F(q)]^2$$
          where $\Phi(u) = \frac{3}{u^3}(\sin u - u\cos u)$.

        - **Multilamellar Liposome Form Factor (General $N_L$):**
          $$F_{\text{MLV}}(q) = \frac{\sum_{k=0}^{N_L - 1} \left[ r_{o,k}^3 \Phi(q r_{o,k}) - r_{i,k}^3 \Phi(q r_{i,k}) \right]}{\sum_{k=0}^{N_L - 1} \left( r_{o,k}^3 - r_{i,k}^3 \right)}, \quad P_{\text{MLV}}(q) = [F_{\text{MLV}}(q)]^2$$

        ---

        ### 4. Wavelength Exponent (Spectroturbidimetry)
        From $\tau^{**} \propto \lambda_0^{-n}$, differentiating the RDG turbidity integral analytically (via the Leibniz integral rule with $q_{\max} = \frac{4\pi n_m}{\lambda_0}$) yields the exact expression:
        $$n = - \frac{d \ln \tau^{**}}{d \ln \lambda_0} = \frac{8\pi P(\theta = \pi) + \pi \int_0^\pi P(q(\theta)) \left[4 - 2(1 - \cos\theta)^2\right] \sin\theta \, d\theta}{\pi \int_0^\pi P(q(\theta)) (1 + \cos^2\theta) \sin\theta \, d\theta}$$
        For Rayleigh scattering ($P \equiv 1$), $n = 4.0$ identically. In RDG scattering of vesicles and liposomes, $n$ decreases toward $\sim 2.0$ as radius $a$ increases, with thin-shell backscattering oscillations driven directly by $P(\theta = \pi)$, enabling particle size determination from UV-Vis spectrophotometer data.

        ---

        ### 5. Standard SI Units
        All scattering quantities are formulated and evaluated in consistent SI units:
        - **Specific Turbidity:** $\tau^{**} = \tau / w$ in **$\text{m}^{-1}$** (normalized by dimensionless weight fraction $w$)
        - **Specific Rayleigh Ratio:** $R^{**}(\theta) = R(\theta) / w$ in **$\text{m}^{-1}$**
        - **Density:** $\rho$ in **$\text{kg/m}^3$** (e.g. $1000\text{ kg/m}^3$)
        - **Particle & Bilayer Volume:** $V_{\text{lipid}}$ in **$\text{m}^3$**
        - **Scattering Vector:** $q$ in **$\text{m}^{-1}$**
        """
    )
