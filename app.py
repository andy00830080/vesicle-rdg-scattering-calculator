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
    default_db = 3.4
    default_dw = 3.0
    default_nb = 1.460
    default_rho = 1.00
elif preset == "POPC / DPPC (Phospholipids)":
    default_db = 4.0
    default_dw = 2.5
    default_nb = 1.470
    default_rho = 1.02
else:
    default_db = 3.4
    default_dw = 3.0
    default_nb = 1.460
    default_rho = 1.00

col_sb1, col_sb2 = st.sidebar.columns(2)
with col_sb1:
    radius_nm = st.number_input("Radius a (nm)", min_value=5.0, max_value=2000.0, value=50.0, step=5.0)
with col_sb2:
    lambda_nm = st.number_input("Wavelength λ (nm)", min_value=300.0, max_value=1100.0, value=500.0, step=10.0)

col_sb3, col_sb4 = st.sidebar.columns(2)
with col_sb3:
    db_nm = st.number_input("Bilayer db (nm)", min_value=0.5, max_value=20.0, value=default_db, step=0.1)
with col_sb4:
    dw_nm = st.number_input("Water dw (nm)", min_value=0.5, max_value=20.0, value=default_dw, step=0.1)

col_sb5, col_sb6 = st.sidebar.columns(2)
with col_sb5:
    nb = st.number_input("Lipid index nb", min_value=1.30, max_value=1.80, value=default_nb, step=0.005, format="%.3f")
with col_sb6:
    rho_val = st.number_input("Density ρ (g/cm³)", min_value=0.5, max_value=2.0, value=default_rho, step=0.01)

use_dispersion = st.sidebar.checkbox("Apply Water Cauchy Dispersion n_m(λ)", value=True)
if use_dispersion:
    nm_val = vs.water_refractive_index(lambda_nm)
    st.sidebar.caption(f"Calculated Water index: n_m = {nm_val:.4f}")
else:
    nm_val = st.sidebar.number_input("Medium index n_m", min_value=1.0, max_value=2.0, value=1.333, step=0.001)

# Main Application Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Single Calculation & Comparison",
    "📈 Size Scaling (τ* vs Radius a)",
    "📐 Angular Scattering R(θ) & P(θ)",
    "🌈 Spectroturbidimetry & Size Inversion",
    "📖 Theory & Equations",
])

# -------------------------------------------------------------
# TAB 1: Single Calculation & Comparison
# -------------------------------------------------------------
with tab1:
    st.subheader(f"Particle Analysis at Radius a = {radius_nm:.1f} nm, λ = {lambda_nm:.0f} nm")

    # Compute values for all 3 morphologies
    res_vesicle = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
    res_mlv = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "mlv")
    res_sphere = vs.specific_turbidity(radius_nm, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "sphere")

    n_vesicle = vs.compute_scaling_exponent_n(radius_nm, db_nm, dw_nm, lambda_nm, "vesicle")
    n_mlv = vs.compute_scaling_exponent_n(radius_nm, db_nm, dw_nm, lambda_nm, "mlv")
    n_sphere = vs.compute_scaling_exponent_n(radius_nm, db_nm, dw_nm, lambda_nm, "sphere")

    # KPI Metrics for Vesicle
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Vesicle RDG τ*", f"{res_vesicle['tau_star_cgs']:.2e} cm²/g", help="Specific Turbidity under Rayleigh-Debye-Gans theory")
    with m2:
        st.metric("Vesicle Rayleigh τ*", f"{res_vesicle['tau_star_rayleigh_cgs']:.2e} cm²/g", help="Rayleigh scattering limit (small particles)")
    with m3:
        st.metric("RDG / Rayleigh Ratio", f"{res_vesicle['rdg_to_rayleigh_ratio']:.3f}", help="Turbidity reduction factor due to intraparticle interference")
    with m4:
        st.metric("Scaling Exponent n", f"{n_vesicle:.2f}", help="Local slope d(ln τ*)/d(ln a); transitions from 2.0 down to ~0.4")
    with m5:
        st.metric("Bilayer Vol Fraction", f"{res_vesicle['lipid_volume_fraction']*100:.1f} %", help="Fraction of vesicle envelope occupied by surfactant bilayer")

    st.write("---")

    # Comparison Table
    st.markdown("#### Comparison Across Particle Morphologies")
    comp_data = {
        "Morphology": [
            "Unilamellar Vesicle (ULV)",
            "Multilamellar Liposome (MLV)",
            "Solid Homogeneous Sphere (Ref)",
        ],
        "Bilayer Vol Fraction (ϕ)": [
            f"{res_vesicle['lipid_volume_fraction']:.3f}",
            f"{res_mlv['lipid_volume_fraction']:.3f}",
            "1.000",
        ],
        "Lipid Volume / particle (nm³)": [
            f"{res_vesicle['v_lipid_nm3']:.2e}",
            f"{res_mlv['v_lipid_nm3']:.2e}",
            f"{res_sphere['v_lipid_nm3']:.2e}",
        ],
        "RDG Specific Turbidity τ* (cm²/g)": [
            f"{res_vesicle['tau_star_cgs']:.3e}",
            f"{res_mlv['tau_star_cgs']:.3e}",
            f"{res_sphere['tau_star_cgs']:.3e}",
        ],
        "Rayleigh Limit τ* (cm²/g)": [
            f"{res_vesicle['tau_star_rayleigh_cgs']:.3e}",
            f"{res_mlv['tau_star_rayleigh_cgs']:.3e}",
            f"{res_sphere['tau_star_rayleigh_cgs']:.3e}",
        ],
        "RDG / Rayleigh Ratio": [
            f"{res_vesicle['rdg_to_rayleigh_ratio']:.4f}",
            f"{res_mlv['rdg_to_rayleigh_ratio']:.4f}",
            f"{res_sphere['rdg_to_rayleigh_ratio']:.4f}",
        ],
        "Local Radius Scaling (n)": [
            f"{n_vesicle:.2f}",
            f"{n_mlv:.2f}",
            f"{n_sphere:.2f}",
        ],
    }
    df_comp = pd.DataFrame(comp_data)
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    # Contextual insight
    st.info(
        f"💡 **Key Paper Insight (Hsieh et al. 2020):** Because the surfactant bilayer volume fraction "
        f"for vesicles is **{res_vesicle['lipid_volume_fraction']*100:.1f}%** (significantly less than 1), "
        f"vesicles scatter far less light per unit surfactant mass than solid spheres of the same radius "
        f"(by a factor of ~{res_sphere['tau_star_cgs']/res_vesicle['tau_star_cgs']:.1f}× at this radius). "
        f"In the Rayleigh regime, vesicle turbidity scales as **a² · d_b** rather than **a³**."
    )

# -------------------------------------------------------------
# TAB 2: Size Scaling (tau* vs Radius a)
# -------------------------------------------------------------
with tab2:
    st.subheader("Specific Turbidity vs Particle Radius (Scaling Curves)")
    st.markdown(
        "Reproduces the core theoretical scaling curves from Hsieh et al. (2020) over particle radii from **10 nm to 1000 nm**."
    )

    col_t2_ctrl1, col_t2_ctrl2 = st.columns(2)
    with col_t2_ctrl1:
        show_rayleigh = st.checkbox("Show Rayleigh Limits (dashed curves)", value=True)
    with col_t2_ctrl2:
        num_points = st.slider("Resolution (number of radii)", min_value=20, max_value=80, value=35, step=5)

    with st.spinner("Calculating scaling curves..."):
        a_grid = np.logspace(np.log10(10.0), np.log10(1000.0), num_points)
        tau_ves_rdg = []
        tau_ves_ray = []
        tau_mlv_rdg = []
        tau_mlv_ray = []
        tau_sph_rdg = []
        tau_sph_ray = []
        n_ves_list = []
        n_mlv_list = []
        n_sph_list = []

        for a_val in a_grid:
            rv = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
            rm = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "mlv")
            rs = vs.specific_turbidity(a_val, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "sphere")

            tau_ves_rdg.append(rv["tau_star_cgs"])
            tau_ves_ray.append(rv["tau_star_rayleigh_cgs"])
            tau_mlv_rdg.append(rm["tau_star_cgs"])
            tau_mlv_ray.append(rm["tau_star_rayleigh_cgs"])
            tau_sph_rdg.append(rs["tau_star_cgs"])
            tau_sph_ray.append(rs["tau_star_rayleigh_cgs"])

            n_ves_list.append(vs.compute_scaling_exponent_n(a_val, db_nm, dw_nm, lambda_nm, "vesicle"))
            n_mlv_list.append(vs.compute_scaling_exponent_n(a_val, db_nm, dw_nm, lambda_nm, "mlv"))
            n_sph_list.append(vs.compute_scaling_exponent_n(a_val, db_nm, dw_nm, lambda_nm, "sphere"))

    # Plot 1: Turbidity vs Radius
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.loglog(a_grid, tau_ves_rdg, "b-", lw=2.2, label="Unilamellar Vesicle (RDG)")
    ax1.loglog(a_grid, tau_mlv_rdg, "g-", lw=2.2, label="Multilamellar Liposome (RDG)")
    ax1.loglog(a_grid, tau_sph_rdg, "r-", lw=2.2, label="Solid Sphere (RDG)")

    if show_rayleigh:
        ax1.loglog(a_grid, tau_ves_ray, "b--", alpha=0.6, label="Vesicle (Rayleigh, a²)")
        ax1.loglog(a_grid, tau_mlv_ray, "g--", alpha=0.6, label="MLV (Rayleigh, a³)")
        ax1.loglog(a_grid, tau_sph_ray, "r--", alpha=0.6, label="Sphere (Rayleigh, a³)")

    ax1.set_xlabel("Particle Radius a (nm)", fontsize=11)
    ax1.set_ylabel("Specific Turbidity τ* (cm²/g)", fontsize=11)
    ax1.set_title("Specific Turbidity vs Radius", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper left")

    # Plot 2: Scaling exponent n vs Radius
    ax2.semilogx(a_grid, n_ves_list, "b-", lw=2.2, label="Vesicle (2.0 → ~0.4)")
    ax2.semilogx(a_grid, n_mlv_list, "g-", lw=2.2, label="MLV (2.0 → ~1.1)")
    ax2.semilogx(a_grid, n_sph_list, "r-", lw=2.2, label="Sphere (3.0 → ~1.0)")
    ax2.axhline(2.0, color="gray", linestyle=":", alpha=0.5)
    ax2.axhline(0.4, color="blue", linestyle=":", alpha=0.3)
    ax2.set_xlabel("Particle Radius a (nm)", fontsize=11)
    ax2.set_ylabel("Scaling Exponent n = d(ln τ*)/d(ln a)", fontsize=11)
    ax2.set_title("Local Scaling Exponent n vs Radius", fontsize=12, fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    st.pyplot(fig)

    # Data export
    df_curves = pd.DataFrame({
        "Radius_nm": a_grid,
        "Vesicle_RDG_cm2_g": tau_ves_rdg,
        "Vesicle_Rayleigh_cm2_g": tau_ves_ray,
        "Vesicle_Exponent_n": n_ves_list,
        "MLV_RDG_cm2_g": tau_mlv_rdg,
        "MLV_Rayleigh_cm2_g": tau_mlv_ray,
        "MLV_Exponent_n": n_mlv_list,
        "Sphere_RDG_cm2_g": tau_sph_rdg,
        "Sphere_Rayleigh_cm2_g": tau_sph_ray,
        "Sphere_Exponent_n": n_sph_list,
    })
    csv_data = df_curves.to_csv(index=False)
    st.download_button(
        "📥 Download Size-Scaling Data (CSV)",
        data=csv_data,
        file_name=f"vesicle_size_scaling_lambda_{lambda_nm:.0f}nm.csv",
        mime="text/csv",
    )

# -------------------------------------------------------------
# TAB 3: Angular Scattering R(theta) & P(theta)
# -------------------------------------------------------------
with tab3:
    st.subheader("Angular Scattering Intensity & Form Factors P(θ)")
    st.markdown("Examine the differential angular scattering profile and intraparticle interference form factors.")

    c_ang1, c_ang2 = st.columns(2)
    with c_ang1:
        selected_radii = st.multiselect(
            "Compare Radii (nm)",
            options=[20, 50, 100, 200, 400],
            default=[50, 100, 200],
        )
    with c_ang2:
        log_scale_ang = st.checkbox("Logarithmic Intensity Scale", value=True)

    if len(selected_radii) == 0:
        selected_radii = [radius_nm]

    theta_deg = np.linspace(1.0, 179.0, 180)
    theta_rad = np.radians(theta_deg)

    fig_ang, (ax_ang1, ax_ang2) = plt.subplots(1, 2, figsize=(13, 5))

    for r_sel in selected_radii:
        r_cgs_v, _ = vs.rayleigh_ratio(theta_rad, r_sel, db_nm, dw_nm, lambda_nm, nm_val, nb, rho_val, "vesicle")
        r_m = r_sel * 1e-9
        q_arr = (4.0 * np.pi * nm_val / (lambda_nm * 1e-9)) * np.sin(theta_rad / 2.0)
        p_q_v = vs.form_factor_vesicle(q_arr, r_m, db_nm * 1e-9)

        if log_scale_ang:
            ax_ang1.semilogy(theta_deg, r_cgs_v, lw=2.0, label=f"a = {r_sel} nm")
            ax_ang2.semilogy(theta_deg, p_q_v, lw=2.0, label=f"a = {r_sel} nm")
        else:
            ax_ang1.plot(theta_deg, r_cgs_v, lw=2.0, label=f"a = {r_sel} nm")
            ax_ang2.plot(theta_deg, p_q_v, lw=2.0, label=f"a = {r_sel} nm")

    ax_ang1.set_xlabel("Scattering Angle θ (degrees)", fontsize=11)
    ax_ang1.set_ylabel("Specific Rayleigh Ratio R(θ)/C (cm²/g)", fontsize=11)
    ax_ang1.set_title("Angular Scattering Intensity R(θ)/C", fontsize=12, fontweight="bold")
    ax_ang1.grid(True, which="both", ls=":", alpha=0.5)
    ax_ang1.legend(fontsize=9)

    ax_ang2.set_xlabel("Scattering Angle θ (degrees)", fontsize=11)
    ax_ang2.set_ylabel("Form Factor P(θ)", fontsize=11)
    ax_ang2.set_title("Vesicle Form Factor P(θ)", fontsize=12, fontweight="bold")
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
        "Simulate the turbidity spectrum $\\tau^*(\\lambda)$ across the UV-visible range (350–800 nm), "
        "calculate the apparent wavelength exponent $\\beta = -\\frac{d \\ln \\tau}{d \\ln \\lambda}$, "
        "or **invert experimental data** to determine vesicle size."
    )

    col_st1, col_st2 = st.columns([1.2, 1.0])

    with col_st1:
        st.markdown("##### 1. Forward Spectrum Simulation")
        wave_min = st.slider("Min Wavelength (nm)", 300, 500, 350, 10)
        wave_max = st.slider("Max Wavelength (nm)", 600, 1000, 800, 10)
        wave_grid = np.linspace(wave_min, wave_max, 25)

        lam_arr, tau_spec, fitted_beta = vs.spectroturbidimetry_sweep(
            wave_grid, radius_nm, db_nm, dw_nm, nb, rho_val, "vesicle", use_dispersion
        )

        fig_spec, ax_spec = plt.subplots(figsize=(6, 4))
        ax_spec.plot(lam_arr, tau_spec, "b.-", lw=2, markersize=8, label="Vesicle RDG τ*(λ)")
        ax_spec.set_xlabel("Wavelength λ (nm)", fontsize=10)
        ax_spec.set_ylabel("Specific Turbidity τ* (cm²/g)", fontsize=10)
        ax_spec.set_title(f"Spectroturbidimetry (a = {radius_nm:.0f} nm) | Fitted β = {fitted_beta:.2f}", fontsize=11)
        ax_spec.grid(True, ls=":", alpha=0.5)
        ax_spec.legend()
        plt.tight_layout()
        st.pyplot(fig_spec)
        st.metric("Apparent Wavelength Exponent β", f"{fitted_beta:.2f}", help="Fitted from τ* ∝ λ^(-β)")

    with col_st2:
        st.markdown("##### 2. Experimental Data Inversion Tool")
        st.markdown(
            "Enter your experimental specific turbidity $\\tau^*$ measured at a specific wavelength, "
            "and the solver will find the corresponding vesicle or liposome radius $a$."
        )

        inv_morph = st.selectbox("Particle Morphology for Inversion", ["vesicle", "mlv"], index=0)
        exp_tau = st.number_input(
            "Measured Specific Turbidity τ* (cm²/g)",
            min_value=1.0,
            max_value=1e6,
            value=float(res_vesicle["tau_star_cgs"]),
            step=50.0,
            format="%.2e",
        )
        inv_lambda = st.number_input("Measurement Wavelength λ (nm)", min_value=300.0, max_value=1000.0, value=lambda_nm)

        if st.button("🔍 Invert & Estimate Particle Radius", type="primary"):
            with st.spinner("Solving inverse scattering equation..."):
                est_a = vs.estimate_radius_from_tau(
                    exp_tau, db_nm, dw_nm, inv_lambda, nb, rho_val, inv_morph
                )
                if est_a is not None:
                    st.success(f"**Estimated Particle Radius a = {est_a:.1f} nm** (Diameter = {est_a*2:.1f} nm)")
                    chk = vs.specific_turbidity(est_a, db_nm, dw_nm, inv_lambda, nb=nb, rho_g_cm3=rho_val, morphology=inv_morph)
                    st.caption(f"Verification: Calculated τ* at a = {est_a:.1f} nm is {chk['tau_star_cgs']:.2e} cm²/g")
                else:
                    st.error("No valid radius found within 5–2000 nm matching this specific turbidity value.")

# -------------------------------------------------------------
# TAB 5: Theory & Paper Summary
# -------------------------------------------------------------
with tab5:
    st.subheader("Theoretical Framework (Hsieh, Corti, & Franses 2020)")
    st.markdown(
        """
        ### 1. Structural Models
        - **Unilamellar Vesicle (ULV):** Spherical shell with outer radius $a$, bilayer thickness $d_b$, and inner radius $r_i = a - d_b$.
          Surfactant volume:
          $$V_{s} = \\frac{4\\pi}{3} [a^3 - (a - d_b)^3] \\approx 4\\pi a^2 d_b \\quad (\\text{for } d_b \\ll a)$$
          Volume fraction:
          $$\\phi_b = 1 - \\left(1 - \\frac{d_b}{a}\\right)^3 \\approx \\frac{3 d_b}{a}$$

        - **Multilamellar Liposome (MLV):** Concentric bilayers of thickness $d_b$ separated by aqueous layers of thickness $d_w$ ($D = d_b + d_w$).
          For $a \\gg D$, the surfactant volume fraction approaches:
          $$\\phi_b \\approx \\frac{d_b}{d_b + d_w}$$

        ---

        ### 2. Rayleigh Scattering Regime ($2\\pi a / \\lambda \\ll 1$)
        In the Rayleigh limit without intraparticle interference ($P(q) = 1$):
        $$\\tau^*_{Rayleigh} = \\frac{\\tau}{C} = \\frac{64\\pi^5 n_m^4}{3 \\lambda_0^4 \\rho} \\left(\\frac{m^2-1}{m^2+2}\\right)^2 V_{lipid}$$

        - **Solid Sphere:** $V_{lipid} \\propto a^3 \\implies \\tau^* \\propto a^3$
        - **Unilamellar Vesicle:** $V_{lipid} \\approx 4\\pi a^2 d_b \\implies \\tau^* \\propto a^2 d_b$
        - **Multilamellar Liposome:** $V_{lipid} \\approx \\frac{4\\pi}{3} a^3 \\frac{d_b}{d_b + d_w} \\implies \\tau^* \\propto a^3 \\frac{d_b}{d_b + d_w}$

        ---

        ### 3. Rayleigh-Debye-Gans (RDG) Scattering Regime
        For optically soft particles ($|m-1| \\ll 1$), intraparticle interference is captured by the form factor $P(q)$:
        $$\\tau^* = \\frac{8\\pi^4 n_m^4}{\\lambda_0^4 \\rho} \\left(\\frac{m^2-1}{m^2+2}\\right)^2 V_{lipid} \\cdot \\pi \\int_0^\\pi (1 + \\cos^2\\theta) P(q(\\theta)) \\sin\\theta \\, d\\theta$$
        where the scattering vector is $q = \\frac{4\\pi n_m}{\\lambda_0} \\sin(\\theta/2)$.

        - **Vesicle Form Factor:**
          $$F(q) = \\frac{a^3 \\Phi(q a) - r_i^3 \\Phi(q r_i)}{a^3 - r_i^3}, \\quad P(q) = [F(q)]^2$$
          where $\\Phi(u) = \\frac{3}{u^3}(\\sin u - u\\cos u)$.

        ---

        ### 4. Wavelength Exponent (Spectroturbidimetry)
        From $\\tau \\propto \\lambda^{-\\beta}$:
        $$\\beta = - \\frac{d \\ln \\tau}{d \\ln \\lambda}$$
        For Rayleigh scattering, $\\beta = 4.0$. In RDG scattering of vesicles and liposomes, $\\beta$ decreases as radius $a$ increases, enabling particle size determination from UV-Vis spectrophotometer data.
        """
    )
