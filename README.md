# Vesicle & Liposome Light Scattering and Spectroturbidimetry Calculator

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vesicle-rdg-scattering-calculator-j47jid9vp97ckwjdpjv5mo.streamlit.app/)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jcis.2020.05.085-blue.svg)](https://doi.org/10.1016/j.jcis.2020.05.085)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

> **🚀 Live Web App:** Launch the interactive calculator directly in your browser—no installation required:  
> **[https://vesicle-rdg-scattering-calculator-j47jid9vp97ckwjdpjv5mo.streamlit.app/](https://vesicle-rdg-scattering-calculator-j47jid9vp97ckwjdpjv5mo.streamlit.app/)**

A Python scientific calculation engine and interactive web application for modeling the light scattering intensities and spectroturbidimetry of dispersions of **unilamellar vesicles (ULVs)**, **multilamellar liposomes (MLVs)**, and **solid spheres**, based on the theoretical and experimental framework published in the *Journal of Colloid and Interface Science*.

---

## 📚 Paper Citation

> **An-Hsuan Hsieh, David S. Corti, and Elias I. Franses (2020)**  
> *"Rayleigh and Rayleigh-Debye-Gans light scattering intensities and spectroturbidimetry of dispersions of unilamellar vesicles and multilamellar liposomes"*  
> **Journal of Colloid and Interface Science**, Volume 578, 15 November 2020, Pages 471–483.  
> **DOI:** [10.1016/j.jcis.2020.05.085](https://doi.org/10.1016/j.jcis.2020.05.085)

---

## 🔬 Core Physics & Theoretical Summary

### 1. Structural Form Factors $P(q)$
- **Unilamellar Vesicle (ULV):** Spherical shell with outer radius $a$, bilayer thickness $d_b$, and inner radius $r_i = a - d_b$:
  $$F_{\text{ves}}(q) = \frac{a^3 \Phi(qa) - r_i^3 \Phi(qr_i)}{a^3 - r_i^3}, \quad P(q) = [F_{\text{ves}}(q)]^2$$
  where $\Phi(u) = \frac{3}{u^3}(\sin u - u\cos u)$ is the Rayleigh sphere scattering amplitude factor.

- **Multilamellar Liposome (MLV):** Concentric bilayers of thickness $d_b$ separated by aqueous layers of thickness $d_w$:
  $$F_{\text{MLV}}(q) = \frac{\sum_{k=1}^{N_L} \left[ r_{o,k}^3 \Phi(q r_{o,k}) - r_{i,k}^3 \Phi(q r_{i,k}) \right]}{\sum_{k=1}^{N_L} \left( r_{o,k}^3 - r_{i,k}^3 \right)}$$

### 2. Specific Turbidity $\tau^{**}$, Specific Rayleigh Ratio $R^{**}(\theta)$, and Wavelength Exponent $n$
Normalized by the dimensionless surfactant weight fraction $w = C/\rho_m$ in pure SI units ($\text{m}^{-1}$):

$$\tau^{**} = \frac{\tau}{w} = \frac{9\pi^2 n_m^4}{\lambda_0^4} \left(\frac{\rho_m}{\rho_b}\right) M_s^2 V_{\text{lipid}} \cdot \pi \int_0^\pi (1 + \cos^2\theta) P(q(\theta)) \sin\theta \, d\theta \quad [\text{m}^{-1}]$$

$$R^{**}(\theta) = \frac{R(\theta)}{w} = \frac{9\pi^2 n_m^4}{\lambda_0^4} \left(\frac{\rho_m}{\rho_b}\right) M_s^2 V_{\text{lipid}} \cdot \frac{1 + \cos^2\theta}{2} P(q(\theta)) \quad [\text{m}^{-1}]$$

where $M_s = \frac{m^2-1}{m^2+2}$ (with $m = n_b / n_m$, e.g. $m = 1.1$ for $n_b = 1.466$ and $n_m = 1.333$) and $\tau^{**} = 2\pi \int_0^\pi R^{**}(\theta) \sin\theta \, d\theta$.

- **Rayleigh Scattering Limit ($q a \ll 1$):**
  - **Solid Spheres:** $\tau^{**} \propto a^3$
  - **Unilamellar Vesicles:** $\tau^{**} \propto a^2 d_b$ (weaker radius dependence due to bilayer volume fraction $\phi_b \ll 1$)
  - **Multilamellar Liposomes:** $\tau^{**} \propto a^3 \frac{d_b}{d_b + d_w}$
- **RDG Regime ($20 \le a \le 1000\text{ nm}$):**
  - Local wavelength exponent $n = -\frac{d\ln\tau^{**}}{d\ln\lambda}$ transitions from $4.0$ in the Rayleigh limit down to $\sim 2.0$ as particle radius $a$ increases.

---

## 💻 Quick Start & Local Execution

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/andy00830080/vesicle-rdg-scattering-calculator.git
cd vesicle-rdg-scattering-calculator
pip install -r requirements.txt
```

### 2. Run the Calculation Script in Terminal
You can use the standalone script `vesicle_scattering.py` for command-line calculations:
```bash
# Calculate specific turbidity and wavelength exponent for a 50 nm vesicle
python vesicle_scattering.py --radius 50 --morphology vesicle

# Calculate for a 300 nm multilamellar liposome (auto full concentric)
python vesicle_scattering.py --radius 300 --morphology mlv --db 2.4 --dw 50.0

# Calculate for an oligolamellar / multilamellar liposome with user-specified layers (e.g. 4 layers)
python vesicle_scattering.py --radius 300 --morphology mlv --db 2.4 --dw 50.0 --n-layers 4

# Command-line options
python vesicle_scattering.py --help
```

### 3. Launch the Interactive Web Application
```bash
python -m streamlit run app.py
```
Open your web browser and navigate to:
**`http://localhost:8501`**

---

## 🌐 Live Web App & Deployment

The interactive web application is publicly deployed on Streamlit Community Cloud:
- **Live App:** [https://vesicle-rdg-scattering-calculator-j47jid9vp97ckwjdpjv5mo.streamlit.app/](https://vesicle-rdg-scattering-calculator-j47jid9vp97ckwjdpjv5mo.streamlit.app/)
- **Source Repository:** [https://github.com/andy00830080/vesicle-rdg-scattering-calculator](https://github.com/andy00830080/vesicle-rdg-scattering-calculator)

### Self-Hosting on Streamlit Community Cloud (Free)
1. Fork or push this repository (`andy00830080/vesicle-rdg-scattering-calculator`) on GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **"Create app"**, select your repository, branch (`main`), and main file path (`app.py`).
4. Click **"Deploy!"**.

---

## 📁 Repository Structure

```
├── vesicle_scattering.py   # Core scientific calculation module and CLI tool
├── app.py                  # Interactive multi-tab Streamlit web application
├── requirements.txt        # Python package dependencies
├── .streamlit/
│   └── config.toml         # Custom clean theme and server configurations
└── README.md               # Documentation and deployment guide
```

---

## 👥 Authors & Acknowledgments

- **Theory & Formulation:** An-Hsuan Hsieh, David S. Corti, and Elias I. Franses (Purdue University)
- **Publication:** *Journal of Colloid and Interface Science* (2020)
