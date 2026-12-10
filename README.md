# Vesicle & Liposome Light Scattering and Spectroturbidimetry Calculator

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jcis.2020.05.085-blue.svg)](https://doi.org/10.1016/j.jcis.2020.05.085)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-green.svg)](https://streamlit.io/)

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
git clone <your-repo-url>
cd <repo-folder>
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

## 🌐 Public Deployment (Share with Readers & Collaborators)

You can deploy this web application online for free so anyone can use it directly from a web browser without installing Python:

### Method 1: Streamlit Community Cloud (Recommended — Free & Instant)
1. Push this folder to a GitHub repository (e.g. `github.com/<username>/vesicle-scattering-calculator`).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **"New app"**, select your repository, branch (`main`), and set the main file path to `app.py`.
4. Click **"Deploy!"**.
5. Streamlit will generate a permanent public URL (e.g. `https://vesicle-scattering.streamlit.app`) that you can share in papers, presentations, and on research websites.

### Method 2: Hugging Face Spaces (Free)
1. Create a free account at [huggingface.co](https://huggingface.co/).
2. Click **New Space** -> Choose **Streamlit** as the Space SDK.
3. Push `app.py`, `vesicle_scattering.py`, and `requirements.txt` to the Space repository.
4. Your app is instantly live with a public URL.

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
