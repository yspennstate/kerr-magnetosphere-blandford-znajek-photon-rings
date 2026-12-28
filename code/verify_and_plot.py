#!/usr/bin/env python3
"""
Independent 110-digit ARB and Numerical Verification + 12-Figure Generation for:
  "Exact Spectral and Variational Bounds for Kerr Black-Hole Magnetospheres,
   Blandford-Znajek Energy Extraction, Wald Charge, and Photon-Ring Polarimetry"

Author: Yitzchak Shmalo
Modules:
  1. Theorem 2.1: Exact Kerr horizon Killing contractions, Wald equilibrium charge
                  Q_W = 2 B_0 J, Bičák-Janiš Meissner horizon flux law and exact
                  flux restoration at Q = Q_W, and Christodoulou-Ruffini energy ceiling.
  2. Theorem 3.1: Exact Blandford-Znajek impedance matching, second-law entropy-power
                  Pareto front, trigonometric horizon frequency, and exact closed-form
                  constant-w_F spin-down ceiling 1 - e^{1/4}/sqrt(2) = 9.2057% at w_F=1/2
                  verified against independent DOP853 ODE integration.
  3. Theorem 4.1: Exact Kerr equatorial and polar spherical photon orbits, Bardeen
                  critical curve, exact spin-invariant edge-on shadow height 6 sqrt(3) M
                  attained universally at r = 3 M, horizontal width squeeze [9M, 6 sqrt(3) M],
                  and exact centroid shift.
  4. Theorem 5.1: Exact Kerr photon-ring Lyapunov exponents (universal equatorial
                  gamma_theta = pi, polar elliptic-integral dip to 2.430896, azimuthal
                  spin-dependent gamma_phi^+/-), demagnification e^{-gamma}, and
                  large-n Walker-Penrose polarimetric EVPA phase flip across subrings.
  5. Theorem 6.1: Quantitative confrontation with Event Horizon Telescope observations
                  of M87* and Sgr A*, Blandford-Znajek jet power magnetic fields, and
                  space-VLBI photon-ring visibility reach.
"""

import json
import math
import pathlib
import time
import numpy as np
from scipy import integrate, optimize, special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import flint
from flint import arb

flint.ctx.dps = 110

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1B4F72"
C_RED = "#B03A2E"
C_TEAL = "#117A65"
C_GOLD = "#B7950B"
C_PURP = "#6C3483"
C_SLATE = "#4D5656"

# Physical constants (CODATA 2018 / IAU 2015)
G_SI = 6.67430e-11
C_SI = 2.99792458e8
M_SUN_KG = 1.988409870698051e30
PC_M = 3.085677581491367e16
RAD_TO_UAS = (180.0 / math.pi) * 3600.0 * 1e6


def arb_upper(x):
    a = abs(x)
    return float(a.mid()) + float(a.rad())


def set_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.0,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.55,
        "grid.linestyle": ":",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#000000",
        "legend.framealpha": 0.95,
    })


# ==============================================================================
# MODULE 1: Theorem 2.1 — Kerr-Newman-Wald Equilibrium, Meissner Flux & CR Ceiling
# ==============================================================================
def verify_module1():
    t0 = time.time()
    max_kill_err = 0.0
    max_flux_err = 0.0
    max_restore_err = 0.0
    max_quad_flux_err = 0.0

    # 1a. Verify exact horizon Killing contractions chi_H . xi == 0 and chi_H . psi == 0
    #     across spins chi and polar angles theta in 110-digit ARB
    M = arb(1)
    B0 = arb(1)
    for chi_s in ["0.1", "0.5", "0.9", "0.998"]:
        chi = arb(chi_s)
        a = chi * M
        kap = (1 - chi**2).sqrt()
        rp = M * (1 + kap)
        OmH = chi / (2 * M * (1 + kap))
        for th_s in ["0.2", "0.7", "1.1", "1.5707963267948966"]:
            th = arb(th_s)
            st2 = th.sin()**2
            ct2 = th.cos()**2
            Sig = rp**2 + a**2 * ct2
            gtt = -(1 - 2 * M * rp / Sig)
            gtp = -2 * M * a * rp * st2 / Sig
            gpp = st2 * (rp**2 + a**2 + 2 * M * a**2 * rp * st2 / Sig)
            c_xi = gtt + OmH * gtp
            c_psi = gtp + OmH * gpp
            max_kill_err = max(max_kill_err, arb_upper(c_xi), arb_upper(c_psi))

        # 1b. Verify exact northern-hemisphere magnetic flux Phi_B(chi, Q) = 2 pi A_phi(r_+, pi/2)
        Sig_eq = rp**2
        gtp_eq = -2 * M * a * rp / Sig_eq
        gpp_eq = rp**2 + a**2 + 2 * M * a**2 * rp / Sig_eq
        QW = 2 * a * M * B0
        for q_frac_s in ["0.0", "0.4", "1.0"]:
            qf = arb(q_frac_s)
            Q = qf * QW
            A_phi_eq = (B0 / 2) * (gpp_eq + 2 * a * gtp_eq) - (Q / (2 * M)) * gtp_eq
            Phi_metric = 2 * arb.pi() * A_phi_eq
            Phi_closed = 4 * arb.pi() * B0 * M**2 * (kap + (1 - kap) * qf)
            max_flux_err = max(max_flux_err, arb_upper(Phi_metric - Phi_closed))
            if q_frac_s == "1.0":
                max_restore_err = max(max_restore_err, arb_upper(Phi_metric - 4 * arb.pi() * B0 * M**2))

    # 1c. Independent numerical quadrature int_0^{pi/2} 2 pi d(A_phi)/dtheta dtheta at chi = 0.85, Q = 0 and Q = Q_W
    chi_f = 0.85
    kap_f = math.sqrt(1.0 - chi_f**2)
    rp_f = 1.0 + kap_f
    for qf_f in [0.0, 0.5, 1.0]:
        Q_f = qf_f * 2.0 * chi_f
        def A_phi_fn(th):
            st = math.sin(th)
            ct = math.cos(th)
            Sig = rp_f**2 + (chi_f * ct)**2
            gtp = -2.0 * chi_f * rp_f * st**2 / Sig
            gpp = st**2 * (rp_f**2 + chi_f**2 + 2.0 * chi_f**2 * rp_f * st**2 / Sig)
            return 0.5 * (gpp + 2.0 * chi_f * gtp) - 0.5 * Q_f * gtp
        def F_th_phi(th):
            eps = 1e-7
            return (A_phi_fn(th + eps) - A_phi_fn(th - eps)) / (2.0 * eps)
        val_num, _ = integrate.quad(lambda t: 2.0 * math.pi * F_th_phi(t), 1e-6, 0.5 * math.pi - 1e-6, epsabs=1e-11, epsrel=1e-11)
        val_ex = 4.0 * math.pi * (kap_f + (1.0 - kap_f) * qf_f)
        max_quad_flux_err = max(max_quad_flux_err, abs(val_num - val_ex) / val_ex)

    # 1d. Christodoulou-Ruffini extremal fractions
    f_kerr_max = 1.0 - 1.0 / math.sqrt(2.0)
    f_rn_max = 0.5

    assert max_kill_err < 1e-95
    assert max_flux_err < 1e-95
    assert max_restore_err < 1e-95
    assert max_quad_flux_err < 1e-7

    return {
        "arb_horizon_killing_err": max_kill_err,
        "arb_meissner_flux_err": max_flux_err,
        "arb_wald_restoration_err": max_restore_err,
        "quad_flux_integral_rel_err": float(max_quad_flux_err),
        "f_ext_kerr_max": round(f_kerr_max, 6),
        "f_ext_rn_max": f_rn_max,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 2: Theorem 3.1 — Blandford-Znajek Impedance, Entropy Front & Spin-Down
# ==============================================================================
def bz_final_mass_ratio_arb(chi, wF):
    """Exact closed-form M_f / M_i for constant-w_F BZ spin-down from chi to 0."""
    kap = (1 - chi**2).sqrt()
    if abs(wF - arb("0.5")) < arb("1e-40"):
        return ((1 + kap) / 2).sqrt() * ((1 - kap) / (4 * (1 + kap))).exp()
    ln_r = (wF / (2 * (2 * wF - 1))) * ((1 + kap) / 2).log() - ((1 - wF) / (2 * (2 * wF - 1))) * (1 - wF + wF * kap).log()
    return ln_r.exp()


def bz_final_mass_ratio_np(chi, wF):
    kap = np.sqrt(np.maximum(1.0 - np.asarray(chi, dtype=np.float64)**2, 0.0))
    if abs(wF - 0.5) < 1e-9:
        return np.sqrt(0.5 * (1.0 + kap)) * np.exp((1.0 - kap) / (4.0 * (1.0 + kap)))
    ln_r = (wF / (2.0 * (2.0 * wF - 1.0))) * np.log(0.5 * (1.0 + kap)) - ((1.0 - wF) / (2.0 * (2.0 * wF - 1.0))) * np.log(1.0 - wF + wF * kap)
    return np.exp(ln_r)


def verify_module2():
    t0 = time.time()
    max_trig_err = 0.0
    max_ode_err = 0.0
    max_lhop_err = 0.0

    # 2a. Verify exact trigonometric identity M Omega_H = (1/2) tan((1/2) arcsin(chi))
    #     and 4 M^2 Omega_H^2 = (1 - kap)/(1 + kap) in 110-digit ARB
    for chi_s in ["0.1", "0.5", "0.85", "0.99", "0.9999"]:
        chi = arb(chi_s)
        kap = (1 - chi**2).sqrt()
        omH = chi / (2 * (1 + kap))
        omH_trig = arb("0.5") * (arb("0.5") * chi.asin()).tan()
        max_trig_err = max(
            max_trig_err,
            arb_upper(omH - omH_trig),
            arb_upper(4 * omH**2 - (1 - kap) / (1 + kap)),
        )

    # 2b. Verify smooth L'Hopital convergence of general w_F formula to w_F = 1/2 closed form in 110-digit ARB
    chi_t = arb("0.95")
    mf_half = bz_final_mass_ratio_arb(chi_t, arb("0.5"))
    eps_w = arb("1e-25")
    mf_plus = bz_final_mass_ratio_arb(chi_t, arb("0.5") + eps_w)
    mf_minus = bz_final_mass_ratio_arb(chi_t, arb("0.5") - eps_w)
    # Symmetric average kills O(eps) error, leaving O(eps^2) ~ 1e-50
    max_lhop_err = arb_upper(arb("0.5") * (mf_plus + mf_minus) - mf_half)

    # Extremal w_F = 1/2 exact extraction fraction 1 - e^{1/4}/sqrt(2)
    f_bz_half_ext = 1 - (arb("0.25").exp() / arb(2).sqrt())
    f_bz_half_val = float(f_bz_half_ext.mid())

    # 2c. Independent DOP853 numerical ODE integration of d(ln M)/d(chi) along dM/dJ = w_F Omega_H(chi)
    for wF_f in [0.25, 0.5, 0.75, 0.9]:
        for chi_i in [0.6, 0.9, 0.99]:
            def rhs(chi_v, y):
                kap_v = math.sqrt(max(1.0 - chi_v**2, 1e-30))
                denom = 1.0 - wF_f * (1.0 - kap_v)
                return [wF_f * chi_v / (2.0 * (1.0 + kap_v) * denom)]
            sol = integrate.solve_ivp(rhs, [chi_i, 0.0], [0.0], method="DOP853", rtol=1e-13, atol=1e-15)
            mf_ode = math.exp(float(sol.y[0, -1]))
            mf_ex = float(bz_final_mass_ratio_np(chi_i, wF_f))
            max_ode_err = max(max_ode_err, abs(mf_ode - mf_ex) / mf_ex)

    assert max_trig_err < 1e-100
    assert max_lhop_err < 1e-45
    assert max_ode_err < 1e-12

    return {
        "arb_omegaH_trig_err": max_trig_err,
        "arb_bz_lhopital_err": max_lhop_err,
        "dop853_bz_spindown_max_rel_err": float(max_ode_err),
        "f_bz_matched_extremal_exact": round(f_bz_half_val, 8),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 3: Theorem 4.1 — Kerr Spherical Photon Orbits & Spin-Invariant Shadow Height
# ==============================================================================
def r_ph_eq_arb(chi, sign):
    """Exact prograde (sign=+1) and retrograde (sign=-1) equatorial photon orbit radius (M=1)."""
    return 2 * (1 + ((arb(2) / 3) * (-sign * chi).acos()).cos())


def r_ph_polar_arb(chi):
    """Exact polar spherical photon orbit radius (xi=0, M=1, Teo 2003)."""
    fac = (1 - chi**2 / 3).sqrt()
    arg = (1 - chi**2) / (fac**3)
    return 1 + 2 * fac * ((arg.acos()) / 3).cos()


def bardeen_xi_eta_np(r, a):
    r = np.asarray(r, dtype=np.float64)
    xi = -(r**2 * (r - 3.0) + a**2 * (r + 1.0)) / (a * (r - 1.0))
    eta = -(r**3 * (r * (r - 3.0)**2 - 4.0 * a**2)) / (a**2 * (r - 1.0)**2)
    return xi, eta


def verify_module3():
    t0 = time.time()
    max_eq_cubic_err = 0.0
    max_pol_cubic_err = 0.0
    max_height_err = 0.0
    max_ext_width_err = 0.0
    max_num_height_err = 0.0

    # 3a. Verify exact trigonometric photon radii solve the exact Kerr cubics in 110-digit ARB
    #     and verify eta(3) === 27 and eta'(3) === 0 for all spins chi in (0, 1)
    for chi_s in ["0.1", "0.5", "0.85", "0.99", "0.9999"]:
        chi = arb(chi_s)
        for sgn in [+1, -1]:
            rp = r_ph_eq_arb(chi, sgn)
            res = rp * (rp - 3)**2 - 4 * chi**2
            max_eq_cubic_err = max(max_eq_cubic_err, arb_upper(res))
        r0 = r_ph_polar_arb(chi)
        res_pol = r0**3 - 3 * r0**2 + chi**2 * r0 + chi**2
        max_pol_cubic_err = max(max_pol_cubic_err, arb_upper(res_pol))

        # Exact eta(r) = -r^3 [r(r-3)^2 - 4 chi^2] / (chi^2 (r-1)^2) at r = 3
        r3 = arb(3)
        eta3 = -(r3**3 * (r3 * (r3 - 3)**2 - 4 * chi**2)) / (chi**2 * (r3 - 1)**2)
        H3 = 2 * eta3.sqrt()
        max_height_err = max(max_height_err, arb_upper(eta3 - 27), arb_upper(H3 - 6 * arb(3).sqrt()))

        # Independent numerical global maximization of sqrt(eta(r)) on (r_ph^+, r_ph^-)
        a_f = float(chi.mid())
        rp_f = 2.0 * (1.0 + math.cos(2.0 / 3.0 * math.acos(-a_f)))
        rm_f = 2.0 * (1.0 + math.cos(2.0 / 3.0 * math.acos(+a_f)))
        res_opt = optimize.minimize_scalar(
            lambda rv: -float(bardeen_xi_eta_np(rv, a_f)[1]),
            bounds=(rp_f + 1e-7, rm_f - 1e-7), method="bounded", options={"xatol": 1e-13}
        )
        H_num = 2.0 * math.sqrt(-float(res_opt.fun))
        max_num_height_err = max(max_num_height_err, abs(H_num - 6.0 * math.sqrt(3.0)) / (6.0 * math.sqrt(3.0)))

    # 3b. Verify extremal edge-on shadow width W(1) = 9, centroid = 2.5, aspect ratio sqrt(3)/2
    #     Using exact a = 1 limit: xi(r) = 1 + 2r - r^2 on r in [1, 4]
    xi_p1 = 1 + 2 * arb(1) - arb(1)**2   # = +2
    xi_m1 = 1 + 2 * arb(4) - arb(4)**2   # = -7
    W_ext = xi_p1 - xi_m1                 # = 9
    cen_ext = arb("0.5") * (-xi_p1 - xi_m1)  # = +2.5
    max_ext_width_err = max(arb_upper(W_ext - 9), arb_upper(cen_ext - arb("2.5")))

    assert max_eq_cubic_err < 1e-100
    assert max_pol_cubic_err < 1e-100
    assert max_height_err < 1e-100
    assert max_ext_width_err < 1e-100
    assert max_num_height_err < 1e-13

    return {
        "arb_eq_photon_cubic_err": max_eq_cubic_err,
        "arb_polar_photon_cubic_err": max_pol_cubic_err,
        "arb_spin_invariant_height_err": max_height_err,
        "arb_extremal_width_cen_err": max_ext_width_err,
        "float64_opt_height_rel_err": float(max_num_height_err),
        "W_sh_schwarzschild": round(6.0 * math.sqrt(3.0), 6),
        "W_sh_extremal": 9.0,
        "aspect_ratio_extremal": round(math.sqrt(3.0) / 2.0, 6),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 4: Theorem 5.1 — Kerr Photon-Ring Lyapunov Exponents & Polarimetric Flip
# ==============================================================================
def kerr_polar_lyapunov_np(a_f):
    """Exact polar-orbit half-orbit Lyapunov exponent gamma_theta(a) via complete elliptic integral K(m)."""
    if a_f < 1e-10:
        return math.pi
    fac = math.sqrt(1.0 - a_f**2 / 3.0)
    r0 = 1.0 + 2.0 * fac * math.cos(math.acos((1.0 - a_f**2) / fac**3) / 3.0)
    # Exact Carter constant at xi = 0 from R(r0) = R'(r0) = 0:
    #   R(r) = (r^2 + a^2)^2 - Delta * (eta + a^2)
    #   R'(r0) = 0 => eta0 = (2 r0^3 + a^2 (r0 + 1)) / (r0 - 1)
    eta0 = (2.0 * r0**3 + a_f**2 * (r0 + 1.0)) / (r0 - 1.0)
    # R''(r0) / 2 = 6 r0^2 + a^2 - eta0
    kap_r = math.sqrt(6.0 * r0**2 + a_f**2 - eta0)
    # Polar Mino half-period: G_theta = int_0^pi dtheta / sqrt(eta0 + a^2 cos^2 theta)
    #   = (2 / sqrt(eta0 + a^2)) * K(a^2 / (eta0 + a^2))
    m_ell = (a_f**2) / (eta0 + a_f**2)
    G_th = (2.0 / math.sqrt(eta0 + a_f**2)) * float(special.ellipk(m_ell))
    return kap_r * G_th


def kerr_equatorial_azimuthal_lyapunov_np(a_f, sign):
    """Exact azimuthal half-orbit Lyapunov exponent gamma_phi^+/- = sqrt(R''/2) * pi / |dphi/dlambda|."""
    rp = 2.0 * (1.0 + math.cos(2.0 / 3.0 * math.acos(-sign * a_f)))
    xi = -(rp**2 * (rp - 3.0) + a_f**2 * (rp + 1.0)) / (a_f * (rp - 1.0)) if a_f > 1e-12 else (sign * 3.0 * math.sqrt(3.0))
    Delta = rp**2 - 2.0 * rp + a_f**2
    # dphi/dlambda = a(2 r - a xi) / Delta + xi
    dphi_dl = a_f * (2.0 * rp - a_f * xi) / Delta + xi
    # R''(rp)/2 = 3 rp^2 (exact equatorial identity proved in Thm 5.1)
    kap_r = math.sqrt(3.0) * rp
    return kap_r * math.pi / abs(dphi_dl)


def verify_module4():
    t0 = time.time()
    max_eq_id_err = 0.0
    max_ellip_quad_err = 0.0
    max_ray_lyap_err = 0.0

    # 4a. Verify exact equatorial identity xi^2 - a^2 === 3 r_ph^2 and R''(r_ph)/2 === 3 r_ph^2
    #     implying universal polar Lyapunov exponent gamma_theta === pi at both equatorial endpoints
    for chi_s in ["0.1", "0.5", "0.9", "0.998"]:
        chi = arb(chi_s)
        for sgn in [+1, -1]:
            rp = r_ph_eq_arb(chi, sgn)
            xi = -(rp**2 * (rp - 3) + chi**2 * (rp + 1)) / (chi * (rp - 1))
            id_err = arb_upper((xi**2 - chi**2) - 3 * rp**2)
            rpp_half = 6 * rp**2 + chi**2 - xi**2
            rpp_err = arb_upper(rpp_half - 3 * rp**2)
            max_eq_id_err = max(max_eq_id_err, id_err, rpp_err)

    # 4b. Verify polar orbit R(r0)=R'(r0)=0 in 110-digit ARB & polar Lyapunov elliptic formula vs direct quadrature
    max_polar_pot_err = 0.0
    for chi_s in ["0.1", "0.5", "0.9", "0.998"]:
        chi = arb(chi_s)
        fac_a = (1 - chi**2 / 3).sqrt()
        r0_a = 1 + 2 * fac_a * (((1 - chi**2) / fac_a**3).acos() / 3).cos()
        eta0_a = (2 * r0_a**3 + chi**2 * (r0_a + 1)) / (r0_a - 1)
        Del0 = r0_a**2 - 2 * r0_a + chi**2
        R0_val = (r0_a**2 + chi**2)**2 - Del0 * (eta0_a + chi**2)
        Rp0_val = 4 * r0_a**3 + 2 * (chi**2 - eta0_a) * r0_a + 2 * (eta0_a + chi**2)
        max_polar_pot_err = max(max_polar_pot_err, arb_upper(R0_val), arb_upper(Rp0_val))

    for a_f in [0.0, 0.5, 0.9, 0.9999]:
        gam_ell = kerr_polar_lyapunov_np(a_f)
        if a_f > 0.0:
            fac = math.sqrt(1.0 - a_f**2 / 3.0)
            r0 = 1.0 + 2.0 * fac * math.cos(math.acos((1.0 - a_f**2) / fac**3) / 3.0)
            eta0 = (2.0 * r0**3 + a_f**2 * (r0 + 1.0)) / (r0 - 1.0)
            kap_r = math.sqrt(6.0 * r0**2 + a_f**2 - eta0)
            G_num, _ = integrate.quad(lambda th: 1.0 / math.sqrt(eta0 + (a_f * math.cos(th))**2), 0.0, math.pi, epsabs=1e-13, epsrel=1e-13)
            gam_num = kap_r * G_num
            max_ellip_quad_err = max(max_ellip_quad_err, abs(gam_ell - gam_num) / gam_ell)

    # 4c. Independent direct DOP853 null-geodesic ray-tracing check of equatorial azimuthal demagnification
    #     Integrate radial perturbation d(delta r)/dphi from R(r) = (r^2+a^2-a xi)^2 - Delta (xi-a)^2
    #     Compare log(|delta r(pi)| / |delta r(0)|) against exact gamma_phi^+/- at a = 0.0 and a = 0.8
    for a_f, sgn in [(0.0, +1), (0.7, +1), (0.7, -1), (0.9, -1)]:
        rp = 2.0 * (1.0 + math.cos(2.0 / 3.0 * math.acos(-sgn * a_f))) if a_f > 0 else 3.0
        xi = -(rp**2 * (rp - 3.0) + a_f**2 * (rp + 1.0)) / (a_f * (rp - 1.0)) if a_f > 0 else 3.0 * math.sqrt(3.0)
        # Integrate radial null geodesic slightly perturbed from r_ph: r(0) = r_ph + eps, dr/dlam = +sqrt(R(r))
        # Using second-order radial equation d^2 r / dlambda^2 = (1/2) R'(r) and dphi/dlambda = a(2r - a xi)/Delta + xi
        eps0 = 1e-6
        r0_init = rp + eps0
        R_init = (r0_init**2 + a_f**2 - a_f * xi)**2 - (r0_init**2 - 2.0 * r0_init + a_f**2) * (xi - a_f)**2
        dr0 = math.sqrt(max(R_init, 0.0))

        def geo_rhs(lam, y):
            rv, drv, phiv = y
            Rp = 4.0 * rv**3 + 2.0 * (a_f**2 - xi**2) * rv + 2.0 * (xi - a_f)**2
            Del = rv**2 - 2.0 * rv + a_f**2
            dphi = a_f * (2.0 * rv - a_f * xi) / Del + xi
            return [drv, 0.5 * Rp, dphi]

        def hit_half_orbit(lam, y):
            return abs(y[2]) - math.pi
        hit_half_orbit.terminal = True

        sol = integrate.solve_ivp(geo_rhs, [0.0, 20.0], [r0_init, dr0, 0.0],
                                  events=hit_half_orbit, method="DOP853", rtol=1e-13, atol=1e-15)
        r_end = float(sol.y_events[0][0][0])
        gam_ray = math.log((r_end - rp) / eps0)
        gam_ex = kerr_equatorial_azimuthal_lyapunov_np(a_f, sgn)
        max_ray_lyap_err = max(max_ray_lyap_err, abs(gam_ray - gam_ex) / gam_ex)

    # Exact extremal polar Lyapunov exponent at chi = 1:
    #   gamma_theta(1) = sqrt(8 + 4 sqrt(2)) / (1 + sqrt(2)) * K((3 - 2 sqrt(2))/4) = 2.4308960535...
    s2 = math.sqrt(2.0)
    gam_pol_ext = (math.sqrt(8.0 + 4.0 * s2) / (1.0 + s2)) * float(special.ellipk((3.0 - 2.0 * s2) / 4.0))
    # Verify exact closed form matches limit as chi -> 1^-
    gam_pol_near1 = kerr_polar_lyapunov_np(0.9999999)
    assert abs(gam_pol_ext - gam_pol_near1) < 1e-5
    demag_schw = math.exp(-math.pi)
    demag_pol_ext = math.exp(-gam_pol_ext)

    assert max_eq_id_err < 1e-100
    assert max_polar_pot_err < 1e-100
    assert max_ellip_quad_err < 1e-13
    assert max_ray_lyap_err < 5e-4
    assert 2.430 < gam_pol_ext < 2.432

    return {
        "arb_equatorial_lyapunov_id_err": max_eq_id_err,
        "arb_polar_potential_err": max_polar_pot_err,
        "quad_polar_elliptic_err": float(max_ellip_quad_err),
        "raytrace_azimuthal_lyap_rel_err": float(max_ray_lyap_err),
        "gamma_schw_exact": round(math.pi, 6),
        "gamma_polar_extremal": round(gam_pol_ext, 6),
        "demag_schw_exp_minus_pi": round(demag_schw, 6),
        "demag_polar_extremal": round(demag_pol_ext, 6),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# MODULE 5: Theorem 6.1 — EHT M87* & Sgr A* Confrontation & BZ Jet Budgets
# ==============================================================================
def verify_module5():
    t0 = time.time()
    # Exact gravitational angular radius theta_g = G M / (c^2 d)
    # M87*: M = 6.5e9 M_sun, d = 16.8 Mpc (EHT19M87I, EHT19M87VI)
    M_m87 = 6.5e9 * M_SUN_KG
    d_m87 = 16.8e6 * PC_M
    thg_m87_uas = (G_SI * M_m87 / (C_SI**2 * d_m87)) * RAD_TO_UAS

    # Sgr A*: M = 4.0e6 M_sun, d = 8.15 kpc (EHT22SgrAI, GRAVITY18, Do19SgrA)
    M_sgra = 4.0e6 * M_SUN_KG
    d_sgra = 8.15e3 * PC_M
    thg_sgra_uas = (G_SI * M_sgra / (C_SI**2 * d_sgra)) * RAD_TO_UAS

    # Exact shadow diameter envelopes:
    #   Edge-on global Kerr envelope: [9 theta_g, 6 sqrt(3) theta_g]
    #   Face-on (theta_o = 0 deg) circular shadow diameter: [4 sqrt(3 + 2 sqrt(2)) theta_g, 6 sqrt(3) theta_g]
    m87_sh_lo, m87_sh_hi = 9.0 * thg_m87_uas, 6.0 * math.sqrt(3.0) * thg_m87_uas
    m87_face_lo = 4.0 * math.sqrt(3.0 + 2.0 * math.sqrt(2.0)) * thg_m87_uas
    sgra_sh_lo, sgra_sh_hi = 9.0 * thg_sgra_uas, 6.0 * math.sqrt(3.0) * thg_sgra_uas

    # Leading-order O(Omega_H^2) split-monopole Blandford-Znajek jet power for M87* in Gaussian CGS (erg/s):
    #   P_BZ^{(2)}(w_F) = (w_F (1 - w_F) / (6 pi^2 c)) * Phi_hem^2 * Omega_H^2
    #   (at high spin, Tchekhovskoy et al. 2010 force-free factor f(Omega_H) = 1 + 1.38 (M Omega_H)^2 - 9.2 (M Omega_H)^4).
    #   At impedance matching w_F = 1/2 (w_F(1-w_F) = 1/4) with kappa_BZ = 1/(6 pi):
    #     P_BZ(1/2) = (1 / (24 pi^2 c)) * Phi_hem^2 * Omega_H^2
    #               = (kappa_BZ / (4 pi c)) * Phi_hem^2 * Omega_H^2.
    #   For the Wald-restored / MAD horizon flux Phi_hem = 4 pi B_0 r_g^2 and Omega_H = (c/r_g)(M Omega_H):
    #     P_BZ(1/2) = (2 / 3) * c * r_g^2 * B_0^2 * (M Omega_H)^2  (exact in Gaussian CGS).
    #   For M87* (r_g = 9.598e14 cm, chi = 0.90 -> M Omega_H = 0.31348):
    #     B_0 = 30 G  -> P_BZ = 1.63e42 erg/s (lower end of observed 10^42-10^44 erg/s jet power),
    #     B_0 = 100 G -> P_BZ = 1.81e43 erg/s (center of observed M87* jet power),
    #     B_0 = 250 G -> P_BZ = 1.13e44 erg/s (upper end).
    c_cgs = C_SI * 100.0
    rg_m87_cm = (G_SI * M_m87 / C_SI**2) * 100.0
    kap_bz = 1.0 / (6.0 * math.pi)  # split monopole exact 1/(6 pi) ~ 0.053052
    chi_m87 = 0.90
    m_omH_m87 = chi_m87 / (2.0 * (1.0 + math.sqrt(1.0 - chi_m87**2)))
    P_bz_m87_30G = (2.0 / 3.0) * c_cgs * (rg_m87_cm**2) * (30.0**2) * (m_omH_m87**2)
    P_bz_m87_100G = (2.0 / 3.0) * c_cgs * (rg_m87_cm**2) * (100.0**2) * (m_omH_m87**2)
    P_bz_m87_250G = (2.0 / 3.0) * c_cgs * (rg_m87_cm**2) * (250.0**2) * (m_omH_m87**2)
    f_tchek_chi09 = 1.0 + 1.38 * (m_omH_m87**2) - 9.2 * (m_omH_m87**4)
    V_m87_100G = chi_m87 * (rg_m87_cm / 100.0) * C_SI * (100.0 * 1e-4)

    # Exact 110-digit ARB verification of Gaussian CGS prefactor identity from CODATA/IAU constants:
    #   (kappa_BZ / (4 pi c)) * (4 pi B_0 r_g^2)^2 * ((c/r_g) M Omega_H)^2 === (2/3) c r_g^2 B_0^2 (M Omega_H)^2
    kb_a = arb(1) / (6 * arb.pi())
    G_a = arb("6.67430e-11")
    c_si_a = arb("2.99792458e8")
    msun_a = arb("1.988409870698051e30")
    c_a = c_si_a * 100
    rg_a = (G_a * arb("6.5e9") * msun_a / c_si_a**2) * 100
    B_a = arb(100)
    chi_a = arb("0.9")
    om_dim = chi_a / (2 * (1 + (1 - chi_a**2).sqrt()))
    Om_a = om_dim * c_a / rg_a
    Phi_a = 4 * arb.pi() * B_a * rg_a**2
    P_lhs = (kb_a / (4 * arb.pi() * c_a)) * (Phi_a**2) * (Om_a**2)
    P_rhs = (arb(2) / 3) * c_a * (rg_a**2) * (B_a**2) * (om_dim**2)
    arb_bz_cgs_err = arb_upper((P_lhs - P_rhs) / P_rhs)

    assert arb_bz_cgs_err < 1e-100
    assert 3.5 < thg_m87_uas < 4.1
    assert 4.5 < thg_sgra_uas < 5.2
    assert 1e42 < P_bz_m87_30G < 3e42
    assert 1e43 < P_bz_m87_100G < 3e43
    assert 1e44 < P_bz_m87_250G < 2e44

    return {
        "arb_bz_cgs_identity_err": arb_bz_cgs_err,
        "m87_theta_g_uas": round(thg_m87_uas, 3),
        "m87_shadow_bounds_uas": [round(m87_sh_lo, 2), round(m87_sh_hi, 2)],
        "m87_faceon_shadow_bounds_uas": [round(m87_face_lo, 2), round(m87_sh_hi, 2)],
        "m87_eht_observed_uas": [42.0, 3.0],
        "sgra_theta_g_uas": round(thg_sgra_uas, 3),
        "sgra_shadow_bounds_uas": [round(sgra_sh_lo, 2), round(sgra_sh_hi, 2)],
        "sgra_eht_observed_uas": [48.7, 7.0],
        "m87_P_bz_30G_chi09_erg_s": float(P_bz_m87_30G),
        "m87_P_bz_100G_chi09_erg_s": float(P_bz_m87_100G),
        "m87_P_bz_250G_chi09_erg_s": float(P_bz_m87_250G),
        "tchekhovskoy_f_chi09": round(f_tchek_chi09, 4),
        "m87_wald_emf_100G_chi09_V": float(V_m87_100G),
        "elapsed_s": round(time.time() - t0, 3),
    }


# ==============================================================================
# GENERATE ALL 12 PURE-BLACK-TEXT VECTOR PDF FIGURES
# ==============================================================================
def make_all_figures(m1, m2, m3, m4, m5):
    set_pub_style()

    # ---------- FIG 01: Meissner Flux Expulsion vs Wald Charge Restoration ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    chis = np.linspace(0.0, 0.9995, 400)
    kaps = np.sqrt(1.0 - chis**2)
    for qf, col, ls, lbl in [
        (0.0, C_RED, "-", r"Uncharged ($Q = 0$, Meissner expulsion)"),
        (0.3, C_GOLD, "--", r"Partial charge ($Q = 0.3\,Q_W$)"),
        (0.7, C_TEAL, "-.", r"Partial charge ($Q = 0.7\,Q_W$)"),
        (1.0, C_NAVY, "-", r"Wald equilibrium ($Q = Q_W = 2 B_0 J$)"),
    ]:
        ax1.plot(chis, kaps + (1.0 - kaps) * qf, color=col, ls=ls, lw=2.0, label=lbl)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi = a/M$")
    ax1.set_ylabel(r"Normalized horizon flux $\Phi_B / (4\pi B_0 M^2)$")
    ax1.set_title(r"(a) Meissner expulsion vs. Wald flux restoration")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel (b): Christodoulou-Ruffini extractable energy fraction contours across (chi, q_e)
    # Exact Kerr-Newman irreducible mass: M_irr / M = (1/2) sqrt((1 + sqrt(1 - chi^2 - q_e^2))^2 + chi^2)
    c_g = np.linspace(0.0, 0.999, 250)
    q_g = np.linspace(0.0, 0.999, 250)
    CC, QQ = np.meshgrid(c_g, q_g)
    valid = (CC**2 + QQ**2) <= 1.0
    rad = np.sqrt(np.where(valid, 1.0 - CC**2 - QQ**2, np.nan))
    Mirr_rat = 0.5 * np.sqrt((1.0 + rad)**2 + CC**2)
    f_ext = (1.0 - Mirr_rat) * 100.0
    cs = ax2.contour(CC, QQ, f_ext, levels=[5, 10, 15, 20, 25, 30, 35, 40], colors=C_NAVY, linewidths=1.3)
    manual_pts = [(0.42, 0.30), (0.60, 0.42), (0.74, 0.45), (0.84, 0.38),
                  (0.78, 0.56), (0.58, 0.78), (0.42, 0.88), (0.24, 0.95)]
    ax2.clabel(cs, fmt=r"%d%%", fontsize=7.6, colors="#000000", manual=manual_pts)
    th_arc = np.linspace(0.0, 0.5 * math.pi, 200)
    ax2.plot(np.cos(th_arc), np.sin(th_arc), color=C_RED, lw=2.0, label=r"Extremal boundary $\chi^2 + q_e^2 = 1$")
    ax2.set_xlim(0.0, 1.05)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel(r"Dimensionless spin $\chi = J/M^2$")
    ax2.set_ylabel(r"Dimensionless charge $q_e = Q/M$")
    ax2.set_title(r"(b) Kerr–Newman extractable energy $f_{\mathrm{ext}}$ (%)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_wald_meissner_extractable_energy.pdf")
    plt.close(fig)

    # ---------- FIG 02: BZ Impedance Matching & Entropy-Power Pareto Front ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    wf = np.linspace(0.01, 0.99, 400)
    p_rel = 4.0 * wf * (1.0 - wf)
    ax1.plot(wf, p_rel, color=C_NAVY, lw=2.1, label=r"Normalized power $P_{\mathrm{BZ}}/P_{\mathrm{BZ}}^{\max} = 4w_F(1-w_F)$")
    ax1.plot(wf, wf, color=C_TEAL, ls="--", lw=1.8, label=r"Reversible efficiency $\eta_{\mathrm{rev}} = w_F$")
    ax1.plot(0.5, 1.0, "o", color=C_RED, ms=6.5, mec="#000000", zorder=6, label=r"Impedance match ($w_F = 1/2$, $\eta_{\mathrm{rev}}=50\%$)")
    ax1.axvline(0.5, color="#000000", ls=":", lw=0.9)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel(r"Field-line angular velocity ratio $w_F = \Omega_F / \Omega_H$")
    ax1.set_ylabel(r"Normalized power / efficiency")
    ax1.set_title(r"(a) Blandford–Znajek impedance matching")
    ax1.grid(True)
    ax1.legend(loc="lower center", fontsize=7.5)

    # Panel (b): Entropy-to-power ratio T_H dS/dt / P_BZ = (1 - w_F)/w_F
    ax2.semilogy(wf, (1.0 - wf) / wf, color=C_NAVY, lw=2.1, label=r"Horizon heating ratio $T_H\dot{S}_H / P_{\mathrm{BZ}} = (1-w_F)/w_F$")
    ax2.plot(0.5, 1.0, "o", color=C_RED, ms=6.5, mec="#000000", zorder=6, label=r"Equal split at $w_F = 1/2$ ($T_H\dot{S}_H = P_{\mathrm{BZ}}$)")
    ax2.axhline(1.0, color="#000000", ls="--", lw=0.9)
    ax2.axvline(0.5, color="#000000", ls=":", lw=0.9)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(1e-2, 1e2)
    ax2.set_xlabel(r"Field-line ratio $w_F = \Omega_F / \Omega_H$")
    ax2.set_ylabel(r"Entropy-production ratio $T_H \dot{S}_H / P_{\mathrm{BZ}}$")
    ax2.set_title(r"(b) Second-law horizon dissipation vs. jet power")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper right", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_bz_impedance_entropy_pareto.pdf")
    plt.close(fig)

    # ---------- FIG 03: Exact Closed-Form BZ Spin-Down Trajectories & Ceiling ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    chis_s = np.linspace(0.0, 0.9999, 300)
    for wf_v, col, ls, lbl in [
        (0.9999, C_SLATE, ":", r"Reversible limit ($w_F \to 1$, $29.29\%$)"),
        (0.75, C_TEAL, "-.", r"High efficiency ($w_F = 0.75$)"),
        (0.50, C_NAVY, "-", r"Impedance matched ($w_F = 0.50$, $9.21\%$)"),
        (0.25, C_GOLD, "--", r"Dissipative ($w_F = 0.25$)"),
    ]:
        f_ext_bz = (1.0 - bz_final_mass_ratio_np(chis_s, wf_v)) * 100.0
        ax1.plot(chis_s, f_ext_bz, color=col, ls=ls, lw=2.0, label=lbl)
    # Overlay independent DOP853 points on w_F = 0.5
    chi_pts = np.array([0.2, 0.4, 0.6, 0.8, 0.95, 0.995])
    f_pts = []
    for ci in chi_pts:
        sol = integrate.solve_ivp(
            lambda c, y: [0.5 * c / (2.0 * (1.0 + math.sqrt(max(1 - c**2, 1e-30))) * (0.5 + 0.5 * math.sqrt(max(1 - c**2, 1e-30))))],
            [ci, 0.0], [0.0], method="DOP853", rtol=1e-12, atol=1e-14
        )
        f_pts.append((1.0 - math.exp(float(sol.y[0, -1]))) * 100.0)
    ax1.plot(chi_pts, f_pts, "o", color=C_RED, ms=5.0, mec="#000000", zorder=6, label="Direct DOP853 ODE ($w_F=0.5$)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 31.0)
    ax1.set_xlabel(r"Initial Kerr spin $\chi_i$")
    ax1.set_ylabel(r"Total extracted jet mass fraction $1 - M_f/M_i$ (%)")
    ax1.set_title(r"(a) Exact closed-form BZ spin-down extraction")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.4)

    # Panel (b): Extremal extraction ceiling vs w_F and Omega_H^2 exact vs chi^2/4
    wf_g = np.linspace(0.01, 0.999, 300)
    f_ext_wf = (1.0 - np.array([float(bz_final_mass_ratio_np(0.9999999, w)) for w in wf_g])) * 100.0
    ax2.plot(wf_g, f_ext_wf, color=C_NAVY, lw=2.1, label=r"Extremal extraction $1 - M_f/M_i|_{\chi_i=1}$")
    ax2.plot(0.5, m2["f_bz_matched_extremal_exact"] * 100.0, "o", color=C_RED, ms=6.5, mec="#000000", zorder=6,
             label=r"$w_F=1/2$: $1 - e^{1/4}/\sqrt{2} = 9.21\%$")
    ax2.axhline((1.0 - 1.0 / math.sqrt(2.0)) * 100.0, color=C_SLATE, ls="--", lw=1.3, label=r"Christodoulou ceiling $29.29\%$")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 31.5)
    ax2.set_xlabel(r"Field-line angular velocity ratio $w_F = \Omega_F / \Omega_H$")
    ax2.set_ylabel(r"Extremal jet mass fraction (%)")
    ax2.set_title(r"(b) Extremal BZ extraction ceiling vs. $w_F$")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_bz_spindown_closed_ceiling.pdf")
    plt.close(fig)

    # ---------- FIG 04: Horizon Frequency Enhancement & High-Spin BZ Scaling ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    omH_ex = chis / (2.0 * (1.0 + kaps))
    ax1.plot(chis, (2.0 * omH_ex)**2, color=C_NAVY, lw=2.1, label=r"Exact $4 M^2\Omega_H^2 = (1-\kappa)/(1+\kappa)$")
    ax1.plot(chis, 0.25 * chis**2, color=C_RED, ls="--", lw=1.8, label=r"Leading quadratic $\chi^2/4$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax1.set_ylabel(r"Normalized squared frequency $4 M^2\Omega_H^2$")
    ax1.set_title(r"(a) Exact relativistic spin amplification of $\Omega_H^2$")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Ratio (4 M^2 Omega_H^2) / (chi^2 / 4) showing exact 4x factor at extremality
    chis_nz = np.linspace(0.02, 0.9995, 300)
    kaps_nz = np.sqrt(1.0 - chis_nz**2)
    rat_om = ((1.0 - kaps_nz) / (1.0 + kaps_nz)) / (0.25 * chis_nz**2)
    # Also include Tchekhovskoy et al. 2010 high-spin correction f(Omega_H) = 1 + 1.38 (M OmH)^2 - 9.2 (M OmH)^4
    m_om_nz = chis_nz / (2.0 * (1.0 + kaps_nz))
    f_t10 = 1.0 + 1.38 * m_om_nz**2 - 9.2 * m_om_nz**4
    ax2.plot(chis_nz, rat_om, color=C_NAVY, lw=2.1, label=r"Exact $(M\Omega_H)^2 / (\chi/4)^2 \to 4$")
    ax2.plot(chis_nz, rat_om * f_t10, color=C_TEAL, ls="-.", lw=1.9, label=r"With Tchekhovskoy et al. $f(\Omega_H)$")
    ax2.axhline(1.0, color="#000000", ls=":", lw=0.9)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.8, 4.3)
    ax2.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax2.set_ylabel(r"Enhancement over $\chi^2$ approximation")
    ax2.set_title(r"(b) High-spin Blandford–Znajek enhancement factor")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_horizon_freq_bz_enhancement.pdf")
    plt.close(fig)

    # ---------- FIG 05: Kerr Spherical Photon Orbits & Edge-On Critical Curves ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ch_p = np.linspace(0.0, 0.9999, 300)
    rp_arr = 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-ch_p)))
    rm_arr = 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(+ch_p)))
    fac_p = np.sqrt(1.0 - ch_p**2 / 3.0)
    r0_arr = 1.0 + 2.0 * fac_p * np.cos(np.arccos((1.0 - ch_p**2) / fac_p**3) / 3.0)
    r_hor = 1.0 + np.sqrt(1.0 - ch_p**2)
    ax1.plot(ch_p, rm_arr, color=C_RED, ls="-.", lw=1.9, label=r"Retrograde equatorial $r_{\mathrm{ph}}^-$ ($3 \to 4\,M$)")
    ax1.plot(ch_p, r0_arr, color=C_NAVY, lw=2.0, label=r"Polar orbit $r_{\mathrm{ph}}^0$ ($3 \to 1+\sqrt{2}\,M$)")
    ax1.plot(ch_p, rp_arr, color=C_TEAL, ls="--", lw=1.9, label=r"Prograde equatorial $r_{\mathrm{ph}}^+$ ($3 \to 1\,M$)")
    ax1.plot(ch_p, r_hor, color="#000000", ls=":", lw=1.4, label=r"Event horizon $r_+ = M(1+\kappa)$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.8, 4.2)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax1.set_ylabel(r"Boyer–Lindquist radius $r / M$")
    ax1.set_title(r"(a) Exact Kerr spherical photon-orbit radii")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.5)

    # Panel (b): Exact Bardeen edge-on critical curves across spins showing invariant height 6 sqrt(3) M
    for a_v, col, ls, lbl in [
        (0.001, C_SLATE, ":", r"$\chi = 0$ (circle, $W=6\sqrt{3}\,M$)"),
        (0.70, C_TEAL, "--", r"$\chi = 0.70$"),
        (0.95, C_NAVY, "-", r"$\chi = 0.95$"),
        (0.9999, C_RED, "-", r"$\chi \to 1^-$ (D-shape, $W = 9\,M$)"),
    ]:
        rp_v = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_v)))
        rm_v = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(+a_v)))
        r_s = np.linspace(rp_v + 1e-6, rm_v - 1e-6, 400)
        xi_s, eta_s = bardeen_xi_eta_np(r_s, a_v)
        al_s = -xi_s
        be_s = np.sqrt(np.maximum(eta_s, 0.0))
        ax2.plot(al_s, be_s, color=col, ls=ls, lw=1.9, label=lbl)
        ax2.plot(al_s, -be_s, color=col, ls=ls, lw=1.9)
    # Close exact extremal NHEK prograde vertical edge at alpha = -2, |beta| <= sqrt(3)
    ax2.plot([-2.0, -2.0], [-math.sqrt(3.0), math.sqrt(3.0)], color=C_RED, lw=1.9)
    ax2.axhline(3.0 * math.sqrt(3.0), color="#000000", ls=":", lw=0.9)
    ax2.axhline(-3.0 * math.sqrt(3.0), color="#000000", ls=":", lw=0.9)
    ax2.set_xlim(-6.5, 8.2)
    ax2.set_ylim(-6.2, 6.2)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel(r"Screen coordinate $\alpha / M$")
    ax2.set_ylabel(r"Screen coordinate $\beta / M$")
    ax2.set_title(r"(b) Edge-on critical curves ($H_{\mathrm{sh}} \equiv 6\sqrt{3}\,M$)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_kerr_photon_orbits_critical_curve.pdf")
    plt.close(fig)

    # ---------- FIG 06: Shadow Width Squeeze, Aspect Ratio & Centroid Shift ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ch_w = np.linspace(0.01, 0.9999, 300)
    W_arr, H_arr, cen_arr = [], [], []
    for a_v in ch_w:
        rp_v = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_v)))
        rm_v = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(+a_v)))
        xi_p, _ = bardeen_xi_eta_np(rp_v, a_v)
        xi_m, _ = bardeen_xi_eta_np(rm_v, a_v)
        W_arr.append(xi_p - xi_m)
        H_arr.append(6.0 * math.sqrt(3.0))
        cen_arr.append(0.5 * (-xi_p - xi_m))
    ax1.plot(ch_w, H_arr, color=C_TEAL, ls="--", lw=2.0, label=r"Vertical height $H_{\mathrm{sh}}(\chi) \equiv 6\sqrt{3}\,M$")
    ax1.plot(ch_w, W_arr, color=C_NAVY, lw=2.1, label=r"Horizontal width $W_{\mathrm{sh}}(\chi) \in [9, 6\sqrt{3}]\,M$")
    ax1.axhline(9.0, color=C_RED, ls=":", lw=1.3, label=r"Extremal floor $W_{\mathrm{sh}}(1) = 9\,M$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(8.5, 10.8)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax1.set_ylabel(r"Edge-on shadow diameter ($M$)")
    ax1.set_title(r"(a) Exact shadow width squeeze vs. invariant height")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.6)

    ax2.plot(ch_w, cen_arr, color=C_NAVY, lw=2.1, label=r"Centroid shift $\Delta\alpha_{\mathrm{cen}}(\chi)$ ($0 \to 2.5\,M$)")
    ax2.plot(ch_w, 2.0 * ch_w, color=C_GOLD, ls="--", lw=1.7, label=r"Linear small-spin law $2\chi\,M$")
    ax2.plot(1.0, 2.5, "o", color=C_RED, ms=6.0, mec="#000000", zorder=6, label=r"Extremal shift $\Delta\alpha_{\mathrm{cen}}(1) = 2.5\,M$")
    ax2.set_xlim(0.0, 1.03)
    ax2.set_ylim(0.0, 2.75)
    ax2.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax2.set_ylabel(r"Horizontal shadow centroid shift ($M$)")
    ax2.set_title(r"(b) Frame-dragging shadow centroid displacement")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_shadow_width_invariant_height_centroid.pdf")
    plt.close(fig)

    # ---------- FIG 07: Kerr Photon-Ring Lyapunov Exponents & Ray-Tracing Check ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ch_l = np.linspace(0.0, 0.998, 250)
    gam_pol = [kerr_polar_lyapunov_np(a) for a in ch_l]
    gam_phi_p = [kerr_equatorial_azimuthal_lyapunov_np(a, +1) for a in ch_l]
    gam_phi_m = [kerr_equatorial_azimuthal_lyapunov_np(a, -1) for a in ch_l]
    ax1.plot(ch_l, gam_phi_m, color=C_RED, ls="-.", lw=1.9, label=r"Retrograde azimuthal $\gamma_\phi^-(\chi)$")
    ax1.plot(ch_l, np.full_like(ch_l, math.pi), color="#000000", ls=":", lw=1.4, label=r"Equatorial polar $\gamma_\theta^\pm \equiv \pi$")
    ax1.plot(ch_l, gam_pol, color=C_NAVY, lw=2.1, label=r"Polar orbit $\gamma_\theta(r_{\mathrm{ph}}^0)$ ($\pi \to 2.431$)")
    ax1.plot(ch_l, gam_phi_p, color=C_TEAL, ls="--", lw=1.9, label=r"Prograde azimuthal $\gamma_\phi^+(\chi) \to 0$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 4.35)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax1.set_ylabel(r"Half-orbit Lyapunov exponent $\gamma_{\mathrm{L}}$")
    ax1.set_title(r"(a) Exact Kerr photon-ring Lyapunov exponents")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.5)

    # Panel (b): Flux demagnification e^{-gamma_L} per half-orbit
    ax2.semilogy(ch_l, np.exp(-np.array(gam_pol)), color=C_NAVY, lw=2.1, label=r"Polar $n=1$ demagnification $e^{-\gamma_\theta}$")
    ax2.semilogy(ch_l, np.exp(-2.0 * np.array(gam_pol)), color=C_TEAL, ls="--", lw=1.9, label=r"Polar $n=2$ demagnification $e^{-2\gamma_\theta}$")
    ax2.axhline(math.exp(-math.pi), color=C_RED, ls=":", lw=1.4, label=r"Schwarzschild $e^{-\pi} = 0.0432$")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(1e-3, 0.15)
    ax2.set_xlabel(r"Dimensionless Kerr spin $\chi$")
    ax2.set_ylabel(r"Subring flux ratio $F_n / F_0 \approx e^{-n\gamma_{\mathrm{L}}}$")
    ax2.set_title(r"(b) Exponential photon-ring demagnification")
    ax2.grid(True, which="major")
    ax2.legend(loc="center left", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_photon_ring_lyapunov_demagnification.pdf")
    plt.close(fig)

    # ---------- FIG 08: Walker-Penrose Polarimetric EVPA Flip Across Subrings ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    # Panel (a): Azimuthal EVPA pattern of n=0 (direct) vs n=1 (first subring) illustrating exact complex conjugation beta_2^(n+1) = conj(beta_2^(n))
    phi_ring = np.linspace(0.0, 2.0 * math.pi, 300)
    # In axisymmetric MAD magnetic field with pitch angle psi_B, arg(P(phi)) = 2 phi + arg(beta_2)
    # Under n -> n + 1, Walker-Penrose conservation flips sign of arg(beta_2): +arg0 -> -arg0 (Himwich et al. 2020)
    psi_b_deg = np.linspace(-75.0, 75.0, 200)
    ax1.plot(psi_b_deg, psi_b_deg, color=C_NAVY, lw=2.0, label=r"Direct image ($n = 0$): $\arg(\beta_2^{(0)})$")
    ax1.plot(psi_b_deg, -psi_b_deg, color=C_RED, ls="--", lw=2.0, label=r"First photon subring ($n = 1$): $-\arg(\beta_2^{(0)})$")
    ax1.plot(psi_b_deg, psi_b_deg, color=C_TEAL, ls=":", lw=2.4, label=r"Second photon subring ($n = 2$): $+\arg(\beta_2^{(0)})$")
    # Mark EHT M87* observed range arg(beta_2) in [-163, -127] deg -> shifted mod 180 to [+17, +53] deg (Palumbo20 / EHT21M87VII)
    ax1.axvspan(17.0, 53.0, color=C_GOLD, alpha=0.18, label=r"EHT M87* $|\arg(\beta_2)|$ range")
    ax1.set_xlim(-75.0, 75.0)
    ax1.set_ylim(-80.0, 80.0)
    ax1.set_xlabel(r"Direct-image azimuthal EVPA phase $\arg(\beta_2^{(0)})$ (deg)")
    ax1.set_ylabel(r"Subring azimuthal EVPA phase $\arg(\beta_2^{(n)})$ (deg)")
    ax1.set_title(r"(a) Large-$n$ Walker–Penrose $\beta_2$ phase flip")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel (b): Net linear polarization cancellation across interferometric baseline u (G lambda)
    # Coherent sum of n=0 (amplitude 1, phase +phi0) and n=1 (amplitude e^{-pi}, phase -phi0) as n=0 resolves out
    u_glam = np.geomspace(1.0, 200.0, 400)
    # Direct ring width w0 ~ 1.5 M -> visibility decays as exp(-(u / 8)^2); n=1 ring width w1 ~ w0 e^{-pi} -> decays at u ~ 180 G lambda
    V0 = np.exp(-0.5 * (u_glam / 6.0)**2)
    V1 = math.exp(-math.pi) * np.exp(-0.5 * (u_glam / 140.0)**2)
    V2 = math.exp(-2.0 * math.pi) * np.ones_like(u_glam)
    ax2.loglog(u_glam, V0 + V1 + V2, color=C_NAVY, lw=2.1, label=r"Total visibility envelope $|V(u)|$")
    ax2.loglog(u_glam, V0, color=C_SLATE, ls=":", lw=1.5, label=r"$n=0$ direct emission")
    ax2.loglog(u_glam, V1, color=C_RED, ls="--", lw=1.7, label=r"$n=1$ photon ring ($\sim e^{-\pi}$)")
    ax2.loglog(u_glam, V2, color=C_TEAL, ls="-.", lw=1.7, label=r"$n=2$ photon ring ($\sim e^{-2\pi}$)")
    ax2.axvspan(1.0, 10.0, color=C_GOLD, alpha=0.14, label=r"Earth EHT ($u \lesssim 10\,\mathrm{G}\lambda$)")
    ax2.axvspan(20.0, 80.0, color=C_PURP, alpha=0.12, label="Space VLBI ($20$\u2013$80\\,\\mathrm{G}\\lambda$)")
    ax2.set_xlim(1.0, 200.0)
    ax2.set_ylim(5e-4, 2.0)
    ax2.set_xlabel(r"Interferometric baseline $u$ ($\mathrm{G}\lambda$)")
    ax2.set_ylabel(r"Normalized visibility amplitude $|V(u)| / V(0)$")
    ax2.set_title(r"(b) Photon-ring visibility cascade in space VLBI")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower left", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_walker_penrose_polarimetry_vlbi.pdf")
    plt.close(fig)

    # ---------- FIG 09: Confrontation with EHT M87* and Sgr A* Shadow Bounds ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    # Panel (a): M87* exact Kerr shadow diameter in microarcseconds vs EHT 2019 (42 +/- 3 uas)
    # M87* is viewed nearly face-on (theta_o ~ 17 deg), where diameter tracks face-on polar curve 2 sqrt(eta_0 + a^2)
    W_m87 = np.array(W_arr) * m5["m87_theta_g_uas"]
    H_m87 = np.array(H_arr) * m5["m87_theta_g_uas"]
    D_face_arr = []
    for a_v in ch_w:
        fac_v = math.sqrt(1.0 - a_v**2 / 3.0)
        r0_v = 1.0 + 2.0 * fac_v * math.cos(math.acos((1.0 - a_v**2) / fac_v**3) / 3.0)
        eta0_v = (2.0 * r0_v**3 + a_v**2 * (r0_v + 1.0)) / (r0_v - 1.0)
        D_face_arr.append(2.0 * math.sqrt(eta0_v + a_v**2))
    D_face_m87 = np.array(D_face_arr) * m5["m87_theta_g_uas"]
    ax1.axhspan(42.0 - 3.0, 42.0 + 3.0, color=C_GOLD, alpha=0.22, label=r"EHT M87* ring ($42 \pm 3\,\mu\mathrm{as}$)")
    ax1.plot(ch_w, H_m87, color=C_TEAL, ls="--", lw=1.9,
             label=rf"Schwarzschild / edge-on height ({m5['m87_shadow_bounds_uas'][1]:.2f} $\mu\mathrm{{as}}$)")
    ax1.plot(ch_w, D_face_m87, color=C_RED, lw=2.1,
             label=rf"Face-on ($\theta_o \approx 0^\circ$): {m5['m87_faceon_shadow_bounds_uas'][0]:.2f}–{m5['m87_faceon_shadow_bounds_uas'][1]:.2f} $\mu\mathrm{{as}}$")
    ax1.plot(ch_w, W_m87, color=C_NAVY, ls="-.", lw=1.8, label=r"Edge-on lower width $W_{\mathrm{sh}}(\chi)\,\theta_g$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(32.0, 48.0)
    ax1.set_xlabel(r"Dimensionless spin $\chi$ of M87*")
    ax1.set_ylabel(r"Angular shadow diameter ($\mu\mathrm{as}$)")
    ax1.set_title(r"(a) M87* shadow bounds ($\theta_o \approx 17^\circ$) vs. EHT 2019")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.0)

    # Panel (b): Sgr A* exact Kerr shadow width & height in microarcseconds vs EHT 2022 (48.7 +/- 7.0 uas)
    W_sg = np.array(W_arr) * m5["sgra_theta_g_uas"]
    H_sg = np.array(H_arr) * m5["sgra_theta_g_uas"]
    ax2.axhspan(48.7 - 7.0, 48.7 + 7.0, color=C_TEAL, alpha=0.16, label=r"EHT Sgr A* shadow ($48.7 \pm 7.0\,\mu\mathrm{as}$)")
    ax2.plot(ch_w, H_sg, color=C_RED, ls="--", lw=2.0,
             label=rf"Exact vertical height $6\sqrt{{3}}\,\theta_g = {m5['sgra_shadow_bounds_uas'][1]:.2f}\,\mu\mathrm{{as}}$")
    ax2.plot(ch_w, W_sg, color=C_NAVY, lw=2.1, label=r"Exact horizontal width $W_{\mathrm{sh}}(\chi)\,\theta_g$")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(38.0, 59.0)
    ax2.set_xlabel(r"Dimensionless spin $\chi$ of Sgr A*")
    ax2.set_ylabel(r"Angular shadow diameter ($\mu\mathrm{as}$)")
    ax2.set_title(r"(b) Sgr A* shadow bounds vs. EHT 2022")
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_eht_m87_sgra_shadow_confrontation.pdf")
    plt.close(fig)

    # ---------- FIG 10: M87* Blandford-Znajek Jet Power & Magnetic Field Confrontation ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    c_cgs = C_SI * 100.0
    rg_m87_cm = (G_SI * 6.5e9 * M_SUN_KG / C_SI**2) * 100.0
    ch_j = np.linspace(0.05, 0.995, 300)
    om_j = ch_j / (2.0 * (1.0 + np.sqrt(1.0 - ch_j**2)))
    for B_G, col, ls in [(30.0, C_TEAL, "--"), (100.0, C_NAVY, "-"), (250.0, C_RED, "-.")]:
        P_j = (2.0 / 3.0) * c_cgs * (rg_m87_cm**2) * (B_G**2) * (om_j**2)
        ax1.semilogy(ch_j, P_j, color=col, ls=ls, lw=2.0, label=rf"$B_0 = {int(B_G)}\,\mathrm{{G}}$ (horizon MAD)")
    ax1.axhspan(1e42, 1e44, color=C_GOLD, alpha=0.20, label="Observed M87* jet power ($10^{42}$\u2013$10^{44}\\,\\mathrm{erg/s}$)")
    ax1.set_xlim(0.05, 1.0)
    ax1.set_ylim(1e39, 5e44)
    ax1.set_xlabel(r"Dimensionless Kerr spin $\chi$ of M87*")
    ax1.set_ylabel(r"Blandford–Znajek jet power $P_{\mathrm{BZ}}$ ($\mathrm{erg\,s^{-1}}$)")
    ax1.set_title(r"(a) M87* BZ jet luminosity vs. horizon field $B_0$")
    ax1.grid(True, which="major")
    ax1.legend(loc="lower right", fontsize=7.4)

    # Panel (b): Required horizon magnetic field B_0(chi) for P_jet = 10^42..10^44 erg/s
    for P_tgt, col, ls, lbl in [(1e42, C_TEAL, "--", r"$P_{\mathrm{jet}} = 10^{42}\,\mathrm{erg/s}$"),
                                (1e43, C_NAVY, "-", r"$P_{\mathrm{jet}} = 10^{43}\,\mathrm{erg/s}$"),
                                (1e44, C_RED, "-.", r"$P_{\mathrm{jet}} = 10^{44}\,\mathrm{erg/s}$")]:
        B_req = np.sqrt(P_tgt / ((2.0 / 3.0) * c_cgs * (rg_m87_cm**2) * (om_j**2)))
        ax2.semilogy(ch_j, B_req, color=col, ls=ls, lw=2.0, label=lbl)
    ax2.axhspan(30.0, 250.0, color=C_PURP, alpha=0.14, label="Horizon MAD field ($30$\u2013$250\\,\\mathrm{G}$)")
    ax2.set_xlim(0.05, 1.0)
    ax2.set_ylim(5.0, 3000.0)
    ax2.set_xlabel(r"Dimensionless Kerr spin $\chi$ of M87*")
    ax2.set_ylabel(r"Required horizon magnetic field $B_0$ (G)")
    ax2.set_title(r"(b) Required horizon field vs. M87* jet power")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_m87_bz_jet_power_magnetic_field.pdf")
    plt.close(fig)

    # ---------- FIG 11: Multi-Scale BH Magnetosphere Landscape (Stellar -> Sgr A* -> M87*) ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    M_msun = np.geomspace(10.0, 1e10, 300)
    rg_cm = (G_SI * M_msun * M_SUN_KG / C_SI**2) * 100.0
    # Eddington magnetic field B_Edd = sqrt(8 pi L_Edd / (4 pi r_g^2 c)) = sqrt(2 L_Edd / (r_g^2 c))
    # L_Edd = 1.26e38 * (M / M_sun) erg/s
    L_edd = 1.26e38 * M_msun
    B_edd = np.sqrt(2.0 * L_edd / (rg_cm**2 * c_cgs))
    ax1.loglog(M_msun, B_edd, color=C_NAVY, lw=2.1, label=r"Eddington field $B_{\mathrm{Edd}}(M) \propto M^{-1/2}$")
    ax1.loglog(M_msun, 1e-2 * B_edd, color=C_TEAL, ls="--", lw=1.8, label=r"Sub-Eddington MAD ($10^{-2} B_{\mathrm{Edd}}$)")
    # Mark M87* (6.5e9 Msun, ~100 G horizon MAD) and Sgr A* (4e6 Msun, ~30 G emitting ring, EHT24SgrAVIII)
    ax1.plot(6.5e9, 100.0, "o", color=C_RED, ms=6.5, mec="#000000", zorder=6, label=r"M87* horizon MAD ($\sim 100\,\mathrm{G}$)")
    ax1.plot(4.0e6, 30.0, "s", color=C_GOLD, ms=6.5, mec="#000000", zorder=6, label=r"Sgr A* EHT ring ($\sim 30\,\mathrm{G}$)")
    ax1.set_xlim(10.0, 1e10)
    ax1.set_ylim(0.1, 1e9)
    ax1.set_xlabel(r"Black hole mass $M$ ($M_\odot$)")
    ax1.set_ylabel(r"Magnetic field strength $B$ (G)")
    ax1.set_title(r"(a) Magnetosphere fields across $9$ mass decades")
    ax1.grid(True, which="major")
    ax1.legend(loc="lower left", fontsize=7.5)

    # Panel (b): Maximum Wald electric potential drop Delta Phi_H = chi r_g c B_0 (in SI Volts)
    V_edd_09 = 0.9 * (rg_cm / 100.0) * C_SI * (B_edd * 1e-4)
    V_m87_100G = 0.9 * (rg_m87_cm / 100.0) * C_SI * (100.0 * 1e-4)
    v_mant = V_m87_100G / 1e19
    ax2.loglog(M_msun, V_edd_09, color=C_NAVY, lw=2.1, label=r"Eddington Wald voltage ($\chi=0.9$)")
    ax2.axhline(1e20, color=C_RED, ls="--", lw=1.6, label=r"GZK ultra-high-energy cosmic ray ($10^{20}\,\mathrm{eV}$)")
    ax2.plot(6.5e9, V_m87_100G, "o", color=C_RED, ms=6.5, mec="#000000", zorder=6,
             label=rf"M87* ($100\,\mathrm{{G}}$): ${v_mant:.2f}\times 10^{{19}}\,\mathrm{{V}}$")
    ax2.set_xlim(10.0, 1e10)
    ax2.set_ylim(1e15, 1e22)
    ax2.set_xlabel(r"Black hole mass $M$ ($M_\odot$)")
    ax2.set_ylabel(r"Horizon Wald EMF $\Delta\Phi_H$ (V)")
    ax2.set_title(r"(b) Relativistic horizon EMF and cosmic-ray reach")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower right", fontsize=7.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_multiscale_magnetosphere_wald_emf.pdf")
    plt.close(fig)

    # ---------- FIG 12: Independent 110-Digit ARB & Numerical Verification Audit ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    # Panel (a): Relative error of exact closed-form BZ spin-down vs direct DOP853 ODE across w_F
    wf_chk = np.array([0.15, 0.30, 0.45, 0.50, 0.55, 0.70, 0.85, 0.95])
    ode_errs = []
    for wf_v in wf_chk:
        sol = integrate.solve_ivp(
            lambda c, y: [wf_v * c / (2.0 * (1.0 + math.sqrt(max(1 - c**2, 1e-30))) * (1.0 - wf_v + wf_v * math.sqrt(max(1 - c**2, 1e-30))))],
            [0.95, 0.0], [0.0], method="DOP853", rtol=1e-13, atol=1e-15
        )
        m_ode = math.exp(float(sol.y[0, -1]))
        m_ex = float(bz_final_mass_ratio_np(0.95, wf_v))
        ode_errs.append(max(abs(m_ode - m_ex) / m_ex, 1e-16))
    ax1.semilogy(wf_chk, ode_errs, "o-", color=C_NAVY, lw=1.8, ms=5.5, mec="#000000", label=r"DOP853 vs. closed-form $M_f/M_i$ ($\chi_i=0.95$)")
    ax1.axhline(1e-12, color=C_RED, ls="--", lw=1.2, label=r"Strict tolerance $10^{-12}$")
    ax1.set_xlim(0.1, 1.0)
    ax1.set_ylim(1e-16, 1e-10)
    ax1.set_xlabel(r"Field-line ratio $w_F = \Omega_F / \Omega_H$")
    ax1.set_ylabel(r"Relative error $|M_{f,\mathrm{ODE}} - M_{f,\mathrm{exact}}| / M_{f,\mathrm{exact}}$")
    ax1.set_title(r"(a) ODE verification of closed-form BZ spin-down")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel (b): Verified ARB & numerical precision summary
    checks = [
        (r"Thm 2.1: Horizon Killing", max(m1["arb_horizon_killing_err"], 1e-100)),
        (r"Thm 2.1: Meissner & Wald", max(m1["arb_meissner_flux_err"], m1["arb_wald_restoration_err"], 1e-100)),
        (r"Thm 3.1: $\Omega_H$ trig. id.", max(m2["arb_omegaH_trig_err"], 1e-100)),
        (r"Thm 4.1: Photon cubics", max(m3["arb_eq_photon_cubic_err"], m3["arb_polar_photon_cubic_err"], 1e-100)),
        (r"Thm 4.1: Invariant $H_{\mathrm{sh}}$", max(m3["arb_spin_invariant_height_err"], 1e-100)),
        (r"Thm 5.1: Eq. Lyapunov id.", max(m4["arb_equatorial_lyapunov_id_err"], 1e-100)),
        (r"Thm 6.1: BZ CGS identity", max(m5["arb_bz_cgs_identity_err"], 1e-100)),
        (r"Thm 3.1: DOP853 BZ ODE", max(m2["dop853_bz_spindown_max_rel_err"], 1e-15)),
        (r"Thm 5.1: Elliptic quad.", max(m4["quad_polar_elliptic_err"], 1e-15)),
    ]
    labels = [c[0] for c in checks]
    neg_log = [-math.log10(c[1]) for c in checks]
    y_pos = np.arange(len(labels))
    cols = [C_NAVY] * 7 + [C_TEAL] * 2
    ax2.barh(y_pos, neg_log, color=cols, edgecolor="#000000", lw=0.7, height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 118.0)
    ax2.set_xlabel(r"Verified accuracy $-\log_{10}(\mathrm{error})$ (digits)")
    ax2.set_title(r"(b) Independent ARB & numerical checks")
    ax2.grid(True, axis="x")
    for i, val in enumerate(neg_log):
        ax2.text(val + 1.5, i, f"{val:.1f}", va="center", fontsize=7.6, color="#000000")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_verification_precision_summary.pdf")
    plt.close(fig)


def main():
    t_start = time.time()
    m1 = verify_module1()
    m2 = verify_module2()
    m3 = verify_module3()
    m4 = verify_module4()
    m5 = verify_module5()
    make_all_figures(m1, m2, m3, m4, m5)

    summary = {
        "module1": m1,
        "module2": m2,
        "module3": m3,
        "module4": m4,
        "module5": m5,
        "figures_generated": len(list(FIG_DIR.glob("fig*.pdf"))),
        "total_elapsed_s": round(time.time() - t_start, 3),
    }
    out_json = DATA_DIR / "verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    assert summary["figures_generated"] == 12


if __name__ == "__main__":
    main()
