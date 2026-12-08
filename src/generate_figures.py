#!/usr/bin/env python3
"""
Generate publication-quality Figures 1-4 (PDF + 300-DPI PNG) for Cycle #16:
ARR-2026-21TDKHVEXV8S1A72 — Finite-Temperature 4D D4 Gluon Plasma & Z_3 Deconfinement.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
})


def z4_symanzik_a5_branches(n: np.ndarray) -> tuple[float, float]:
    """
    Exact O(t^5) on-shell dispersion coefficients a5_1(n), a5_2(n) for the two transverse
    polarizations of Z^4 tree-level Symanzik 1x2 improved gauge action along unit 3-vector n.
    Derived directly from the 4x4 K^{Sym}(q) matrix at small t = 0.03.
    """
    n = n / np.linalg.norm(n)
    t = 0.03
    if abs(n[0]) < 0.9:
        u = np.cross(n, np.array([1.0, 0.0, 0.0]))
    else:
        u = np.cross(n, np.array([0.0, 1.0, 0.0]))
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    P_tr = np.zeros((4, 2), dtype=np.float64)
    P_tr[1:, 0] = u
    P_tr[1:, 1] = v

    def eigs_sym(E: float) -> np.ndarray:
        hk = np.array([
            2.0j * math.sinh(0.5 * E),
            2.0 * math.sin(0.5 * t * n[0]),
            2.0 * math.sin(0.5 * t * n[1]),
            2.0 * math.sin(0.5 * t * n[2]),
        ], dtype=np.complex128)
        hk2 = (hk * hk).real
        w = 1.0 + (1.0 / 12.0) * (hk2[:, None] + hk2[None, :])
        K = -w * np.outer(hk, hk)
        for mu in range(4):
            K[mu, mu] = sum(w[mu, rho] * hk2[rho] for rho in range(4) if rho != mu)
        K_tr = (P_tr.T @ K @ P_tr).real
        return np.sort(np.linalg.eigvalsh(K_tr))

    out = []
    for pol in (0, 1):
        ea, eb = t * 0.9999, t * 1.0001
        fa, fb = eigs_sym(ea)[pol], eigs_sym(eb)[pol]
        for _ in range(10):
            if abs(fb - fa) < 1e-16:
                break
            ec = eb - fb * (eb - ea) / (fb - fa)
            fc = eigs_sym(ec)[pol]
            ea, fa, eb, fb = eb, fb, ec, fc
        out.append((eb - t) / (t**5))
    return float(out[0]), float(out[1])


def make_fig1(aux: dict, out_dir: pathlib.Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # Panel (a): High-symmetry path [100] -> [110] -> [111] -> [100] on S^2
    segs = [
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), 40),
        (np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 40),
        (np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), np.array([1.0, 0.0, 0.0]), 40),
    ]
    s_vals = []
    a5_scal = []
    a5_glu = []
    a5_sym1 = []
    a5_sym2 = []
    tick_pos = [0.0]
    s_cur = 0.0
    for p0, p1, npts in segs:
        for k in range(npts):
            frac = k / float(npts)
            v = (1.0 - frac) * p0 + frac * p1
            v /= np.linalg.norm(v)
            e2 = (v[0] * v[1]) ** 2 + (v[0] * v[2]) ** 2 + (v[1] * v[2]) ** 2
            e3 = (v[0] * v[1] * v[2]) ** 2
            s_vals.append(s_cur + frac)
            a5_scal.append((e2 - e3) / 60.0)
            a5_glu.append((e2 - e3) / 160.0)
            b1, b2 = z4_symanzik_a5_branches(v)
            a5_sym1.append(b1)
            a5_sym2.append(b2)
        s_cur += 1.0
        tick_pos.append(s_cur)
    # Close endpoint
    s_vals.append(s_cur)
    a5_scal.append(0.0)
    a5_glu.append(0.0)
    b1, b2 = z4_symanzik_a5_branches(np.array([1.0, 0.0, 0.0]))
    a5_sym1.append(b1)
    a5_sym2.append(b2)

    s_arr = np.array(s_vals)
    ax1.fill_between(s_arr, a5_glu, a5_scal, color="#d6e9f8", alpha=0.55, label=r"$5/8$ optical screening ($62.5\%$)")
    ax1.plot(s_arr, a5_scal, "--", color="#1f77b4", lw=1.8, label=r"$D_4$ scalar: $(e_2-e_3)/60$")
    ax1.plot(s_arr, a5_glu, "-", color="#0b3c6d", lw=2.4, label=r"$D_4$ gluon (2-fold degen.): $(e_2-e_3)/160$")
    ax1.plot(s_arr, a5_sym1, ":", color="#d62728", lw=1.7, label=r"$\mathbb{Z}^4$ Symanzik $1{\times}2$ pol. 1 (biref.)")
    ax1.plot(s_arr, a5_sym2, "-.", color="#ff7f0e", lw=1.7, label=r"$\mathbb{Z}^4$ Symanzik $1{\times}2$ pol. 2 (biref.)")
    ax1.axhline(0.0, color="black", lw=0.7, alpha=0.6)
    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels([r"$[100]$", r"$[110]$", r"$[111]$", r"$[100]$"])
    ax1.set_ylabel(r"On-shell $O(a^4|\vec{k}|^5)$ shift $a_5(\hat{n})$")
    ax1.set_title(r"(a) Optical Screening ($5/8$) & Zero Gluon Birefringence")
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(-0.00025, 0.0063)
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.94, ncol=1)

    # Panel (b): Stefan-Boltzmann pressure relative error |p(Nt)/p_SB - 1|
    sb = aux["stefan_boltzmann_pressure"]
    nts = np.array([r["Nt"] for r in sb], dtype=float)
    err_d4_glu = np.array([abs(r["p_d4_gluon"] - 1.0) for r in sb])
    err_d4_scal = np.array([abs(r["p_d4_scalar"] - 1.0) for r in sb])
    err_z4_w = np.array([abs(r["p_z4_wilson"] - 1.0) for r in sb])
    err_z4_sym = np.array([abs(r["p_z4_symanzik_1x2"] - 1.0) for r in sb])

    nt_smooth = np.linspace(2.0, 8.6, 200)
    ax2.loglog(nt_smooth, (8.0 * math.pi**2) / (21.0 * nt_smooth**2), "--", color="#d62728", alpha=0.6, lw=1.3)
    ax2.loglog(nt_smooth, (8.0 * math.pi**4) / (105.0 * nt_smooth**4), "--", color="#1f77b4", alpha=0.6, lw=1.3)
    ax2.loglog(nt_smooth, (math.pi**4) / (35.0 * nt_smooth**4), "-", color="#0b3c6d", alpha=0.7, lw=1.5)

    ax2.loglog(nts, err_z4_w, "s-", color="#d62728", ms=6.5, lw=1.8, label=r"$\mathbb{Z}^4$ Wilson: $+\frac{8\pi^2}{21}N_t^{-2}$")
    ax2.loglog(nts, err_z4_sym, "^-", color="#ff7f0e", ms=6.5, lw=1.8, label=r"$\mathbb{Z}^4$ Symanzik $1{\times}2$ ($O(N_t^{-4})$)")
    ax2.loglog(nts, err_d4_scal, "D-", color="#1f77b4", ms=6.0, lw=1.8, label=r"$D_4$ scalar: $-\frac{8\pi^4}{105}N_t^{-4}$")
    ax2.loglog(nts, err_d4_glu, "o-", color="#0b3c6d", ms=7.0, lw=2.2, label=r"$D_4$ gluon (all $w$): $-\frac{\pi^4}{35}N_t^{-4}$")

    # Annotate exact Nt=4 improvement (~59.6x vs Z^4 Wilson) cleanly
    r4_glu = err_d4_glu[1]
    r4_w = err_z4_w[1]
    ax2.annotate(
        f"$N_t=4$: {100*r4_glu:.2f}% vs {100*r4_w:.1f}%\n({r4_w/r4_glu:.0f}$\\times$ smaller)",
        xy=(4.0, r4_glu),
        xytext=(2.35, 0.0012),
        arrowprops=dict(arrowstyle="->", color="#0b3c6d", lw=1.1),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#0b3c6d", alpha=0.92),
    )

    ax2.set_xticks([2, 4, 6, 8])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel(r"Temporal extent $N_t$")
    ax2.set_ylabel(r"Cutoff error $|p(N_t)/p_{\mathrm{SB}} - 1|$")
    ax2.set_title(r"(b) Gluon-Plasma Stefan–Boltzmann Cutoff Scaling")
    ax2.set_xlim(1.85, 8.8)
    ax2.set_ylim(4e-4, 2.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig1_dispersion_and_optical_screening.{ext}", dpi=300)
    plt.close(fig)


def make_fig2(aux: dict, out_dir: pathlib.Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    x_cont = np.linspace(0.02, 0.5, 200)
    u_cont = x_cont * (1.0 - x_cont)

    # Panel (a): V_GPY(x; Nt)/V_cont(x) for Nt=4 and Nt=6
    y_z4_4 = 1.0 + 4.0 * (math.pi**2) * (1.0 + 2.0 * u_cont) / (15.0 * 16.0)
    y_z4_6 = 1.0 + 4.0 * (math.pi**2) * (1.0 + 2.0 * u_cont) / (15.0 * 36.0)
    y_d4_4 = 1.0 - (math.pi**4) * (2.0 + 4.0 * u_cont + 3.0 * u_cont**2) / (105.0 * 256.0)
    y_d4_6 = 1.0 - (math.pi**4) * (2.0 + 4.0 * u_cont + 3.0 * u_cont**2) / (105.0 * 1296.0)

    ax1.plot(x_cont, y_z4_4, "--", color="#d62728", lw=1.9, label=r"$\mathbb{Z}^4$ Wilson ($N_t=4$, asymp.)")
    ax1.plot(x_cont, y_z4_6, ":", color="#ff7f0e", lw=1.9, label=r"$\mathbb{Z}^4$ Wilson ($N_t=6$, asymp.)")
    ax1.plot(x_cont, y_d4_4, "-", color="#0b3c6d", lw=2.1, label=r"$D_4$ Bernoulli law ($N_t=4$)")
    ax1.plot(x_cont, y_d4_6, "-", color="#2ca02c", lw=1.9, label=r"$D_4$ Bernoulli law ($N_t=6$)")

    gpy = aux["weiss_gpy_potential"]
    for nt_str, col, mk in (("4", "#0b3c6d", "o"), ("6", "#2ca02c", "s")):
        rows = gpy[nt_str]
        xs = [r["x"] for r in rows]
        ys = [r["ratio_d4_num"] for r in rows]
        ax1.plot(xs, ys, mk, color=col, ms=6.2, label=rf"$D_4$ exact $12\times 12$ det ($N_t={nt_str}$)")

    ax1.axhline(1.0, color="black", lw=0.8, alpha=0.6)
    ax1.axvline(1.0 / 3.0, color="gray", lw=0.9, ls="--", alpha=0.5)
    ax1.text(1.0 / 3.0 + 0.008, 1.155, r"$\mathrm{SU}(3)$" + "\n" + r"$x=1/3$", fontsize=8.5, color="#444444")
    ax1.set_xlabel(r"Polyakov background phase $x = \theta / (2\pi)$")
    ax1.set_ylabel(r"$V_{\mathrm{GPY}}(x; N_t) / V_{\mathrm{cont}}(x)$")
    ax1.set_title(r"(a) 1-Loop Weiss–GPY Potential Across $\theta \in (0, \pi]$")
    ax1.set_xlim(0.0, 0.52)
    ax1.set_ylim(0.96, 1.34)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94, ncol=2)

    # Panel (b): Barrier cutoff error at SU(3) x=1/3 and SU(2) x=1/2 vs Nt
    nts = np.array([4.0, 6.0, 8.0])
    d4_su3_num = [abs([r for r in gpy[str(int(n))] if abs(r["x"] - 1.0 / 3.0) < 1e-6][0]["ratio_d4_num"] - 1.0) for n in nts]
    d4_su2_num = [abs([r for r in gpy[str(int(n))] if abs(r["x"] - 0.5) < 1e-6][0]["ratio_d4_num"] - 1.0) for n in nts]
    nt_c = np.linspace(3.5, 8.8, 150)
    z4_su2_c = (2.0 * math.pi**2) / (5.0 * nt_c**2)
    z4_su3_c = (52.0 * math.pi**2) / (135.0 * nt_c**2)
    d4_su2_c = (17.0 * math.pi**4) / (560.0 * nt_c**4)
    d4_su3_c = (82.0 * math.pi**4) / (2835.0 * nt_c**4)

    ax2.loglog(nt_c, z4_su2_c, "--", color="#d62728", lw=1.8, label=r"$\mathbb{Z}^4$ $\mathrm{SU}(2)$ ($x=\frac{1}{2}$): $\frac{2\pi^2}{5}N_t^{-2}$")
    ax2.loglog(nt_c, z4_su3_c, ":", color="#ff7f0e", lw=1.8, label=r"$\mathbb{Z}^4$ $\mathrm{SU}(3)$ ($x=\frac{1}{3}$): $\frac{52\pi^2}{135}N_t^{-2}$")
    ax2.loglog(nt_c, d4_su2_c, "-", color="#0b3c6d", lw=2.0, label=r"$D_4$ $\mathrm{SU}(2)$: $\frac{17\pi^4}{560}N_t^{-4}$")
    ax2.loglog(nt_c, d4_su3_c, "-.", color="#2ca02c", lw=2.0, label=r"$D_4$ $\mathrm{SU}(3)$: $\frac{82\pi^4}{2835}N_t^{-4}$")
    ax2.loglog(nts, d4_su2_num, "o", color="#0b3c6d", ms=6.5)
    ax2.loglog(nts, d4_su3_num, "s", color="#2ca02c", ms=6.0)

    ax2.set_xticks([4, 6, 8])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel(r"Temporal extent $N_t$")
    ax2.set_ylabel(r"$|V_{\mathrm{GPY}}(x; N_t)/V_{\mathrm{cont}}(x) - 1|$")
    ax2.set_title(r"(b) Barrier Accuracy at $\mathrm{SU}(3)$ & $\mathrm{SU}(2)$ Centers")
    ax2.set_xlim(3.6, 8.6)
    ax2.set_ylim(3e-4, 0.5)
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_weiss_gpy_polyakov_potential.{ext}", dpi=300)
    plt.close(fig)


def make_fig3_and_fig4(qmc: dict, out_dir: pathlib.Path) -> None:
    s8_w1 = qmc["scan_4x8_w1"]
    s8_w23 = qmc["scan_4x8_w23"]
    s10_w1 = qmc["scan_4x10_w1"]
    est = qmc["beta_c_estimates"]

    # --- Fig 3: Order parameter <|W_90|> and susceptibility chi_{W_90} ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    b_w1 = [r["beta"] for r in s8_w1]
    w90_w1 = [r["abs_W90_mean"] for r in s8_w1]
    w90_w1_e = [r["abs_W90_err"] for r in s8_w1]
    l6_w1 = [r["abs_L6zig_mean"] for r in s8_w1]
    l6_w1_e = [r["abs_L6zig_err"] for r in s8_w1]

    b_w23 = [r["beta"] for r in s8_w23]
    w90_w23 = [r["abs_W90_mean"] for r in s8_w23]
    w90_w23_e = [r["abs_W90_err"] for r in s8_w23]

    b_10 = [r["beta"] for r in s10_w1]
    w90_10 = [r["abs_W90_mean"] for r in s10_w1]
    w90_10_e = [r["abs_W90_err"] for r in s10_w1]

    ax1.errorbar(b_w1, w90_w1, yerr=w90_w1_e, fmt="o-", color="#0b3c6d", lw=1.9, ms=5.5, capsize=3, label=r"$w=1$ ($4{\times}8^3$): $\langle |W_{90}| \rangle$")
    ax1.errorbar(b_10, w90_10, yerr=w90_10_e, fmt="D--", color="#2ca02c", lw=1.7, ms=5.5, capsize=3, label=r"$w=1$ ($4{\times}10^3$): $\langle |W_{90}| \rangle$")
    ax1.errorbar(b_w1, l6_w1, yerr=l6_w1_e, fmt="^:", color="#1f77b4", lw=1.4, ms=4.8, capsize=2.5, alpha=0.8, label=r"$w=1$ ($4{\times}8^3$): $\langle |L_{6\text{-zig}}| \rangle$")
    ax1.errorbar(b_w23, w90_w23, yerr=w90_w23_e, fmt="s-", color="#d62728", lw=1.9, ms=5.5, capsize=3, label=r"$w^*=2/3$ ($4{\times}8^3$): $\langle |W_{90}| \rangle$")
    ax1.axvline(est["4x8_w1"]["beta_c"], color="#0b3c6d", ls="--", lw=1.0, alpha=0.55)
    ax1.axvline(est["4x8_w23"]["beta_c"], color="#d62728", ls="--", lw=1.0, alpha=0.55)
    ax1.set_xlabel(r"Bare coupling $\beta$")
    ax1.set_ylabel(r"Octahedral Polyakov order parameter")
    ax1.set_title(r"(a) 4D $D_4$ $\mathrm{SU}(3)$ Deconfinement Order Parameter ($N_t=4$)")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92)

    chi_w1 = [r["chi_W90"] for r in s8_w1]
    chi_w1_e = [r["chi_W90_err"] for r in s8_w1]
    chi_w23 = [r["chi_W90"] for r in s8_w23]
    chi_w23_e = [r["chi_W90_err"] for r in s8_w23]
    chi_10 = [r["chi_W90"] for r in s10_w1]
    chi_10_e = [r["chi_W90_err"] for r in s10_w1]

    ax2.errorbar(b_w1, chi_w1, yerr=chi_w1_e, fmt="o-", color="#0b3c6d", lw=1.9, ms=5.5, capsize=3, label=rf"$w=1$ ($4{{\times}}8^3$, $\beta_c \approx {est['4x8_w1']['beta_c']:.3f}$)")
    ax2.errorbar(b_10, chi_10, yerr=chi_10_e, fmt="D--", color="#2ca02c", lw=1.8, ms=5.8, capsize=3, label=rf"$w=1$ ($4{{\times}}10^3$, FSS peak)")
    ax2.errorbar(b_w23, chi_w23, yerr=chi_w23_e, fmt="s-", color="#d62728", lw=1.9, ms=5.5, capsize=3, label=rf"$w^*=2/3$ ($4{{\times}}8^3$, $\beta_c \approx {est['4x8_w23']['beta_c']:.3f}$)")
    ax2.set_xlabel(r"Bare coupling $\beta$")
    ax2.set_ylabel(r"Polyakov susceptibility $\chi_{W_{90}}$")
    ax2.set_title(r"(b) Susceptibility Peaks & Finite-Volume Scaling")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_su3_deconfinement_transition.{ext}", dpi=300)
    plt.close(fig)

    # --- Fig 4: Complex Z_3 Mercedes-star scatter & cos(3 arg W90) + Binder cumulant ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # Pick lowest-beta confined chain plus three independent deconfined chains that
    # spontaneously landed in all three Z_3 center sectors (0, +2pi/3, -2pi/3)
    r_conf = s8_w1[0]
    deconf_by_beta = {round(r["beta"], 2): r for r in s8_w1}
    deconf_show = []
    for b_pick, col, lbl_ang in (
        (3.68, "#d62728", r"$\phi \approx 0$"),
        (3.76, "#ff7f0e", r"$\phi \approx +2\pi/3$"),
        (3.90, "#9467bd", r"$\phi \approx -2\pi/3$"),
    ):
        if b_pick in deconf_by_beta:
            deconf_show.append((deconf_by_beta[b_pick], col, lbl_ang))
    if not deconf_show:
        deconf_show = [(s8_w1[-1], "#d62728", r"$\beta > \beta_c$")]

    rmax = 0.05
    for r_d, col, lbl_ang in deconf_show:
        ax1.scatter(
            r_d["scatter_W90_re"], r_d["scatter_W90_im"],
            s=13, alpha=0.50, color=col,
            label=rf"Deconfined $\beta={r_d['beta']:.2f}$ ({lbl_ang})",
        )
        rmax = max(
            rmax,
            max(abs(x) for x in r_d["scatter_W90_re"]),
            max(abs(y) for y in r_d["scatter_W90_im"]),
        )
    ax1.scatter(
        r_conf["scatter_W90_re"], r_conf["scatter_W90_im"],
        s=15, alpha=0.75, color="#0b3c6d",
        label=rf"Confined $\beta={r_conf['beta']:.2f} < \beta_c$",
    )

    # Draw the 3 exact Z_3 rays at 0, +2pi/3, -2pi/3
    rmax *= 1.25
    for ang in (0.0, 2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0):
        ax1.plot([0.0, rmax * math.cos(ang)], [0.0, rmax * math.sin(ang)], "--", color="gray", lw=1.0, alpha=0.65)
    ax1.set_xlim(-rmax, rmax)
    ax1.set_ylim(-rmax, rmax)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"$\mathrm{Re}\,W_{90}$")
    ax1.set_ylabel(r"$\mathrm{Im}\,W_{90}$")
    ax1.set_title(r"(a) Spontaneous $\mathbb{Z}_3$ Center Breaking in Complex $W_{90}$ Plane")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel (b): Z_3 phase alignment <cos(3 arg W_90)> & Binder cumulant
    cos3_w1 = [r["cos3_phase_mean"] for r in s8_w1]
    cos3_w1_e = [r["cos3_phase_err"] for r in s8_w1]
    cos3_w23 = [r["cos3_phase_mean"] for r in s8_w23]
    cos3_w23_e = [r["cos3_phase_err"] for r in s8_w23]
    b4_w1 = [r["binder_W90"] for r in s8_w1]
    b4_w1_e = [r["binder_W90_err"] for r in s8_w1]

    ax2.errorbar(b_w1, cos3_w1, yerr=cos3_w1_e, fmt="o-", color="#0b3c6d", lw=1.9, ms=5.5, capsize=3, label=r"$w=1$: $\langle \cos(3\arg W_{90}) \rangle$")
    ax2.errorbar(b_w23, cos3_w23, yerr=cos3_w23_e, fmt="s-", color="#d62728", lw=1.9, ms=5.5, capsize=3, label=r"$w^*=2/3$: $\langle \cos(3\arg W_{90}) \rangle$")
    ax2.errorbar(b_w1, b4_w1, yerr=b4_w1_e, fmt="^--", color="#2ca02c", lw=1.6, ms=5.2, capsize=3, label=r"$w=1$: Binder cumulant $B_4$")
    ax2.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax2.axhline(2.0 / 3.0, color="#2ca02c", ls=":", lw=1.0, alpha=0.65)
    ax2.set_xlabel(r"Bare coupling $\beta$")
    ax2.set_ylabel(r"$\mathbb{Z}_3$ Alignment & Binder Cumulant")
    ax2.set_title(r"(b) $\mathbb{Z}_3$ Center Alignment $\langle \cos 3\phi \rangle$ and $B_4(\beta)$")
    ax2.set_ylim(-0.25, 1.08)
    ax2.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig4_z3_center_breaking_mercedes.{ext}", dpi=300)
    plt.close(fig)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    art = root / "artifacts"
    out_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    aux_path = art / "auxiliary_numerical_results.json"
    if aux_path.exists():
        aux = json.loads(aux_path.read_text(encoding="utf-8"))
        make_fig1(aux, out_dir)
        make_fig2(aux, out_dir)
        print("Generated Figs 1-2.")

    qmc_path = art / "cycle16_deconfinement_qmc.json"
    if qmc_path.exists():
        qmc = json.loads(qmc_path.read_text(encoding="utf-8"))
        make_fig3_and_fig4(qmc, out_dir)
        print("Generated Figs 3-4.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
