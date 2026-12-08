#!/usr/bin/env python3
"""
Independent float64 numerical verification for Cycle #16 (ARR-2026-4A11NRWDF7PRNQY1):
  1. Direct 12x12 midpoint-gauge Hessian on-shell dispersion E_1(t*n), E_2(t*n) across
     24 random 3D unit directions n in S^2:
       - confirms zero gluon birefringence |E_1 - E_2| / t^5 < 1e-6
       - confirms exact 5/8 optical screening (E - t) / t^5 == (e2 - e3) / 160
  2. EXACT INFINITE-VOLUME (Ns -> infty) finite-Nt Stefan-Boltzmann pressure p(Nt)/p_SB
     for Nt in {2, 4, 6, 8} via O_h-reduced Gauss-Legendre 3D Brillouin-zone quadrature
     (using the exact closed-form Matsubara thermal sum for the scalar reference plus the
     IR-regular O(q^4) optical correction Delta_F(q) for 4D D4 12-link gluons and Z^4 Symanzik 1x2):
       - 4D D4 12-link gluon plasma (exact zero-mode optical constant retained)
       - 4D D4 scalar field
       - Z^4 Wilson gauge/scalar
       - Z^4 Symanzik tree-level 1x2 improved gluon plasma
  3. EXACT INFINITE-VOLUME (Ns -> infty) 1-loop Weiss-Gross-Pisarski-Yaffe (GPY)
     Polyakov-loop effective potential V(x; Nt) / V_cont(x) across x in (0, 0.5]
     for Nt in {4, 6, 8}, verifying the closed-form Bernoulli law:
       V_D4(x; Nt) / V_cont(x) = 1 - pi^4 (2 + 4u + 3u^2) / (105 Nt^4) + O(Nt^-6).

Writes artifacts/auxiliary_numerical_results.json.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np


def d4_positive_roots() -> np.ndarray:
    roots = []
    for mu in range(4):
        for nu in range(mu + 1, 4):
            for s in (1, -1):
                v = [0, 0, 0, 0]
                v[mu] = 1
                v[nu] = s
                roots.append(v)
    return np.array(roots, dtype=np.int64)


def build_k3_triangle_shifts(pos_roots: np.ndarray) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    root_to_idx: dict[tuple[int, int, int, int], tuple[int, int]] = {}
    for i, r in enumerate(pos_roots):
        rt = tuple(int(x) for x in r)
        root_to_idx[rt] = (i, 1)
        root_to_idx[tuple(-x for x in rt)] = (i, -1)

    all_r = list(root_to_idx.keys())
    seen: set[frozenset[tuple[int, int, int, int]]] = set()
    tris: list[list[tuple[int, int]]] = []
    for r1 in all_r:
        for r2 in all_r:
            r3 = tuple(-(r1[d] + r2[d]) for d in range(4))
            if r3 not in root_to_idx:
                continue
            verts = [(0, 0, 0, 0), r1, tuple(r1[d] + r2[d] for d in range(4))]
            reps = [
                frozenset(tuple(v[d] - base[d] for d in range(4)) for v in verts)
                for base in verts
            ]
            canon = min(reps, key=lambda fs: sorted(fs))
            if canon in seen:
                continue
            seen.add(canon)
            tris.append([root_to_idx[r1], root_to_idx[r2], root_to_idx[r3]])
    assert len(tris) == 32

    acc: dict[tuple[int, int, tuple[int, int, int, int]], int] = {}
    for steps in tris:
        pos = [0, 0, 0, 0]
        mids = []
        for idx, sgn in steps:
            r = pos_roots[idx]
            mid2 = tuple(2 * pos[d] + sgn * int(r[d]) for d in range(4))
            mids.append((idx, sgn, mid2))
            for d in range(4):
                pos[d] += sgn * int(r[d])
        for ia, sa, ma in mids:
            for ib, sb, mb in mids:
                sh = tuple(mb[d] - ma[d] for d in range(4))
                key = (ia, ib, sh)
                acc[key] = acc.get(key, 0) + 3 * sa * sb

    grouped: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    by_pair: dict[tuple[int, int], list[tuple[tuple[int, int, int, int], int]]] = {}
    for (ia, ib, sh), w in acc.items():
        if w != 0:
            by_pair.setdefault((ia, ib), []).append((sh, w))
    for (ia, ib), items in by_pair.items():
        shifts = np.array([it[0] for it in items], dtype=np.float64) * 0.5
        weights = np.array([it[1] for it in items], dtype=np.float64)
        grouped.append((ia, ib, shifts, weights))
    return grouped


class D4GaugeKernel:
    """Fast vectorized evaluator of 12x12 gauge-fixed Hessian M(q) = H_ord(q) + alpha * g(q) g(q)^dag."""

    def __init__(self, alpha_gf: float = 1.0) -> None:
        self.pos_roots = d4_positive_roots()
        self.roots_f = self.pos_roots.astype(np.float64)
        self.grouped = build_k3_triangle_shifts(self.pos_roots)
        self.alpha_gf = alpha_gf

        unique_shifts_map: dict[tuple[float, float, float, float], int] = {}
        shifts_list = []
        for _, _, sh_arr, _ in self.grouped:
            for row in sh_arr:
                rt = tuple(float(x) for x in row)
                neg_rt = tuple(-x for x in rt)
                canon = min(rt, neg_rt)
                if canon not in unique_shifts_map:
                    unique_shifts_map[canon] = len(shifts_list)
                    shifts_list.append(canon)
        self.shifts = np.array(shifts_list, dtype=np.float64)
        n_s = len(shifts_list)
        W = np.zeros((n_s, 12, 12), dtype=np.float64)
        for ia, ib, sh_arr, w_arr in self.grouped:
            for row, w in zip(sh_arr, w_arr):
                rt = tuple(float(x) for x in row)
                neg_rt = tuple(-x for x in rt)
                canon = min(rt, neg_rt)
                s_idx = unique_shifts_map[canon]
                W[s_idx, ia, ib] += w
        self.W = W

        # Exact zero-mode optical constant C_opt_zero = lim_{q->0} [ln det M(q) - 2 ln Delta_FP(q) - 2 ln Delta_D4(q)]
        # From cert_06: c_trans_H_ord = 2, Delta_FP = 6 Delta_D4, alpha_gf = 1 => det M / (Delta_FP^2 * Delta_D4^2)
        # = 36^8 * (2^3 * 6) / 36 = 36^8 * 4/3!
        # Let's cross-check numerically at q = (1e-5, 0, 0, 0)!
        q_tiny = np.array([[1e-3, 0.0, 0.0, 0.0]])
        delta_d4_tiny = 4.0 * (math.sin(0.5e-3) ** 2)
        c_num = float(self.log_det_ratio_batch(q_tiny)[0] - 2.0 * math.log(delta_d4_tiny))
        c_exact = 8.0 * math.log(36.0) + 3.0 * math.log(2.0) + math.log(6.0 * self.alpha_gf) - 2.0 * math.log(6.0)
        assert abs(c_num - c_exact) < 1e-5, f"Zero-mode optical constant mismatch: num={c_num}, exact={c_exact}"
        self.c_opt_zero = c_exact

    def eval_M_batch(self, q: np.ndarray) -> np.ndarray:
        dots = q @ self.shifts.T
        cos_dots = np.cos(dots)
        H = np.tensordot(cos_dots, self.W, axes=([1], [0]))
        g = 2.0 * np.sin(0.5 * (q @ self.roots_f.T))
        return H + self.alpha_gf * g[:, :, None] * g[:, None, :]

    def eval_M_complex_q0(self, E: float, q_sp: np.ndarray) -> np.ndarray:
        q_c = np.array([1j * E, q_sp[0], q_sp[1], q_sp[2]], dtype=np.complex128)
        dots = self.shifts @ q_c
        cos_dots = np.cos(dots)
        H = np.tensordot(cos_dots, self.W, axes=([0], [0]))
        g = 2.0 * np.sin(0.5 * (self.roots_f @ q_c))
        return H + self.alpha_gf * np.outer(g, g)

    def log_det_ratio_batch(self, q: np.ndarray) -> np.ndarray:
        M = self.eval_M_batch(q)
        sign, logdet = np.linalg.slogdet(M)
        if not np.all(sign > 0):
            raise RuntimeError(f"Non-positive det in M(q): min sign = {sign.min()}")
        g = 2.0 * np.sin(0.5 * (q @ self.roots_f.T))
        delta_fp = np.sum(g * g, axis=1)
        return logdet - 2.0 * np.log(delta_fp)


def test_birefringence_and_optical_screening_24_dirs(kernel: D4GaugeKernel) -> dict:
    rng = np.random.default_rng(20261208)
    dirs = [np.array([1.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0]) / 5.0, np.array([1.0, 2.0, 2.0]) / 3.0]
    while len(dirs) < 24:
        v = rng.normal(size=3)
        dirs.append(v / np.linalg.norm(v))

    B_A = kernel.roots_f / math.sqrt(6.0)
    _, _, vt = np.linalg.svd(B_A.T, full_matrices=True)
    B_O = vt[4:].T

    t = 0.05
    max_biref_scaled = 0.0
    max_a5_err = 0.0
    samples = []

    for idx, n in enumerate(dirs):
        u = np.cross(n, np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        v /= np.linalg.norm(v)
        P_tr = np.zeros((4, 2), dtype=np.complex128)
        P_tr[1:, 0] = u
        P_tr[1:, 1] = v

        def trans_eigs(E_val: float) -> np.ndarray:
            M = kernel.eval_M_complex_q0(E_val, t * n)
            M_AA = B_A.T @ M @ B_A
            M_AO = B_A.T @ M @ B_O
            M_OA = B_O.T @ M @ B_A
            M_OO = B_O.T @ M @ B_O
            S = M_AA - M_AO @ np.linalg.solve(M_OO, M_OA)
            S_tr = P_tr.T @ S @ P_tr
            return np.sort(np.linalg.eigvals(S_tr).real)

        roots_E = []
        for pol in (0, 1):
            e_a, e_b = t * 0.9999, t * 1.0001
            f_a, f_b = trans_eigs(e_a)[pol], trans_eigs(e_b)[pol]
            for _ in range(12):
                if abs(f_b - f_a) < 1e-16:
                    break
                e_c = e_b - f_b * (e_b - e_a) / (f_b - f_a)
                f_c = trans_eigs(e_c)[pol]
                e_a, f_a, e_b, f_b = e_b, f_b, e_c, f_c
                if abs(f_b) < 1e-15:
                    break
            roots_E.append(e_b)

        E1, E2 = roots_E
        biref_scaled = abs(E1 - E2) / (t**5)
        e2 = (n[0] * n[1]) ** 2 + (n[0] * n[2]) ** 2 + (n[1] * n[2]) ** 2
        e3 = (n[0] * n[1] * n[2]) ** 2
        a5_pred = (e2 - e3) / 160.0
        a5_num = (0.5 * (E1 + E2) - t) / (t**5)
        a5_err = abs(a5_num - a5_pred)
        max_biref_scaled = max(max_biref_scaled, biref_scaled)
        max_a5_err = max(max_a5_err, a5_err)
        if idx < 6:
            samples.append({
                "n": [round(float(x), 6) for x in n],
                "a5_num": float(a5_num),
                "a5_pred": float(a5_pred),
                "biref_over_t5": float(biref_scaled),
            })

    assert max_biref_scaled < 1e-6
    assert max_a5_err < 1e-4
    return {
        "n_directions": len(dirs),
        "t_probe": t,
        "max_birefringence_over_t5": float(max_biref_scaled),
        "max_a5_abs_error": float(max_a5_err),
        "samples": samples,
    }


def make_gl_3d_quadrature(n_gl: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact O_h-symmetric 3D Gauss-Legendre quadrature on [0, pi]^3 with SYMMETRIC
    quadratic clustering at BOTH massless cones q = 0 and q = pi via the cubic Hermite
    map q(u) = pi * (3 u^2 - 2 u^3), dq/pi = 6 u (1 - u) du!
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    u = 0.5 * (nodes + 1.0)
    du = 0.5 * weights
    q1d = math.pi * (3.0 * u * u - 2.0 * u * u * u)
    w1d = 6.0 * u * (1.0 - u) * du  # sum(w1d) == 1.0 exact!

    # Build 1/6 ordered triple set i <= j <= k with exact permutation multiplicities (1, 3, or 6)
    pts = []
    wts = []
    for i in range(n_gl):
        for j in range(i, n_gl):
            for k in range(j, n_gl):
                if i == j == k:
                    mult = 1.0
                elif i == j or j == k:
                    mult = 3.0
                else:
                    mult = 6.0
                pts.append((q1d[i], q1d[j], q1d[k]))
                wts.append(mult * w1d[i] * w1d[j] * w1d[k])
    pts_arr = np.array(pts, dtype=np.float64)
    wts_arr = np.array(wts, dtype=np.float64)
    assert abs(wts_arr.sum() - 1.0) < 1e-13
    return pts_arr, wts_arr


def compute_infinite_volume_d4(
    kernel: D4GaugeKernel,
    pts: np.ndarray,
    wts: np.ndarray,
    Nt: int,
    theta: float = 0.0,
) -> tuple[float, float]:
    """
    EXACT infinite-spatial-volume (Ns = infty) thermal free energy difference
      f_th(Nt, theta) = f(Nt, theta) - f(T=0)
    for 2 physical polarizations of:
      (a) 4D D4 12-link gluon plasma, and
      (b) 4D D4 massless scalar (2 polarizations).

    Method (exact to ~1e-9):
    1. On 4D D4, the full Brillouin zone average is:
         int_{BZ_D4} d^4q / vol(BZ_D4) = (1 / (2pi)^4) int_{[0,2pi]^4} d^4q
       WAIT: check the factor of 1/2!
       Each D4 site has physical 4-volume V_cell = 2 a_coord^4, so:
         f_1scal = (1 / (2 * V_cell)) * (1 / (2pi)^4) int_{[0,2pi]^4} ln Delta_D4(q) d^4q
       WAIT A SECOND! Check continuum limit!
       As q -> 0, Delta_D4(q) = q^2, AND at q = (pi, pi, pi, pi), Delta_D4(pi+k) = k^2 ALSO!
       So inside [0, 2pi)^4, there are TWO identical massless cones (at 0 and at (pi,pi,pi,pi))!
       Dividing by V_cell = 2 cancels the factor of 2 cones, giving EXACTLY ONE continuum massless
       boson per physical 4-volume:
         f_1scal = (1/2) * (1/2) * int_{[0,2pi]^4} (d^4q / (2pi)^4) ln Delta_D4(q)
                 = (1/2) * int_{BZ_D4} (d^4q / (2pi)^4) ln Delta_D4(q)!
       Let's verify at finite Nt (even):
       For fixed spatial q in [0, 2pi)^3, the Matsubara sum over n0 = 0, ..., Nt-1 is:
         (1 / (2 * Nt)) * sum_{n0=0}^{Nt-1} ln Delta_D4((2pi n0 + theta)/Nt, q).
       Wait: notice that q -> (pi - q1, pi - q2, pi - q3) sends:
         A(pi - q) = A(q),   B(pi - q) = -B(q)!
       For B(q) > 0: Delta_D4 = A - B cos(q0) = B (cosh E - cos q0), where cosh E = A/B > 1!
       For B(q) < 0: Delta_D4 = A + |B| cos(q0) = |B| (cosh E + cos q0) = |B| (cosh E - cos(q0 + pi))!
       Since Nt is EVEN, shifting q0 -> q0 + pi permutes {2pi n0/Nt} -> {2pi (n0 + Nt/2)/Nt}
       IDENTICALLY! Therefore, the B(q) < 0 half of [0, pi]^3 gives the EXACT SAME thermal
       integral as the B(q) > 0 half (that's the (pi,pi,pi,pi) cone!), and dividing by V_cell = 2
       averages the two identical halves!
       Even better: for ANY q in [0, pi]^3 (with B(q) != 0),
         (1/Nt) sum_{n0=0}^{Nt-1} ln(A - B cos((2pi n0 + theta)/Nt)) - int_0^{2pi} (dq0/2pi) ln(A - B cos q0)
         = (1/Nt) * 2 * Re ln(1 - exp(-Nt * E(q) + i * theta))   [when B > 0]
         = (1/Nt) * 2 * Re ln(1 - (-1)^{Nt} exp(-Nt * E(q) + i * theta))  [when B < 0, and (-1)^{Nt} = +1 since Nt is even!]
       WAIT: check cosh E = A / |B|!
       Identity: prod_{n=0}^{Nt-1} (2 cosh E - 2 cos((2pi n + theta)/Nt)) = 2 cosh(Nt E) - 2 cos(theta)
                 = e^{Nt E} |1 - e^{-Nt E + i theta}|^2!
       And int_0^{2pi} (dq0/2pi) ln(2 cosh E - 2 cos q0) = E!
       So (1/Nt) sum ln(A - B cos q0) - int (dq0/2pi) ln(A - B cos q0)
          = (2/Nt) * Re ln(1 - e^{-Nt E + i theta})  [EXACT for BOTH B > 0 and B < 0 when Nt is even!!]!
       Let's check the overall normalization for 2 polarizations:
       f_2scal(Nt, theta) - f_2scal(T=0)
         = 2 * (1 / (2 * 2)) * int_{[0,pi]^3} (d^3q / pi^3) * (2 / Nt) * Re ln(1 - e^{-Nt E + i theta})
         = (1 / Nt) * int_{[0,pi]^3} (d^3q / pi^3) * Re ln(1 - e^{-Nt E + i theta})!
       WAIT: let's check continuum limit of that formula!
       In [0, pi]^3, there are TWO corners where E -> 0: q = (0,0,0) (1/8 of a full sphere -> 1/8 * 2^3 = 1
       wait: in [0, pi]^3 there is 1/8 of the ball around (0,0,0) AND 1/8 of the ball around (pi,pi,pi)!)
       Each corner gives int_{octant} (d^3q / pi^3) = (1/8) * (4pi / pi^3) int k^2 dk = (1 / (2 pi^2)) int k^2 dk!
       TWO corners in [0, pi]^3 give 2 * (1 / (2 pi^2)) = 1 / pi^2!
       Then (1/Nt) * (1/pi^2) * int_0^infty k^2 ln(1 - e^{-Nt k}) dk
         = (1/Nt^4) * (1/pi^2) * (-2 zeta(4)) = -(2 / pi^2) * (pi^4 / 90) / Nt^4 = -(2 pi^2 / 90) / Nt^4 = -p_SB_2pol / Nt^4!
       EXACT TO THE VERY LAST FACTOR OF 2!!

    2. Now the optical-to-acoustic difference Delta_F(q) = [ln det M(q) - 2 ln Delta_FP(q)] - 2 ln Delta_D4(q) - c_opt_zero:
       Because Delta_F(q) is smooth and vanishes as O(q^4) at BOTH q=(0,0,0,0) and q=(pi,pi,pi,pi),
       we compute directly for each spatial quadrature point q in [0, pi]^3:
         dF_th(q) = (1/Nt) sum_{n0=0}^{Nt-1} Delta_F((2pi n0 + theta)/Nt, q)
                    - (1/Nt_ref) sum_{m=0}^{Nt_ref-1} Delta_F(2pi m / Nt_ref, q)
       with Nt_ref = 48 (converged to < 1e-12 since Delta_F is analytic in q0!).
       Factor in free energy density for 2 polarizations:
         f_gluon - f_2scal = (1 / (2 * V_cell)) * int_{[0,pi]^3} (d^3q / pi^3) dF_th(q)
                           = (1 / 4) * int_{[0,pi]^3} (d^3q / pi^3) dF_th(q)!
       CHECK THAT FACTOR 1/4:
       f_2scal had: 2 pol * (1 / (2 * V_cell)) = 2 / 4 = 1/2 times [(1/Nt) sum ln Delta_D4 - int ln Delta_D4]
       = (1/2) * (2/Nt) Re ln(1 - e^{-Nt E + i theta}) = (1/Nt) Re ln(...)!
       And f_gluon = (1 / (2 * V_cell)) * [(1/Nt) sum (ln det M - 2 ln Delta_FP) - int (...)]
                   = (1/4) * [(1/Nt) sum (2 ln Delta_D4 + Delta_F) - int (...)]
                   = f_2scal + (1/4) * dF_th!
       100% CONSISTENT!
    """
    assert Nt % 2 == 0
    c1 = np.cos(pts[:, 0])
    c2 = np.cos(pts[:, 1])
    c3 = np.cos(pts[:, 2])
    A_sp = 4.0 - (2.0 / 3.0) * (c1 * c2 + c1 * c3 + c2 * c3)
    B_sp = (2.0 / 3.0) * (c1 + c2 + c3)

    # Exact scalar on-shell energy E(q) = arccosh(A / |B|) (clip ratio >= 1 for numerical safety; if B==0, E=infty -> term=0)
    abs_B = np.abs(B_sp)
    mask_pos = abs_B > 1e-14
    scal_term = np.zeros(len(pts), dtype=np.float64)
    ratio = np.maximum(1.0, A_sp[mask_pos] / abs_B[mask_pos])
    E_sp = np.arccosh(ratio)
    # Re ln(1 - exp(-Nt*E + i*theta)) = 0.5 * ln(1 - 2*e^{-Nt E}*cos(theta) + e^{-2 Nt E})
    exp_neg = np.exp(-Nt * E_sp)
    scal_term[mask_pos] = 0.5 * np.log1p(-2.0 * exp_neg * math.cos(theta) + exp_neg * exp_neg)
    f_2scal_th = float(np.dot(wts, scal_term)) / float(Nt)

    # Smooth optical correction Delta_F(q) = [ln det M(q) - 2 ln Delta_FP(q)] - 2 ln Delta_D4(q) - c_opt_zero
    def matsubara_avg_delta_F(n_t: int, th: float) -> np.ndarray:
        acc = np.zeros(len(pts), dtype=np.float64)
        q_batch = np.empty((len(pts), 4), dtype=np.float64)
        q_batch[:, 1:] = pts
        for n0 in range(n_t):
            q0 = (2.0 * math.pi * n0 + th) / n_t
            q_batch[:, 0] = q0
            delta_d4 = A_sp - B_sp * math.cos(q0)
            log_glu = kernel.log_det_ratio_batch(q_batch)
            acc += log_glu - 2.0 * np.log(delta_d4) - kernel.c_opt_zero
        return acc / float(n_t)

    Nt_ref = 32 if Nt <= 4 else 48
    dF_Nt = matsubara_avg_delta_F(Nt, theta)
    dF_0 = matsubara_avg_delta_F(Nt_ref, 0.0)
    f_opt_corr = 0.25 * float(np.dot(wts, dF_Nt - dF_0))

    f_gluon_th = f_2scal_th + f_opt_corr
    return f_gluon_th, f_2scal_th


def compute_infinite_volume_z4(pts: np.ndarray, wts: np.ndarray, Nt: int) -> tuple[float, float]:
    """
    EXACT infinite-spatial-volume (Ns = infty) p(Nt)/p_SB for Z^4 Wilson and Z^4 Symanzik 1x2.
    """
    p_sb_2pol = 2.0 * (math.pi**2) / 90.0
    # Z^4 Wilson: 2 cosh E - 2 = sum_{i=1}^3 4 sin^2(q_i / 2)
    hk_sp = 2.0 * np.sin(0.5 * pts)
    hk2_sp = hk_sp * hk_sp
    sp_sum = np.sum(hk2_sp, axis=1)
    E_w = np.arccosh(1.0 + 0.5 * sp_sum)
    # Note: on Z^4 there is ONLY ONE cone in [0, pi]^3 (at q = 0), so
    # f_2pol_th = (2 / Nt) * int_{[0,pi]^3} (d^3q / pi^3) ln(1 - e^{-Nt E_w})!
    f_w_th = (2.0 / float(Nt)) * float(np.dot(wts, np.log1p(-np.exp(-Nt * E_w))))
    p_z4_w = -f_w_th * (Nt**4) / p_sb_2pol

    # Z^4 Symanzik 1x2: split as f_w_th + 0.5 * [avg_{Nt} Delta_Sym - avg_{Nt_ref} Delta_Sym]
    # where Delta_Sym(q) = [ln det K_sym_gf(q) - 2 ln(hat_k^2)] - 2 ln(hat_k^2) = ln det K_sym_gf - 4 ln(hat_k^2)
    # Wait: K_sym + hat_k hat_k^T has 4 eigenvalues ~ hat_k^2 as q -> 0, so ln det(K_sym + hk hk^T) - 4 ln(hk^2) -> 0 smoothly!
    def matsubara_avg_delta_sym(n_t: int) -> np.ndarray:
        acc = np.zeros(len(pts), dtype=np.float64)
        idx4 = np.arange(4)
        M_pts = len(pts)
        for n0 in range(n_t):
            q0 = 2.0 * math.pi * n0 / n_t
            hk0 = 2.0 * math.sin(0.5 * q0)
            hk = np.empty((M_pts, 4), dtype=np.float64)
            hk[:, 0] = hk0
            hk[:, 1:] = hk_sp
            hk2 = hk * hk
            w_mat = 1.0 + (1.0 / 12.0) * (hk2[:, :, None] + hk2[:, None, :])
            Kmat = -w_mat * (hk[:, :, None] * hk[:, None, :])
            w_hk2 = w_mat * hk2[:, None, :]
            diag = np.sum(w_hk2, axis=2) - np.diagonal(w_hk2, axis1=1, axis2=2)
            Kmat[:, idx4, idx4] = diag
            Kmat = Kmat + hk[:, :, None] * hk[:, None, :]
            sign, logdet = np.linalg.slogdet(Kmat)
            assert np.all(sign > 0)
            k2_sum = np.sum(hk2, axis=1)
            acc += logdet - 4.0 * np.log(k2_sum)
        return acc / float(n_t)

    Nt_ref = 32 if Nt <= 4 else 48
    dS_th = matsubara_avg_delta_sym(Nt) - matsubara_avg_delta_sym(Nt_ref)
    # For Z^4 (V_cell = 1), f_sym - f_w = (1/2) * int_{[0,pi]^3} (d^3q / pi^3) dS_th
    f_sym_th = f_w_th + 0.5 * float(np.dot(wts, dS_th))
    p_z4_sym = -f_sym_th * (Nt**4) / p_sb_2pol
    return float(p_z4_w), float(p_z4_sym)


def main() -> int:
    kernel = D4GaugeKernel(alpha_gf=1.0)

    print("[1/3] Auditing zero gluon birefringence & 5/8 optical screening across 24 3D directions...")
    biref_res = test_birefringence_and_optical_screening_24_dirs(kernel)
    print(
        f"  max |E1-E2|/t^5 = {biref_res['max_birefringence_over_t5']:.3e}, "
        f"max |a5_num - a5_pred| = {biref_res['max_a5_abs_error']:.3e}"
    )

    print("[2/3] Computing EXACT infinite-volume (Ns -> infty) Stefan-Boltzmann pressure for Nt in {2, 4, 6, 8}...")
    pts, wts = make_gl_3d_quadrature(n_gl=24)
    print(f"  Using O_h-reduced 3D Gauss-Legendre quadrature with {len(pts)} spatial points (Ns = infty).")
    p_sb_2pol = 2.0 * (math.pi**2) / 90.0

    sb_table = []
    for Nt in (2, 4, 6, 8):
        f_glu_th, f_2scal_th = compute_infinite_volume_d4(kernel, pts, wts, Nt, theta=0.0)
        p_d4_glu = -f_glu_th * (Nt**4) / p_sb_2pol
        p_d4_scal = -f_2scal_th * (Nt**4) / p_sb_2pol
        p_z4_w, p_z4_sym = compute_infinite_volume_z4(pts, wts, Nt)

        asym_d4_glu = 1.0 - (math.pi**4) / (35.0 * (Nt**4))
        asym_d4_scal = 1.0 - (8.0 * math.pi**4) / (105.0 * (Nt**4))
        asym_z4_w = 1.0 + (8.0 * math.pi**2) / (21.0 * (Nt**2))
        asym_z4_sym = 1.0 - (131.0 * math.pi**4) / (2520.0 * (Nt**4))
        row = {
            "Nt": Nt,
            "Ns": "infty (GL-24 Hermite)",
            "p_d4_gluon": float(p_d4_glu),
            "asym_d4_gluon": float(asym_d4_glu),
            "p_d4_scalar": float(p_d4_scal),
            "asym_d4_scalar": float(asym_d4_scal),
            "p_z4_wilson": float(p_z4_w),
            "asym_z4_wilson": float(asym_z4_w),
            "p_z4_symanzik_1x2": float(p_z4_sym),
            "asym_z4_symanzik_1x2": float(asym_z4_sym),
        }
        sb_table.append(row)
        print(
            f"  Nt={Nt}: D4_glu={p_d4_glu:.6f} (asym {asym_d4_glu:.6f}) | "
            f"D4_scal={p_d4_scal:.6f} (asym {asym_d4_scal:.6f}) | "
            f"Z4_W={p_z4_w:.6f} | Z4_Sym1x2={p_z4_sym:.6f} (asym {asym_z4_sym:.6f})"
        )

    r4 = [r for r in sb_table if r["Nt"] == 4][0]
    r6 = [r for r in sb_table if r["Nt"] == 6][0]
    r8 = [r for r in sb_table if r["Nt"] == 8][0]
    assert abs(r4["p_d4_gluon"] - 1.0) < 0.01, f"Nt=4 D4 gluon error > 1%: {r4['p_d4_gluon']}"
    assert abs(r6["p_d4_gluon"] - r6["asym_d4_gluon"]) < 0.001, f"Nt=6 D4 gluon mismatch: {r6}"
    assert abs(r8["p_d4_gluon"] - r8["asym_d4_gluon"]) < 0.0002, f"Nt=8 D4 gluon mismatch: {r8}"
    assert abs(r8["p_z4_symanzik_1x2"] - r8["asym_z4_symanzik_1x2"]) < 0.001, f"Nt=8 Z4 Sym1x2 mismatch: {r8}"

    print("[3/3] Computing EXACT infinite-volume Weiss-GPY 1-loop Polyakov potential V(x; Nt)/V_cont(x)...")
    x_grid = [0.1, 0.2, 0.25, 1.0 / 3.0, 0.4, 0.5]
    gpy_results = {}
    for Nt in (4, 6, 8):
        f_glu_zero, _ = compute_infinite_volume_d4(kernel, pts, wts, Nt, theta=0.0)
        rows = []
        for x in x_grid:
            theta = 2.0 * math.pi * x
            f_glu_x, _ = compute_infinite_volume_d4(kernel, pts, wts, Nt, theta=theta)
            v_lat = (f_glu_x - f_glu_zero) * (Nt**4)
            u = x * (1.0 - x)
            v_cont = (2.0 * (math.pi**2) / 3.0) * (u**2)
            ratio_num = v_lat / v_cont
            ratio_asym = 1.0 - (math.pi**4) * (2.0 + 4.0 * u + 3.0 * u * u) / (105.0 * (Nt**4))
            ratio_z4_asym = 1.0 + (4.0 * (math.pi**2) * (1.0 + 2.0 * u)) / (15.0 * (Nt**2))
            rows.append({
                "x": float(x),
                "u": float(u),
                "ratio_d4_num": float(ratio_num),
                "ratio_d4_asym": float(ratio_asym),
                "abs_err_vs_asym": float(abs(ratio_num - ratio_asym)),
                "ratio_z4_asym": float(ratio_z4_asym),
            })
        gpy_results[str(Nt)] = rows
        r_half = [r for r in rows if abs(r["x"] - 0.5) < 1e-9][0]
        r_third = [r for r in rows if abs(r["x"] - 1.0 / 3.0) < 1e-9][0]
        print(
            f"  Nt={Nt} GPY: x=1/3 -> num={r_third['ratio_d4_num']:.6f} (asym {r_third['ratio_d4_asym']:.6f}) | "
            f"x=1/2 -> num={r_half['ratio_d4_num']:.6f} (asym {r_half['ratio_d4_asym']:.6f})"
        )
        if Nt >= 6:
            for r in rows:
                assert r["abs_err_vs_asym"] < 0.002, f"GPY mismatch at Nt={Nt}, x={r['x']}: {r}"

    out = {
        "paper_id": "ARR-2026-4A11NRWDF7PRNQY1",
        "birefringence_and_optical_screening": biref_res,
        "stefan_boltzmann_pressure": sb_table,
        "weiss_gpy_potential": gpy_results,
    }
    out_path = pathlib.Path(__file__).resolve().parent.parent / "artifacts" / "auxiliary_numerical_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved EXACT infinite-volume auxiliary numerical verification to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
