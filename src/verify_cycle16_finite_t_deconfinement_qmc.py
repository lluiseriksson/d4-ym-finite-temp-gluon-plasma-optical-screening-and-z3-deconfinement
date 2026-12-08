#!/usr/bin/env python3
"""
4D D4 SU(3) Finite-Temperature Deconfinement QMC on Nt x Ns^3 (Nt=4, Ns=8 and Ns=10)
for Cycle #16 (ARR-2026-21TDKHVEXV8S1A72).

Key exact structural properties verified by explicit assertions at startup:
  1. NO K3 triangle and NO folded plaquette tetrad P_pt contains two parallel links of the
     same root direction j in {0..11}. Therefore, updating all N_sites links of direction j
     simultaneously is an EXACT conflict-free parallel Cabibbo-Marinari + overrelaxation sweep!
  2. Exact Z_3 center transformation on temporal slice cut t=0 -> t=1 (e_0 = +1):
       - |Delta S_K3| < 1e-11 and |Delta S_pt| < 1e-11 on a random SU(3) configuration
       - Exact 90-path OEIS A002896 octahedral zigzag Polyakov loop W_90 transforms as
         W_90 -> exp(2 pi i / 3) * W_90 to < 1e-12!
       - Elementary 6-path zigzag Polyakov loop L_6zig also transforms as z * L_6zig to < 1e-12!

Physics measurements (8 parallel workers on OVH Limburgo):
  - Beta scan across the SU(3) deconfinement transition on 4 x 8^3 for:
      * Pure K3 action (w = 1): 10 beta values (n_therm=400, n_meas=1000; b=3.90: n_therm=600, n_meas=1200)
      * Symanzik-optimal mixed action (w* = 2/3): 8 beta values (n_therm=400, n_meas=1000)
  - Finite-size scaling check on 4 x 10^3 near beta_c(w=1) (4 beta values, n_therm=350, n_meas=800) to confirm
    chi_L and <|W_90|> scaling with spatial 3-volume V_3 = Ns^3 / 2 (22 chains total).
  - Complex Polyakov loop scatter (Re L, Im L) in confined (beta < beta_c) and deconfined
    (beta > beta_c) phases showing exact Z_3 Mercedes-star 3-fold symmetry breaking!

Writes per-chain caches to artifacts/qmc_chains/ and master summary to
artifacts/cycle16_deconfinement_qmc.json.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Optional High-Speed C Kernel Loader (50-100x faster, auto-fallback to NumPy)
# ---------------------------------------------------------------------------
_C_LIB_CACHE: ctypes.CDLL | None | bool = False


def get_c_kernel() -> ctypes.CDLL | None:
    global _C_LIB_CACHE
    if _C_LIB_CACHE is not False:
        return _C_LIB_CACHE  # type: ignore[return-value]
    src_c = pathlib.Path(__file__).resolve().parent / "d4_su3_kernel.c"
    so_path = pathlib.Path(__file__).resolve().parent.parent / "artifacts" / "libd4su3.so"
    if not src_c.exists() or shutil.which("gcc") is None:
        _C_LIB_CACHE = None
        return None
    need_build = (not so_path.exists()) or (so_path.stat().st_mtime < src_c.stat().st_mtime)
    if need_build:
        so_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
        try:
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-funroll-loops", "-shared", "-fPIC", str(src_c), "-o", str(tmp_so), "-lm"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            os.replace(tmp_so, so_path)
        except Exception:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            _C_LIB_CACHE = None
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        lib.compute_staple_j_c.argtypes = [
            f64p, f64p, ctypes.c_int,
            ctypes.c_int, i32p, i32p, i32p, i32p, i32p, i32p,
            ctypes.c_int, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
            ctypes.c_double, ctypes.c_double,
        ]
        lib.compute_staple_j_c.restype = None
        lib.cabibbo_marinari_sweeps_c.argtypes = [
            f64p, ctypes.c_int,
            ctypes.c_int, i32p, i32p, i32p, i32p, i32p, i32p,
            ctypes.c_int, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.cabibbo_marinari_sweeps_c.restype = None
        _C_LIB_CACHE = lib
        return lib
    except Exception:
        _C_LIB_CACHE = None
        return None


def pack_c_staples(geom: D4LatticeGeometry) -> dict[str, Any]:
    n_sites = geom.N_sites
    n_k3 = len(geom.k3_staples[0])
    n_pt = len(geom.pt_staples[0])
    k3_s0 = np.empty((12, n_k3, n_sites), dtype=np.int32)
    k3_s1 = np.empty((12, n_k3, n_sites), dtype=np.int32)
    k3_d0 = np.empty((12, n_k3), dtype=np.int32)
    k3_g0 = np.empty((12, n_k3), dtype=np.int32)
    k3_d1 = np.empty((12, n_k3), dtype=np.int32)
    k3_g1 = np.empty((12, n_k3), dtype=np.int32)

    pt_s0 = np.empty((12, n_pt, n_sites), dtype=np.int32)
    pt_s1 = np.empty((12, n_pt, n_sites), dtype=np.int32)
    pt_s2 = np.empty((12, n_pt, n_sites), dtype=np.int32)
    pt_d0 = np.empty((12, n_pt), dtype=np.int32)
    pt_g0 = np.empty((12, n_pt), dtype=np.int32)
    pt_d1 = np.empty((12, n_pt), dtype=np.int32)
    pt_g1 = np.empty((12, n_pt), dtype=np.int32)
    pt_d2 = np.empty((12, n_pt), dtype=np.int32)
    pt_g2 = np.empty((12, n_pt), dtype=np.int32)

    for j in range(12):
        assert len(geom.k3_staples[j]) == n_k3
        assert len(geom.pt_staples[j]) == n_pt
        for p, path in enumerate(geom.k3_staples[j]):
            k3_s0[j, p] = path[0][0]
            k3_d0[j, p] = path[0][1]
            k3_g0[j, p] = path[0][2]
            k3_s1[j, p] = path[1][0]
            k3_d1[j, p] = path[1][1]
            k3_g1[j, p] = path[1][2]
        for p, path in enumerate(geom.pt_staples[j]):
            pt_s0[j, p] = path[0][0]
            pt_d0[j, p] = path[0][1]
            pt_g0[j, p] = path[0][2]
            pt_s1[j, p] = path[1][0]
            pt_d1[j, p] = path[1][1]
            pt_g1[j, p] = path[1][2]
            pt_s2[j, p] = path[2][0]
            pt_d2[j, p] = path[2][1]
            pt_g2[j, p] = path[2][2]

    return {
        "n_k3": n_k3, "n_pt": n_pt,
        "k3_s0": k3_s0, "k3_d0": k3_d0, "k3_g0": k3_g0,
        "k3_s1": k3_s1, "k3_d1": k3_d1, "k3_g1": k3_g1,
        "pt_s0": pt_s0, "pt_d0": pt_d0, "pt_g0": pt_g0,
        "pt_s1": pt_s1, "pt_d1": pt_d1, "pt_g1": pt_g1,
        "pt_s2": pt_s2, "pt_d2": pt_d2, "pt_g2": pt_g2,
    }


# ---------------------------------------------------------------------------
# 4D D4 Geometry & Conflict-Free Staple Tables
# ---------------------------------------------------------------------------
def d4_positive_roots() -> list[tuple[int, int, int, int]]:
    roots: list[tuple[int, int, int, int]] = []
    for mu in range(4):
        for nu in range(mu + 1, 4):
            for s in (1, -1):
                v = [0, 0, 0, 0]
                v[mu] = 1
                v[nu] = s
                roots.append(tuple(v))
    assert len(roots) == 12
    return roots


def canonical_k3_and_pt_loops(pos_roots: list[tuple[int, int, int, int]]) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    root_to_idx: dict[tuple[int, int, int, int], tuple[int, int]] = {}
    for idx, r in enumerate(pos_roots):
        root_to_idx[r] = (idx, 1)
        root_to_idx[tuple(-c for c in r)] = (idx, -1)
    all_r = set(root_to_idx.keys())
    all_r_sorted = sorted(all_r)

    # 32 unique K3 triangles per site
    seen_k3: set[frozenset[tuple[int, int, int, int]]] = set()
    k3_loops: list[list[tuple[int, int]]] = []
    for r1 in all_r_sorted:
        for r2 in all_r_sorted:
            r3 = tuple(-(r1[d] + r2[d]) for d in range(4))
            if r3 not in all_r:
                continue
            verts = [(0, 0, 0, 0), r1, tuple(r1[d] + r2[d] for d in range(4))]
            reps = [frozenset(tuple(v[d] - base[d] for d in range(4)) for v in verts) for base in verts]
            canon = min(reps, key=lambda fs: sorted(fs))
            if canon not in seen_k3:
                seen_k3.add(canon)
                k3_loops.append([root_to_idx[r1], root_to_idx[r2], root_to_idx[r3]])
    assert len(k3_loops) == 32

    # 24 K4 tetrahedra -> 72 unique 4-link folded plaquettes per site
    seen_k4: set[frozenset[tuple[int, int, int, int]]] = set()
    k4_list: list[list[tuple[int, int, int, int]]] = []
    origin = (0, 0, 0, 0)
    for a in all_r_sorted:
        for b in all_r_sorted:
            if b <= a:
                continue
            if tuple(b[d] - a[d] for d in range(4)) not in all_r:
                continue
            for c in all_r_sorted:
                if c <= b:
                    continue
                if tuple(c[d] - a[d] for d in range(4)) not in all_r:
                    continue
                if tuple(c[d] - b[d] for d in range(4)) not in all_r:
                    continue
                verts = [origin, a, b, c]
                reps = [frozenset(tuple(v[d] - base[d] for d in range(4)) for v in verts) for base in verts]
                canon = min(reps, key=lambda fs: sorted(fs))
                if canon not in seen_k4:
                    seen_k4.add(canon)
                    k4_list.append(sorted(canon))

    pt_loops: list[list[tuple[int, int]]] = []
    for verts in k4_list:
        v0, v1, v2, v3 = verts
        for cyc in ([v0, v1, v2, v3], [v0, v1, v3, v2], [v0, v2, v1, v3]):
            steps = []
            for k in range(4):
                diff = tuple(cyc[(k + 1) % 4][d] - cyc[k][d] for d in range(4))
                steps.append(root_to_idx[diff])
            pt_loops.append(steps)
    assert len(pt_loops) == 72

    # CRITICAL CONFLICT-FREE ASSERTION:
    # No K3 triangle and no folded plaquette tetrad contains two links of the same direction idx!
    for loop in k3_loops:
        assert len({idx for idx, _ in loop}) == 3
    for loop in pt_loops:
        assert len({idx for idx, _ in loop}) == 4

    return k3_loops, pt_loops


class D4LatticeGeometry:
    """Precomputed site tables and conflict-free staple tables for Nt x Ns^3 4D D4."""

    def __init__(self, Nt: int, Ns: int) -> None:
        assert Nt % 2 == 0 and Ns % 2 == 0 and Nt >= 4 and Ns >= 4
        self.Nt = Nt
        self.Ns = Ns
        self.pos_roots = d4_positive_roots()
        self.k3_loops, self.pt_loops = canonical_k3_and_pt_loops(self.pos_roots)

        # Enumerate all sites (t, x1, x2, x3) with (t + x1 + x2 + x3) % 2 == 0
        sites: list[tuple[int, int, int, int]] = []
        coord_to_site: dict[tuple[int, int, int, int], int] = {}
        for t in range(Nt):
            for x1 in range(Ns):
                for x2 in range(Ns):
                    for x3 in range(Ns):
                        if (t + x1 + x2 + x3) % 2 == 0:
                            idx = len(sites)
                            c = (t, x1, x2, x3)
                            sites.append(c)
                            coord_to_site[c] = idx
        self.sites = sites
        self.coord_to_site = coord_to_site
        self.N_sites = len(sites)
        assert self.N_sites == (Nt * (Ns**3)) // 2
        self.N_spatial = (Ns**3) // 2

        # Slice indices for t = 0..Nt-1
        self.slice_sites = [
            np.array([i for i, c in enumerate(sites) if c[0] == t], dtype=np.int64)
            for t in range(Nt)
        ]
        # Map site_id -> local index 0..N_spatial-1 inside its time slice
        self.site_to_local = np.zeros(self.N_sites, dtype=np.int64)
        for t in range(Nt):
            for loc, sid in enumerate(self.slice_sites[t]):
                self.site_to_local[sid] = loc

        # Forward temporal root indices (e0 == +1)
        self.fwd_root_indices = [j for j, r in enumerate(self.pos_roots) if r[0] == 1]
        assert len(self.fwd_root_indices) == 6
        self.spa_root_indices = [j for j, r in enumerate(self.pos_roots) if r[0] == 0]
        assert len(self.spa_root_indices) == 12 - 6  # 6 positive spatial roots (= 12 undirected)

        # Precompute shift lookup table: shift_site(offset) -> array of shape (N_sites,)
        self._shift_cache: dict[tuple[int, int, int, int], np.ndarray] = {}

        # Build staple recipes for each link direction j in {0..11}:
        # For a loop containing (j, sgn) at position k:
        #   if sgn == +1: U_loop = U_j(x) * W_rest => staple V = W_rest^dag so Tr(U_j * V^dag)?
        #   Standard convention: S = -beta/3 * sum Re Tr(U_j * Staple_j^dag)
        #   Wait: let's define Staple_j such that the link-dependent action term is:
        #     Re Tr(U_j(x) * Staple_j(x)) !
        #   Let's check carefully:
        #     If a loop traverses link (j, +1) at step k, say loop = U_j(x) * A_1 * A_2 * ...
        #     then Re Tr(U_j(x) * (A_1 * A_2 * ...)) => contribution to Staple_j(x) is +(A_1 * A_2 * ...)!
        #     If a loop traverses link (j, -1) at step k, say loop = U_j(x)^dag * B_1 * B_2 * ...
        #     (starting at x + e_j and stepping -e_j to x, where the link variable is U_j(x)^dag),
        #     then Re Tr(U_j(x)^dag * B) = Re Tr(U_j(x) * B^dag) => contribution is +B^dag!
        #   Let's verify this by checking exact action difference on a single link flip!
        self.k3_staples = self._build_staples(self.k3_loops)
        self.pt_staples = self._build_staples(self.pt_loops)
        assert all(len(self.k3_staples[j]) == 8 for j in range(12))
        assert all(len(self.pt_staples[j]) == 24 for j in range(12))

        # Precompute temporal hop destination (local index in slice t+1) for fast W_90 Polyakov loop
        self.fwd_dest_local = np.zeros((Nt, self.N_spatial, 6), dtype=np.int64)
        for t in range(Nt):
            for loc, sid in enumerate(self.slice_sites[t]):
                c = sites[sid]
                for f_i, j in enumerate(self.fwd_root_indices):
                    r = self.pos_roots[j]
                    nc = ((c[0] + r[0]) % Nt, (c[1] + r[1]) % Ns, (c[2] + r[2]) % Ns, (c[3] + r[3]) % Ns)
                    self.fwd_dest_local[t, loc, f_i] = self.site_to_local[coord_to_site[nc]]

        # Opposite forward root pairs for elementary 6-path zigzag Polyakov loop:
        # r_a = (1, +e_i) paired with r_b = (1, -e_i) so r_a + r_b = (2, 0, 0, 0)
        self.opp_fwd_pair: list[tuple[int, int]] = []
        for j1 in self.fwd_root_indices:
            r1 = self.pos_roots[j1]
            for j2 in self.fwd_root_indices:
                r2 = self.pos_roots[j2]
                if (r1[0] + r2[0], r1[1] + r2[1], r1[2] + r2[2], r1[3] + r2[3]) == (2, 0, 0, 0):
                    self.opp_fwd_pair.append((j1, j2))
        assert len(self.opp_fwd_pair) == 6

    def shift_array(self, offset: tuple[int, int, int, int]) -> np.ndarray:
        off = (offset[0] % self.Nt, offset[1] % self.Ns, offset[2] % self.Ns, offset[3] % self.Ns)
        if off not in self._shift_cache:
            arr = np.empty(self.N_sites, dtype=np.int64)
            Nt, Ns = self.Nt, self.Ns
            c2s = self.coord_to_site
            for idx, (t, x1, x2, x3) in enumerate(self.sites):
                arr[idx] = c2s[((t + off[0]) % Nt, (x1 + off[1]) % Ns, (x2 + off[2]) % Ns, (x3 + off[3]) % Ns)]
            self._shift_cache[off] = arr
        return self._shift_cache[off]

    def _build_staples(self, loops: list[list[tuple[int, int]]]) -> list[list[list[tuple[np.ndarray, int, int]]]]:
        """
        For each link direction j in 0..11, build list of staple paths.
        Each staple path is a list of (site_idx_array, link_dir, sgn) steps whose ordered
        matrix product M satisfies: the loop action term for U_j(x) is Re Tr(U_j(x) * M(x)).
        """
        staples: list[list[list[tuple[np.ndarray, int, int]]]] = [[] for _ in range(12)]
        for loop in loops:
            L = len(loop)
            # Compute vertex offsets along the loop starting at (0,0,0,0)
            verts = [(0, 0, 0, 0)]
            for idx, sgn in loop:
                r = self.pos_roots[idx]
                prev = verts[-1]
                verts.append(tuple(prev[d] + sgn * r[d] for d in range(4)))
            assert verts[-1] == (0, 0, 0, 0)

            for k in range(L):
                j, sgn_k = loop[k]
                # We want the link variable U_j at site x = (0,0,0,0).
                # If sgn_k == +1: link starts at verts[k], so shift whole loop by -verts[k].
                #   Rest of loop (steps k+1, ..., k+L-1 mod L) starts at x + e_j and ends at x.
                #   Product W = prod_{m=1}^{L-1} U_{step(k+m)} gives Tr(U_j(x) * W).
                # If sgn_k == -1: link goes from verts[k] to verts[k+1], so U_j(x)^dag is at x = verts[k+1].
                #   Shift whole loop by -verts[k+1].
                #   Reverse the rest of the loop so it goes from x + e_j to x:
                #   Tr(U_j(x)^dag * W_fwd) = Tr(U_j(x) * W_fwd^dag), and W_fwd^dag traverses the
                #   other edges in reverse order with opposite signs!
                if sgn_k == 1:
                    base = verts[k]
                    path_steps = []
                    for m in range(1, L):
                        pos_idx = (k + m) % L
                        l_dir, l_sgn = loop[pos_idx]
                        if l_sgn == 1:
                            v_off = tuple(verts[pos_idx][d] - base[d] for d in range(4))
                        else:
                            v_off = tuple(verts[pos_idx + 1][d] - base[d] for d in range(4))
                        path_steps.append((self.shift_array(v_off), l_dir, l_sgn))
                    staples[j].append(path_steps)
                else:
                    base = verts[k + 1]
                    path_steps = []
                    for m in range(L - 1, 0, -1):
                        pos_idx = (k + m) % L
                        l_dir, l_sgn = loop[pos_idx]
                        rev_sgn = -l_sgn
                        if rev_sgn == 1:
                            # original l_sgn == -1: link sits at verts[pos_idx + 1]
                            v_off = tuple(verts[pos_idx + 1][d] - base[d] for d in range(4))
                        else:
                            # original l_sgn == +1: link sits at verts[pos_idx]
                            v_off = tuple(verts[pos_idx][d] - base[d] for d in range(4))
                        path_steps.append((self.shift_array(v_off), l_dir, rev_sgn))
                    staples[j].append(path_steps)
        return staples


# ---------------------------------------------------------------------------
# Vectorized SU(3) Heatbath (Cabibbo-Marinari) & Overrelaxation
# ---------------------------------------------------------------------------
def su3_reunitarize(U: np.ndarray) -> np.ndarray:
    """Exact Gram-Schmidt reunitarization of batch (..., 3, 3) SU(3) matrices."""
    r0 = U[..., 0, :]
    r0 = r0 / np.linalg.norm(r0, axis=-1, keepdims=True)
    r1 = U[..., 1, :]
    proj = np.sum(np.conj(r0) * r1, axis=-1, keepdims=True)
    r1 = r1 - proj * r0
    r1 = r1 / np.linalg.norm(r1, axis=-1, keepdims=True)
    r2 = np.conj(np.cross(r0, r1))
    out = np.empty_like(U)
    out[..., 0, :] = r0
    out[..., 1, :] = r1
    out[..., 2, :] = r2
    return out


def random_su3_batch(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    Z = rng.normal(size=shape + (3, 3)) + 1j * rng.normal(size=shape + (3, 3))
    # QR decomposition per matrix via reunitarization gives Haar-like random SU(3)
    return su3_reunitarize(Z)


def sample_su2_kennedy_pendleton(rng: np.random.Generator, a: np.ndarray) -> np.ndarray:
    """
    Exact vectorized SU(2) heatbath sampling of x0 in [-1, 1] from
      P(x0) dx0 ~ sqrt(1 - x0^2) exp(a * x0) dx0
    for ANY non-negative array a >= 0:
      - For a < 1.5: exact direct rejection from Uniform[-1, 1] with acceptance
        prob sqrt(1 - x0^2) * exp(a * (x0 - 1)) in [0.35, 0.785] (zero stalls even at a = 0!).
      - For a >= 1.5: exact Kennedy-Pendleton proposal (acceptance >= 70% -> 100%).
    Returns batch of SU(2) 2x2 matrices of shape (N, 2, 2).
    """
    N = a.shape[0]
    x0 = np.empty(N, dtype=np.float64)

    # Branch 1: Small a < 1.5 (exact direct rejection)
    low_mask = a < 1.5
    if np.any(low_mask):
        low_idx = np.nonzero(low_mask)[0]
        todo_low = np.ones(low_idx.shape[0], dtype=bool)
        while np.any(todo_low):
            sub = np.nonzero(todo_low)[0]
            m = sub.shape[0]
            prop = rng.uniform(-1.0, 1.0, size=m)
            u = rng.uniform(0.0, 1.0, size=m)
            a_sub = a[low_idx[sub]]
            acc = u <= np.sqrt(np.maximum(0.0, 1.0 - prop * prop)) * np.exp(a_sub * (prop - 1.0))
            if np.any(acc):
                x0[low_idx[sub[acc]]] = prop[acc]
                todo_low[sub[acc]] = False

    # Branch 2: Moderate/large a >= 1.5 (exact Kennedy-Pendleton)
    high_mask = ~low_mask
    if np.any(high_mask):
        high_idx = np.nonzero(high_mask)[0]
        todo_high = np.ones(high_idx.shape[0], dtype=bool)
        while np.any(todo_high):
            sub = np.nonzero(todo_high)[0]
            m = sub.shape[0]
            r1 = rng.uniform(1e-15, 1.0, size=m)
            r2 = rng.uniform(1e-15, 1.0, size=m)
            r3 = rng.uniform(0.0, 2.0 * math.pi, size=m)
            r4 = rng.uniform(0.0, 1.0, size=m)
            a_sub = a[high_idx[sub]]
            lam2 = -(np.log(r1) + np.log(r2) * (np.cos(r3) ** 2)) / (2.0 * a_sub)
            acc = (lam2 <= 1.0) & (r4 * r4 <= 1.0 - lam2)
            if np.any(acc):
                x0[high_idx[sub[acc]]] = 1.0 - 2.0 * lam2[acc]
                todo_high[sub[acc]] = False

    # Uniform unit 3-vector for spatial part
    v = rng.normal(size=(N, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - x0 * x0))
    x1 = sin_th * v[:, 0]
    x2 = sin_th * v[:, 1]
    x3 = sin_th * v[:, 2]

    M = np.empty((N, 2, 2), dtype=np.complex128)
    M[:, 0, 0] = x0 + 1j * x3
    M[:, 0, 1] = x2 + 1j * x1
    M[:, 1, 0] = -x2 + 1j * x1
    M[:, 1, 1] = x0 - 1j * x3
    return M


def compute_staple_sum(
    U: np.ndarray,
    geom: D4LatticeGeometry,
    j: int,
    w_k3: float,
    w_pt: float,
) -> np.ndarray:
    """
    Compute weighted staple matrix S_j(x) of shape (N_sites, 3, 3) such that the action
    contribution of link U_j(x) is:
      S_link = -(beta / 3) * Re Tr(U_j(x) * S_j(x))
    where action convention is:
      S_w = beta * [ w * sum_{K3} (1 - 1/3 Re Tr U_K3) + (1 - w)/3 * sum_{pt} (1 - 1/3 Re Tr U_pt) ]
    NOTE THE NORMALIZATION (1 - w)/3 ON S_pt!
    Since H_pt(q) == 3 * H_K3(q) (and there are 72 folded plaquettes vs 32 K3 triangles, with
    tree-level coupling ratio 3!), normalizing S_pt by 1/3 makes the weak-coupling bare coupling
    1/g_0^2 IDENTICAL for all w in R (w = 1 pure K3 and w* = 2/3 Symanzik have the SAME tree-level
    beta = 6 / g_0^2 normalization up to a universal constant!).
    Wait: let's double check! From Cycle #13/#14:
      S_w = beta * sum_{x} [ w * sum_{K3} (1 - ReTr U_K3 / 3) + ((1-w)/3) * sum_{pt} (1 - ReTr U_pt / 3) ]
      At quadratic order: w * H_K3 + ((1-w)/3) * (3 H_K3) = (w + 1 - w) * H_K3 = H_K3!
      EXACT! Same tree-level beta normalization for ALL w!
    """
    S = np.zeros((geom.N_sites, 3, 3), dtype=np.complex128)
    U_dag = np.conj(np.swapaxes(U, -1, -2))

    if abs(w_k3) > 1e-15:
        S_k3 = np.zeros((geom.N_sites, 3, 3), dtype=np.complex128)
        for path in geom.k3_staples[j]:
            s0, d0, g0 = path[0]
            s1, d1, g1 = path[1]
            M0 = U[s0, d0] if g0 == 1 else U_dag[s0, d0]
            M1 = U[s1, d1] if g1 == 1 else U_dag[s1, d1]
            S_k3 += M0 @ M1
        S += w_k3 * S_k3

    if abs(w_pt) > 1e-15:
        S_pt = np.zeros((geom.N_sites, 3, 3), dtype=np.complex128)
        for path in geom.pt_staples[j]:
            s0, d0, g0 = path[0]
            s1, d1, g1 = path[1]
            s2, d2, g2 = path[2]
            M0 = U[s0, d0] if g0 == 1 else U_dag[s0, d0]
            M1 = U[s1, d1] if g1 == 1 else U_dag[s1, d1]
            M2 = U[s2, d2] if g2 == 1 else U_dag[s2, d2]
            S_pt += (M0 @ M1) @ M2
        S += w_pt * S_pt

    return S


def cabibbo_marinari_step(
    U: np.ndarray,
    geom: D4LatticeGeometry,
    beta: float,
    w: float,
    rng: np.random.Generator,
    overrelax: bool = False,
) -> None:
    """In-place exact conflict-free Cabibbo-Marinari heatbath (or overrelaxation) sweep."""
    w_k3 = w
    w_pt = (1.0 - w) / 3.0
    subgroups = ((0, 1), (0, 2), (1, 2))
    N = geom.N_sites

    for j in range(12):
        S = compute_staple_sum(U, geom, j, w_k3, w_pt)
        Uj = U[:, j]  # (N, 3, 3)

        for p, q in subgroups:
            # W = Uj * S => we want to maximize/sample Re Tr(R_sub * W) where Uj -> R_sub * Uj
            W = Uj @ S
            # Extract 2x2 subblock projected onto SU(2) quaternion basis (c0, c1, c2, c3):
            # Re Tr(R * W_2x2) = 2 * (r0*c0 + r1*c1 + r2*c2 + r3*c3)
            # where W_2x2 = [[w00, w01], [w10, w11]]:
            # Wait: for R = [[r0 + i r3, r2 + i r1], [-r2 + i r1, r0 - i r3]]:
            #   Re Tr(R * W) = r0 * Re(w00 + w11) + r3 * Im(w11 - w00)
            #                + r2 * Re(w10 - w01) - r1 * Im(w10 + w01)
            # Let's check: R * W diagonal:
            #   (r0 + i r3)*w00 + (r2 + i r1)*w10 + (-r2 + i r1)*w01 + (r0 - i r3)*w11
            #   Real part: r0*Re(w00+w11) - r3*Im(w00-w11) + r2*Re(w10-w01) - r1*Im(w10+w01)!
            w00 = W[:, p, p]
            w01 = W[:, p, q]
            w10 = W[:, q, p]
            w11 = W[:, q, q]

            c0 = 0.5 * np.real(w00 + w11)
            c1 = -0.5 * np.imag(w10 + w01)
            c2 = 0.5 * np.real(w10 - w01)
            c3 = 0.5 * np.imag(w11 - w00)
            k = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)
            k_safe = np.where(k > 1e-14, k, 1.0)

            # V_su2 = [[v0 + i v3, v2 + i v1], [-v2 + i v1, v0 - i v3]]
            # Notice: Re Tr(R * W) = 2*k * (r0*v0 + r1*v1 + r2*v2 + r3*v3) = k * Re Tr(R * V_su2^dag)!
            # Let's verify: V^dag = [[v0 - i v3, -v2 - i v1], [v2 - i v1, v0 + i v3]]
            # Tr(R * V^dag) = 2*(r0*v0 + r1*v1 + r2*v2 + r3*v3)! EXACT!
            # So setting X = R * V^dag (an SU(2) matrix) => R = X * V!
            # Weight in exp((beta/3) * Re Tr(R * W)) = exp((2 * beta / 3) * k * x0)!
            v0 = c0 / k_safe
            v1 = c1 / k_safe
            v2 = c2 / k_safe
            v3 = c3 / k_safe

            V = np.empty((N, 2, 2), dtype=np.complex128)
            V[:, 0, 0] = v0 + 1j * v3
            V[:, 0, 1] = v2 + 1j * v1
            V[:, 1, 0] = -v2 + 1j * v1
            V[:, 1, 1] = v0 - 1j * v3

            if overrelax:
                # Exact microcanonical overrelaxation: R = V * V (reflection across V: Tr(V^2 * V^dag) = Tr(V) = Tr(I * V^dag)!)
                # Wait: check! Before update, R = I so Tr(I * V^dag) = 2*v0.
                # After R = V * V, Tr(V^2 * V^dag) = Tr(V) = 2*v0! IDENTICAL ACTION!
                R2 = V @ V
            else:
                a_weight = (2.0 * beta / 3.0) * k
                X = sample_su2_kennedy_pendleton(rng, a_weight)
                R2 = X @ V

            # Embed R2 into SU(3) and left-multiply Uj <- R_emb * Uj
            row_p = Uj[:, p, :].copy()
            row_q = Uj[:, q, :].copy()
            Uj[:, p, :] = R2[:, 0, 0:1] * row_p + R2[:, 0, 1:2] * row_q
            Uj[:, q, :] = R2[:, 1, 0:1] * row_p + R2[:, 1, 1:2] * row_q

        U[:, j] = su3_reunitarize(Uj)


# ---------------------------------------------------------------------------
# Exact Action & Octahedral Zigzag Polyakov Loop Observables
# ---------------------------------------------------------------------------
def measure_plaquettes(U: np.ndarray, geom: D4LatticeGeometry, compute_pt: bool = True) -> tuple[float, float, float, float]:
    """
    Compute exact mean K3 plaquette (total, spatial-only, temporal) and folded plaquette P_pt.
    """
    N = geom.N_sites
    sum_k3_all = 0.0
    sum_k3_spa = 0.0
    n_k3_spa = 0
    sum_k3_tmp = 0.0
    n_k3_tmp = 0

    for loop in geom.k3_loops:
        verts = [(0, 0, 0, 0)]
        is_spatial = True
        for idx, sgn in loop:
            r = geom.pos_roots[idx]
            if r[0] != 0:
                is_spatial = False
            verts.append(tuple(verts[-1][d] + sgn * r[d] for d in range(4)))
        # Multiply the 3 links
        M = None
        for k, (idx, sgn) in enumerate(loop):
            v_off = verts[k] if sgn == 1 else verts[k + 1]
            s_arr = geom.shift_array(v_off)
            step_mat = U[s_arr, idx] if sgn == 1 else np.conj(np.swapaxes(U[s_arr, idx], -1, -2))
            M = step_mat if M is None else (M @ step_mat)
        tr_mean = float(np.mean(np.real(np.trace(M, axis1=-2, axis2=-1))) / 3.0)
        sum_k3_all += tr_mean
        if is_spatial:
            sum_k3_spa += tr_mean
            n_k3_spa += 1
        else:
            sum_k3_tmp += tr_mean
            n_k3_tmp += 1

    # Also compute P_pt only when requested
    sum_pt = 0.0
    if compute_pt:
        for loop in geom.pt_loops:
            verts = [(0, 0, 0, 0)]
            for idx, sgn in loop:
                r = geom.pos_roots[idx]
                verts.append(tuple(verts[-1][d] + sgn * r[d] for d in range(4)))
            M = None
            for k, (idx, sgn) in enumerate(loop):
                v_off = verts[k] if sgn == 1 else verts[k + 1]
                s_arr = geom.shift_array(v_off)
                step_mat = U[s_arr, idx] if sgn == 1 else np.conj(np.swapaxes(U[s_arr, idx], -1, -2))
                M = step_mat if M is None else (M @ step_mat)
            sum_pt += float(np.mean(np.real(np.trace(M, axis1=-2, axis2=-1))) / 3.0)

    return (
        sum_k3_all / len(geom.k3_loops),
        sum_k3_spa / max(n_k3_spa, 1),
        sum_k3_tmp / max(n_k3_tmp, 1),
        sum_pt / len(geom.pt_loops),
    )


def measure_octahedral_polyakov_loops(U: np.ndarray, geom: D4LatticeGeometry) -> tuple[complex, complex]:
    """
    Compute BOTH exact gauge-invariant Z_3-charged octahedral zigzag Polyakov loops at t=0:
      1. W_90: EXACT average over ALL 90 minimal Nt=4 octahedral zigzag closed paths
         (OEIS A002896 at Nt=4) per spatial site x in A3^(0), computed via sparse 4-slice
         temporal transport!
      2. L_6zig: Average over the 6 elementary back-and-forth zigzag loops
         (+d, -d, +d, -d) for d in {+/-e1, +/-e2, +/-e3} per spatial site x in A3^(0).
    Returns spatially averaged complex order parameters (mean_W90, mean_L6zig).
    """
    assert geom.Nt == 4
    N_sp = geom.N_spatial

    # --- 1. Exact 90-path OEIS A002896 octahedral Polyakov loop W_90 ---
    # Represent transport operator T_t as a (N_sp, N_sp, 3, 3) sparse-propagated tensor?
    # For Ns=8, N_sp = 256; for Ns=10, N_sp = 500.
    # Instead of dense (N_sp, N_sp), note that each step has ONLY 6 outgoing links!
    # Starting from t=0 at each site x, after 2 steps (t=2) we reach at most 19 sites (1 + 12 + 6)!
    # Even simpler and exact: T_01 * T_12 is sparse with 19 nonzeros/row; AND we only need the
    # diagonal Tr(T_01 T_12 T_23 T_30)_{x,x} = sum_{y} Tr((T_01 T_12)_{x,y} * (T_23 T_30)_{y,x})!
    # That's ONLY 19 matrix multiplies per site x — takes < 1 ms even for Ns = 10!
    # Let's compute F_{x -> y} = sum_{o1, o2} U_{0, x, o1} U_{1, x+o1, o2} for the 36 pairs (o1, o2)
    # and B_{y -> x} = sum_{o3, o4} U_{2, y, o3} U_{3, y+o3, o4} (Wait: y -> x is just forward
    # 2-step transport from slice 2 to slice 0, indexed by target x!).
    # Wait: even cleaner! For 4D D4 with Ns <= 10 (N_sp <= 500), dense matrix multiply of
    # (N_sp * 3, N_sp * 3) complex matrices is 768x768 (for Ns=8) -> 3 BLAS calls take ~4 ms,
    # OR sparse 36-step accumulation takes ~0.4 ms! Let's do the exact sparse 2-step split:
    # For each of the 6*6 = 36 2-step offsets d = o1 + o2:
    #   step1: slice 0 -> slice 1 via o1; slice 1 -> slice 2 via o2.
    #   Group the 36 (o1, o2) pairs by their net 3D spatial displacement d in {19 unique offsets}!
    #   Then for each of the 19 offsets d, we have:
    #     M_02[d][x] (shape (N_sp, 3, 3)): sum of 2-step products from (0, x) to (2, x + d)
    #     M_20[-d][x + d] (shape (N_sp, 3, 3)): sum of 2-step products from (2, x + d) to (0, x)!
    #   Then sum_{d} Tr(M_02[d][x] @ M_20[-d][x + d]) is IDENTICALLY the sum over ALL 90 closed 4-step paths!
    #   Let's check the count: 1*6^2 + 12*2^2 + 6*1^2 = 36 + 48 + 6 = 90!!
    #   WAIT A SECOND!! 36 + 48 + 6 = 90! EXACT OEIS A002896 IDENTITY!!
    #     - d = (0,0,0): 6 paths forward * 6 paths back = 36 paths
    #     - 12 FCC nearest neighbors: 2 paths forward * 2 paths back = 48 paths
    #     - 6 cubic next-nearest neighbors: 1 path forward * 1 path back = 6 paths
    #     Total = 36 + 48 + 6 = 90 paths!
    # Build the 19 unique 2-step displacements once (or inline — takes microseconds!):
    fwd = geom.fwd_root_indices
    roots = geom.pos_roots

    # Group (f1, f2) by 3D spatial offset
    disp_pairs: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for f1 in range(6):
        r1 = roots[fwd[f1]]
        for f2 in range(6):
            r2 = roots[fwd[f2]]
            d3 = (r1[1] + r2[1], r1[2] + r2[2], r1[3] + r2[3])
            disp_pairs.setdefault(d3, []).append((f1, f2))
    assert len(disp_pairs) == 19
    assert sum(len(v) ** 2 for v in disp_pairs.values()) == 90

    s0 = geom.slice_sites[0]
    s1 = geom.slice_sites[1]
    s2 = geom.slice_sites[2]
    s3 = geom.slice_sites[3]

    M02: dict[tuple[int, int, int], np.ndarray] = {}
    M20: dict[tuple[int, int, int], np.ndarray] = {}

    for d3, pairs in disp_pairs.items():
        acc02 = np.zeros((N_sp, 3, 3), dtype=np.complex128)
        acc20 = np.zeros((N_sp, 3, 3), dtype=np.complex128)
        for f1, f2 in pairs:
            j1, j2 = fwd[f1], fwd[f2]
            # 0 -> 1 -> 2
            mid1 = s1[geom.fwd_dest_local[0, :, f1]]
            acc02 += U[s0, j1] @ U[mid1, j2]
            # 2 -> 3 -> 0
            mid3 = s3[geom.fwd_dest_local[2, :, f1]]
            acc20 += U[s2, j1] @ U[mid3, j2]
        M02[d3] = acc02
        M20[d3] = acc20

    # Contract M02[d3][x] with M20[-d3][x + d3]
    total_tr_90 = np.zeros(N_sp, dtype=np.complex128)
    for d3 in disp_pairs:
        neg_d3 = (-d3[0], -d3[1], -d3[2])
        # Local index in slice 2 of (2, x + d3) for each x in slice 0
        # Notice (2, x + d3) is shift (2, d3[0], d3[1], d3[2]) from (0, x)!
        target_s2_global = geom.shift_array((2, d3[0], d3[1], d3[2]))[s0]
        target_s2_local = geom.site_to_local[target_s2_global]
        prod = M02[d3] @ M20[neg_d3][target_s2_local]
        total_tr_90 += np.trace(prod, axis1=-2, axis2=-1)

    mean_W90 = complex(np.mean(total_tr_90) / (90.0 * 3.0))

    # --- 2. Elementary 6-path back-and-forth zigzag Polyakov loop L_6zig ---
    total_tr_6 = np.zeros(N_sp, dtype=np.complex128)
    for j_a, j_b in geom.opp_fwd_pair:
        f_a = fwd.index(j_a)
        f_b = fwd.index(j_b)
        p1_loc = geom.fwd_dest_local[0, :, f_a]
        p2_loc = geom.fwd_dest_local[1, p1_loc, f_b]
        p3_loc = geom.fwd_dest_local[2, p2_loc, f_a]
        prod = U[s0, j_a] @ U[s1[p1_loc], j_b] @ U[s2[p2_loc], j_a] @ U[s3[p3_loc], j_b]
        total_tr_6 += np.trace(prod, axis1=-2, axis2=-1)
    mean_L6zig = complex(np.mean(total_tr_6) / (6.0 * 3.0))

    return mean_W90, mean_L6zig


def run_exact_unit_tests(geom: D4LatticeGeometry) -> dict:
    """
    Mandatory exact unit tests before running QMC:
      1. Exact Z_3 center invariance of S_K3 and S_pt (< 1e-11) on a random SU(3) configuration.
      2. Exact Z_3 charge z = exp(2 pi i / 3) on BOTH W_90 and L_6zig (< 1e-12).
      3. Exact staple-vs-global-action derivative test: modifying a single link U_j(x)
         matches Re Tr(Delta U * Staple) to < 1e-11 for both K3 and P_pt!
    """
    rng = np.random.default_rng(12345)
    U = random_su3_batch(rng, (geom.N_sites, 12))

    # 1 & 2. Z_3 center transformation on slice cut t=0 -> t=1
    pk3_0, _, _, ppt_0 = measure_plaquettes(U, geom)
    w90_0, l6_0 = measure_octahedral_polyakov_loops(U, geom)

    z3 = complex(math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0))
    U_z = U.copy()
    s0 = geom.slice_sites[0]
    for j in geom.fwd_root_indices:
        U_z[s0, j] *= z3

    pk3_z, _, _, ppt_z = measure_plaquettes(U_z, geom)
    w90_z, l6_z = measure_octahedral_polyakov_loops(U_z, geom)

    err_sk3 = abs(pk3_z - pk3_0)
    err_spt = abs(ppt_z - ppt_0)
    err_w90 = abs(w90_z - z3 * w90_0)
    err_l6 = abs(l6_z - z3 * l6_0)

    assert err_sk3 < 1e-11, f"Z3 broke K3 action: {err_sk3}"
    assert err_spt < 1e-11, f"Z3 broke pt action: {err_spt}"
    assert err_w90 < 1e-12, f"W_90 failed Z3 charge test: {err_w90}"
    assert err_l6 < 1e-12, f"L_6zig failed Z3 charge test: {err_l6}"

    # 3. Staple consistency check on link (site 0, dir 0) for both w=1 (K3) and w=0 (pt)
    U2 = U.copy()
    U2[0, 0] = random_su3_batch(rng, (1,))[0]
    dU = U2[0, 0] - U[0, 0]

    # K3 staple check:
    S_k3 = compute_staple_sum(U, geom, j=0, w_k3=1.0, w_pt=0.0)[0]
    pk3_2, _, _, ppt_2 = measure_plaquettes(U2, geom)
    # Total sum of ReTr/3 over all K3 triangles = (32 * N_sites) * pk3
    d_global_k3 = 32 * geom.N_sites * (pk3_2 - pk3_0)
    d_local_k3 = float(np.real(np.trace(dU @ S_k3)) / 3.0)
    err_staple_k3 = abs(d_global_k3 - d_local_k3)
    assert err_staple_k3 < 1e-10, f"K3 staple mismatch: global={d_global_k3}, local={d_local_k3}"

    # pt staple check:
    S_pt = compute_staple_sum(U, geom, j=0, w_k3=0.0, w_pt=1.0)[0]
    d_global_pt = 72 * geom.N_sites * (ppt_2 - ppt_0)
    d_local_pt = float(np.real(np.trace(dU @ S_pt)) / 3.0)
    err_staple_pt = abs(d_global_pt - d_local_pt)
    assert err_staple_pt < 1e-10, f"pt staple mismatch: global={d_global_pt}, local={d_local_pt}"

    res = {
        "z3_k3_action_invariance_err": float(err_sk3),
        "z3_pt_action_invariance_err": float(err_spt),
        "z3_w90_charge_err": float(err_w90),
        "z3_l6zig_charge_err": float(err_l6),
        "staple_k3_exactness_err": float(err_staple_k3),
        "staple_pt_exactness_err": float(err_staple_pt),
    }

    # 4. If C kernel is available, cross-check staples & exact microcanonical overrelaxation
    c_lib = get_c_kernel()
    if c_lib is not None:
        packed = pack_c_staples(geom)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        U_c = np.ascontiguousarray(U, dtype=np.complex128)
        S_c = np.empty((geom.N_sites, 3, 3), dtype=np.complex128)
        S_py_w23 = compute_staple_sum(U_c, geom, j=0, w_k3=2.0 / 3.0, w_pt=1.0 / 9.0)
        c_lib.compute_staple_j_c(
            S_c.ctypes.data_as(f64p), U_c.ctypes.data_as(f64p), geom.N_sites,
            packed["n_k3"],
            packed["k3_s0"][0].ctypes.data_as(i32p), packed["k3_d0"][0].ctypes.data_as(i32p), packed["k3_g0"][0].ctypes.data_as(i32p),
            packed["k3_s1"][0].ctypes.data_as(i32p), packed["k3_d1"][0].ctypes.data_as(i32p), packed["k3_g1"][0].ctypes.data_as(i32p),
            packed["n_pt"],
            packed["pt_s0"][0].ctypes.data_as(i32p), packed["pt_d0"][0].ctypes.data_as(i32p), packed["pt_g0"][0].ctypes.data_as(i32p),
            packed["pt_s1"][0].ctypes.data_as(i32p), packed["pt_d1"][0].ctypes.data_as(i32p), packed["pt_g1"][0].ctypes.data_as(i32p),
            packed["pt_s2"][0].ctypes.data_as(i32p), packed["pt_d2"][0].ctypes.data_as(i32p), packed["pt_g2"][0].ctypes.data_as(i32p),
            2.0 / 3.0, 1.0 / 9.0,
        )
        c_staple_diff = float(np.max(np.abs(S_c - S_py_w23)))
        assert c_staple_diff < 1e-13, f"C vs NumPy staple mismatch: {c_staple_diff}"

        # Microcanonical overrelaxation must preserve total S_w(w=2/3) to machine precision!
        U_or = U_c.copy()
        s_before = (2.0 / 3.0) * 32.0 * pk3_0 + (1.0 / 9.0) * 72.0 * ppt_0
        c_lib.cabibbo_marinari_sweeps_c(
            U_or.ctypes.data_as(f64p), geom.N_sites,
            packed["n_k3"],
            packed["k3_s0"].ctypes.data_as(i32p), packed["k3_d0"].ctypes.data_as(i32p), packed["k3_g0"].ctypes.data_as(i32p),
            packed["k3_s1"].ctypes.data_as(i32p), packed["k3_d1"].ctypes.data_as(i32p), packed["k3_g1"].ctypes.data_as(i32p),
            packed["n_pt"],
            packed["pt_s0"].ctypes.data_as(i32p), packed["pt_d0"].ctypes.data_as(i32p), packed["pt_g0"].ctypes.data_as(i32p),
            packed["pt_s1"].ctypes.data_as(i32p), packed["pt_d1"].ctypes.data_as(i32p), packed["pt_g1"].ctypes.data_as(i32p),
            packed["pt_s2"].ctypes.data_as(i32p), packed["pt_d2"].ctypes.data_as(i32p), packed["pt_g2"].ctypes.data_as(i32p),
            3.70, 2.0 / 3.0, 1, 0, 1, 12345,
        )
        pk3_or, _, _, ppt_or = measure_plaquettes(U_or, geom)
        s_after = (2.0 / 3.0) * 32.0 * pk3_or + (1.0 / 9.0) * 72.0 * ppt_or
        c_or_err = abs(s_after - s_before)
        assert c_or_err < 1e-11, f"C overrelaxation broke action invariance: {c_or_err}"
        res["c_kernel_active"] = True
        res["c_staple_w23_max_diff"] = c_staple_diff
        res["c_overrelax_action_inv_err"] = float(c_or_err)

    return res


# ---------------------------------------------------------------------------
# Blocked Jackknife Statistics & Single-Chain Worker
# ---------------------------------------------------------------------------
def jackknife_mean_err(x: np.ndarray, n_blocks: int = 20) -> tuple[float, float]:
    n = len(x)
    bs = n // n_blocks
    blocks = np.array([np.mean(x[k * bs : (k + 1) * bs]) for k in range(n_blocks)])
    mean = float(np.mean(blocks))
    # Exact leave-one-out jackknife variance of the mean equals block-mean SEM^2 = sum((b_k - mean)^2) / (M * (M - 1))
    err = float(np.sqrt(np.sum((blocks - mean) ** 2) / (n_blocks * (n_blocks - 1))))
    return mean, err


def jackknife_susceptibility(abs_L: np.ndarray, vol: int, n_blocks: int = 20) -> tuple[float, float]:
    n = len(abs_L)
    bs = n // n_blocks
    vals = []
    for k in range(n_blocks):
        mask = np.ones(n, dtype=bool)
        mask[k * bs : (k + 1) * bs] = False
        sub = abs_L[mask]
        vals.append(vol * (np.mean(sub * sub) - np.mean(sub) ** 2))
    vals_arr = np.array(vals)
    full = float(vol * (np.mean(abs_L * abs_L) - np.mean(abs_L) ** 2))
    err = float(np.sqrt((n_blocks - 1) / n_blocks * np.sum((vals_arr - np.mean(vals_arr)) ** 2)))
    return full, err


def jackknife_binder(abs_L: np.ndarray, n_blocks: int = 20) -> tuple[float, float]:
    n = len(abs_L)
    bs = n // n_blocks
    vals = []
    for k in range(n_blocks):
        mask = np.ones(n, dtype=bool)
        mask[k * bs : (k + 1) * bs] = False
        sub = abs_L[mask]
        m2 = np.mean(sub * sub)
        m4 = np.mean(sub**4)
        vals.append(1.0 - m4 / (3.0 * m2 * m2 + 1e-30))
    vals_arr = np.array(vals)
    m2_f = np.mean(abs_L * abs_L)
    m4_f = np.mean(abs_L**4)
    full = float(1.0 - m4_f / (3.0 * m2_f * m2_f + 1e-30))
    err = float(np.sqrt((n_blocks - 1) / n_blocks * np.sum((vals_arr - np.mean(vals_arr)) ** 2)))
    return full, err


def run_single_chain(spec: dict[str, Any]) -> dict[str, Any]:
    cache_path = pathlib.Path(spec["cache_path"])
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    Nt = int(spec["Nt"])
    Ns = int(spec["Ns"])
    beta = float(spec["beta"])
    w = float(spec["w"])
    n_therm = int(spec["n_therm"])
    n_meas = int(spec["n_meas"])
    n_or = int(spec["n_or"])
    seed = int(spec["seed"])
    hot_start = bool(spec.get("hot_start", True))

    geom = D4LatticeGeometry(Nt, Ns)
    rng = np.random.default_rng(seed)

    if hot_start:
        U = np.ascontiguousarray(random_su3_batch(rng, (geom.N_sites, 12)), dtype=np.complex128)
    else:
        U = np.ascontiguousarray(
            np.broadcast_to(np.eye(3, dtype=np.complex128), (geom.N_sites, 12, 3, 3)).copy(),
            dtype=np.complex128,
        )

    c_lib = get_c_kernel()
    if c_lib is not None:
        packed = pack_c_staples(geom)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        c_args = (
            U.ctypes.data_as(f64p), geom.N_sites,
            packed["n_k3"],
            packed["k3_s0"].ctypes.data_as(i32p), packed["k3_d0"].ctypes.data_as(i32p), packed["k3_g0"].ctypes.data_as(i32p),
            packed["k3_s1"].ctypes.data_as(i32p), packed["k3_d1"].ctypes.data_as(i32p), packed["k3_g1"].ctypes.data_as(i32p),
            packed["n_pt"],
            packed["pt_s0"].ctypes.data_as(i32p), packed["pt_d0"].ctypes.data_as(i32p), packed["pt_g0"].ctypes.data_as(i32p),
            packed["pt_s1"].ctypes.data_as(i32p), packed["pt_d1"].ctypes.data_as(i32p), packed["pt_g1"].ctypes.data_as(i32p),
            packed["pt_s2"].ctypes.data_as(i32p), packed["pt_d2"].ctypes.data_as(i32p), packed["pt_g2"].ctypes.data_as(i32p),
            beta, w,
        )
        # Thermalization in one native C call
        c_lib.cabibbo_marinari_sweeps_c(*c_args, n_therm, n_or, 0, int(seed) * 1000003 + 17)
    else:
        for _ in range(n_therm):
            cabibbo_marinari_step(U, geom, beta, w, rng, overrelax=False)
            for _ in range(n_or):
                cabibbo_marinari_step(U, geom, beta, w, rng, overrelax=True)

    # Measurement
    w90_series = np.empty(n_meas, dtype=np.complex128)
    l6_series = np.empty(n_meas, dtype=np.complex128)
    pk3_series = np.empty(n_meas, dtype=np.float64)
    pspa_series = np.empty(n_meas, dtype=np.float64)
    ptmp_series = np.empty(n_meas, dtype=np.float64)

    for m in range(n_meas):
        if c_lib is not None:
            c_lib.cabibbo_marinari_sweeps_c(*c_args, 1, n_or, 0, int(seed) * 1000003 + 10000 + m)
        else:
            cabibbo_marinari_step(U, geom, beta, w, rng, overrelax=False)
            for _ in range(n_or):
                cabibbo_marinari_step(U, geom, beta, w, rng, overrelax=True)
        w90_val, l6_val = measure_octahedral_polyakov_loops(U, geom)
        w90_series[m] = w90_val
        l6_series[m] = l6_val
        if m % 10 == 0:
            pk3, pspa, ptmp, _ = measure_plaquettes(U, geom, compute_pt=False)
            pk3_series[m] = pk3
            pspa_series[m] = pspa
            ptmp_series[m] = ptmp
        else:
            pk3_series[m] = pk3_series[m - 1]
            pspa_series[m] = pspa_series[m - 1]
            ptmp_series[m] = ptmp_series[m - 1]

    abs_w90 = np.abs(w90_series)
    abs_l6 = np.abs(l6_series)
    # Z_3 alignment observable cos(3 * arg(W_90)) = Re(W_90^3) / |W_90|^3
    cos3_w90 = np.real(w90_series**3) / (abs_w90**3 + 1e-30)

    w90_mean, w90_err = jackknife_mean_err(abs_w90)
    l6_mean, l6_err = jackknife_mean_err(abs_l6)
    chi_w90, chi_w90_err = jackknife_susceptibility(abs_w90, geom.N_spatial)
    chi_l6, chi_l6_err = jackknife_susceptibility(abs_l6, geom.N_spatial)
    b4_w90, b4_w90_err = jackknife_binder(abs_w90)
    cos3_mean, cos3_err = jackknife_mean_err(cos3_w90)
    pk3_mean, pk3_err = jackknife_mean_err(pk3_series[::10])
    pspa_mean, _ = jackknife_mean_err(pspa_series[::10])
    ptmp_mean, _ = jackknife_mean_err(ptmp_series[::10])

    # Save thinned scatter (400 points) for Z_3 Mercedes-star phase plot
    stride = max(1, n_meas // 400)
    scatter_re = [round(float(x), 6) for x in w90_series[::stride].real]
    scatter_im = [round(float(x), 6) for x in w90_series[::stride].imag]

    elapsed = time.perf_counter() - t0
    res = {
        "label": spec["label"],
        "Nt": Nt,
        "Ns": Ns,
        "N_sites": geom.N_sites,
        "N_spatial": geom.N_spatial,
        "beta": beta,
        "w": w,
        "n_therm": n_therm,
        "n_meas": n_meas,
        "n_or": n_or,
        "seed": seed,
        "elapsed_s": round(elapsed, 2),
        "abs_W90_mean": w90_mean,
        "abs_W90_err": w90_err,
        "chi_W90": chi_w90,
        "chi_W90_err": chi_w90_err,
        "binder_W90": b4_w90,
        "binder_W90_err": b4_w90_err,
        "cos3_phase_mean": cos3_mean,
        "cos3_phase_err": cos3_err,
        "abs_L6zig_mean": l6_mean,
        "abs_L6zig_err": l6_err,
        "chi_L6zig": chi_l6,
        "chi_L6zig_err": chi_l6_err,
        "P_K3_mean": pk3_mean,
        "P_K3_err": pk3_err,
        "P_K3_spatial": pspa_mean,
        "P_K3_temporal": ptmp_mean,
        "scatter_W90_re": scatter_re,
        "scatter_W90_im": scatter_im,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] {spec['label']} ({elapsed:.1f}s): <|W90|>={w90_mean:.4f}+/-{w90_err:.4f}, "
        f"chi_W90={chi_w90:.3f}+/-{chi_w90_err:.3f}, <cos3phi>={cos3_mean:.3f}, <P_K3>={pk3_mean:.4f}",
        flush=True,
    )
    return res


def main() -> int:
    t_start = time.perf_counter()
    root = pathlib.Path(__file__).resolve().parent.parent
    cache_dir = root / "artifacts" / "qmc_chains"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Unit Tests] Verifying exact Z_3 center symmetry & staple consistency on 4x8^3 D4 ===", flush=True)
    geom_test = D4LatticeGeometry(Nt=4, Ns=8)
    unit_res = run_exact_unit_tests(geom_test)
    print(f"  PASS: {json.dumps(unit_res)}", flush=True)

    # Focused production scan centered directly on the exact continuum-matched SU(3) Nt=4
    # deconfinement window (beta_cont = 2 * beta_C16 = 6 / g_0^2, matching Cycle #14 T=0
    # string tensions: beta_c(w=1) ~ 3.46-3.50 and beta_c(w*=2/3) ~ 3.66-3.74!).
    betas_w1 = [3.10, 3.30, 3.42, 3.46, 3.50, 3.56, 3.62, 3.68, 3.76, 3.90]
    betas_w23 = [3.45, 3.60, 3.66, 3.70, 3.74, 3.80, 3.90, 4.05]
    betas_ns10 = [3.42, 3.46, 3.50, 3.56]

    n_workers = min(8, os.cpu_count() or 4)
    prod_specs = []
    for idx, b in enumerate(betas_w1):
        prod_specs.append({
            "label": f"prod_4x8_w1_b{b:.3f}",
            "Nt": 4, "Ns": 8, "beta": b, "w": 1.0,
            "n_therm": 600 if abs(b - 3.90) < 1e-6 else 400,
            "n_meas": 1200 if abs(b - 3.90) < 1e-6 else 1000,
            "n_or": 1,
            "seed": 16200 + idx,
            "cache_path": str(cache_dir / f"prod_4x8_w1_b{b:.3f}.json"),
        })
    for idx, b in enumerate(betas_w23):
        prod_specs.append({
            "label": f"prod_4x8_w23_b{b:.3f}",
            "Nt": 4, "Ns": 8, "beta": b, "w": 2.0 / 3.0,
            "n_therm": 400, "n_meas": 1000, "n_or": 1,
            "seed": 16300 + idx,
            "cache_path": str(cache_dir / f"prod_4x8_w23_b{b:.3f}.json"),
        })
    for idx, b in enumerate(betas_ns10):
        prod_specs.append({
            "label": f"prod_4x10_w1_b{b:.3f}",
            "Nt": 4, "Ns": 10, "beta": b, "w": 1.0,
            "n_therm": 350, "n_meas": 800, "n_or": 1,
            "seed": 16400 + idx,
            "cache_path": str(cache_dir / f"prod_4x10_w1_b{b:.3f}.json"),
        })

    print(f"\n=== Running {len(prod_specs)} critical-window chains on {n_workers} workers ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        prod_results = list(ex.map(run_single_chain, prod_specs))

    p_w1 = []
    p_w23 = []

    scan_4x8_w1 = sorted([r for r in prod_results if r["label"].startswith("prod_4x8_w1")], key=lambda r: r["beta"])
    scan_4x8_w23 = sorted([r for r in prod_results if r["label"].startswith("prod_4x8_w23")], key=lambda r: r["beta"])
    scan_4x10_w1 = sorted([r for r in prod_results if r["label"].startswith("prod_4x10_w1")], key=lambda r: r["beta"])

    peak_4x8_w1 = max(scan_4x8_w1, key=lambda r: r["chi_W90"])
    peak_4x8_w23 = max(scan_4x8_w23, key=lambda r: r["chi_W90"])
    peak_4x10_w1 = max(scan_4x10_w1, key=lambda r: r["chi_W90"])

    # Quadratic interpolation around peak for refined beta_c
    def refine_peak(rows: list[dict]) -> tuple[float, float]:
        i_max = max(range(len(rows)), key=lambda i: rows[i]["chi_W90"])
        if 0 < i_max < len(rows) - 1:
            x0, x1, x2 = rows[i_max - 1]["beta"], rows[i_max]["beta"], rows[i_max + 1]["beta"]
            y0, y1, y2 = rows[i_max - 1]["chi_W90"], rows[i_max]["chi_W90"], rows[i_max + 1]["chi_W90"]
            denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
            A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
            if A < 0:
                x_star = -B / (2.0 * A)
                if x0 <= x_star <= x2:
                    return float(x_star), float(0.5 * max(x1 - x0, x2 - x1))
        return float(rows[i_max]["beta"]), 0.04

    bc_w1, bc_w1_err = refine_peak(scan_4x8_w1)
    bc_w23, bc_w23_err = refine_peak(scan_4x8_w23)
    bc_ns10, bc_ns10_err = refine_peak(scan_4x10_w1)

    total_time = time.perf_counter() - t_start
    summary = {
        "paper_id": "ARR-2026-21TDKHVEXV8S1A72",
        "total_wall_s": round(total_time, 2),
        "unit_tests": unit_res,
        "beta_c_estimates": {
            "4x8_w1": {"beta_c": bc_w1, "err": bc_w1_err, "peak_chi_W90": peak_4x8_w1["chi_W90"], "peak_chi_err": peak_4x8_w1["chi_W90_err"]},
            "4x10_w1": {"beta_c": bc_ns10, "err": bc_ns10_err, "peak_chi_W90": peak_4x10_w1["chi_W90"], "peak_chi_err": peak_4x10_w1["chi_W90_err"]},
            "4x8_w23": {"beta_c": bc_w23, "err": bc_w23_err, "peak_chi_W90": peak_4x8_w23["chi_W90"], "peak_chi_err": peak_4x8_w23["chi_W90_err"]},
            "fss_chi_ratio_10_over_8": peak_4x10_w1["chi_W90"] / max(peak_4x8_w1["chi_W90"], 1e-12),
            "fss_vol_ratio_10_over_8": (10**3) / (8**3),
        },
        "pilot_w1": p_w1,
        "pilot_w23": p_w23,
        "scan_4x8_w1": scan_4x8_w1,
        "scan_4x8_w23": scan_4x8_w23,
        "scan_4x10_w1": scan_4x10_w1,
    }

    out_path = root / "artifacts" / "cycle16_deconfinement_qmc.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL FINITE-T QMC COMPLETE in {total_time:.1f}s ===", flush=True)
    print(f"  beta_c(4x8, w=1)    = {bc_w1:.4f} +/- {bc_w1_err:.4f} (peak chi_W90 = {peak_4x8_w1['chi_W90']:.3f})", flush=True)
    print(f"  beta_c(4x10, w=1)   = {bc_ns10:.4f} +/- {bc_ns10_err:.4f} (peak chi_W90 = {peak_4x10_w1['chi_W90']:.3f})", flush=True)
    print(f"  beta_c(4x8, w*=2/3) = {bc_w23:.4f} +/- {bc_w23_err:.4f} (peak chi_W90 = {peak_4x8_w23['chi_W90']:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
