"""Regression test suite for Cycle #16 (ARR-2026-21TDKHVEXV8S1A72)."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_zero_float_certificates_present_and_all_passed() -> None:
    p = ROOT / "artifacts" / "zero_float_certificates.json"
    assert p.exists(), "Run src/verify_zero_float.py first"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["certificates_passed"] == 10
    assert data["certificates_total"] == 10


def test_exact_5_8_optical_screening_and_zero_birefringence_symbolic() -> None:
    data = json.loads((ROOT / "artifacts" / "zero_float_certificates.json").read_text(encoding="utf-8"))
    c5 = [c for c in data["certificates"] if c["name"] == "cert_05_gluon_optical_screening_5_8_and_zero_birefringence"][0]
    assert c5["universal_symbolic_proof_on_S2"] is True
    assert c5["S4_transverse_identically_zero"] is True
    assert c5["S6_birefringence_identically_zero"] is True
    assert c5["optical_screening_fraction_cancelled"] == "5/8"
    assert c5["d4_gluon_s2_avg_a5"] == "1/840"


def test_stefan_boltzmann_and_weiss_gpy_exact_formulas() -> None:
    data = json.loads((ROOT / "artifacts" / "zero_float_certificates.json").read_text(encoding="utf-8"))
    c7 = [c for c in data["certificates"] if c["name"] == "cert_07_stefan_boltzmann_pressure_comparison"][0]
    c8 = [c for c in data["certificates"] if c["name"] == "cert_08_bernoulli_weiss_gpy_potential"][0]
    assert c7["d4_gluon_c4"] == "-pi**4/35"
    assert c7["d4_scalar_c4"] == "-8*pi**4/105"
    assert c7["z4_wilson_c2"] == "8*pi**2/21"
    assert c7["z4_symanzik_1x2_c4"] == "-131*pi**4/2520"
    assert c7["z4_symanzik_1x2_has_o5_birefringence"] is True
    assert c8["d4_su2_x_half"] == "-17*pi**4/560"
    assert c8["d4_su3_x_third"] == "-82*pi**4/2835"


def test_auxiliary_numerical_birefringence_and_sb_pressure() -> None:
    p = ROOT / "artifacts" / "auxiliary_numerical_results.json"
    assert p.exists(), "Run src/verify_auxiliary_numerical.py first"
    aux = json.loads(p.read_text(encoding="utf-8"))
    assert aux["birefringence_and_optical_screening"]["max_birefringence_over_t5"] < 1e-6
    assert aux["birefringence_and_optical_screening"]["max_a5_abs_error"] < 1e-4

    sb = {r["Nt"]: r for r in aux["stefan_boltzmann_pressure"]}
    # At Nt=4, D4 gluon cutoff error is < 1% while Z^4 Wilson is > 30%
    assert abs(sb[4]["p_d4_gluon"] - 1.0) < 0.01
    assert abs(sb[4]["p_z4_wilson"] - 1.0) > 0.30
    assert abs(sb[6]["p_d4_gluon"] - sb[6]["asym_d4_gluon"]) < 0.001

    # GPY at Nt=6 matches Bernoulli law to < 0.002 across all x
    for r in aux["weiss_gpy_potential"]["6"]:
        assert r["abs_err_vs_asym"] < 0.002


def test_lean_file_zero_sorry_zero_native_decide_zero_imports() -> None:
    import re
    lean_path = ROOT / "lean" / "D4FiniteTempGluonPlasmaAndDeconfinement.lean"
    assert lean_path.exists()
    txt = lean_path.read_text(encoding="utf-8")
    # Strip block comments /- ... -/ and line comments -- ... before auditing code tokens
    code = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code = re.sub(r"--[^\n]*", "", code)
    assert "sorry" not in code
    assert "native_decide" not in code
    assert "import " not in code
    for k in range(1, 11):
        assert f"theorem thm{k:02d}_" in code


def test_qmc_unit_tests_and_deconfinement_signal() -> None:
    p = ROOT / "artifacts" / "cycle16_deconfinement_qmc.json"
    assert p.exists(), "Run src/verify_cycle16_finite_t_deconfinement_qmc.py first"
    qmc = json.loads(p.read_text(encoding="utf-8"))
    ut = qmc["unit_tests"]
    assert ut["z3_k3_action_invariance_err"] < 1e-11
    assert ut["z3_pt_action_invariance_err"] < 1e-11
    assert ut["z3_w90_charge_err"] < 1e-12
    assert ut["z3_l6zig_charge_err"] < 1e-12
    assert ut["staple_k3_exactness_err"] < 1e-10
    assert ut["staple_pt_exactness_err"] < 1e-10

    # Order parameter must increase significantly from confined to deconfined side
    s8_w1 = qmc["scan_4x8_w1"]
    assert len(s8_w1) == 10
    assert s8_w1[-1]["abs_W90_mean"] > 3.0 * s8_w1[0]["abs_W90_mean"]
    assert s8_w1[-1]["cos3_phase_mean"] > 0.4
    # Susceptibility peak must exceed endpoints
    peak_chi = max(r["chi_W90"] for r in s8_w1)
    assert peak_chi > 2.0 * s8_w1[0]["chi_W90"]
    # Same for w*=2/3 and 4x10^3 FSS check, plus exact sweep-count reproducibility
    s8_w23 = qmc["scan_4x8_w23"]
    s10_w1 = qmc["scan_4x10_w1"]
    assert len(s8_w23) == 8 and len(s10_w1) == 4
    assert all(r["n_therm"] == 400 and r["n_meas"] == 1000 for r in s8_w23)
    assert all(r["n_therm"] == 350 and r["n_meas"] == 800 for r in s10_w1)
    assert s8_w23[-1]["abs_W90_mean"] > 2.5 * s8_w23[0]["abs_W90_mean"]
