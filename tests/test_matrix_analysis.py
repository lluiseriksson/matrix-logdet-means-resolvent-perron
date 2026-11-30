"""Automated pytest suite for Track BI (ARR-2026-5YYY4EJ9RR8XNRWF)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matrix_analysis_suite import (
    verify_theorem_21,
    verify_theorem_31,
    verify_theorem_41,
    verify_theorem_51,
)


def test_theorem_21_logdet_stieltjes():
    res = verify_theorem_21()
    assert res["violations"] == 0
    assert max(r["width_reduction_vs_classical"] for r in res["rows"]) > 10.0


def test_theorem_31_fourth_order_operator_mean():
    res = verify_theorem_31()
    assert res["violations"] == 0
    assert max(r["gap_reduction_factor"] for r in res["rows"]) > 25.0


def test_theorem_41_maclaurin_schur_resolvent():
    res = verify_theorem_41()
    assert res["violations"] == 0
    assert max(r["gain_mac_vs_henrici"] for r in res["benchmarks"]) > 50.0


def test_theorem_51_rebalanced_perron():
    res = verify_theorem_51()
    assert res["violations"] == 0
    assert max(r["width_reduction_vs_frob"] for r in res["rows"]) > 3.0
