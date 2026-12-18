"""End-to-end tests for class group computation and PARI/GP verification."""

from __future__ import annotations

import pytest

from classgroup_engine.benchmarks import BENCHMARK_SUITE, run_single_engine
from classgroup_engine.verification import verify_against_sage


@pytest.mark.parametrize("case", BENCHMARK_SUITE, ids=[c.polynomial for c in BENCHMARK_SUITE])
def test_end_to_end_benchmark_fields(case) -> None:
    res = run_single_engine(case.polynomial, seed=42)
    report = verify_against_sage(res, proof=True)
    assert report.passed, f"Verification failed for {case.polynomial}: {report.details}"


def test_exhaustive_check_mode_small_minkowski() -> None:
    for poly in ("x^2 + 23", "x^2 + 84", "x^3 + x^2 - 2*x + 8", "x^3 - 19"):
        res = run_single_engine(poly, seed=7, exhaustive=True)
        assert res.harvest_result.exhaustive_used
        report = verify_against_sage(res, proof=True)
        assert report.passed, f"Exhaustive check failed for {poly}: {report.details}"


def test_non_cyclic_class_groups_exact_invariants() -> None:
    r84 = run_single_engine("x^2 + 84", seed=42)
    assert r84.invariant_factors == (2, 2)
    assert r84.class_number == 4

    r974 = run_single_engine("x^2 + 974", seed=42)
    assert r974.invariant_factors == (3, 12)
    assert r974.class_number == 36

    r4027 = run_single_engine("x^2 + 4027", seed=42)
    assert r4027.invariant_factors == (3, 3)
    assert r4027.class_number == 9
