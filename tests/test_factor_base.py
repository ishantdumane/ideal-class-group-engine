"""Unit tests for factor_base.py, including index-divisor Buchmann-Lenstra splitting."""

from __future__ import annotations

import pytest

from classgroup_engine.core.factor_base import build_factor_base
from classgroup_engine.core.field_invariants import compute_field_invariants


@pytest.mark.parametrize(
    "poly_str, expected_index_divisors",
    [
        ("x^2 - 2", ()),
        ("x^2 + 23", (2,)),
        ("x^2 + 84", (2,)),
        ("x^2 + 4027", (2,)),
        ("x^3 + x^2 - 2*x + 8", (2,)),
        ("x^3 - 19", (3,)),
        ("x^3 - 21*x - 28", (2,)),
    ],
)
def test_factor_base_matches_sage_primes_above(
    poly_str: str,
    expected_index_divisors: tuple[int, ...],
) -> None:
    inv = compute_field_invariants(poly_str)
    fb = build_factor_base(inv)
    K = inv.field
    arith = fb.arith

    assert tuple(int(p) for p in fb.index_divisors) == expected_index_divisors

    for p in fb.rational_primes:
        sage_primes = K.primes_above(p)
        engine_primes = fb.primes_by_p[p]
        assert len(engine_primes) == len(sage_primes)

        sage_set = {
            (P, int(P.ramification_index()), int(P.residue_class_degree()))
            for P in sage_primes
        }
        engine_set = {
            (
                K.ideal([arith.element_from_coords(r) for r in P.ideal.hnf.rows()]),
                P.ramification_index,
                P.inertia_degree,
            )
            for P in engine_primes
        }
        assert engine_set == sage_set


def test_dedekind_non_monogenic_cubic_splits_into_three_primes_at_2() -> None:
    """Dedekind's cubic x^3 + x^2 - 2*x + 8 has [O_K : Z[a]] = 2 and splits 2*O_K = P1*P2*P3."""
    inv = compute_field_invariants("x^3 + x^2 - 2*x + 8")
    fb = build_factor_base(inv)
    assert inv.index == 2
    assert 2 in fb.index_divisors
    primes_above_2 = fb.primes_by_p[2]
    assert len(primes_above_2) == 3
    assert all(P.ramification_index == 1 and P.inertia_degree == 1 for P in primes_above_2)
    assert all(P.from_index_divisor for P in primes_above_2)


def test_empty_factor_base_when_minkowski_bound_below_2() -> None:
    inv = compute_field_invariants("x^2 - 2")
    assert inv.minkowski_bound_floor == 1
    fb = build_factor_base(inv)
    assert len(fb) == 0
    assert fb.rational_primes == ()
