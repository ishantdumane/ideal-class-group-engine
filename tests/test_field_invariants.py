"""Unit tests for field_invariants.py."""

from __future__ import annotations

import pytest
from sage.all import NumberField, PolynomialRing, QQ, RealField, ZZ

from classgroup_engine.core.field_invariants import compute_field_invariants


@pytest.mark.parametrize(
    "poly_str, expected_deg, expected_sig, expected_disc, expected_idx",
    [
        ("x^2 + 23", 2, (0, 1), -23, 2),
        ("x^2 - 2", 2, (2, 0), 8, 1),
        ("x^2 - 79", 2, (2, 0), 316, 1),
        ("x^2 + 84", 2, (0, 1), -84, 2),
        ("x^2 - 229", 2, (2, 0), 229, 2),
        ("x^3 - 2", 3, (1, 1), -108, 1),
        ("x^3 + x^2 - 2*x + 8", 3, (1, 1), -503, 2),
        ("x^3 - 21*x - 28", 3, (3, 0), 3969, 2),
    ],
)
def test_field_invariants_match_sage(
    poly_str: str,
    expected_deg: int,
    expected_sig: tuple[int, int],
    expected_disc: int,
    expected_idx: int,
) -> None:
    inv = compute_field_invariants(poly_str)
    K = inv.field
    assert inv.degree == expected_deg
    assert inv.signature == expected_sig
    assert inv.discriminant == expected_disc
    assert inv.index == expected_idx
    assert inv.discriminant == K.disc()
    assert abs(float(inv.minkowski_bound) - float(K.minkowski_bound())) < 1e-10
    assert inv.minkowski_bound_floor == ZZ(RealField(200)(K.minkowski_bound()).floor())


def test_non_monic_polynomial_normalization() -> None:
    R = PolynomialRing(QQ, "x")
    x = R.gen()
    # 2*x^2 + x + 1 -> monic y^2 + y + 2 (substituting y = 2*x)
    inv = compute_field_invariants(2 * x**2 + x + 1)
    assert inv.normalized_poly.is_monic()
    assert inv.normalized_poly.base_ring() == ZZ
    assert inv.discriminant == -7


def test_reject_reducible_and_low_degree_polynomials() -> None:
    with pytest.raises(ValueError):
        compute_field_invariants("x^2 - 1")
    with pytest.raises(ValueError):
        compute_field_invariants("x^3 - x")
    with pytest.raises(ValueError):
        compute_field_invariants("x + 3")
    with pytest.raises(ValueError):
        compute_field_invariants("")


def test_multiplication_tensor_associativity_and_identity() -> None:
    inv = compute_field_invariants("x^3 + x^2 - 2*x + 8")
    B = inv.integral_basis
    n = inv.degree
    for i in range(n):
        for j in range(n):
            prod_elt = sum(inv.mult_tensor[i][j][k] * B[k] for k in range(n))
            assert prod_elt == B[i] * B[j]
    one_elt = sum(inv.one_coords[k] * B[k] for k in range(n))
    assert one_elt == inv.field.one()
