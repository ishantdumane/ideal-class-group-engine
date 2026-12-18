"""Unit tests for ideals.py: HNF ideal arithmetic and anti-uniformizer valuations."""

from __future__ import annotations

from sage.all import ZZ

from classgroup_engine.core.field_invariants import compute_field_invariants
from classgroup_engine.core.ideals import IdealArithmetic


def test_ideal_operations_against_sage() -> None:
    inv = compute_field_invariants("x^3 + x^2 - 2*x + 8")
    arith = IdealArithmetic(inv)
    K = inv.field
    w0, w1, w2 = inv.integral_basis

    g1 = 2 * w0 + w1
    g2 = w0 - 3 * w2
    I = arith.principal_ideal(g1)
    J = arith.principal_ideal(g2)

    I_sage = K.ideal(g1)
    J_sage = K.ideal(g2)

    assert arith.norm(I) == abs(g1.norm()) == I_sage.norm()
    assert arith.norm(J) == abs(g2.norm()) == J_sage.norm()

    prod_IJ = arith.ideal_product(I, J)
    sum_IJ = arith.ideal_sum(I, J)
    assert arith.norm(prod_IJ) == (I_sage * J_sage).norm()
    assert arith.norm(sum_IJ) == (I_sage + J_sage).norm()

    assert arith.contains(I, g1 * w2)
    assert arith.contains(sum_IJ, g1 + g2)
    assert arith.equals(
        arith.ideal_product(I, arith.unit_ideal()),
        I,
    )


def test_ideal_quotient_principal() -> None:
    inv = compute_field_invariants("x^2 + 23")
    arith = IdealArithmetic(inv)
    w0, w1 = inv.integral_basis  # 1, (1 + sqrt(-23))/2
    P2 = arith.ideal_sum(
        arith.principal_ideal(2 * w0),
        arith.principal_ideal(w1),
    )
    assert arith.norm(P2) == 2
    assert arith.contains(P2, w1)
    J = arith.ideal_quotient_principal(w1, P2)
    # w1 has norm 6, N(P2) = 2 -> N(J) = 3 and P2 * J == (w1)
    assert arith.norm(J) == 3
    assert arith.equals(arith.ideal_product(P2, J), arith.principal_ideal(w1))


def test_anti_uniformizer_valuation_against_sage() -> None:
    inv = compute_field_invariants("x^3 + x^2 - 2*x + 8")
    arith = IdealArithmetic(inv)
    K = inv.field
    w0, w1, w2 = inv.integral_basis

    # Verify against Sage primes_above(2) and primes_above(7) in test oracle
    for p in (2, 7):
        sage_primes = K.primes_above(p)
        gamma = (2 * w0 + 3 * w1 - w2) * p
        for P_sage in sage_primes:
            gens = P_sage.gens()
            P_hnf = arith.principal_ideal(gens[0])
            for g in gens[1:]:
                P_hnf = arith.ideal_sum(P_hnf, arith.principal_ideal(g))
            v_engine = arith.p_adic_valuation(gamma, P_hnf, p)
            v_sage = K.ideal(gamma).valuation(P_sage)
            assert v_engine == v_sage

        # Verify norm identity sum f * v_P(gamma) == v_p(N(gamma))
        n_gamma = abs(arith.norm_element(gamma))
        v_p_norm = ZZ(n_gamma).valuation(p)
        weighted = 0
        for P_sage in sage_primes:
            gens = P_sage.gens()
            P_hnf = arith.principal_ideal(gens[0])
            for g in gens[1:]:
                P_hnf = arith.ideal_sum(P_hnf, arith.principal_ideal(g))
            v_engine = arith.p_adic_valuation(gamma, P_hnf, p)
            weighted += int(P_sage.residue_class_degree()) * v_engine
        assert weighted == v_p_norm
