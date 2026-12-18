"""Oracle verification against SageMath's PARI/GP backend.

This module is permitted to call K.class_group(), K.primes_above(), etc.
to verify every stage of the first-principles engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from classgroup_engine.core.snf_solver import ClassGroupResult


@dataclass(frozen=True)
class VerificationReport:
    """Detailed verification outcome comparing engine output with PARI/GP."""

    invariants_match: bool
    class_number_match: bool
    factor_base_match: bool
    generator_orders_match: bool
    generators_span_full_group: bool
    expected_invariants: tuple[int, ...]
    expected_class_number: int
    details: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            self.invariants_match
            and self.class_number_match
            and self.factor_base_match
            and self.generator_orders_match
            and self.generators_span_full_group
        )


def verify_against_sage(
    result: ClassGroupResult,
    proof: bool = True,
) -> VerificationReport:
    """Cross-check invariant factors, factor base primes, and generator orders against Sage."""
    fb = result.factor_base
    inv = fb.field_invariants
    arith = fb.arith
    K = inv.field
    details: list[str] = []

    try:
        CG = K.class_group(proof=proof)
    except Exception:
        CG = K.class_group(proof=False)
        details.append("Fell back to proof=False for K.class_group().")

    expected_invs = tuple(sorted(int(d) for d in CG.elementary_divisors() if int(d) > 1))
    expected_h = int(CG.order())

    invariants_match = result.invariant_factors == expected_invs
    class_number_match = result.class_number == expected_h
    if not invariants_match:
        details.append(
            f"Invariant mismatch: engine={result.invariant_factors} vs Sage={expected_invs}."
        )

    # Verify factor base prime ideals match K.primes_above(p) as sets for every p <= floor(M_K)
    factor_base_match = True
    for p in fb.rational_primes:
        sage_primes = K.primes_above(p)
        engine_primes = fb.primes_by_p.get(p, ())
        if len(sage_primes) != len(engine_primes):
            factor_base_match = False
            details.append(
                f"Prime count mismatch above p={p}: engine={len(engine_primes)} vs Sage={len(sage_primes)}."
            )
            continue

        sage_sig_set = {
            (P, int(P.ramification_index()), int(P.residue_class_degree()))
            for P in sage_primes
        }
        engine_sig_set = set()
        for P_data in engine_primes:
            gens = [arith.element_from_coords(row) for row in P_data.ideal.hnf.rows()]
            P_sage = K.ideal(gens)
            engine_sig_set.add((P_sage, int(P_data.ramification_index), int(P_data.inertia_degree)))

        if sage_sig_set != engine_sig_set:
            factor_base_match = False
            details.append(f"Prime ideal set mismatch above p={p}.")

    # Verify recovered generator orders and full-group generation in K.class_group()
    generator_orders_match = True
    generators_span_full_group = True
    cg_elements: list[Any] = []

    for idx, gen in enumerate(result.generators):
        gens = [arith.element_from_coords(row) for row in gen.representative_ideal.hnf.rows()]
        I_sage = K.ideal(gens)
        cg_elt = CG(I_sage)
        actual_order = int(cg_elt.order())
        if actual_order != gen.order:
            generator_orders_match = False
            details.append(
                f"Generator {idx} order mismatch: claimed {gen.order}, actual {actual_order}."
            )
        cg_elements.append(cg_elt)

    if expected_h > 1:
        if not cg_elements:
            generators_span_full_group = False
            details.append("No generators returned for non-trivial class group.")
        else:
            sub = CG.subgroup(cg_elements)
            if int(sub.order()) != expected_h:
                generators_span_full_group = False
                details.append(
                    f"Generators span subgroup of order {sub.order()} != {expected_h}."
                )

    return VerificationReport(
        invariants_match=invariants_match,
        class_number_match=class_number_match,
        factor_base_match=factor_base_match,
        generator_orders_match=generator_orders_match,
        generators_span_full_group=generators_span_full_group,
        expected_invariants=expected_invs,
        expected_class_number=expected_h,
        details=tuple(details),
    )
