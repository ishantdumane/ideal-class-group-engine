"""Minkowski embedding and LLL random-ideal relation harvesting for Cl(K).

Constructs the real Minkowski embedding sigma: O_K -> R^{r1} x C^{r2} ~= R^n
and harvests smooth relations by LLL-reducing random power-product ideals I = prod P_i^{e_i}
over the factor base.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Sequence

from sage.all import ComplexField, Matrix, RealField, ZZ, vector

from classgroup_engine.core.factor_base import FactorBase
from classgroup_engine.core.field_invariants import FieldInvariants
from classgroup_engine.core.ideals import IdealArithmetic, IdealHNF


@dataclass(frozen=True)
class RelationStepTelemetry:
    """Snapshot recorded each time a new distinct relation row is accepted."""

    relation_count: int
    matrix_rank: int
    tentative_invariants: tuple[int, ...] | None
    tentative_class_number: int | None
    unchanged_streak: int


@dataclass
class RelationHarvestResult:
    """Full relation matrix, Minkowski embedding matrix, and harvesting telemetry."""

    factor_base: FactorBase
    relation_matrix: Any
    minkowski_matrix: Any
    telemetry: tuple[RelationStepTelemetry, ...]
    final_rank: int
    lll_calls: int
    candidates_tested: int
    smooth_hits: int
    exhaustive_used: bool
    stabilization_window: int


def build_minkowski_matrix(inv: FieldInvariants, prec: int = 200) -> Any:
    """Compute the n x n real Minkowski embedding matrix of the integral basis of O_K.

    Row i is sigma(w_i) = (sigma_1(w_i), ..., sigma_{r1}(w_i),
    sqrt(2)*Re(tau_1(w_i)), sqrt(2)*Im(tau_1(w_i)), ...).
    """
    RF = RealField(prec)
    CF = ComplexField(prec)
    f = inv.normalized_poly
    n = inv.degree
    r1, r2 = inv.signature

    real_roots = sorted(f.change_ring(RF).roots(multiplicities=False))
    complex_roots = [
        z for z in f.change_ring(CF).roots(multiplicities=False) if z.imag() > 0
    ]
    complex_roots.sort(key=lambda z: (z.real(), z.imag()))

    if len(real_roots) != r1 or len(complex_roots) != r2:
        raise AssertionError(
            f"Root count mismatch for Minkowski embedding: got ({len(real_roots)}, {len(complex_roots)}), "
            f"expected ({r1}, {r2})."
        )

    sqrt2 = RF(2).sqrt()
    rows = []
    for w in inv.integral_basis:
        coeffs = list(w.list())
        row = []
        for r_root in real_roots:
            val = sum(RF(coeffs[m]) * (r_root**m) for m in range(n))
            row.append(val)
        for c_root in complex_roots:
            val = sum(CF(coeffs[m]) * (c_root**m) for m in range(n))
            row.append(sqrt2 * val.real())
            row.append(sqrt2 * val.imag())
        rows.append(row)

    return Matrix(RF, rows)


def lll_reduce_ideal(
    arith: IdealArithmetic,
    minkowski_matrix: Any,
    ideal: IdealHNF,
    scale_bits: int = 60,
) -> list[tuple[Any, ...]]:
    """Run LLL on the scaled Minkowski embedding of an ideal I and return O_K coordinates."""
    n = arith.n
    RF = minkowski_matrix.base_ring()
    scale = ZZ(2) ** scale_bits
    M_mink = ideal.hnf.change_ring(RF) * minkowski_matrix
    L_int = Matrix(
        ZZ,
        [[(scale * M_mink[r, c]).round() for c in range(n)] for r in range(n)],
    )
    _, U = L_int.LLL(transformation=True)
    B_red = U * ideal.hnf
    return [tuple(ZZ(B_red[r, c]) for c in range(n)) for r in range(n)]


def _in_rowspace_hnf(H: Any, row_vec: Sequence[Any]) -> bool:
    """Check if row_vec in Z^k is an integer combination of the upper-triangular row-HNF H."""
    k = H.ncols()
    v = [ZZ(x) for x in row_vec]
    for i in range(k):
        piv = ZZ(H[i, i])
        if v[i] % piv != 0:
            return False
        q = v[i] // piv
        if q != 0:
            for j in range(i, k):
                v[j] -= q * ZZ(H[i, j])
    return all(x == 0 for x in v)


def _invariants_from_hnf(H: Any) -> tuple[int, ...]:
    """Extract sorted non-unit SNF invariant factors from a full-rank k x k HNF matrix."""
    D = H.smith_form(transformation=False)
    return tuple(sorted(int(D[i, i]) for i in range(H.nrows()) if D[i, i] > 1))


def _trial_smooth_cofactor(val: Any, rational_primes: tuple[Any, ...]) -> tuple[Any, dict[Any, int]]:
    """Factor out all primes in rational_primes from val > 0; return (cofactor, p_valuations)."""
    rem = ZZ(abs(val))
    p_vals: dict[Any, int] = {}
    for p in rational_primes:
        if rem % p == 0:
            cnt = 0
            while rem % p == 0:
                rem //= p
                cnt += 1
            p_vals[p] = cnt
    return rem, p_vals


def _canonical_row_key(row: Sequence[int]) -> tuple[int, ...] | None:
    """Return canonical sign-normalized tuple for deduplication, or None if all zero."""
    for val in row:
        if val != 0:
            if val < 0:
                return tuple(-int(x) for x in row)
            return tuple(int(x) for x in row)
    return None


def harvest_relations(
    fb: FactorBase,
    seed: int = 42,
    stabilization_window: int | None = None,
    exhaustive_check: bool = False,
    max_iterations: int | None = None,
) -> RelationHarvestResult:
    """Harvest smooth factor-base relations via Minkowski LLL reduction.

    EXAMPLES::

        sage: from classgroup_engine.core.field_invariants import compute_field_invariants
        sage: from classgroup_engine.core.factor_base import build_factor_base
        sage: from classgroup_engine.core.relations import harvest_relations
        sage: inv = compute_field_invariants("x^2 + 23")
        sage: fb = build_factor_base(inv)
        sage: res = harvest_relations(fb, seed=42)
        sage: res.final_rank == len(fb)
        True
    """
    inv = fb.field_invariants
    arith = fb.arith
    n = inv.degree
    k = len(fb)
    mink_mat = build_minkowski_matrix(inv, prec=200)

    if k == 0:
        return RelationHarvestResult(
            factor_base=fb,
            relation_matrix=Matrix(ZZ, 0, 0),
            minkowski_matrix=mink_mat,
            telemetry=(),
            final_rank=0,
            lll_calls=0,
            candidates_tested=0,
            smooth_hits=0,
            exhaustive_used=exhaustive_check,
            stabilization_window=0,
        )

    S = stabilization_window if stabilization_window is not None else max(25, 3 * k)
    if max_iterations is None:
        max_iterations = max(2500, 120 * k)

    rows: list[list[int]] = []
    seen_keys: set[tuple[int, ...]] = set()
    telemetry: list[RelationStepTelemetry] = []
    col_usage = [0] * k

    rank = 0
    H_lat: Any = None
    current_invs: tuple[int, ...] | None = None
    unchanged_streak = 0
    lll_calls = 0
    candidates_tested = 0
    smooth_hits = 0

    # Precompute prime index lookup per rational prime
    prime_indices_by_p: dict[Any, list[int]] = {}
    for idx, P in enumerate(fb.primes):
        prime_indices_by_p.setdefault(P.rational_prime, []).append(idx)

    def register_relation(row: list[int]) -> bool:
        nonlocal rank, H_lat, current_invs, unchanged_streak
        key = _canonical_row_key(row)
        if key is None or key in seen_keys:
            return False
        seen_keys.add(key)
        rows.append(row)
        for idx, val in enumerate(row):
            if val != 0:
                col_usage[idx] += 1

        if rank < k:
            rank = int(Matrix(ZZ, rows).rank())
            if rank == k:
                H_lat = Matrix(ZZ, rows).hermite_form(include_zero_rows=False)
                current_invs = _invariants_from_hnf(H_lat)
                unchanged_streak = 0
                h_tent = int(abs(H_lat.det()))
                telemetry.append(
                    RelationStepTelemetry(
                        relation_count=len(rows),
                        matrix_rank=rank,
                        tentative_invariants=current_invs,
                        tentative_class_number=h_tent,
                        unchanged_streak=unchanged_streak,
                    )
                )
            else:
                telemetry.append(
                    RelationStepTelemetry(
                        relation_count=len(rows),
                        matrix_rank=rank,
                        tentative_invariants=None,
                        tentative_class_number=None,
                        unchanged_streak=0,
                    )
                )
        else:
            if _in_rowspace_hnf(H_lat, row):
                unchanged_streak += 1
            else:
                H_lat = H_lat.stack(Matrix(ZZ, [row])).hermite_form(include_zero_rows=False)
                new_invs = _invariants_from_hnf(H_lat)
                if new_invs != current_invs:
                    current_invs = new_invs
                    unchanged_streak = 0
                else:
                    unchanged_streak += 1
            h_tent = int(abs(H_lat.det()))
            telemetry.append(
                RelationStepTelemetry(
                    relation_count=len(rows),
                    matrix_rank=rank,
                    tentative_invariants=current_invs,
                    tentative_class_number=h_tent,
                    unchanged_streak=unchanged_streak,
                )
            )
        return True

    def test_candidate_element(
        gamma_coords: tuple[Any, ...],
        norm_I: Any,
        exponents: Sequence[int],
    ) -> bool:
        nonlocal candidates_tested, smooth_hits
        if all(c == 0 for c in gamma_coords):
            return False
        candidates_tested += 1
        N_gamma = abs(arith.norm_element(gamma_coords))
        if N_gamma == 0:
            return False
        if N_gamma % norm_I != 0:
            raise AssertionError("Candidate element gamma in I has norm not divisible by N(I).")
        N_J = N_gamma // norm_I

        cofactor, _ = _trial_smooth_cofactor(N_J, fb.rational_primes)
        if cofactor != 1:
            return False

        _, p_vals_gamma = _trial_smooth_cofactor(N_gamma, fb.rational_primes)
        smooth_hits += 1

        v_vec = [0] * k
        for p, v_p_norm in p_vals_gamma.items():
            weighted_sum = 0
            for idx in prime_indices_by_p[p]:
                P_data = fb.primes[idx]
                v_P = arith.p_adic_valuation(
                    gamma_coords,
                    P_data.ideal,
                    p,
                    anti_unif=P_data.anti_uniformizer,
                )
                v_vec[idx] = v_P
                weighted_sum += P_data.inertia_degree * v_P
            if weighted_sum != v_p_norm:
                raise AssertionError(
                    f"Norm-valuation identity failed at p={p}: "
                    f"sum f*v_P={weighted_sum} != v_p(N)={v_p_norm}."
                )

        # Since (gamma) = I * J is principal and both I and J split over B,
        # the full valuation vector v(gamma) = e(I) + e(J) is a relation in Cl(K).
        rel_row = v_vec
        return register_relation(rel_row)

    def harvest_ideal(ideal: IdealHNF, exponents: Sequence[int], combo_bound: int = 1) -> int:
        nonlocal lll_calls
        lll_calls += 1
        norm_I = arith.norm(ideal)
        basis_vecs = lll_reduce_ideal(arith, mink_mat, ideal)
        new_added = 0
        seen_elts: set[tuple[Any, ...]] = set()

        # Always check the reduced basis vectors first
        for bv in basis_vecs:
            if bv not in seen_elts:
                seen_elts.add(bv)
                if test_candidate_element(bv, norm_I, exponents):
                    new_added += 1

        # Bounded small integer combinations of the LLL-reduced basis
        coeff_range = range(-combo_bound, combo_bound + 1)
        for coeffs in itertools.product(coeff_range, repeat=n):
            if all(c == 0 for c in coeffs):
                continue
            # Canonicalize sign so c and -c aren't both tested
            first_nz = next(c for c in coeffs if c != 0)
            if first_nz < 0:
                continue
            if sum(abs(c) for c in coeffs) == 1:
                continue
            cand = tuple(
                sum(ZZ(coeffs[r]) * basis_vecs[r][col] for r in range(n)) for col in range(n)
            )
            if cand not in seen_elts:
                seen_elts.add(cand)
                if test_candidate_element(cand, norm_I, exponents):
                    new_added += 1
        return new_added

    # Phase 0: Deterministic O_K relations (rational primes p <= M_K, LLL on O_K, singletons P_i)
    zero_exps = [0] * k
    for p in fb.rational_primes:
        p_coords = tuple(ZZ(p) * ZZ(c) for c in inv.one_coords)
        test_candidate_element(p_coords, ZZ(1), zero_exps)

    harvest_ideal(arith.unit_ideal(), zero_exps, combo_bound=2 if n == 2 else 1)

    for idx, P_data in enumerate(fb.primes):
        exps = [0] * k
        exps[idx] = 1
        harvest_ideal(P_data.ideal, exps, combo_bound=1)

    # Optional exhaustive enumeration of all ideal products with N(I) <= floor(M_K)
    if exhaustive_check:
        bound = int(inv.minkowski_bound_floor)
        # Generate all exponent tuples recursively with prod N(P_i)^{e_i} <= bound
        prime_norms = [int(P.norm) for P in fb.primes]

        def enum_ideals(pos: int, cur_norm: int, cur_ideal: IdealHNF, cur_exps: list[int]) -> None:
            if pos == k:
                if any(e > 0 for e in cur_exps):
                    harvest_ideal(cur_ideal, cur_exps, combo_bound=1)
                return
            # e_pos = 0
            enum_ideals(pos + 1, cur_norm, cur_ideal, cur_exps)
            # e_pos >= 1
            p_norm = prime_norms[pos]
            next_norm = cur_norm * p_norm
            next_ideal = cur_ideal
            exp_val = 0
            while next_norm <= bound:
                exp_val += 1
                next_ideal = arith.ideal_product(next_ideal, fb.primes[pos].ideal)
                cur_exps[pos] = exp_val
                enum_ideals(pos + 1, next_norm, next_ideal, cur_exps)
                next_norm *= p_norm
            cur_exps[pos] = 0

        enum_ideals(0, 1, arith.unit_ideal(), [0] * k)

    # Phase 1 & 2: Random-ideal LLL harvesting until full rank + stabilization
    rng = random.Random(int(seed))
    dry_streak = 0
    iterations = 0
    while (rank < k or unchanged_streak < S) and iterations < max_iterations:
        if rank == k and current_invs == () and (unchanged_streak >= min(S, 10) or dry_streak >= 25):
            # Once rowspace(M) == Z^k (h_tentative == 1), Cl(K) is proven trivial and cannot change.
            break
        iterations += 1
        max_exp = 2 if dry_streak < 15 else (3 if dry_streak < 35 else 4)
        num_active = rng.randint(1, min(3 if k <= 8 else 4, k))

        if rank < k and rng.random() < 0.35:
            # Bias toward under-represented factor-base columns when seeking full rank
            ranked_cols = sorted(range(k), key=lambda idx: (col_usage[idx], rng.random()))
            pool = ranked_cols[: max(num_active, min(k, 4))]
            chosen = rng.sample(pool, num_active)
        else:
            chosen = rng.sample(range(k), num_active)

        exps = [0] * k
        ideal = arith.unit_ideal()
        for idx in chosen:
            e_val = rng.randint(1, max_exp)
            exps[idx] = e_val
            ideal = arith.ideal_product(ideal, arith.ideal_power(fb.primes[idx].ideal, e_val))

        added = harvest_ideal(ideal, exps, combo_bound=1 if dry_streak < 25 else 2)
        if added == 0:
            dry_streak += 1
        else:
            dry_streak = 0

    rel_mat = Matrix(ZZ, rows) if rows else Matrix(ZZ, 0, k)
    return RelationHarvestResult(
        factor_base=fb,
        relation_matrix=rel_mat,
        minkowski_matrix=mink_mat,
        telemetry=tuple(telemetry),
        final_rank=rank,
        lll_calls=lll_calls,
        candidates_tested=candidates_tested,
        smooth_hits=smooth_hits,
        exhaustive_used=exhaustive_check,
        stabilization_window=S,
    )
