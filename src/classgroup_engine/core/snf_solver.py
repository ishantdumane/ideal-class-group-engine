"""Smith Normal Form solver, naive reference SNF, and class group generator recovery.

Convention:
-----------
Factor base B = [P_1, ..., P_k].
Relation rows form M in Z^{r x k}, so Cl(K) ~= Z^k / rowspace(M).
Using D, U, V = M.smith_form() satisfying U * M * V == D with U in GL_r(Z), V in GL_k(Z):
rowspace(M) = rowspace(D * V^{-1}), so the non-unit diagonal entries d_j > 1 of D
give Cl(K) ~= bigoplus Z / d_j Z, and row j of V^{-1} encodes a generator ideal class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from sage.all import Matrix, ZZ, identity_matrix, prod

from classgroup_engine.core.factor_base import FactorBase
from classgroup_engine.core.ideals import IdealHNF
from classgroup_engine.core.relations import RelationHarvestResult, lll_reduce_ideal


@dataclass(frozen=True)
class ClassGroupGenerator:
    """Cyclic factor generator of Cl(K) with its order, exponent vector, and reduced ideal."""

    order: int
    exponent_vector: tuple[int, ...]
    representative_ideal: IdealHNF
    norm: Any


@dataclass
class ClassGroupResult:
    """Complete computed ideal class group structure and generator representatives."""

    factor_base: FactorBase
    harvest_result: RelationHarvestResult
    class_number: int
    invariant_factors: tuple[int, ...]
    generators: tuple[ClassGroupGenerator, ...]
    snf_diagonal: tuple[int, ...]
    unimodular_V_inv: Any

    def structure_string(self) -> str:
        """Human-readable cyclic decomposition such as 'C3 x C12' or 'trivial (C1)'."""
        if not self.invariant_factors:
            return "trivial (C1)"
        return " x ".join(f"C{d}" for d in self.invariant_factors)


def smith_normal_form_naive(M: Any) -> tuple[Any, Any, Any]:
    """Compute the Smith Normal Form (D, U, V) of an integer matrix M from scratch.

    Returns (D, U, V) over ZZ satisfying U * M * V == D, with U in GL_r(Z),
    V in GL_k(Z), and D having non-negative diagonal d_0 | d_1 | ... | d_{s-1}.

    EXAMPLES::

        sage: from sage.all import Matrix, ZZ
        sage: from classgroup_engine.core.snf_solver import smith_normal_form_naive
        sage: M = Matrix(ZZ, [[2, 4, 4], [-6, 6, 12], [10, -4, -16]])
        sage: D, U, V = smith_normal_form_naive(M)
        sage: U * M * V == D
        True
        sage: abs(U.det()) == 1 and abs(V.det()) == 1
        True
        sage: [D[i, i] for i in range(3)]
        [2, 6, 12]
    """
    A = Matrix(ZZ, M)
    r = A.nrows()
    k = A.ncols()
    U = identity_matrix(ZZ, r)
    V = identity_matrix(ZZ, k)

    # Work on mutable lists of ZZ for fast elementary row/column operations
    a_rows = [[ZZ(A[i, j]) for j in range(k)] for i in range(r)]
    u_rows = [[ZZ(U[i, j]) for j in range(r)] for i in range(r)]
    v_rows = [[ZZ(V[i, j]) for j in range(k)] for i in range(k)]

    def swap_rows(i1: int, i2: int) -> None:
        if i1 != i2:
            a_rows[i1], a_rows[i2] = a_rows[i2], a_rows[i1]
            u_rows[i1], u_rows[i2] = u_rows[i2], u_rows[i1]

    def swap_cols(j1: int, j2: int) -> None:
        if j1 != j2:
            for row in a_rows:
                row[j1], row[j2] = row[j2], row[j1]
            for row in v_rows:
                row[j1], row[j2] = row[j2], row[j1]

    def negate_row(i: int) -> None:
        a_rows[i] = [-x for x in a_rows[i]]
        u_rows[i] = [-x for x in u_rows[i]]

    def add_row_mult(dst: int, src: int, factor: Any) -> None:
        if factor == 0:
            return
        for j in range(k):
            a_rows[dst][j] += factor * a_rows[src][j]
        for j in range(r):
            u_rows[dst][j] += factor * u_rows[src][j]

    def add_col_mult(dst: int, src: int, factor: Any) -> None:
        if factor == 0:
            return
        for i in range(r):
            a_rows[i][dst] += factor * a_rows[i][src]
        for i in range(k):
            v_rows[i][dst] += factor * v_rows[i][src]

    limit = min(r, k)
    for t in range(limit):
        while True:
            # Find nonzero entry in A[t:, t:] with minimum absolute value
            best_val = None
            best_pos = None
            for i in range(t, r):
                for j in range(t, k):
                    val = abs(a_rows[i][j])
                    if val != 0 and (best_val is None or val < best_val):
                        best_val = val
                        best_pos = (i, j)
            if best_pos is None:
                break

            pi, pj = best_pos
            swap_rows(t, pi)
            swap_cols(t, pj)
            if a_rows[t][t] < 0:
                negate_row(t)

            piv = a_rows[t][t]
            # Eliminate column t below row t
            col_changed = False
            for i in range(t + 1, r):
                if a_rows[i][t] != 0:
                    q = a_rows[i][t] // piv
                    add_row_mult(i, t, -q)
                    if a_rows[i][t] != 0:
                        col_changed = True
            if col_changed:
                continue

            # Eliminate row t to the right of column t
            row_changed = False
            for j in range(t + 1, k):
                if a_rows[t][j] != 0:
                    q = a_rows[t][j] // piv
                    add_col_mult(j, t, -q)
                    if a_rows[t][j] != 0:
                        row_changed = True
            if row_changed:
                continue

            # Enforce divisibility across the trailing submatrix A[t+1:, t+1:]
            bad_pos = None
            for i in range(t + 1, r):
                for j in range(t + 1, k):
                    if a_rows[i][j] % piv != 0:
                        bad_pos = (i, j)
                        break
                if bad_pos is not None:
                    break
            if bad_pos is not None:
                add_row_mult(t, bad_pos[0], ZZ(1))
                continue

            break

        # If submatrix is zero, remaining diagonals are zero too
        if a_rows[t][t] == 0:
            break

    D_mat = Matrix(ZZ, a_rows)
    U_mat = Matrix(ZZ, u_rows)
    V_mat = Matrix(ZZ, v_rows)
    if U_mat * A * V_mat != D_mat:
        raise AssertionError("Naive SNF failed verification U * M * V == D.")
    return D_mat, U_mat, V_mat


def _reduce_generator_ideal(
    fb: FactorBase,
    minkowski_matrix: Any,
    exponent_vec: Sequence[int],
) -> IdealHNF:
    """Turn a fractional exponent vector into a small-norm equivalent integral IdealHNF."""
    arith = fb.arith
    k = len(fb)

    # Shift any negative exponents into non-negative exponents using [(p)] = sum e_P [P] = 0.
    pos_exps = [int(x) for x in exponent_vec]
    for p, p_primes in fb.primes_by_p.items():
        indices = [idx for idx, P in enumerate(fb.primes) if P.rational_prime == p]
        neg_ratios = [
            (-pos_exps[idx] + P.ramification_index - 1) // P.ramification_index
            for idx, P in zip(indices, p_primes)
            if pos_exps[idx] < 0
        ]
        if neg_ratios:
            mult = max(neg_ratios)
            for idx, P in zip(indices, p_primes):
                pos_exps[idx] += mult * P.ramification_index

    ideal = arith.unit_ideal()
    for idx, e_val in enumerate(pos_exps):
        if e_val > 0:
            ideal = arith.ideal_product(ideal, arith.ideal_power(fb.primes[idx].ideal, e_val))

    # Double LLL inversion: I -> J = (g1)*I^{-1} (class -[I]) -> J' = (g2)*J^{-1} (class +[I])
    # yields an equivalent integral ideal of norm <= c * sqrt(|Delta_K|).
    for _ in range(2):
        basis_vecs = lll_reduce_ideal(arith, minkowski_matrix, ideal)
        best_gamma = min(
            (bv for bv in basis_vecs if any(c != 0 for c in bv)),
            key=lambda bv: abs(arith.norm_element(bv)),
        )
        ideal = arith.ideal_quotient_principal(best_gamma, ideal)

    return ideal


def solve_class_group(fb: FactorBase, harvest: RelationHarvestResult) -> ClassGroupResult:
    """Compute Cl(K) structure and explicit generators from the relation matrix via SNF.

    EXAMPLES::

        sage: from classgroup_engine.core.field_invariants import compute_field_invariants
        sage: from classgroup_engine.core.factor_base import build_factor_base
        sage: from classgroup_engine.core.relations import harvest_relations
        sage: from classgroup_engine.core.snf_solver import solve_class_group
        sage: inv = compute_field_invariants("x^2 + 23")
        sage: fb = build_factor_base(inv)
        sage: harv = harvest_relations(fb, seed=42)
        sage: res = solve_class_group(fb, harv)
        sage: res.class_number, res.invariant_factors
        (3, (3,))
    """
    k = len(fb)
    if k == 0:
        return ClassGroupResult(
            factor_base=fb,
            harvest_result=harvest,
            class_number=1,
            invariant_factors=(),
            generators=(),
            snf_diagonal=(),
            unimodular_V_inv=Matrix(ZZ, 0, 0),
        )

    M = harvest.relation_matrix
    if harvest.final_rank < k:
        raise RuntimeError(
            f"Relation matrix does not have full column rank ({harvest.final_rank} < {k}); "
            "cannot determine finite class group."
        )

    D, U, V = M.smith_form()
    if U * M * V != D:
        raise AssertionError("Sage smith_form failed U * M * V == D invariant.")
    V_inv = V.inverse()

    diag = tuple(int(D[i, i]) for i in range(k))
    inv_factors = tuple(sorted(d for d in diag if d > 1))
    class_number = int(prod(inv_factors, 1))

    generators: list[ClassGroupGenerator] = []
    for j, d_j in enumerate(diag):
        if d_j <= 1:
            continue
        exp_vec = tuple(int(V_inv[j, i]) for i in range(k))
        rep_ideal = _reduce_generator_ideal(fb, harvest.minkowski_matrix, exp_vec)
        generators.append(
            ClassGroupGenerator(
                order=d_j,
                exponent_vector=exp_vec,
                representative_ideal=rep_ideal,
                norm=fb.arith.norm(rep_ideal),
            )
        )

    # Sort generators to match sorted ascending invariant factors
    generators.sort(key=lambda g: g.order)

    return ClassGroupResult(
        factor_base=fb,
        harvest_result=harvest,
        class_number=class_number,
        invariant_factors=inv_factors,
        generators=tuple(generators),
        snf_diagonal=diag,
        unimodular_V_inv=V_inv,
    )
