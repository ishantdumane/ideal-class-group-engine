"""Prime ideal factor base construction via Dedekind-Kummer and Buchmann-Lenstra splitting.

Constructs all prime ideals P of O_K lying above rational primes p <= floor(M_K):
- Regular primes (p does not divide [O_K : Z[alpha]]): Dedekind-Kummer theorem.
- Index-dividing primes (p | [O_K : Z[alpha]]): explicit F_p-algebra decomposition
  of A = O_K / p*O_K via nilradical extraction and Berlekamp Frobenius splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sage.all import GF, Matrix, VectorSpace, ZZ, identity_matrix, primes, vector

from classgroup_engine.core.field_invariants import FieldInvariants
from classgroup_engine.core.ideals import IdealArithmetic, IdealHNF


@dataclass(frozen=True)
class PrimeIdealData:
    """Prime ideal P above rational prime p with ramification, inertia, and anti-uniformizer."""

    ideal: IdealHNF
    rational_prime: Any
    ramification_index: int
    inertia_degree: int
    norm: Any
    anti_uniformizer: tuple[Any, ...]
    from_index_divisor: bool

    def __repr__(self) -> str:
        tag = " [index-divisor]" if self.from_index_divisor else ""
        return (
            f"PrimeIdealData(p={self.rational_prime}, N={self.norm}, "
            f"e={self.ramification_index}, f={self.inertia_degree}{tag})"
        )


@dataclass
class FactorBase:
    """Ordered factor base of prime ideals up to the Minkowski bound."""

    field_invariants: FieldInvariants
    arith: IdealArithmetic
    primes: tuple[PrimeIdealData, ...]
    rational_primes: tuple[Any, ...]
    primes_by_p: dict[Any, tuple[PrimeIdealData, ...]]
    index_divisors: tuple[Any, ...]

    def __len__(self) -> int:
        return len(self.primes)


def _split_regular_prime(
    inv: FieldInvariants,
    arith: IdealArithmetic,
    p: Any,
) -> list[PrimeIdealData]:
    """Factor p*O_K via Dedekind-Kummer when p does not divide [O_K : Z[alpha]]."""
    Fp = GF(p)
    f_mod = inv.normalized_poly.change_ring(Fp)
    K = inv.field
    alpha = K.gen()
    p_ideal = arith.principal_ideal(p * K.one())

    result: list[PrimeIdealData] = []
    for g_mod, e in f_mod.factor():
        g_zz = g_mod.change_ring(ZZ)
        g_alpha = g_zz(alpha)
        P_ideal = arith.ideal_sum(p_ideal, arith.principal_ideal(g_alpha))
        f_deg = int(g_mod.degree())
        anti_unif = arith.anti_uniformizer(P_ideal, p)
        result.append(
            PrimeIdealData(
                ideal=P_ideal,
                rational_prime=p,
                ramification_index=int(e),
                inertia_degree=f_deg,
                norm=p**f_deg,
                anti_uniformizer=anti_unif,
                from_index_divisor=False,
            )
        )
    return result


def _algebra_mul_matrix(T_bar: list[Any], u_vec: Any) -> Any:
    """Return the F_p multiplication matrix M(u) such that x * M(u) = x * u in A."""
    mat = Matrix(u_vec.base_ring(), len(T_bar), len(T_bar))
    for i, coeff in enumerate(u_vec):
        if coeff != 0:
            mat += coeff * T_bar[i]
    return mat


def _algebra_pow(T_bar: list[Any], one_vec: Any, base_vec: Any, exp: int) -> Any:
    """Compute base_vec^exp in A = O_K / p*O_K via binary exponentiation."""
    res = one_vec
    cur = base_vec
    e = int(exp)
    while e > 0:
        if e & 1:
            res = res * _algebra_mul_matrix(T_bar, cur)
        e >>= 1
        if e > 0:
            cur = cur * _algebra_mul_matrix(T_bar, cur)
    return res


def _split_index_divisor_prime(
    inv: FieldInvariants,
    arith: IdealArithmetic,
    p: Any,
) -> list[PrimeIdealData]:
    """Factor p*O_K for an index-dividing prime p | [O_K : Z[alpha]] via Buchmann-Lenstra."""
    n = inv.degree
    Fp = GF(p)
    V = VectorSpace(Fp, n)
    T_bar = [M.change_ring(Fp) for M in arith.mult_matrices]
    one_vec = vector(Fp, [Fp(c) for c in inv.one_coords])

    # Step 1: Compute nilradical I_p = rad(A) = ker(x -> x^(p^k)) with p^k >= n.
    q = int(p)
    while q < n:
        q *= int(p)
    frob_q_rows = [_algebra_pow(T_bar, one_vec, V.gen(i), q) for i in range(n)]
    frob_q_mat = Matrix(Fp, frob_q_rows)
    nilradical = frob_q_mat.left_kernel()

    # Step 2: Recursively split radical ideals J using the Berlekamp subalgebra of A / J.
    maximal_ideals: list[Any] = []

    def split_radical(J: Any) -> None:
        E = J.basis_matrix()  # Reduced row echelon form
        pivots = set(E.pivots())
        free_cols = [col for col in range(n) if col not in pivots]
        m = len(free_cols)
        if m == 0:
            raise AssertionError("Encountered improper full-space ideal while splitting A.")
        if m == 1:
            maximal_ideals.append(J)
            return

        pivot_rows = list(zip(E.pivots(), range(E.nrows())))

        def proj(v: Any) -> Any:
            w = vector(Fp, v)
            for p_col, r_idx in pivot_rows:
                coeff = w[p_col]
                if coeff != 0:
                    w -= coeff * E.row(r_idx)
            return vector(Fp, [w[c] for c in free_cols])

        def lift(w_bar: Any) -> Any:
            res = V.zero()
            for idx, col in enumerate(free_cols):
                if w_bar[idx] != 0:
                    res += w_bar[idx] * V.gen(col)
            return res

        # Frobenius matrix on A_bar = A / J
        phi_rows = [proj(_algebra_pow(T_bar, one_vec, V.gen(col), int(p))) for col in free_cols]
        phi_bar = Matrix(Fp, phi_rows)
        berlekamp = (phi_bar - identity_matrix(Fp, m)).left_kernel()

        if berlekamp.dimension() == 1:
            maximal_ideals.append(J)
            return

        one_bar = proj(one_vec)
        one_span = VectorSpace(Fp, m).subspace([one_bar])
        chosen_bar = None
        for b_vec in berlekamp.basis():
            if b_vec not in one_span:
                chosen_bar = b_vec
                break
        if chosen_bar is None:
            raise AssertionError("Berlekamp subspace has dim > 1 but no non-scalar element found.")

        u_vec = lift(chosen_bar)
        M_u_A = _algebra_mul_matrix(T_bar, u_vec)
        M_u_bar = Matrix(Fp, [proj(V.gen(col) * M_u_A) for col in free_cols])
        min_poly = M_u_bar.minimal_polynomial()
        roots = min_poly.roots(multiplicities=False)
        if len(roots) < 2:
            raise AssertionError(
                f"Expected >= 2 roots for Berlekamp element minimal poly, got {min_poly}."
            )

        for root in roots:
            M_shift = _algebra_mul_matrix(T_bar, u_vec - root * one_vec)
            new_gens = list(J.basis()) + [M_shift.row(r) for r in range(n)]
            J_sub = V.subspace(new_gens)
            split_radical(J_sub)

    split_radical(nilradical)

    # Step 3: Lift each maximal ideal back to an HNF ideal of O_K.
    p_hnf = p * identity_matrix(ZZ, n)
    p_elt = p * inv.field.one()
    result: list[PrimeIdealData] = []
    for max_id in maximal_ideals:
        lifted_rows = [[ZZ(c) for c in vec] for vec in max_id.basis()]
        mat = Matrix(ZZ, lifted_rows) if lifted_rows else Matrix(ZZ, 0, n)
        P_ideal = arith.from_generators_matrix(p_hnf.stack(mat))
        f_deg = n - int(max_id.dimension())
        anti_unif = arith.anti_uniformizer(P_ideal, p)
        e_ram = arith.p_adic_valuation(p_elt, P_ideal, p, anti_unif=anti_unif)
        result.append(
            PrimeIdealData(
                ideal=P_ideal,
                rational_prime=p,
                ramification_index=e_ram,
                inertia_degree=f_deg,
                norm=p**f_deg,
                anti_uniformizer=anti_unif,
                from_index_divisor=True,
            )
        )
    return result


def build_factor_base(inv: FieldInvariants) -> FactorBase:
    """Build and verify all prime ideals above rational primes p <= floor(M_K).

    EXAMPLES::

        sage: from classgroup_engine.core.field_invariants import compute_field_invariants
        sage: from classgroup_engine.core.factor_base import build_factor_base
        sage: inv = compute_field_invariants("x^3 + x^2 - 2*x + 8")
        sage: fb = build_factor_base(inv)
        sage: fb.index_divisors
        (2,)
        sage: [(P.rational_prime, P.ramification_index, P.inertia_degree) for P in fb.primes_by_p[2]]
        [(2, 1, 1), (2, 1, 1), (2, 1, 1)]
    """
    arith = IdealArithmetic(inv)
    bound = int(inv.minkowski_bound_floor)
    if bound < 2:
        return FactorBase(
            field_invariants=inv,
            arith=arith,
            primes=(),
            rational_primes=(),
            primes_by_p={},
            index_divisors=(),
        )

    rat_primes = tuple(ZZ(p) for p in primes(2, bound + 1))
    all_primes: list[PrimeIdealData] = []
    primes_by_p: dict[Any, tuple[PrimeIdealData, ...]] = {}
    index_divisors: list[Any] = []

    for p in rat_primes:
        is_bad = (inv.index % p == 0)
        if is_bad:
            index_divisors.append(p)
            p_list = _split_index_divisor_prime(inv, arith, p)
        else:
            p_list = _split_regular_prime(inv, arith, p)

        # Deterministic sort by (norm, HNF rows)
        p_list.sort(key=lambda P: (P.norm, tuple(ZZ(x) for x in P.ideal.hnf.list())))

        # Verify fundamental identity sum e_i * f_i == n and prod P_i^{e_i} == p*O_K
        deg_sum = sum(P.ramification_index * P.inertia_degree for P in p_list)
        if deg_sum != inv.degree:
            raise AssertionError(
                f"Factorization degree sum mismatch at p={p}: {deg_sum} != {inv.degree}."
            )
        prod_ideal = arith.unit_ideal()
        for P in p_list:
            prod_ideal = arith.ideal_product(prod_ideal, arith.ideal_power(P.ideal, P.ramification_index))
        expected_p_ideal = arith.principal_ideal(p * inv.field.one())
        if not arith.equals(prod_ideal, expected_p_ideal):
            raise AssertionError(f"Prime factorization product mismatch at p={p}.")

        primes_by_p[p] = tuple(p_list)
        all_primes.extend(p_list)

    return FactorBase(
        field_invariants=inv,
        arith=arith,
        primes=tuple(all_primes),
        rational_primes=rat_primes,
        primes_by_p=primes_by_p,
        index_divisors=tuple(index_divisors),
    )
