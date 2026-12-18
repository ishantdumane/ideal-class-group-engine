"""Hermite Normal Form (HNF) ideal arithmetic and anti-uniformizer valuations.

Convention:
-----------
Let B = [w_1, ..., w_n] be the integral basis of O_K from FieldInvariants.
Every element gamma in O_K is represented by its integer coordinate row vector
v(gamma) = (c_1, ..., c_n) in Z^n such that gamma = sum_{i=1}^n c_i * w_i.

Every nonzero integral ideal I subseteq O_K is represented by its unique n x n
integer **row Hermite Normal Form (HNF)** matrix H_I in M_n(Z), whose rows form
a Z-basis of I with respect to B. In SageMath, M.hermite_form(include_zero_rows=False)
produces the canonical upper-triangular row-HNF with positive diagonal pivots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from sage.all import GF, Matrix, ZZ, block_matrix, identity_matrix, vector

from classgroup_engine.core.field_invariants import FieldInvariants


@dataclass(frozen=True)
class IdealHNF:
    """Nonzero integral ideal of O_K represented by its row-HNF matrix over Z."""

    hnf: Any
    field_invariants: FieldInvariants

    def __post_init__(self) -> None:
        n = self.field_invariants.degree
        if self.hnf.nrows() != n or self.hnf.ncols() != n:
            raise ValueError(f"Ideal HNF must be {n}x{n}, got {self.hnf.nrows()}x{self.hnf.ncols()}.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IdealHNF):
            return False
        return (
            self.field_invariants.normalized_poly == other.field_invariants.normalized_poly
            and self.hnf == other.hnf
        )

    def __hash__(self) -> int:
        return hash((tuple(ZZ(x) for x in self.hnf.list()), str(self.field_invariants.normalized_poly)))

    def __repr__(self) -> str:
        rows = [list(self.hnf.row(i)) for i in range(self.hnf.nrows())]
        return f"IdealHNF(norm={abs(self.hnf.det())}, hnf={rows})"


class IdealArithmetic:
    """Exact HNF ideal arithmetic and p-adic valuation engine using the multiplication tensor."""

    def __init__(self, inv: FieldInvariants) -> None:
        self.inv = inv
        self.n = inv.degree
        # T_i has entries (T_i)_{j,k} = M_{i,j,k}, so row vector v(y) maps to v(y) * T_i = v(w_i * y).
        self.mult_matrices = [
            Matrix(ZZ, [[inv.mult_tensor[i][j][k] for k in range(self.n)] for j in range(self.n)])
            for i in range(self.n)
        ]
        self._unit_hnf = identity_matrix(ZZ, self.n)
        self._unit_ideal = IdealHNF(self._unit_hnf, inv)

    def unit_ideal(self) -> IdealHNF:
        """Return the unit ideal O_K."""
        return self._unit_ideal

    def coords(self, gamma: Any) -> tuple[Any, ...]:
        """Convert an element of O_K (or an integer coordinate sequence) to an integral basis tuple."""
        if isinstance(gamma, (tuple, list)):
            if len(gamma) != self.n:
                raise ValueError(f"Expected coordinate vector of length {self.n}, got {len(gamma)}.")
            return tuple(ZZ(c) for c in gamma)

        K = self.inv.field
        elt = K(gamma)
        v_qq = vector(self.inv.basis_change_inv.base_ring(), list(elt.list())) * self.inv.basis_change_inv
        res = []
        for c in v_qq:
            if c not in ZZ:
                raise ValueError(f"Element {gamma} does not lie in O_K (coord {c}).")
            res.append(ZZ(c))
        return tuple(res)

    def element_from_coords(self, coords: Sequence[Any]) -> Any:
        """Reconstruct a NumberField element from its integral basis coordinates."""
        if len(coords) != self.n:
            raise ValueError(f"Expected {self.n} coordinates, got {len(coords)}.")
        return sum(ZZ(coords[i]) * self.inv.integral_basis[i] for i in range(self.n))

    def regular_matrix(self, gamma: Any) -> Any:
        """Return the n x n integer matrix R(gamma) such that v(y * gamma) = v(y) * R(gamma)."""
        c = self.coords(gamma)
        mat = Matrix(ZZ, self.n, self.n)
        for i in range(self.n):
            if c[i] != 0:
                mat += c[i] * self.mult_matrices[i]
        return mat

    def multiply_elements(self, a: Any, b: Any) -> tuple[Any, ...]:
        """Multiply two elements of O_K using the multiplication tensor and return coordinates."""
        va = vector(ZZ, self.coords(a))
        Rb = self.regular_matrix(b)
        prod = va * Rb
        return tuple(ZZ(x) for x in prod)

    def norm_element(self, gamma: Any) -> Any:
        """Compute N_{K/Q}(gamma) = det(R(gamma)) directly from the multiplication tensor."""
        return ZZ(self.regular_matrix(gamma).det())

    def norm(self, I: IdealHNF) -> Any:
        """Return the ideal norm N(I) = |det(H_I)|."""
        return ZZ(abs(I.hnf.det()))

    def equals(self, I: IdealHNF, J: IdealHNF) -> bool:
        """Check exact equality of two ideals via their canonical HNF matrices."""
        return I.hnf == J.hnf

    def contains(self, I: IdealHNF, gamma: Any) -> bool:
        """Return True iff gamma in O_K belongs to the ideal I.

        Uses exact forward-substitution against the upper-triangular row-HNF matrix H_I.
        """
        v = [ZZ(x) for x in self.coords(gamma)]
        H = I.hnf
        for i in range(self.n):
            piv = ZZ(H[i, i])
            if v[i] % piv != 0:
                return False
            q = v[i] // piv
            if q != 0:
                for j in range(i, self.n):
                    v[j] -= q * ZZ(H[i, j])
        return all(x == 0 for x in v)

    def from_generators_matrix(self, mat: Any) -> IdealHNF:
        """Reduce an m x n integer matrix of generator rows to a canonical IdealHNF."""
        hnf = Matrix(ZZ, mat).hermite_form(include_zero_rows=False)
        if hnf.nrows() != self.n:
            raise ValueError(
                f"Generators do not span a full-rank (nonzero) ideal: rank {hnf.nrows()} < {self.n}."
            )
        return IdealHNF(hnf, self.inv)

    def ideal_sum(self, I: IdealHNF, J: IdealHNF) -> IdealHNF:
        """Compute I + J by HNF reduction of the stacked Z-bases."""
        stacked = I.hnf.stack(J.hnf)
        return self.from_generators_matrix(stacked)

    def ideal_product(self, I: IdealHNF, J: IdealHNF) -> IdealHNF:
        """Compute I * J from pairwise products of basis elements reduced via HNF."""
        blocks = [J.hnf * self.regular_matrix(tuple(I.hnf.row(r))) for r in range(self.n)]
        stacked = blocks[0]
        for blk in blocks[1:]:
            stacked = stacked.stack(blk)
        return self.from_generators_matrix(stacked)

    def ideal_power(self, I: IdealHNF, exp: int) -> IdealHNF:
        """Compute I^exp for exp >= 0 using binary exponentiation."""
        if exp < 0:
            raise ValueError(f"Ideal exponent must be non-negative, got {exp}.")
        result = self.unit_ideal()
        base = I
        e = int(exp)
        while e > 0:
            if e & 1:
                result = self.ideal_product(result, base)
            e >>= 1
            if e > 0:
                base = self.ideal_product(base, base)
        return result

    def principal_ideal(self, gamma: Any) -> IdealHNF:
        """Construct the nonzero principal ideal (gamma) = gamma * O_K."""
        c = self.coords(gamma)
        if all(x == 0 for x in c):
            raise ValueError("Cannot construct a nonzero principal ideal from 0.")
        return self.from_generators_matrix(self.regular_matrix(c))

    def ideal_quotient_principal(self, gamma: Any, I: IdealHNF) -> IdealHNF:
        """Compute J = (gamma) * I^{-1} = {x in O_K : x * I subseteq (gamma)} for gamma in I \\ {0}."""
        if not self.contains(I, gamma):
            raise ValueError("gamma must belong to I to form integral ideal (gamma) * I^{-1}.")
        H_g = self.principal_ideal(gamma).hnf
        D = ZZ(abs(H_g.det()))
        M_adj = (D * H_g.inverse()).change_ring(ZZ)

        blocks = [
            (self.regular_matrix(tuple(I.hnf.row(r))) * M_adj) for r in range(self.n)
        ]
        W = blocks[0]
        for blk in blocks[1:]:
            W = W.augment(blk)

        B = block_matrix([[W], [-D * identity_matrix(ZZ, self.n**2)]])
        ker_basis = B.left_kernel().matrix()[:, : self.n]
        return self.from_generators_matrix(ker_basis)

    def anti_uniformizer(self, P: IdealHNF, p: int) -> tuple[Any, ...]:
        """Compute an anti-uniformizer numerator x in (p*O_K : P) \\ p*O_K (Cohen Alg. 4.8.17).

        The returned vector x in Z^n defines pi_P = x / p in P^{-1} \\ O_K satisfying:
        v_P(pi_P) = -1 and v_Q(pi_P) >= 0 for every prime ideal Q != P.

        EXAMPLES::

            sage: from classgroup_engine.core.field_invariants import compute_field_invariants
            sage: from classgroup_engine.core.ideals import IdealArithmetic
            sage: inv = compute_field_invariants("x^2 + 23")
            sage: arith = IdealArithmetic(inv)
            sage: p_ideal = arith.principal_ideal(2 * inv.field.one())
            sage: gen = inv.integral_basis[1]  # (1 + sqrt(-23))/2, norm 6
            sage: P = arith.ideal_sum(p_ideal, arith.principal_ideal(gen))
            sage: arith.norm(P)
            2
            sage: x = arith.anti_uniformizer(P, 2)
            sage: arith.p_adic_valuation(gen, P, 2, anti_unif=x)
            1
        """
        p_zz = ZZ(p)
        Fp = GF(p_zz)
        blocks = [self.regular_matrix(tuple(P.hnf.row(r))).change_ring(Fp) for r in range(self.n)]
        sys_mat = blocks[0]
        for blk in blocks[1:]:
            sys_mat = sys_mat.augment(blk)

        left_ker = sys_mat.left_kernel()
        if left_ker.dimension() < 1:
            raise ValueError(f"Ideal {P} does not admit an anti-uniformizer above p={p}.")
        x_fp = left_ker.basis()[0]
        x_zz = tuple(ZZ(c) for c in x_fp)
        if all(c % p_zz == 0 for c in x_zz):
            raise AssertionError("Anti-uniformizer numerator unexpectedly lies in p*O_K.")
        return x_zz

    def p_adic_valuation(
        self,
        gamma: Any,
        P: IdealHNF,
        p: int,
        anti_unif: tuple[Any, ...] | None = None,
    ) -> int:
        """Compute exact v_P(gamma) for gamma in O_K \\ {0} without calling .factor()."""
        cur = [ZZ(c) for c in self.coords(gamma)]
        if all(c == 0 for c in cur):
            raise ValueError("Valuation of 0 is +infinity (not supported).")

        if anti_unif is None:
            anti_unif = self.anti_uniformizer(P, p)

        p_zz = ZZ(p)
        R_x = self.regular_matrix(anti_unif)
        val = 0
        while True:
            prod = vector(ZZ, cur) * R_x
            if all(ZZ(entry) % p_zz == 0 for entry in prod):
                cur = [ZZ(entry) // p_zz for entry in prod]
                val += 1
            else:
                break
        return val
