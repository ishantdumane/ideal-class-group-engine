"""Number field normalization, integral basis, multiplication tensor, and Minkowski bound.

This module initializes the core invariants of a quadratic or cubic number field
K = Q(alpha) defined by an irreducible polynomial f(x) over Q or Z, using only
allowed low-level SageMath primitives (NumberField, maximal_order, Matrix, RealField).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sage.all import (
    CC,
    ComplexField,
    Matrix,
    NumberField,
    PolynomialRing,
    QQ,
    RR,
    RealField,
    ZZ,
    factorial,
    vector,
)


@dataclass(frozen=True)
class FieldInvariants:
    """Immutable container of exact invariants and integral-basis structure of K."""

    defining_poly: Any
    normalized_poly: Any
    field: Any
    degree: int
    signature: tuple[int, int]
    integral_basis: tuple[Any, ...]
    basis_change_matrix: Any
    basis_change_inv: Any
    one_coords: tuple[Any, ...]
    alpha_coords: tuple[Any, ...]
    mult_tensor: tuple[tuple[tuple[Any, ...], ...], ...]
    discriminant: Any
    poly_discriminant: Any
    index: Any
    minkowski_bound: Any
    minkowski_bound_floor: Any


def _parse_polynomial(poly_input: str | Any) -> Any:
    """Parse a polynomial string or Polynomial object into QQ[x]."""
    R = PolynomialRing(QQ, "x")
    if isinstance(poly_input, str):
        expr = poly_input.strip().replace("**", "^")
        if not expr:
            raise ValueError("Defining polynomial string cannot be empty.")
        try:
            poly = R(expr)
        except Exception as exc:
            # Support alternative indeterminate names like y or t by normalizing via SR/eval
            raise ValueError(f"Could not parse polynomial '{poly_input}' in Q[x]: {exc}") from exc
        return poly

    try:
        parent = poly_input.parent()
    except AttributeError as exc:
        raise TypeError(f"Expected str or Sage Polynomial, got {type(poly_input)}") from exc

    if hasattr(parent, "gens") and len(parent.gens()) == 1:
        coeffs = poly_input.list()
        return R(coeffs)
    raise TypeError(f"Unsupported polynomial object: {poly_input!r}")


def _normalize_to_monic_zz(poly: Any) -> Any:
    """Normalize an irreducible polynomial in Q[x] to a monic polynomial in Z[x]."""
    R_qq = PolynomialRing(QQ, "x")
    R_zz = PolynomialRing(ZZ, "x")
    poly = R_qq(poly)

    if poly.degree() < 2:
        raise ValueError(f"Polynomial degree must be at least 2 (got degree {poly.degree()}).")
    if not poly.is_irreducible():
        raise ValueError(f"Polynomial {poly} is reducible over Q.")

    # Clear denominators to obtain a primitive polynomial in Z[x].
    den_lcm = ZZ(1)
    for coeff in poly.list():
        den_lcm = den_lcm.lcm(ZZ(coeff.denominator()))
    poly_zz = R_zz([ZZ(c * den_lcm) for c in poly.list()])
    if poly_zz.leading_coefficient() < 0:
        poly_zz = -poly_zz
    content = ZZ(poly_zz.content())
    if content > 1:
        poly_zz = R_zz([ZZ(c // content) for c in poly_zz.list()])

    # If leading coefficient c_n != 1, substitute y = c_n * x to obtain monic f(y) in Z[y].
    c_n = poly_zz.leading_coefficient()
    if c_n == 1:
        return poly_zz

    n = poly_zz.degree()
    coeffs = poly_zz.list()
    monic_coeffs = [ZZ(coeffs[k] * (c_n ** (n - 1 - k))) for k in range(n)] + [ZZ(1)]
    monic_poly = R_zz(monic_coeffs)
    if not monic_poly.is_irreducible():
        raise ValueError(f"Normalized polynomial {monic_poly} failed irreducibility check.")
    return monic_poly


def _quadratic_integral_basis(K: Any, f: Any) -> tuple[list[Any], Any]:
    """Explicitly construct the integral basis of a quadratic field K from disc(f) mod 4.

    Verifies exact lattice agreement against K.maximal_order().basis().
    """
    alpha = K.gen()
    c0, c1, c2 = [ZZ(c) for c in f.list()]
    assert c2 == 1
    poly_disc = c1**2 - 4 * c0
    d = ZZ(poly_disc).squarefree_part()
    m = ZZ((poly_disc // d).sqrt())
    assert d * (m**2) == poly_disc

    sqrt_d = (2 * alpha + c1) / m
    assert sqrt_d**2 == d

    if d % 4 == 1:
        omega = (1 + sqrt_d) / 2
        expected_disc = d
    else:
        omega = sqrt_d
        expected_disc = 4 * d

    explicit_basis = [K(1), omega]

    # Assert agreement with K.maximal_order() as Z-lattices.
    O_K = K.maximal_order()
    sage_basis = list(O_K.basis())
    M_explicit = Matrix(QQ, [list(b.list()) for b in explicit_basis])
    M_sage = Matrix(QQ, [list(b.list()) for b in sage_basis])
    change = M_explicit * M_sage.inverse()
    if not all(entry in ZZ for entry in change.list()):
        raise AssertionError("Explicit quadratic basis is not contained in Sage maximal_order.")
    if abs(change.det()) != 1:
        raise AssertionError("Explicit quadratic basis does not span the full maximal order.")

    return explicit_basis, expected_disc


def _compute_signature(f: Any) -> tuple[int, int]:
    """Compute (r1, r2) from high-precision real and complex roots of f."""
    RF = RealField(200)
    CF = ComplexField(200)
    real_roots = f.change_ring(RF).roots(multiplicities=False)
    complex_roots = f.change_ring(CF).roots(multiplicities=False)
    r1 = len(real_roots)
    n = f.degree()
    if len(complex_roots) != n:
        raise ValueError(f"Expected {n} complex roots, found {len(complex_roots)}.")
    if (n - r1) % 2 != 0:
        raise ValueError(f"Invalid root count parity: deg={n}, r1={r1}.")
    r2 = (n - r1) // 2
    return (r1, r2)


def compute_field_invariants(poly_input: str | Any) -> FieldInvariants:
    """Compute normalized polynomial, integral basis, multiplication tensor, and Minkowski bound.

    EXAMPLES::

        sage: from classgroup_engine.core.field_invariants import compute_field_invariants
        sage: inv = compute_field_invariants("x^2 + 23")
        sage: inv.degree, inv.signature, inv.discriminant, inv.index
        (2, (0, 1), -23, 2)
        sage: inv.minkowski_bound_floor
        3
        sage: inv_c = compute_field_invariants("x^3 + x^2 - 2*x + 8")
        sage: inv_c.degree, inv_c.signature, inv_c.discriminant, inv_c.index
        (3, (1, 1), -503, 2)
    """
    raw_poly = _parse_polynomial(poly_input)
    f = _normalize_to_monic_zz(raw_poly)
    n = int(f.degree())
    if n not in (2, 3):
        raise ValueError(
            f"Only quadratic and cubic fields (degree 2 or 3) are supported; got degree {n}."
        )

    K = NumberField(f, "alpha")
    r1, r2 = _compute_signature(f)
    if r1 + 2 * r2 != n:
        raise AssertionError("Signature invariant r1 + 2*r2 == n violated.")

    if n == 2:
        basis, expected_disc = _quadratic_integral_basis(K, f)
    else:
        basis = list(K.maximal_order().basis())
        expected_disc = None

    # Basis change matrix: rows are coordinates of w_i in the power basis [1, alpha, ..., alpha^(n-1)]
    C = Matrix(QQ, [list(w.list()) for w in basis])
    C_inv = C.inverse()

    def to_basis_coords(elt: Any) -> tuple[Any, ...]:
        coords_qq = vector(QQ, list(K(elt).list())) * C_inv
        coords_zz = []
        for c in coords_qq:
            if c not in ZZ:
                raise ValueError(f"Element {elt} is not in O_K (non-integer coordinate {c}).")
            coords_zz.append(ZZ(c))
        return tuple(coords_zz)

    one_coords = to_basis_coords(K.one())
    alpha_coords = to_basis_coords(K.gen())

    # Multiplication tensor M_{ijk}: w_i * w_j = sum_k M_{ijk} * w_k
    mult_tensor_list = []
    for i in range(n):
        row_i = []
        for j in range(n):
            prod_coords = to_basis_coords(basis[i] * basis[j])
            row_i.append(prod_coords)
        mult_tensor_list.append(tuple(row_i))
    mult_tensor = tuple(mult_tensor_list)

    # Field discriminant Delta_K = det(Tr(w_i * w_j)) computed via the multiplication tensor
    # Trace of element x = sum_k c_k w_k is sum_k c_k * Tr(w_k) = sum_k c_k * sum_r M_{k,r,r}
    basis_traces = [sum(mult_tensor[k][r][r] for r in range(n)) for k in range(n)]
    trace_mat = Matrix(
        ZZ,
        [
            [sum(mult_tensor[i][j][k] * basis_traces[k] for k in range(n)) for j in range(n)]
            for i in range(n)
        ],
    )
    disc_K = ZZ(trace_mat.det())
    if expected_disc is not None and disc_K != expected_disc:
        raise AssertionError(f"Discriminant mismatch: got {disc_K}, expected {expected_disc}.")

    poly_disc = ZZ(f.discriminant())
    ratio = abs(poly_disc) // abs(disc_K)
    if abs(poly_disc) % abs(disc_K) != 0 or not ratio.is_square():
        raise AssertionError(
            f"Discriminant ratio |disc(f)/Delta_K| = {abs(poly_disc)}/{abs(disc_K)} is not a square."
        )
    index = ZZ(ratio.sqrt())

    # Exact Minkowski bound using 200-bit precision
    RF = RealField(200)
    M_K = (
        (RF(factorial(n)) / RF(n**n))
        * (RF(4) / RF.pi()) ** r2
        * RF(abs(disc_K)).sqrt()
    )
    M_K_floor = ZZ(M_K.floor())

    return FieldInvariants(
        defining_poly=raw_poly,
        normalized_poly=f,
        field=K,
        degree=n,
        signature=(r1, r2),
        integral_basis=tuple(basis),
        basis_change_matrix=C,
        basis_change_inv=C_inv,
        one_coords=one_coords,
        alpha_coords=alpha_coords,
        mult_tensor=mult_tensor,
        discriminant=disc_K,
        poly_discriminant=poly_disc,
        index=index,
        minkowski_bound=M_K,
        minkowski_bound_floor=M_K_floor,
    )
