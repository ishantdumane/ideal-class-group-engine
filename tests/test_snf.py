"""Unit tests for naive Smith Normal Form vs Sage's Matrix.smith_form()."""

from __future__ import annotations

import random

from sage.all import Matrix, ZZ

from classgroup_engine.core.snf_solver import smith_normal_form_naive


def test_naive_snf_matches_sage_on_diverse_matrices() -> None:
    rng = random.Random(12345)
    test_matrices = [
        Matrix(ZZ, [[0, 0], [0, 0]]),
        Matrix(ZZ, [[6]]),
        Matrix(ZZ, [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]),
        Matrix(ZZ, [[3, 0, 0], [0, 12, 0], [0, 0, 1], [6, 12, 2]]),
        Matrix(ZZ, [[2, 2, 0], [0, 2, 2], [2, 0, 2]]),
        Matrix(ZZ, [[0, 6, 0, 10], [0, 0, 15, 0], [12, 0, 0, 0]]),
    ]
    for _ in range(15):
        rows = rng.randint(2, 6)
        cols = rng.randint(2, 5)
        entries = [[rng.randint(-12, 12) for _ in range(cols)] for _ in range(rows)]
        test_matrices.append(Matrix(ZZ, entries))

    for M in test_matrices:
        D_naive, U_naive, V_naive = smith_normal_form_naive(M)
        D_sage, _, _ = M.smith_form()

        assert U_naive * M * V_naive == D_naive
        assert abs(U_naive.det()) == 1
        assert abs(V_naive.det()) == 1
        assert D_naive == D_sage

        # Verify divisibility chain along diagonal
        diag = [D_naive[i, i] for i in range(min(D_naive.nrows(), D_naive.ncols()))]
        for idx, d in enumerate(diag):
            assert d >= 0
            if idx + 1 < len(diag) and diag[idx + 1] != 0:
                assert d != 0 and diag[idx + 1] % d == 0
