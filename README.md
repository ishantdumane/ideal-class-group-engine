# Ideal Class Group Engine

A first-principles SageMath engine for computing the ideal class group $\mathrm{Cl}(K)$—both its cyclic invariant factor decomposition and explicit ideal class generators—of quadratic and cubic number fields $K = \mathbb{Q}(\alpha)$, cross-checked against SageMath's PARI/GP backend.

> **Anti-Cheating Contract:** All modules under `src/classgroup_engine/core/` are strictly prohibited from calling `class_group`, `class_number`, `S_class_group`, `K.factor()`, `K.primes_above()`, `K.prime_above()`, `I.factor()`, `I.valuation()`, or `I.prime_factors()`. This invariant is enforced automatically via AST inspection in `tests/test_no_cheating.py`.

---

## Mathematical Pipeline

1. **Field Invariants & Minkowski Bound (`core/field_invariants.py`)**
   - Normalizes an arbitrary irreducible polynomial $g(x) \in \mathbb{Q}[x]$ to a monic polynomial $f(x) \in \mathbb{Z}[x]$.
   - Computes signature $(r_1, r_2)$ at 200-bit precision (`RealField(200)` / `ComplexField(200)`).
   - For quadratic fields, derives the integral basis $[\omega_1, \omega_2]$ explicitly from the squarefree part of $\operatorname{disc}(f) \bmod 4$ and verifies $\mathbb{Z}$-lattice equality against `K.maximal_order()`.
   - Builds the exact $\mathbb{Z}$-valued multiplication tensor $M_{ijk}$ ($\omega_i \omega_j = \sum_k M_{ijk} \omega_k$), field discriminant $\Delta_K = \det(\operatorname{Tr}(\omega_i \omega_j))$, order index $[\mathcal{O}_K : \mathbb{Z}[\alpha]]$, and 200-bit Minkowski bound:
     $$M_K = \frac{n!}{n^n}\left(\frac{4}{\pi}\right)^{r_2}\sqrt{|\Delta_K|}.$$

2. **HNF Ideal Arithmetic & Anti-Uniformizer Valuations (`core/ideals.py`)**
   - Represents every nonzero integral ideal $I \subseteq \mathcal{O}_K$ by its unique $n \times n$ integer **row Hermite Normal Form** matrix $H_I$ relative to the integral basis.
   - Implements `norm`, `contains`, `ideal_sum`, `ideal_product`, `ideal_power`, `principal_ideal`, and `ideal_quotient_principal` purely from $\mathbb{Z}$-linear algebra and the multiplication tensor.
   - Computes exact $P$-adic valuations $v_P(\gamma)$ via **anti-uniformizers** $\pi_P = x / p \in P^{-1} \setminus \mathcal{O}_K$ (Cohen, Algorithm 4.8.17), solving for $x \in (p\mathcal{O}_K : P) \setminus p\mathcal{O}_K$ over $\mathbb{F}_p$.

3. **Dedekind–Kummer & Buchmann–Lenstra Splitting (`core/factor_base.py`)**
   - Enumerates all rational primes $p \le \lfloor M_K \rfloor$ (handling $M_K < 2$ cleanly as trivial $\mathrm{Cl}(K)$).
   - **Regular primes ($p \nmid [\mathcal{O}_K : \mathbb{Z}[\alpha]]$):** factors $f(x) \bmod p$ over $\mathbb{F}_p[x]$ and lifts to $P_i = p\mathcal{O}_K + g_i(\alpha)\mathcal{O}_K$.
   - **Index-dividing primes ($p \mid [\mathcal{O}_K : \mathbb{Z}[\alpha]]$):** decomposes the finite $\mathbb{F}_p$-algebra $A = \mathcal{O}_K / p\mathcal{O}_K$ directly via nilradical extraction ($\ker(x \mapsto x^{p^k})$ for $p^k \ge n$) and deterministic Berlekamp Frobenius splitting ($\ker(\bar{\Phi} - I)$), handling non-monogenic fields such as Dedekind's cubic $x^3 + x^2 - 2x + 8$ at $p = 2$.
   - Verifies $\sum_i e_i f_i = n$ and $\prod_i P_i^{e_i} = p\mathcal{O}_K$ for every prime $p$.

4. **Minkowski Embedding & LLL Relation Harvesting (`core/relations.py`)**
   - Embeds ideals into $\mathbb{R}^{r_1} \times \mathbb{C}^{r_2} \cong \mathbb{R}^n$ via $\Sigma(\gamma) = (\sigma_1(\gamma), \dots, \sqrt{2}\operatorname{Re}\tau_1(\gamma), \sqrt{2}\operatorname{Im}\tau_1(\gamma), \dots)$ and applies `.LLL(transformation=True)` to random power-product ideals $I = \prod P_i^{e_i}$.
   - Smoothness-tests $N(J) = |N_{K/\mathbb{Q}}(\gamma)| / N(I)$ over $p \le \lfloor M_K \rfloor$, verifies $\sum_{P \mid p} f(P \mid p) v_P(\gamma) = v_p(|N(\gamma)|)$, and stabilizes the SNF invariant factors over $S = \max(25, 3|B|)$ consecutive relations (with an optional `--exhaustive` norm-bounded enumeration mode).

5. **Smith Normal Form & Generator Recovery (`core/snf_solver.py`)**
   - Computes $U M V = D$ with $\mathrm{Cl}(K) \cong \mathbb{Z}^{|B|} / \operatorname{rowspace}(M) \cong \bigoplus \mathbb{Z} / d_j \mathbb{Z}$ and extracts reduced ideal class representatives from the rows of $V^{-1}$ via double LLL inversion.
   - Includes a from-scratch `smith_normal_form_naive(M)` verified against Sage's `M.smith_form()`.

---

## Architecture

```text
ideal-class-group-engine/
├── pyproject.toml
├── Makefile
├── README.md
├── src/classgroup_engine/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── verification.py
│   ├── benchmarks.py
│   ├── plotting.py
│   └── core/
│       ├── __init__.py
│       ├── field_invariants.py
│       ├── ideals.py
│       ├── factor_base.py
│       ├── relations.py
│       └── snf_solver.py
├── tests/
│   ├── test_no_cheating.py
│   ├── test_field_invariants.py
│   ├── test_ideals.py
│   ├── test_factor_base.py
│   ├── test_snf.py
│   └── test_class_group_e2e.py
├── notebooks/
│   └── walkthrough.ipynb
└── outputs/
    ├── benchmark_results.json
    ├── minkowski_lattice.png
    ├── relation_convergence.png
    └── benchmark_comparison.png
```

---

## Benchmark Results (Measured via `outputs/benchmark_results.json`, `seed=42`)

All 19 benchmark fields pass full PARI/GP oracle verification (`K.class_group(proof=True)`): exact invariant factors, exact factor-base prime ideal sets, exact generator orders, and full subgroup generation.

| Category | Defining Poly | $\Delta_K$ | $[\mathcal{O}_K : \mathbb{Z}[\alpha]]$ | $M_K$ | $\|B\|$ | Relations | $\mathrm{Cl}(K)$ | Engine (ms) | PARI/GP (ms) | Verified |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|:---:|
| Trivial | `x^2 + 163` | -163 | 2 | 8.13 | 4 | 14 | trivial (C1) | 81.80 | 2.82 | PASS |
| Trivial | `x^2 - 2` | 8 | 1 | 1.41 | 0 | 0 | trivial (C1) | 4.65 | 0.96 | PASS |
| Trivial | `x^3 - 2` | -108 | 1 | 2.94 | 1 | 5 | trivial (C1) | 49.89 | 1.48 | PASS |
| Cyclic Imag Quad | `x^2 + 23` | -23 | 2 | 3.05 | 4 | 32 | C3 | 31.27 | 1.47 | PASS |
| Cyclic Imag Quad | `x^2 + 47` | -47 | 2 | 4.36 | 4 | 32 | C5 | 30.25 | 1.54 | PASS |
| Cyclic Imag Quad | `x^2 + 71` | -71 | 2 | 5.36 | 6 | 34 | C7 | 31.66 | 1.70 | PASS |
| Non-Cyclic Imag Quad | `x^2 + 84` | -84 | 2 | 5.83 | 4 | 31 | C2 x C2 | 36.99 | 1.62 | PASS |
| Non-Cyclic Imag Quad | `x^2 + 195` | -195 | 2 | 8.89 | 5 | 34 | C2 x C2 | 29.05 | 1.45 | PASS |
| Non-Cyclic Imag Quad | `x^2 + 974` | -3896 | 1 | 39.74 | 18 | 91 | C3 x C12 | 91.62 | 1.87 | PASS |
| Non-Cyclic Imag Quad | `x^2 + 4027` | -4027 | 2 | 40.40 | 16 | 72 | C3 x C3 | 82.75 | 1.80 | PASS |
| Real Quad | `x^2 - 79` | 316 | 1 | 8.89 | 7 | 37 | C3 | 32.58 | 2.69 | PASS |
| Real Quad | `x^2 - 142` | 568 | 1 | 11.92 | 7 | 36 | C3 | 32.53 | 2.87 | PASS |
| Real Quad | `x^2 - 229` | 229 | 2 | 7.57 | 6 | 33 | C3 | 28.28 | 1.40 | PASS |
| Complex Cubic | `x^3 - 11` | -3267 | 1 | 16.17 | 8 | 57 | C2 | 40.54 | 2.28 | PASS |
| Complex Cubic | `x^3 - 19` | -1083 | 3 | 9.31 | 7 | 50 | C3 | 38.10 | 2.18 | PASS |
| Complex Cubic | `x^3 - 7` | -1323 | 1 | 10.29 | 6 | 39 | C3 | 30.00 | 1.88 | PASS |
| Totally Real Cubic | `x^3 - 4*x - 1` | 229 | 1 | 3.36 | 3 | 15 | trivial (C1) | 15.03 | 1.36 | PASS |
| Totally Real Cubic | `x^3 - 21*x - 28` | 3969 | 2 | 14.00 | 8 | 76 | C3 | 49.68 | 2.77 | PASS |
| Non-Monogenic Cubic | `x^3 + x^2 - 2*x + 8` | -503 | 2 | 6.35 | 6 | 56 | trivial (C1) | 34.35 | 4.86 | PASS |

---

## Visualizations

### 1. Minkowski Lattice & LLL Basis Reduction
![Minkowski Lattice](outputs/minkowski_lattice.png)

### 2. Relation Matrix Sparsity & Class Number Convergence
![Relation Convergence](outputs/relation_convergence.png)

### 3. Benchmark Comparison vs. PARI/GP
![Benchmark Comparison](outputs/benchmark_comparison.png)

---

## CLI Usage & Verification

In SageMath 10.10 conda/meson environments, run using the active Sage `python` executable (or set `PYTHON="sage -python"` on legacy Sage installations):

```bash
# Compute Cl(K) for a non-cyclic field and verify against PARI/GP
PYTHONPATH=src python -m classgroup_engine compute "x^2 + 4027" --verify

# Inspect Dedekind's non-monogenic cubic (p=2 algebra splitting)
PYTHONPATH=src python -m classgroup_engine compute "x^3 + x^2 - 2*x + 8" --verbose --verify

# Exhaustive enumeration mode for small Minkowski bounds
PYTHONPATH=src python -m classgroup_engine compute "x^2 - 79" --exhaustive --verify

# Run full benchmark suite and regenerate JSON + PNG plots
PYTHONPATH=src python -m classgroup_engine benchmark --output outputs/

# Run unit/e2e/AST tests and Sage doctests
make test
make doctest
```
