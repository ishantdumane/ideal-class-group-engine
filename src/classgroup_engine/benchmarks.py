"""Benchmark suite comparing the first-principles engine against SageMath's PARI/GP backend."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sage.all import NumberField

from classgroup_engine.core.factor_base import build_factor_base
from classgroup_engine.core.field_invariants import compute_field_invariants
from classgroup_engine.core.relations import harvest_relations
from classgroup_engine.core.snf_solver import ClassGroupResult, solve_class_group
from classgroup_engine.verification import verify_against_sage


@dataclass(frozen=True)
class BenchmarkCase:
    """Definition of a single benchmark field."""

    category: str
    polynomial: str
    label: str


BENCHMARK_SUITE: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("Trivial", "x^2 + 163", "Q(sqrt(-163))"),
    BenchmarkCase("Trivial", "x^2 - 2", "Q(sqrt(2))"),
    BenchmarkCase("Trivial", "x^3 - 2", "Q(cbrt(2))"),
    BenchmarkCase("Cyclic Imag Quad", "x^2 + 23", "Q(sqrt(-23))"),
    BenchmarkCase("Cyclic Imag Quad", "x^2 + 47", "Q(sqrt(-47))"),
    BenchmarkCase("Cyclic Imag Quad", "x^2 + 71", "Q(sqrt(-71))"),
    BenchmarkCase("Non-Cyclic Imag Quad", "x^2 + 84", "Q(sqrt(-84))"),
    BenchmarkCase("Non-Cyclic Imag Quad", "x^2 + 195", "Q(sqrt(-195))"),
    BenchmarkCase("Non-Cyclic Imag Quad", "x^2 + 974", "Q(sqrt(-974))"),
    BenchmarkCase("Non-Cyclic Imag Quad", "x^2 + 4027", "Q(sqrt(-4027))"),
    BenchmarkCase("Real Quad", "x^2 - 79", "Q(sqrt(79))"),
    BenchmarkCase("Real Quad", "x^2 - 142", "Q(sqrt(142))"),
    BenchmarkCase("Real Quad", "x^2 - 229", "Q(sqrt(229))"),
    BenchmarkCase("Complex Cubic", "x^3 - 11", "Q(cbrt(11))"),
    BenchmarkCase("Complex Cubic", "x^3 - 19", "Q(cbrt(19))"),
    BenchmarkCase("Complex Cubic", "x^3 - 7", "Q(cbrt(7))"),
    BenchmarkCase("Totally Real Cubic", "x^3 - 4*x - 1", "Totally real disc=229"),
    BenchmarkCase("Totally Real Cubic", "x^3 - 21*x - 28", "Totally real idx=2, h=3"),
    BenchmarkCase("Non-Monogenic Cubic", "x^3 + x^2 - 2*x + 8", "Dedekind cubic idx=2"),
)


@dataclass
class BenchmarkEntry:
    """Measured results for a single benchmark field."""

    category: str
    polynomial: str
    label: str
    degree: int
    signature: list[int]
    discriminant: int
    index: int
    index_divisors: list[int]
    minkowski_bound: float
    factor_base_size: int
    relations_harvested: int
    lll_calls: int
    class_number: int
    invariant_factors: list[int]
    structure: str
    engine_time_ms: float
    pari_time_ms: float
    verified: bool


def run_single_engine(poly_str: str, seed: int = 42, exhaustive: bool = False) -> ClassGroupResult:
    """Run the full first-principles pipeline on a defining polynomial."""
    inv = compute_field_invariants(poly_str)
    fb = build_factor_base(inv)
    harv = harvest_relations(fb, seed=seed, exhaustive_check=exhaustive)
    return solve_class_group(fb, harv)


def run_benchmarks(
    seed: int = 42,
    output_dir: str | Path | None = None,
    cases: tuple[BenchmarkCase, ...] = BENCHMARK_SUITE,
) -> tuple[list[BenchmarkEntry], dict[str, ClassGroupResult]]:
    """Run the full benchmark suite, verify against PARI/GP, and optionally save JSON."""
    entries: list[BenchmarkEntry] = []
    results_map: dict[str, ClassGroupResult] = {}

    for idx, case in enumerate(cases):
        t0 = time.perf_counter()
        res = run_single_engine(case.polynomial, seed=seed)
        t1 = time.perf_counter()
        engine_ms = (t1 - t0) * 1000.0

        inv = res.factor_base.field_invariants
        # Construct an uncached NumberField instance so PARI timing is fair
        t2 = time.perf_counter()
        K_bench = NumberField(inv.normalized_poly, f"a_bench_{idx}")
        _ = K_bench.class_group(proof=True)
        t3 = time.perf_counter()
        pari_ms = (t3 - t2) * 1000.0

        ver = verify_against_sage(res, proof=True)
        if not ver.passed:
            raise AssertionError(
                f"Benchmark verification failed for {case.polynomial}: {ver.details}"
            )

        results_map[case.polynomial] = res
        entries.append(
            BenchmarkEntry(
                category=case.category,
                polynomial=case.polynomial,
                label=case.label,
                degree=int(inv.degree),
                signature=[int(s) for s in inv.signature],
                discriminant=int(inv.discriminant),
                index=int(inv.index),
                index_divisors=[int(p) for p in res.factor_base.index_divisors],
                minkowski_bound=float(inv.minkowski_bound),
                factor_base_size=int(len(res.factor_base)),
                relations_harvested=int(res.harvest_result.relation_matrix.nrows()),
                lll_calls=int(res.harvest_result.lll_calls),
                class_number=int(res.class_number),
                invariant_factors=[int(d) for d in res.invariant_factors],
                structure=res.structure_string(),
                engine_time_ms=round(engine_ms, 2),
                pari_time_ms=round(pari_ms, 2),
                verified=ver.passed,
            )
        )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "seed": seed,
            "count": len(entries),
            "all_verified": all(e.verified for e in entries),
            "benchmarks": [asdict(e) for e in entries],
        }
        (out_path / "benchmark_results.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    return entries, results_map
