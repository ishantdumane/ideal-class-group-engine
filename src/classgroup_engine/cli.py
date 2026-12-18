"""Command-line interface for the Ideal Class Group Engine."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from classgroup_engine.benchmarks import run_benchmarks, run_single_engine
from classgroup_engine.plotting import (
    plot_benchmark_comparison,
    plot_minkowski_lattice,
    plot_relation_convergence,
)
from classgroup_engine.verification import verify_against_sage


def _cmd_compute(args: argparse.Namespace) -> int:
    res = run_single_engine(args.poly, seed=args.seed, exhaustive=args.exhaustive)
    fb = res.factor_base
    inv = fb.field_invariants
    harv = res.harvest_result

    print(f"=== Ideal Class Group Computation: {args.poly} ===")
    print(f"Normalized poly   : {inv.normalized_poly}")
    print(f"Degree / Signature: n={inv.degree}, (r1, r2)={inv.signature}")
    print(f"Field Discriminant: Delta_K = {inv.discriminant}")
    print(f"Poly Discriminant : disc(f) = {inv.poly_discriminant}")
    print(f"Order Index       : [O_K : Z[a]] = {inv.index}")
    print(
        f"Minkowski Bound   : M_K = {float(inv.minkowski_bound):.6f} "
        f"(floor = {inv.minkowski_bound_floor})"
    )

    if fb.index_divisors:
        print(f"Index Divisors    : {list(fb.index_divisors)} (Buchmann-Lenstra algebra splitting)")
    else:
        print("Index Divisors    : none in factor base (pure Dedekind-Kummer)")

    print(f"Factor Base Size  : |B| = {len(fb)} over rational primes {list(fb.rational_primes)}")
    if args.verbose:
        for idx, P in enumerate(fb.primes):
            mode = "Buchmann-Lenstra" if P.from_index_divisor else "Dedekind-Kummer"
            print(
                f"  P[{idx:2d}]: p={P.rational_prime}, N={P.norm}, "
                f"e={P.ramification_index}, f={P.inertia_degree} ({mode})"
            )

    print(
        f"Relations         : rows={harv.relation_matrix.nrows()}, rank={harv.final_rank}/{len(fb)}, "
        f"LLL calls={harv.lll_calls}, smooth hits={harv.smooth_hits}/{harv.candidates_tested}"
    )
    print(f"Class Number      : h_K = {res.class_number}")
    print(f"Group Structure   : Cl(K) ~= {res.structure_string()}")
    if res.generators:
        print("Generators        :")
        for idx, g in enumerate(res.generators):
            print(
                f"  g[{idx}]: order={g.order}, N(I)={g.norm}, "
                f"exponents={list(g.exponent_vector)}"
            )
    else:
        print("Generators        : (trivial group)")

    if args.verify:
        ver = verify_against_sage(res, proof=True)
        status = "PASS" if ver.passed else "FAIL"
        print(
            f"PARI/GP Verify    : {status} "
            f"(Sage Cl={ver.expected_invariants}, h={ver.expected_class_number}, "
            f"primes_ok={ver.factor_base_match}, orders_ok={ver.generator_orders_match}, "
            f"span_ok={ver.generators_span_full_group})"
        )
        if not ver.passed:
            for d in ver.details:
                print(f"  [!] {d}")
            return 1

    if args.plot:
        out_dir = Path(args.plot)
        out_dir.mkdir(parents=True, exist_ok=True)
        conv_path = plot_relation_convergence(res, out_dir / "relation_convergence.png")
        print(f"Saved plot        : {conv_path}")
        if inv.degree == 2:
            cubic_res = run_single_engine("x^3 + x^2 - 2*x + 8", seed=args.seed)
            lat_path = plot_minkowski_lattice(res, cubic_res, out_dir / "minkowski_lattice.png")
            print(f"Saved plot        : {lat_path}")
        else:
            quad_res = run_single_engine("x^2 + 23", seed=args.seed)
            lat_path = plot_minkowski_lattice(quad_res, res, out_dir / "minkowski_lattice.png")
            print(f"Saved plot        : {lat_path}")

    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.output)
    entries, results_map = run_benchmarks(seed=args.seed, output_dir=out_dir)

    print(
        f"{'Polynomial':24s} | {'Delta_K':>8s} | {'idx':>3s} | {'M_K':>6s} | "
        f"{'|B|':>3s} | {'Rels':>4s} | {'Cl(K)':12s} | {'Engine(ms)':>10s} | {'PARI(ms)':>8s} | {'OK'}"
    )
    print("-" * 108)
    for e in entries:
        print(
            f"{e.polynomial:24s} | {e.discriminant:8d} | {e.index:3d} | {e.minkowski_bound:6.2f} | "
            f"{e.factor_base_size:3d} | {e.relations_harvested:4d} | {e.structure:12s} | "
            f"{e.engine_time_ms:10.2f} | {e.pari_time_ms:8.2f} | {'PASS' if e.verified else 'FAIL'}"
        )

    quad_res = results_map.get("x^2 + 23") or next(
        r for r in results_map.values() if r.factor_base.field_invariants.degree == 2
    )
    cubic_res = results_map.get("x^3 + x^2 - 2*x + 8") or next(
        r for r in results_map.values() if r.factor_base.field_invariants.degree == 3
    )
    conv_res = results_map.get("x^2 + 4027") or results_map.get("x^2 + 974") or quad_res

    p1 = plot_minkowski_lattice(quad_res, cubic_res, out_dir / "minkowski_lattice.png")
    p2 = plot_relation_convergence(conv_res, out_dir / "relation_convergence.png")
    p3 = plot_benchmark_comparison(entries, out_dir / "benchmark_comparison.png")

    print(f"\nSaved JSON : {out_dir / 'benchmark_results.json'}")
    print(f"Saved plots: {p1}, {p2}, {p3}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="classgroup_engine",
        description="First-principles SageMath ideal class group engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compute", help="Compute Cl(K) for a defining polynomial.")
    p_comp.add_argument("poly", help='Defining polynomial, e.g. "x^2 + 4027"')
    p_comp.add_argument("--seed", type=int, default=42, help="PRNG seed for LLL relation harvesting")
    p_comp.add_argument("--verbose", action="store_true", help="Print full factor base table")
    p_comp.add_argument("--verify", action="store_true", help="Verify against Sage PARI/GP oracle")
    p_comp.add_argument(
        "--exhaustive",
        action="store_true",
        help="Also enumerate all ideal products of norm <= floor(M_K)",
    )
    p_comp.add_argument("--plot", type=str, default=None, help="Directory to save diagnostic plots")

    p_bench = sub.add_parser("benchmark", help="Run the full benchmark suite and generate plots.")
    p_bench.add_argument("--seed", type=int, default=42, help="PRNG seed")
    p_bench.add_argument("--output", type=str, default="outputs/", help="Output directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compute":
        return _cmd_compute(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
