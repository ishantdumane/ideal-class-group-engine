"""Publication-grade visualizations for Minkowski lattices, relation convergence, and benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classgroup_engine.benchmarks import BenchmarkEntry
from classgroup_engine.core.relations import build_minkowski_matrix, lll_reduce_ideal
from classgroup_engine.core.snf_solver import ClassGroupResult


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_minkowski_lattice(
    quad_result: ClassGroupResult,
    cubic_result: ClassGroupResult,
    output_path: str | Path,
) -> Path:
    """Plot 2D Minkowski lattice + LLL basis for a quadratic field and 3D projection for a cubic field."""
    _setup_style()
    fig = plt.figure(figsize=(13, 5.6))

    # Left panel: 2D quadratic lattice
    ax1 = fig.add_subplot(1, 2, 1)
    q_inv = quad_result.factor_base.field_invariants
    q_arith = quad_result.factor_base.arith
    q_mink = np.array(
        [[float(x) for x in row] for row in build_minkowski_matrix(q_inv)], dtype=float
    )
    q_lll_coords = lll_reduce_ideal(q_arith, build_minkowski_matrix(q_inv), q_arith.unit_ideal())
    q_lll_vecs = np.array(
        [np.array(c, dtype=float) @ q_mink for c in q_lll_coords], dtype=float
    )

    # Generate lattice points
    grid_rng = range(-4, 5)
    pts = np.array(
        [i * q_mink[0] + j * q_mink[1] for i in grid_rng for j in grid_rng],
        dtype=float,
    )
    ax1.scatter(pts[:, 0], pts[:, 1], s=26, color="#334155", alpha=0.65, label=r"$\Sigma(\mathcal{O}_K)$")

    # Original integral basis vs LLL-reduced basis
    for idx in range(2):
        lbl_orig = "Integral basis" if idx == 0 else None
        lbl_lll = "LLL-reduced basis" if idx == 0 else None
        ax1.quiver(
            0, 0, q_mink[idx, 0], q_mink[idx, 1],
            angles="xy", scale_units="xy", scale=1,
            color="#dc2626", linestyle="--", width=0.015, alpha=0.55, label=lbl_orig,
        )
        ax1.quiver(
            0, 0, q_lll_vecs[idx, 0], q_lll_vecs[idx, 1],
            angles="xy", scale_units="xy", scale=1,
            color="#2563eb", width=0.008, alpha=0.95, label=lbl_lll,
        )

    ax1.axhline(0, color="#94a3b8", linewidth=0.8)
    ax1.axvline(0, color="#94a3b8", linewidth=0.8)
    max_lim = max(np.max(np.abs(q_mink)) * 2.1, np.max(np.abs(q_lll_vecs)) * 2.3, 4.0)
    ax1.set_xlim(-max_lim, max_lim)
    ax1.set_ylim(-max_lim, max_lim)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title(f"2D Minkowski Lattice: {q_inv.normalized_poly} (Delta_K={q_inv.discriminant})")
    ax1.set_xlabel(r"$x_1$ (real or $\sqrt{2}\,\mathrm{Re}$)")
    ax1.set_ylabel(r"$x_2$ (real or $\sqrt{2}\,\mathrm{Im}$)")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right panel: 3D cubic lattice
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    c_inv = cubic_result.factor_base.field_invariants
    c_arith = cubic_result.factor_base.arith
    c_mink_sage = build_minkowski_matrix(c_inv)
    c_mink = np.array([[float(x) for x in row] for row in c_mink_sage], dtype=float)
    c_lll_coords = lll_reduce_ideal(c_arith, c_mink_sage, c_arith.unit_ideal())
    c_lll_vecs = np.array(
        [np.array(c, dtype=float) @ c_mink for c in c_lll_coords], dtype=float
    )

    cr = range(-2, 3)
    c_pts = np.array(
        [i * c_mink[0] + j * c_mink[1] + k * c_mink[2] for i in cr for j in cr for k in cr],
        dtype=float,
    )
    ax2.scatter(c_pts[:, 0], c_pts[:, 1], c_pts[:, 2], s=14, color="#475569", alpha=0.35)

    for idx in range(3):
        lbl_orig = "Integral basis" if idx == 0 else None
        lbl_lll = "LLL-reduced basis" if idx == 0 else None
        ax2.plot(
            [0, c_mink[idx, 0]], [0, c_mink[idx, 1]], [0, c_mink[idx, 2]],
            color="#dc2626", linestyle="--", linewidth=1.8, label=lbl_orig,
        )
        ax2.plot(
            [0, c_lll_vecs[idx, 0]], [0, c_lll_vecs[idx, 1]], [0, c_lll_vecs[idx, 2]],
            color="#2563eb", linewidth=2.4, label=lbl_lll,
        )

    ax2.set_title(f"3D Minkowski Lattice: {c_inv.normalized_poly} (Delta_K={c_inv.discriminant})")
    ax2.set_xlabel(r"$\sigma_1$")
    ax2.set_ylabel(r"$\sqrt{2}\,\mathrm{Re}\,\tau$" if c_inv.signature[1] else r"$\sigma_2$")
    ax2.set_zlabel(r"$\sqrt{2}\,\mathrm{Im}\,\tau$" if c_inv.signature[1] else r"$\sigma_3$")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_relation_convergence(
    result: ClassGroupResult,
    output_path: str | Path,
) -> Path:
    """Plot relation-matrix sparsity heatmap and tentative class number convergence."""
    _setup_style()
    harv = result.harvest_result
    M = harv.relation_matrix
    inv = result.factor_base.field_invariants

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))

    # Left panel: sparsity heatmap of relation matrix
    if M.nrows() > 0 and M.ncols() > 0:
        arr = np.array([[int(M[r, c]) for c in range(M.ncols())] for r in range(M.nrows())], dtype=float)
        vmax = max(1.0, float(np.max(arr)))
        im = ax1.imshow(arr, aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax, interpolation="nearest")
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Valuation $v_P(\\gamma)$")
        ax1.set_xlabel(f"Factor Base Primes (|B| = {M.ncols()})")
        ax1.set_ylabel(f"Harvested Relations (r = {M.nrows()})")
    else:
        ax1.text(0.5, 0.5, "Empty factor base (M_K < 2)", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title(f"Relation Matrix Sparsity ({inv.normalized_poly})")

    # Right panel: rank buildup + tentative class number convergence
    telem = harv.telemetry
    counts = [t.relation_count for t in telem]
    ranks = [t.matrix_rank for t in telem]
    full_pts = [(t.relation_count, t.tentative_class_number) for t in telem if t.tentative_class_number is not None]

    if full_pts:
        x_h = [pt[0] for pt in full_pts]
        y_h = [pt[1] for pt in full_pts]
        ax2.axvspan(0, x_h[0], color="#fef3c7", alpha=0.45, label="Phase 1: rank buildup")
        ax2.axvspan(x_h[0], counts[-1], color="#dcfce7", alpha=0.35, label="Phase 2: SNF stabilization")
        ax2.step(x_h, y_h, where="post", color="#2563eb", linewidth=2.3, label=r"$h_{\mathrm{tentative}}$")
        ax2.axhline(result.class_number, color="#16a34a", linestyle="--", linewidth=1.6, label=f"True $h_K = {result.class_number}$")
        ax2.axvline(x_h[0], color="#d97706", linestyle=":", linewidth=1.6, label=f"Full rank (r={x_h[0]})")
        y_max = max(max(y_h), result.class_number)
        ax2.set_ylim(0, max(y_max * 1.35, result.class_number + 2))
        ax2.set_ylabel(r"Tentative Class Number $h_{\mathrm{tentative}}$", color="#1e3a8a")

        ax2_r = ax2.twinx()
        ax2_r.plot(counts, ranks, color="#7c3aed", linestyle="-.", linewidth=1.5, alpha=0.8, label="Matrix rank")
        ax2_r.set_ylabel(f"Matrix Rank (max {len(result.factor_base)})", color="#6d28d9")
        ax2_r.set_ylim(0, len(result.factor_base) * 1.15)
        ax2_r.grid(False)
    else:
        ax2.plot(counts, ranks, color="#2563eb", label="Matrix rank")
        ax2.set_ylabel("Rank")

    ax2.set_title(f"Class Number Convergence: Cl(K) = {result.structure_string()}")
    ax2.set_xlabel("Harvested Distinct Relations")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_benchmark_comparison(
    entries: Sequence[BenchmarkEntry],
    output_path: str | Path,
) -> Path:
    """Plot runtime comparison (engine vs PARI/GP) and relation count vs |Delta_K|."""
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    labels = [e.polynomial for e in entries]
    x = np.arange(len(entries))
    eng_ms = np.array([e.engine_time_ms for e in entries], dtype=float)
    pari_ms = np.array([e.pari_time_ms for e in entries], dtype=float)

    width = 0.38
    ax1.bar(x - width / 2, eng_ms, width, label="From-Scratch Engine", color="#2563eb", alpha=0.9)
    ax1.bar(x + width / 2, pari_ms, width, label="PARI/GP (Sage)", color="#ea580c", alpha=0.9)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Runtime (ms, log scale)")
    ax1.set_title("Runtime: First-Principles Engine vs. PARI/GP")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right panel: relation count & factor base size vs |Delta_K|
    deltas = np.array([abs(e.discriminant) for e in entries], dtype=float)
    rels = np.array([e.relations_harvested for e in entries], dtype=float)
    fb_sizes = np.array([e.factor_base_size for e in entries], dtype=float)
    deg2 = np.array([e.degree == 2 for e in entries])
    deg3 = np.array([e.degree == 3 for e in entries])

    ax2.scatter(deltas[deg2], rels[deg2], s=65, color="#2563eb", marker="o", label="Quadratic: relations")
    ax2.scatter(deltas[deg3], rels[deg3], s=75, color="#7c3aed", marker="^", label="Cubic: relations")
    ax2.scatter(deltas, fb_sizes, s=38, color="#16a34a", marker="s", alpha=0.8, label="Factor base |B|")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$|\Delta_K|$ (log scale)")
    ax2.set_ylabel("Count")
    ax2.set_title(r"Harvested Relations & Factor Base Size vs. $|\Delta_K|$")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
