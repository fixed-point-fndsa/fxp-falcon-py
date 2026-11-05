"""
Plot the NTRUGen observable histograms from the CSVs written by
simulate_ntrugen_dist.py: pre-solve checks from the attempts CSV,
post-solve checks from the solved-keys CSV, rejection thresholds
drawn as vertical lines.
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # experiments/
sys.path.insert(0, str(HERE))

from ntrugen_gamma_tables import CANDIDATES  # noqa: E402

# (column, source csv, xlabel, paper threshold, power-of-two bound in fixed-point-c)
PANELS = [
    ("gamma_fg", "attempts", r"$\|FFT(f),FFT(g)\|_\infty$", 255, 256),
    ("alpha_hybrid", "attempts", r"$\alpha_{hybrid}$", 4, 4),
    ("gamma_FG", "solved", r"$\|FFT(F),FFT(G)\|_\infty$", 3500, 4096),
    ("gamma_root", "solved", r"$\|FFT(k)\|_\infty$", 24, 32),
]

# Candidate thresholds per panel, from CANDIDATES in ntrugen_gamma_tables.py.
FIELD_IDX = {"gamma_fg": 0, "alpha_hybrid": 1, "gamma_FG": 2, "gamma_root": 3}
# alpha_hybrid has a long tail (up to ~190) while the bounds are 4 to 6.5.
LOGX_COLS = {"alpha_hybrid"}
CAND_COLORS = ("#1e8449", "#7d3c98", "#b7950b", "#117a8b")


def candidate_lines(n, col, paper):
    """Distinct candidate thresholds for one panel, with their labels.
    Values equal to the paper's are left out, the paper line covers them."""
    seen = {}
    for label, *vals in CANDIDATES.get(n, []):
        v = vals[FIELD_IDX[col]]
        if label == "512-literal" or v == paper:
            continue
        seen.setdefault(v, []).append(label)
    return sorted(seen.items())


def read_columns(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def plot_dist(n, tables_dir, logy=False):
    """Render the four histogram panels for one campaign; returns the figure name."""
    import matplotlib.pyplot as plt
    from _outputs import save_fig

    tables_dir = Path(tables_dir)
    data = {
        "attempts": read_columns(tables_dir / f"ntrugen_attempts_n{n}.csv"),
        "solved": read_columns(tables_dir / f"ntrugen_solved_n{n}.csv"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (col, src, xlabel, paper, pow2) in zip(axes.flat, PANELS):
        values = data[src][col]
        if col in LOGX_COLS:
            bins = np.logspace(np.log10(min(values)), np.log10(max(values)), 60)
            ax.hist(values, bins=bins, color="#3d6f9e")
            ax.set_xscale("log")
        else:
            ax.hist(values, bins=60, color="#3d6f9e")
        ax.axvline(paper, color="#c0392b", linestyle="--", linewidth=1.3,
                   label=f"paper: {paper:g}")
        if pow2 != paper:
            ax.axvline(pow2, color="#e67e22", linestyle=":", linewidth=1.3,
                       label=f"fixed-point-c: {pow2:g}")
        cands = candidate_lines(n, col, paper)
        for j, (v, labs) in enumerate(cands):
            ax.axvline(v, color=CAND_COLORS[j % len(CAND_COLORS)],
                       linestyle="-.", linewidth=1.2,
                       label=f"{'/'.join(labs)}: <{v:.4g}")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, max([hi, pow2 * 1.05] + [v * 1.05 for v, _ in cands]))
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("candidates" if src == "attempts" else "solved keys")
        ax.set_title(
            f"N={len(values)}, med={statistics.median(values):.4g}, "
            f"mean={statistics.mean(values):.4g}", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"NTRUGen observables, n={n}")
    fig.tight_layout()
    name = f"ntrugen_dist_n{n}" + ("_logy" if logy else "")
    save_fig(fig, name, HERE, exts=("png",))
    plt.close(fig)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--dir", type=Path, default=HERE / "tables",
                        help="directory holding the ntrugen_*_n<n>.csv files")
    parser.add_argument("--logy", action="store_true",
                        help="log-scaled counts (tails visible)")
    args = parser.parse_args()
    plot_dist(args.n, args.dir, logy=args.logy)


if __name__ == "__main__":
    main()
