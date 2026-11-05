"""
Evaluate candidate NTRUGen gamma tuples against a simulate_ntrugen_dist
campaign: derived m-budgets plus measured acceptance per tuple, and the
per-1000-keys rejection table (the paper's Table 2 layout) replayed from
the same data. Both tables print as markdown.

Structural rates (NTT, NTRUSolve failures) are read from
ntrugen_stats_n<n>.csv, or parsed from a run log via --log.
"""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # experiments/
sys.path.insert(0, str(HERE.parent / "scripts"))

from derive_m_budgets import Params, derive  # noqa: E402

Q = 12289

# Candidate tuples per n: (label, gamma_fg, alpha_h, gamma_FG, gamma_root).
# All thresholds are strict (reject at >= gamma), see derive_m_budgets.py.
# Edit here or add via --tuple.
CANDIDATES = {
    512: [
        ("paper", 255, 4.0, 3500, 24),
    ],
    1024: [
        # the n=512 values, unchanged
        ("512-literal", 255, 4.0, 3500, 24),
        # the largest gamma_FG that keeps m(t,z) std at 23
        ("512-parity", 256, 4.0, 7686, 32),
        # the largest integer alpha_h^2 within the m(t,z) std budget
        ("A", 256, 29 ** 0.5, 7510, 32),
        # q * alpha_h^2 = 2^19, the edge of m(Djj) = 19
        ("B", 256, (2 ** 19 / Q) ** 0.5, 7365, 32),
        # B with gamma_fg = 512, at the cost of m(f,g) = 9 and m(G10) = 23
        ("C", 512, (2 ** 19 / Q) ** 0.5, 7365, 32),
    ],
}

SIGMA = {512: 165.7366171829776, 1024: 168.38857}

BUDGETS = ["M_B_FG", "M_D", "M_B_FG_UP", "M_G01", "M_L10_ROOT",
           "M_SIGN_DEFAULT", "M_SIGN_STD"]
BUDGET_HDRS = ["m(f,g)", "m(Djj)", "m(F,G)", "m(G10)", "m(L10 root)",
               "m(t,z) twk", "m(t,z) std"]


def read_rows(path, cols):
    with open(path, newline="") as f:
        return [tuple(float(r[c]) for c in cols) for r in csv.DictReader(f)]


def read_stats(tables_dir, n, log_path=None):
    """Structural counts from ntrugen_stats_n<n>.csv, else from a run log."""
    stats_csv = tables_dir / f"ntrugen_stats_n{n}.csv"
    if stats_csv.exists():
        row = next(csv.DictReader(open(stats_csv, newline="")))
        return {k: int(v) for k, v in row.items()}
    if log_path is None:
        return None
    counts = {}
    for line in open(log_path):
        parts = line.split()
        if (len(parts) >= 2 and parts[1].isdigit() and parts[0] in
                ("alpha_gpv", "ntt", "ntrusolve", "solve_timeout")):
            counts[parts[0]] = int(parts[1])
    counts.setdefault("solve_timeout", 0)
    return counts


def accept(fg_t, ah_t, FG_t, k_t, solved):
    ok = sum(fg < fg_t and h < ah_t and FG < FG_t and k < k_t
             for fg, h, FG, k in solved)
    return ok / len(solved)


def m_table(n, bitsec, tuples, solved):
    print(f"\n### m-budgets and acceptance (n={n}, lambda={bitsec})\n")
    print("| tuple | g_fg | a_h | g_FG | g_root | accept | "
          + " | ".join(BUDGET_HDRS) + " |")
    print("|" + "---|" * (6 + len(BUDGETS)))
    for label, fg, ah, FG, root in tuples:
        m = derive(Params(n=n, sigma=SIGMA[n], bitsec=bitsec,
                          gamma_fg=fg, alpha_h=ah, gamma_FG=FG,
                          gamma_root=root))
        acc = accept(fg, ah, FG, root, solved)
        cells = " | ".join(str(m[k][0]) for k in BUDGETS)
        # The paper's own values keep its inclusive checks.
        op = "<=" if label in ("paper", "512-literal") else "<"
        print(f"| {label} | {op}{fg} | {op}{ah:.3g} | {op}{FG} | {op}{root} | "
              f"{100 * acc:.1f}% | {cells} |")


def table2(n, tuples, attempts, solved, stats):
    """Rejection counts per 1000 accepted keys, in the gated check order
    (paper Table 2). Gamma lines are replayed from the data; NTT and
    solve failures use the measured rates, independent of the norm checks.
    """
    n_att, n_sol = len(attempts), len(solved)
    reached_ntt = n_att - stats["alpha_gpv"]
    r_ntt = stats["ntt"] / reached_ntt
    r_solve = (stats["ntrusolve"] + stats["solve_timeout"]) / (
        reached_ntt - stats["ntt"])

    print(f"\n### Rejection counts per 1000 accepted keys (n={n})\n")
    hdr = ["||f,g||", "a_hybrid", "a_GPV", "NTT", "(F,G)=bot",
           "||F,G||", "||k||", "attempts"]
    print("| tuple | " + " | ".join(hdr) + " |")
    print("|" + "---|" * (1 + len(hdr)))

    # stock baseline: structural checks only, per 1000 solved keys
    s = 1000 / n_sol
    print(f"| stock | - | - | {stats['alpha_gpv'] * s:.0f} | "
          f"{stats['ntt'] * s:.0f} | "
          f"{(stats['ntrusolve'] + stats['solve_timeout']) * s:.0f} | - | - | "
          f"{n_att * s:.0f} |")

    for label, fg_t, ah_t, FG_t, k_t in tuples:
        c7 = c8 = c9 = surv = 0
        for fg, h, gpv in attempts:
            if fg >= fg_t:
                c7 += 1
            elif h >= ah_t:
                c8 += 1
            elif gpv > 1.17:
                c9 += 1
            else:
                surv += 1
        f_ntt = (surv / n_att) * r_ntt
        f_sf = (surv / n_att) * (1 - r_ntt) * r_solve
        f_su = (surv / n_att) * (1 - r_ntt) * (1 - r_solve)
        up = [(FG, k) for fg, h, FG, k in solved if fg < fg_t and h < ah_t]
        p13 = sum(FG >= FG_t for FG, k in up) / len(up)
        ok13 = [k for FG, k in up if FG < FG_t]
        p15 = sum(k >= k_t for k in ok13) / len(ok13)
        A = 1000 / (f_su * (1 - p13) * (1 - p15))  # attempts per 1000 accepted
        row = [c7 / n_att * A, c8 / n_att * A, c9 / n_att * A,
               f_ntt * A, f_sf * A, f_su * A * p13,
               f_su * A * (1 - p13) * p15, A]
        print(f"| {label} | " + " | ".join(f"{v:.0f}" for v in row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None,
                        help="single n (default: every n with data present)")
    parser.add_argument("--dir", type=Path, default=HERE / "tables",
                        help="directory holding the ntrugen_*_n<n>.csv files")
    parser.add_argument("--log", type=Path, default=None,
                        help="run log to parse structural counts from when "
                             "the stats csv is missing (single-n runs only)")
    parser.add_argument("--bitsec", type=int, default=None,
                        help="lambda for the budget derivation "
                             "(default: 128 at n=512, 256 at n=1024)")
    parser.add_argument("--tuple", action="append", default=[],
                        metavar="LABEL:FG,AH,GFG,GROOT",
                        help="extra tuple, e.g. mine:256,5,7500,32")
    args = parser.parse_args()

    extras = []
    for spec in args.tuple:
        label, vals = spec.split(":")
        fg, ah, FG, root = (float(v) for v in vals.split(","))
        extras.append((label, int(fg), ah, int(FG), int(root)))

    ns = [args.n] if args.n else sorted(CANDIDATES)
    for n in ns:
        att_path = args.dir / f"ntrugen_attempts_n{n}.csv"
        if not att_path.exists():
            print(f"\n(n={n}: no campaign data in {args.dir}, skipped)")
            continue
        bitsec = args.bitsec if args.bitsec is not None else (
            128 if n == 512 else 256)
        tuples = list(CANDIDATES.get(n, [])) + extras
        attempts = read_rows(att_path,
                             ["gamma_fg", "alpha_hybrid", "alpha_gpv"])
        solved = read_rows(args.dir / f"ntrugen_solved_n{n}.csv",
                           ["gamma_fg", "alpha_hybrid", "gamma_FG",
                            "gamma_root"])

        m_table(n, bitsec, tuples, solved)

        stats = read_stats(args.dir, n,
                           args.log if len(ns) == 1 else None)
        if stats is None:
            print("\n(no stats csv and no --log: skipping the "
                  "rejection-count table)")
        else:
            table2(n, tuples, attempts, solved, stats)


if __name__ == "__main__":
    main()
