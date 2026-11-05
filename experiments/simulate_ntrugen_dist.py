"""
Run NTRUGen and record the four bound-check quantities without enforcing
them, so candidate gamma values can be evaluated afterwards from the CSVs
instead of re-running the solve. Each check is counted on its own, not
accumulated.
"""

import argparse
import csv
import signal
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent  # experiments/
sys.path.insert(0, str(HERE.parent / "falcon_ref"))  # vendored Falcon reference

from _outputs import write_csv  # noqa: E402
from ntt import ntt  # noqa: E402
from ntrugen import gen_poly, ntru_solve  # noqa: E402
from ntrugen_filters import (  # noqa: E402
    GAMMA_FG_512,
    GAMMA_HYBRID,
    GAMMA_FG_UPPER_512,
    GAMMA_ROOT,
    alpha_gpv_squared,
    alpha_hybrid_squared,
    norm_fft_fg,
    norm_fft_FG,
    norm_fft_k,
)

REJECTION_LABELS = [
    "gamma_fg",
    "alpha_hybrid",
    "alpha_gpv",
    "ntt",
    "ntrusolve",
    "solve_timeout",
    "gamma_FG",
    "gamma_root",
]

OBS_KEYS = ("gamma_fg", "alpha_hybrid", "alpha_gpv", "gamma_FG", "gamma_root")

ATTEMPT_COLS = ["gamma_fg", "alpha_hybrid", "alpha_gpv"]
SOLVED_COLS = ["gamma_fg", "alpha_hybrid", "alpha_gpv", "gamma_FG", "gamma_root"]


class SolveTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise SolveTimeout()


def gen_poly_odd(n):
    """gen_poly with Pornin's parity loop: resample until the coefficient
    sum is odd, so the resultants are odd and NTRUSolve rarely fails."""
    while True:
        p = gen_poly(n)
        if sum(p) % 2 == 1:
            return p


def simulate(n: int, n_successes: int,
             gamma_fg: float, alpha_h: float,
             gamma_FG: float, gamma_root: float, verbose_every: int = 5,
             solve_timeout: int = 0):
    """Run NTRUGen until n_successes completions. Track rejections + observations."""
    if solve_timeout:
        signal.signal(signal.SIGALRM, _on_alarm)

    rejections = Counter()
    observations = {k: [] for k in OBS_KEYS}

    successes = 0
    total_attempts = 0
    solved_rows = []  # (v_fg, v_hybrid, v_gpv, v_FG, v_k) per solved key
    t_start = time.time()

    while successes < n_successes:
        total_attempts += 1
        f = gen_poly_odd(n)
        g = gen_poly_odd(n)

        # Check 1: norm of f, g in FFT domain.
        v_fg = norm_fft_fg(f, g)
        observations["gamma_fg"].append(v_fg)
        if v_fg > gamma_fg:
            rejections["gamma_fg"] += 1

        # Check 2: alpha_hybrid.
        v_hybrid = alpha_hybrid_squared(f, g) ** 0.5
        observations["alpha_hybrid"].append(v_hybrid)
        if v_hybrid > alpha_h:
            rejections["alpha_hybrid"] += 1

        # Check (existing): alpha_GPV.
        v_gpv = alpha_gpv_squared(f, g) ** 0.5
        observations["alpha_gpv"].append(v_gpv)
        if v_gpv > 1.17:
            rejections["alpha_gpv"] += 1
            continue

        # NTT invertibility.
        if any(v == 0 for v in ntt(f)):
            rejections["ntt"] += 1
            continue

        # NTRU solve. The wall-clock cap skips the rare candidates whose
        # big-integer reduction runs for an hour in pure Python.
        try:
            if solve_timeout:
                signal.alarm(solve_timeout)
            F, G = ntru_solve(f, g)
        except (ValueError, AssertionError):
            rejections["ntrusolve"] += 1
            continue
        except SolveTimeout:
            rejections["solve_timeout"] += 1
            continue
        finally:
            if solve_timeout:
                signal.alarm(0)
        F = [int(c) for c in F]
        G = [int(c) for c in G]

        # Check 3: norm of F, G in FFT domain.
        v_FG = norm_fft_FG(F, G)
        observations["gamma_FG"].append(v_FG)
        if v_FG > gamma_FG:
            rejections["gamma_FG"] += 1

        # Check 4: norm of k in FFT domain.
        v_k = norm_fft_k(f, g, F, G)
        observations["gamma_root"].append(v_k)
        if v_k > gamma_root:
            rejections["gamma_root"] += 1

        solved_rows.append((v_fg, v_hybrid, v_gpv, v_FG, v_k))
        successes += 1
        if verbose_every and successes % verbose_every == 0:
            elapsed = time.time() - t_start
            print(
                f"[{successes}/{n_successes}] {elapsed:.0f}s elapsed, "
                f"{total_attempts} attempts, {sum(rejections.values())} rejections"
            )

    return rejections, observations, total_attempts, solved_rows


def simulate_parallel(n, n_solved, jobs, gamma_fg, alpha_h, gamma_FG, gamma_root,
                      chunk=10, out_dir=None, solve_timeout=0):
    """Fan simulate() out over worker processes in chunks of solved keys.

    With out_dir set, every finished chunk is appended to the CSVs right
    away, so a straggler or crash cannot lose the completed work.
    """
    sizes = [chunk] * (n_solved // chunk)
    if n_solved % chunk:
        sizes.append(n_solved % chunk)

    attempts_file = solved_file = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        attempts_file = open(out_dir / f"ntrugen_attempts_n{n}.csv", "w", newline="")
        attempts_csv = csv.writer(attempts_file)
        attempts_csv.writerow(ATTEMPT_COLS)
        solved_file = open(out_dir / f"ntrugen_solved_n{n}.csv", "w", newline="")
        solved_csv = csv.writer(solved_file)
        solved_csv.writerow(SOLVED_COLS)

    rejections = Counter()
    observations = {k: [] for k in OBS_KEYS}
    total_attempts = 0
    solved_rows = []
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(simulate, n, s, gamma_fg, alpha_h, gamma_FG, gamma_root,
                          verbose_every=0, solve_timeout=solve_timeout)
                for s in sizes]
        for done, fut in enumerate(as_completed(futs), 1):
            rej, obs, att, rows = fut.result()
            rejections.update(rej)
            for k in observations:
                observations[k].extend(obs[k])
            total_attempts += att
            solved_rows.extend(rows)
            if attempts_file is not None:
                attempts_csv.writerows(
                    zip(obs["gamma_fg"], obs["alpha_hybrid"], obs["alpha_gpv"]))
                attempts_file.flush()
                solved_csv.writerows(rows)
                solved_file.flush()
            elapsed = time.time() - t_start
            print(f"[{done}/{len(sizes)} chunks] {len(solved_rows)}/{n_solved} keys "
                  f"solved, {total_attempts} attempts, {elapsed:.0f}s elapsed",
                  flush=True)

    if attempts_file is not None:
        attempts_file.close()
        solved_file.close()

    return rejections, observations, total_attempts, solved_rows


def _stats(values):
    if not values:
        return "(empty)"
    return (
        f"n={len(values)} "
        f"min={min(values):.3g} med={statistics.median(values):.3g} "
        f"mean={statistics.mean(values):.3g} max={max(values):.3g}"
    )


def print_report(n, rejections, observations, total_attempts, n_successes):
    print()
    print(f"=== NTRUGen simulation summary (n={n}) ===")
    print(f"Successful runs: {n_successes}")
    print(f"Total sampled (f,g) candidates: {total_attempts}")
    print()
    # ntt/ntrusolve have no observation list; their base is what reached them.
    reached = {
        "ntt": total_attempts - rejections["alpha_gpv"],
        "ntrusolve": total_attempts - rejections["alpha_gpv"] - rejections["ntt"],
    }
    reached["solve_timeout"] = reached["ntrusolve"]
    print("Rejection counts:")
    for label in REJECTION_LABELS:
        count = rejections[label]
        base = len(observations[label]) if label in observations else reached[label]
        pct = 100 * count / base if base else 0.0
        print(f"  {label:14s} {count:6d}  ({pct:5.1f}% of measured)")
    print()
    print("Observation distributions (unfiltered):")
    for label, values in observations.items():
        print(f"  {label:14s} {_stats(values)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=512,
                        help="ring degree (512 or 1024)")
    parser.add_argument("--successes", type=int, default=30,
                        help="number of accepted keys to collect")
    parser.add_argument("--gamma-fg", type=float, default=GAMMA_FG_512,
                        help="threshold on ||FFT(f),FFT(g)||_inf (Check 1b)")
    parser.add_argument("--alpha-h", type=float, default=GAMMA_HYBRID,
                        help="threshold on alpha_hybrid (Check 2)")
    parser.add_argument("--gamma-FG", type=float, default=GAMMA_FG_UPPER_512,
                        help="threshold on ||FFT(F),FFT(G)||_inf (Check 3)")
    parser.add_argument("--gamma-root", type=float, default=GAMMA_ROOT,
                        help="threshold on ||FFT(k)||_inf (Check 4)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="worker processes (1 = serial)")
    parser.add_argument("--solve-timeout", type=int, default=120,
                        help="seconds before an ntru_solve call is skipped "
                             "and counted (0 = no limit)")
    args = parser.parse_args()

    print(f"Running NTRUGen simulation: n={args.n}, n_successes={args.successes}, "
          f"gammas=({args.gamma_fg}, {args.alpha_h}, {args.gamma_FG}, {args.gamma_root}), "
          f"jobs={args.jobs}")
    if args.jobs > 1:
        rejections, observations, attempts, solved_rows = simulate_parallel(
            args.n, args.successes, args.jobs,
            args.gamma_fg, args.alpha_h,
            args.gamma_FG, args.gamma_root,
            out_dir=HERE / "tables", solve_timeout=args.solve_timeout)
    else:
        rejections, observations, attempts, solved_rows = simulate(
            args.n, args.successes,
            args.gamma_fg, args.alpha_h,
            args.gamma_FG, args.gamma_root,
            solve_timeout=args.solve_timeout)
    print_report(args.n, rejections, observations, attempts, args.successes)

    # Joint rate over solved keys: correlated checks, marginals don't multiply.
    if solved_rows:
        rejected = sum(
            1 for v_fg, v_hybrid, _, v_FG, v_k in solved_rows
            if v_fg > args.gamma_fg or v_hybrid > args.alpha_h
            or v_FG > args.gamma_FG or v_k > args.gamma_root)
        pct = 100 * rejected / len(solved_rows)
        print()
        print(f"Joint over {len(solved_rows)} solved keys: {rejected} rejected "
              f"by >=1 gamma check ({pct:.1f}%), acceptance {100 - pct:.1f}%")

    # Persist the dataset: per-attempt pre-solve values (the three lists are
    # appended in lockstep, so zip aligns them) + the per-solved-key tuples.
    write_csv(HERE / "tables" / f"ntrugen_attempts_n{args.n}.csv",
              ATTEMPT_COLS,
              list(zip(observations["gamma_fg"], observations["alpha_hybrid"],
                       observations["alpha_gpv"])))
    write_csv(HERE / "tables" / f"ntrugen_solved_n{args.n}.csv",
              SOLVED_COLS, solved_rows)
    # attempt/rejection counts, for the rates the per-key CSVs can't give
    stats_cols = ["attempts", "solved"] + REJECTION_LABELS
    write_csv(HERE / "tables" / f"ntrugen_stats_n{args.n}.csv", stats_cols,
              [[attempts, len(solved_rows)] + [rejections[k] for k in REJECTION_LABELS]])

    try:
        from plot_ntrugen_dist import plot_dist
        plot_dist(args.n, HERE / "tables")
    except ImportError:
        print("matplotlib not available, skipping plot")


if __name__ == "__main__":
    main()
