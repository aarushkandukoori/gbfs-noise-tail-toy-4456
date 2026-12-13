"""Entry point: python3 src/run_demo.py (run from the repo root).

Toy illustration on synthetic data. Inspired by Asai, Expected-Case Behavior
of Greedy Best First Search (arXiv:2612.04456). It does not reproduce any
result of that paper. All settings below are this toy's own choices.

Standard library only: random numbers come from random.Random with fixed
seeds, and the figure is written by the small PNG renderer in png_plot.py.

Part 1 (simulation): GBFS on a toy tree with Gaussian or two-sided Lomax
heuristic noise of equal variance. Median expansions for each branching
factor b.

Part 2 (tail diagnostic): with delta = noise(v) - noise(u), the
underestimation quantile is q(t) = Pr[delta > t]. J(b) is the gap t where
b * q(t) = 1, which is the upper 1/b quantile of delta. It is estimated by
sampling, for b from 3 to 10000.
"""
import bisect
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy_gbfs import make_sampler, run_gbfs  # noqa: E402
from png_plot import Canvas, Panel, DASHED, DOTTED, DASHDOT  # noqa: E402

SEED = 2026
SIGMA = 1.5          # noise standard deviation, shared by both families
ALPHA = 3.0          # Lomax tail index (above 2, so the variance is finite)
DEPTH = 20           # solution depth d
RUNS = 20            # GBFS runs per (family, b) cell
BUDGET = 5000        # expansion budget per run
B_SIM = [2, 3, 4, 6, 8, 12]
MC_SAMPLES = 1_000_000
FAMILIES = ["gaussian", "lomax"]
LABELS = {"gaussian": "Gaussian noise", "lomax": "two-sided Lomax noise"}


def make_b_grid(lo=3, hi_exp=4, n=120):
    """Unique rounded integers, log-spaced from lo to 10**hi_exp."""
    a = math.log10(lo)
    vals = (round(10 ** (a + i * (hi_exp - a) / (n - 1))) for i in range(n))
    return sorted(set(int(v) for v in vals))


B_GRID = make_b_grid()


def simulate():
    """Run GBFS for every family and b. Return medians and censored counts."""
    medians = {f: [] for f in FAMILIES}
    censored = {f: 0 for f in FAMILIES}
    for fi, fam in enumerate(FAMILIES):
        for b in B_SIM:
            rng = random.Random(SEED * 1000 + fi * 100 + b)
            draw = make_sampler(rng, fam, SIGMA, ALPHA)
            counts = []
            for _ in range(RUNS):
                t, cens = run_gbfs(b, DEPTH, draw, BUDGET)
                counts.append(t)
                censored[fam] += int(cens)
            # Censored runs count as BUDGET, so a median is a lower bound
            # whenever half or more of the runs were censored.
            medians[fam].append(float(statistics.median(counts)))
    return medians, censored


def sample_delta_sorted(fi, fam):
    """Sorted samples of delta = noise(v) - noise(u) for independent nodes."""
    rng = random.Random(SEED * 1000 + 900 + fi)
    draw = make_sampler(rng, fam, SIGMA, ALPHA)
    delta = [draw() - draw() for _ in range(MC_SAMPLES)]
    delta.sort()
    return delta


def quantile_sorted(xs, p):
    """Linear-interpolation quantile of a sorted list (numpy's default rule)."""
    pos = p * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def tail_diagnostic():
    """Return J(b) on B_GRID for each family, and the sampled q(1) values."""
    j_curves, q_one = {}, {}
    for fi, fam in enumerate(FAMILIES):
        delta = sample_delta_sorted(fi, fam)
        j_curves[fam] = [quantile_sorted(delta, 1.0 - 1.0 / b) for b in B_GRID]
        n = len(delta)
        q_one[fam] = (n - bisect.bisect_right(delta, 1.0)) / n
        del delta
    return j_curves, q_one


def crossover(j_curves):
    """Smallest grid b after which the Lomax J stays above the Gaussian J.

    Returns -1 if the Lomax curve does not end above the Gaussian one.
    """
    diff = [l - g for l, g in zip(j_curves["lomax"], j_curves["gaussian"])]
    not_above = [i for i, v in enumerate(diff) if v <= 0]
    if not not_above:
        return int(B_GRID[0])
    last = not_above[-1]
    if last == len(B_GRID) - 1:
        return -1
    return int(B_GRID[last + 1])


def make_figure(medians, j_curves, cross, path):
    """Two grayscale panels: simulation (left), tail diagnostic (right)."""
    cv = Canvas(1000, 640)
    cv.text(500, 10, "Synthetic data: equal-variance heuristic noise "
            "(sigma = %.1f), different tails" % SIGMA, 2, anchor="center")

    # Left panel: median expansions, log y axis.
    all_med = medians["gaussian"] + medians["lomax"]
    lo_exp = int(math.floor(math.log10(min(min(all_med), DEPTH))))
    hi_exp = int(math.ceil(math.log10(max(max(all_med), BUDGET))))
    if hi_exp <= lo_exp:
        hi_exp = lo_exp + 1
    left = Panel(cv, (100, 80, 470, 440), (0, B_SIM[-1] + 1),
                 (10 ** lo_exp, 10 ** hi_exp), ylog=True)
    left.hline(BUDGET, 128, DOTTED)
    left.hline(DEPTH, 128, DASHDOT)
    left.series(B_SIM, medians["gaussian"], 0, None, "o")
    left.series(B_SIM, medians["lomax"], 0, DASHED, "s")
    left.frame()
    left.xticks(B_SIM, [str(b) for b in B_SIM])
    decades = [10 ** k for k in range(lo_exp, hi_exp + 1)]
    left.yticks(decades, [str(v) for v in decades])
    left.labels("Toy GBFS on a tree", "branching factor b",
                "median expansions (%d runs)" % RUNS)
    left.legend([
        (LABELS["gaussian"], 0, None, "o"),
        (LABELS["lomax"], 0, DASHED, "s"),
        ("expansion budget", 128, DOTTED, None),
        ("solution depth d", 128, DASHDOT, None),
    ], 500)

    # Right panel: J(b), log x axis.
    jmax = max(max(j_curves["gaussian"]), max(j_curves["lomax"]))
    step = max(1, int(math.ceil(jmax / 8.0)))
    ytop = step * int(math.ceil(jmax / step))
    right = Panel(cv, (610, 80, 960, 440), (1, 10000), (0, ytop), xlog=True)
    if cross > 0:
        right.vline(cross, 128, DOTTED)
    right.series(B_GRID, j_curves["gaussian"], 0, None)
    right.series(B_GRID, j_curves["lomax"], 0, DASHED)
    right.frame()
    xt = [1, 10, 100, 1000, 10000]
    right.xticks(xt, [str(v) for v in xt])
    yt = list(range(0, ytop + 1, step))
    right.yticks(yt, [str(v) for v in yt])
    right.labels("Tail diagnostic", "branching factor b",
                 "gap J(b) where b q(J) = 1")
    entries = [(LABELS["gaussian"], 0, None, None),
               (LABELS["lomax"], 0, DASHED, None)]
    if cross > 0:
        entries.append(("crossover b = %d" % cross, 128, DOTTED, None))
    right.legend(entries, 500)

    cv.save_png(path)


def main():
    os.makedirs("results", exist_ok=True)
    medians, censored = simulate()
    j_curves, q_one = tail_diagnostic()
    cross = crossover(j_curves)
    total_runs = RUNS * len(B_SIM) * len(FAMILIES)
    cens_frac = (censored["gaussian"] + censored["lomax"]) / total_runs

    results = {
        "sigma": SIGMA,
        "alpha": ALPHA,
        "depth_d": DEPTH,
        "runs_per_cell": RUNS,
        "budget": BUDGET,
        "b_max_sim": B_SIM[-1],
        "gauss_medT_b2": medians["gaussian"][0],
        "lomax_medT_b2": medians["lomax"][0],
        "gauss_medT_bmax": medians["gaussian"][-1],
        "lomax_medT_bmax": medians["lomax"][-1],
        "censored_frac": round(cens_frac, 4),
        "crossover_b": cross,
    }
    with open(os.path.join("results", "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    make_figure(medians, j_curves, cross, os.path.join("results", "figure.png"))

    # Plain-text summary.
    print("Toy illustration on synthetic data (seeded).")
    print("sigma=%.2f alpha=%.1f d=%d runs=%d budget=%d"
          % (SIGMA, ALPHA, DEPTH, RUNS, BUDGET))
    print("Median GBFS expansions by branching factor b:")
    print("  b       " + "  ".join("%8d" % b for b in B_SIM))
    for fam in FAMILIES:
        print("  %-8s" % fam[:8]
              + "  ".join("%8.0f" % m for m in medians[fam]))
    print("Censored runs: gaussian %d, lomax %d (of %d each)"
          % (censored["gaussian"], censored["lomax"], total_runs // 2))
    exact_g = 0.5 * math.erfc(1.0 / (2.0 * SIGMA))
    print("Check q(1): gaussian sampled %.4f vs exact %.4f, lomax sampled %.4f"
          % (q_one["gaussian"], exact_g, q_one["lomax"]))
    delta_gauss = statistics.NormalDist(0.0, SIGMA * math.sqrt(2.0))
    for b in (3, 10, 100, 1000, 10000):
        i = min(range(len(B_GRID)), key=lambda k: abs(B_GRID[k] - b))
        bg = B_GRID[i]
        print("  J(b=%5d): gaussian %.2f (exact %.2f), lomax %.2f"
              % (bg, j_curves["gaussian"][i],
                 delta_gauss.inv_cdf(1.0 - 1.0 / bg), j_curves["lomax"][i]))
    print("Crossover b (Lomax J stays above Gaussian J): %d" % cross)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
