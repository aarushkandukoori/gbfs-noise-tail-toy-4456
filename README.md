# Heuristic Noise Tails and Greedy Search Effort on a Toy Tree

A toy greedy best-first search on a synthetic tree, plus a tail diagnostic, showing how Gaussian and two-sided Lomax heuristic noise with the same variance lead to different search effort depending on the branching factor.

Inspired by Asai, Expected-Case Behavior of Greedy Best First Search (arXiv:2612.04456). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/gbfs-noise-tail-toy-4456/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Noise scale sigma (same for both families) | 1.5 |
| Lomax tail index | 3.0 |
| Solution depth of the toy tree (steps) | 20 |
| Runs per branching factor and noise family | 20 |
| Expansion budget per run (nodes) | 5000 |
| Largest branching factor in the search runs | 12 |
| Median expansions, Gaussian noise, b=2 (nodes) | 26.0 |
| Median expansions, Lomax noise, b=2 (nodes) | 23.0 |
| Median expansions, Gaussian noise, largest b (nodes) | 327.0 |
| Median expansions, Lomax noise, largest b (nodes) | 46.0 |
| Share of runs that hit the budget (fraction) | 0.0458 |
| Branching factor where the Lomax gap passes Gaussian | 60 |

- With both noise families scaled to the same variance (sigma 1.50), Gaussian noise led to more median GBFS expansions than Lomax noise at every branching factor tried, from 26 versus 23 at b=2 up to 327 versus 46 at b=12.
- The gap between the two families grew with branching factor in this toy tree. For example, at b=8 the medians were 203 for Gaussian and 108 for Lomax.
- Lomax runs hit the expansion budget of 5000 more often, with 10 of 120 runs censored compared with 1 of 120 for Gaussian, so the Lomax medians at larger b should be read with care.
- In the separate gap diagnostic, the Lomax gap J(b) was smaller than the Gaussian one at b=3 (0.43 versus 0.91) and b=10 (1.76 versus 2.72) but larger at b=97 (5.64 versus 4.91), and the demo puts the crossover at b=60.
- The sampled Gaussian values closely matched the exact ones, for example q(1) was 0.3187 sampled and 0.3187 exact, which is a basic check that the sampling works.

## Limits

- This is a toy illustration on a synthetic tree with solution depth 20, 20 runs per setting and seeds fixed in the code. It does not use the paper's data and is not a test of the paper's method.
- The search simulation only covers b from 2 to 12, which is below the crossover b of 60 found by the diagnostic, so it does not show search effort on both sides of the crossover.
- Some runs hit the expansion budget (a censored fraction of 0.0458 overall, mostly Lomax runs), which can bias the reported medians.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
