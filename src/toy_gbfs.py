"""Toy greedy best-first search (GBFS) on a synthetic tree with noisy heuristics.

This is a toy illustration on synthetic data. It is inspired by
Asai, Expected-Case Behavior of Greedy Best First Search (arXiv:2612.04456).
The tree model, noise scaling, budget and all sizes are this toy's own choices.

Standard library only (no numpy), so it runs on a bare Python 3.

Tree model used here (toy):
  * The solution path is s_d, ..., s_0 = goal, with h*(s_k) = k.
  * Every node has b children. A path node s_k has one path child s_{k-1}
    and b - 1 off-path children. An off-path node has b off-path children.
  * Each step away from the path adds 1 to h*.
  * The goal gets h = 0. Every other node gets h = h* + noise, drawn once
    when the node is generated.
  * The goal test happens when a node is expanded.
"""
import heapq
import math


def lomax_scale(sigma, alpha):
    """Scale lambda of two-sided Lomax noise whose variance equals sigma**2.

    For noise = sign * lambda * Lomax(alpha), the variance is
    2 * lambda**2 / ((alpha - 1) * (alpha - 2)), valid for alpha > 2.
    """
    if alpha <= 2:
        raise ValueError("alpha must be above 2 for a finite variance")
    return sigma * math.sqrt((alpha - 1.0) * (alpha - 2.0) / 2.0)


def make_sampler(rng, family, sigma, alpha):
    """Return a function that draws one zero-mean noise value with sd sigma.

    rng is a random.Random instance. family is "gaussian" or "lomax"
    (two-sided, symmetric around zero). Lomax magnitudes use the inverse
    CDF: x = lambda * ((1 - u) ** (-1 / alpha) - 1).
    """
    if family == "gaussian":
        def draw_gauss():
            return rng.gauss(0.0, sigma)
        return draw_gauss
    if family == "lomax":
        lam = lomax_scale(sigma, alpha)
        inv = -1.0 / alpha

        def draw_lomax():
            mag = lam * ((1.0 - rng.random()) ** inv - 1.0)
            return mag if rng.random() < 0.5 else -mag
        return draw_lomax
    raise ValueError("unknown noise family: " + str(family))


def run_gbfs(b, d, draw, budget):
    """Run GBFS on the toy tree and count expansions.

    Arguments:
      b: branching factor.
      d: solution depth (h* of the start node).
      draw: function with no arguments that returns one noise value. It is
        called once per generated non-goal node, in generation order.
      budget: maximum number of expansions before the run is stopped.

    Returns (expansions, censored). censored is True when the run hit the
    budget before expanding the goal.
    """
    counter = 0
    # Open list entries: (h, insertion counter, h*, is_on_path).
    # The counter only breaks exact ties, which have probability zero here.
    open_list = [(d + draw(), counter, d, True)]
    expansions = 0
    while open_list:
        _h, _c, hstar, on_path = heapq.heappop(open_list)
        expansions += 1
        if on_path and hstar == 0:
            return expansions, False
        if expansions >= budget:
            return expansions, True
        if on_path:
            # One child stays on the solution path.
            child_star = hstar - 1
            if child_star == 0:
                child_h = 0.0
            else:
                child_h = child_star + draw()
            counter += 1
            heapq.heappush(open_list, (child_h, counter, child_star, True))
            n_off = b - 1
        else:
            n_off = b
        # Off-path children are one step further from the goal.
        off_star = hstar + 1
        for _ in range(n_off):
            counter += 1
            heapq.heappush(
                open_list, (off_star + draw(), counter, off_star, False)
            )
    return expansions, True
