"""Estimate three ECI hyperparameters by summing a small, discrete posterior."""

import itertools
import math
from collections import Counter
from functools import cache

from eci_posterior_experiment import (
    BENCHMARKS, MODELS, beta_log_density, beta_shapes, epoch_scores, report,
)


ITEMS = (*BENCHMARKS, "SimpleBench")
CAPABILITIES = (-1.5, -0.75, 0.0, 0.75, 1.5)
DIFFICULTIES = (-0.75, 0.0, 0.75)
LOG_SLOPES = (-math.log(2), 0.0, math.log(2))
NOISE = (0.0625, 0.10, 0.16)
# Equal prior mass on the two choices for each teaching hyperparameter.
HYPER_GRID = {
    "tau_alpha": (0.35, 0.75),
    "sigma_median": (0.08, 0.13),
    "tau_sigma": (0.35, 0.75),
}


def zero_sum_vectors(grid):
    return [v for v in itertools.product(grid, repeat=len(ITEMS)) if math.isclose(sum(v), 0, abs_tol=1e-12)]


def normal_weights(squared_distances, spread):
    weights = [math.exp(-distance / (2 * spread**2)) for distance in squared_distances]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


@cache
def item_likelihood(scores, capabilities, difficulty, log_slope, noise):
    slope = math.exp(log_slope)
    return math.exp(sum(
        beta_log_density(y, *beta_shapes(c, difficulty, slope, noise))
        for y, c in zip(scores, capabilities)
    ))


def fit(scores_by_item):
    capabilities = [
        cs for cs in itertools.product(CAPABILITIES, repeat=len(MODELS)) if cs[0] < cs[1]
    ]
    difficulties = zero_sum_vectors(DIFFICULTIES)
    log_slopes = zero_sum_vectors(LOG_SLOPES)
    hyper = {key: Counter() for key in HYPER_GRID}
    items = {f"{item} {name}": Counter() for item in ITEMS for name in ("D", "alpha", "sigma")}

    for tau_alpha, median, tau_sigma in itertools.product(*HYPER_GRID.values()):
        slope_prior = normal_weights([sum(x * x for x in v) for v in log_slopes], tau_alpha)
        noise_prior = normal_weights([math.log(sigma / median)**2 for sigma in NOISE], tau_sigma)
        evidence = 0.0
        for cs, ds, (slopes, p_slope) in itertools.product(
            capabilities, difficulties, zip(log_slopes, slope_prior)
        ):
            # Sum out each benchmark's noise on its own grid.
            noise_weights = [
                [prior * item_likelihood(ys, cs, d, slope, sigma)
                 for sigma, prior in zip(NOISE, noise_prior)]
                for ys, d, slope in zip(scores_by_item, ds, slopes)
            ]
            totals = [math.fsum(weights) for weights in noise_weights]
            weight = p_slope * math.prod(totals)
            evidence += weight
            for item, d, slope, weights, total in zip(ITEMS, ds, slopes, noise_weights, totals):
                items[f"{item} D"][d] += weight
                items[f"{item} alpha"][math.exp(slope)] += weight
                for sigma, local_weight in zip(NOISE, weights):
                    items[f"{item} sigma"][sigma] += weight * local_weight / total

        for marginal, value in zip(hyper.values(), (tau_alpha, median, tau_sigma)):
            marginal[value] += evidence

    total = math.fsum(hyper["tau_alpha"].values())
    return {
        name: {value: weight / total for value, weight in marginal.items()}
        for name, marginal in (hyper | items).items()
    }


def main():
    scores_by_item = list(zip(*epoch_scores(ITEMS)))
    print("Epoch normalized scores (2026-12-08 snapshot):")
    for model, scores in zip(MODELS, zip(*scores_by_item)):
        print(f"  {model}: " + ", ".join(f"{item}={score:.6f}" for item, score in zip(ITEMS, scores)))
    posterior = fit(scores_by_item)
    print("\nShared hyperparameters (each choice starts at prior probability 0.5):")
    for name in HYPER_GRID:
        print(f"  {name}: " + ", ".join(f"P({x:g} | scores)={p:.3f}" for x, p in posterior[name].items()))
    report("Benchmark posterior summaries", {name: p for name, p in posterior.items() if name not in HYPER_GRID})


if __name__ == "__main__":
    main()
