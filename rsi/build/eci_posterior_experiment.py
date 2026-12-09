#!/usr/bin/env python3
"""Fit a six-score Epoch example by exact grid enumeration."""
import argparse
import csv
import itertools
import math
import random
from collections import Counter
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[2] / "writing" / "eci-reproduction"
MODELS = ("Claude 3.5 Sonnet", "GPT-5", "Claude Sonnet 4")
BENCHMARKS = ("GPQA diamond", "WeirdML")
CAPABILITY_GRID = (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)
# The names and order match the tuple unpacked in parameters().
# D_A = -D_B and alpha_B = 1 / alpha_A fix the raw location and scale.
GRID_BY_PARAMETER = {
    "C_S": CAPABILITY_GRID,  # Claude 3.5 Sonnet, the 130 anchor
    "C_G": CAPABILITY_GRID,  # GPT-5, the 150 anchor
    "C_X": CAPABILITY_GRID,  # Claude Sonnet 4, the model to score
    "D_B": (-1, -0.5, 0, 0.5, 1),  # WeirdML difficulty
    "alpha_A": (0.5, 1, 2),  # GPQA slope
    "sigma_A": (0.06, 0.10, 0.16),  # GPQA score noise at mu = 0.5
    "sigma_B": (0.06, 0.10, 0.16),  # WeirdML score noise at mu = 0.5
}
GRIDS = tuple(GRID_BY_PARAMETER.values())
LABELS = ("C_S", "C_G", "C_X", "D_A", "D_B", "alpha_A", "alpha_B", "sigma_A", "sigma_B", "ECI_X")


def beta_shapes(capability, difficulty, slope, noise):
    mean = 1 / (1 + math.exp(-slope * (capability - difficulty)))
    concentration = 1 / (4 * noise**2) - 1
    return mean * concentration, (1 - mean) * concentration


def beta_log_density(score, a, b):
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return (a - 1) * math.log(score) + (b - 1) * math.log1p(-score) - log_beta


def parameters(state):
    c_s, c_g, c_x, d_b, slope_a, noise_a, noise_b = state
    return (c_s, c_g, c_x), ((-d_b, slope_a, noise_a), (d_b, 1 / slope_a, noise_b))


def synthetic_scores(state):
    rng = random.Random(17)
    capabilities, benchmarks = parameters(state)
    return [
        [rng.betavariate(*beta_shapes(capability, *benchmark)) for benchmark in benchmarks]
        for capability in capabilities
    ]


def epoch_scores(benchmarks=BENCHMARKS):
    with (DATA_DIR / "grid-input.csv").open(encoding="utf-8", newline="") as data:
        scores = {
            (row["model"], row["benchmark"]): float(row["normalized_score"])
            for row in csv.DictReader(data)
        }
    return [[scores[model, benchmark] for benchmark in benchmarks] for model in MODELS]


def report_full_fit(distribution):
    with (DATA_DIR / "comparison.csv").open(encoding="utf-8", newline="") as data:
        target = next(row for row in csv.DictReader(data) if row["Model"] == MODELS[-1])
    full_mean, low, high = (
        float(target[name]) for name in ("two_stage_eci", "two_stage_eci_ci_low", "two_stage_eci_ci_high")
    )
    grid_mean = math.fsum(value * probability for value, probability in distribution.items())
    print(f"Full fit, same snapshot (266 models, 57 benchmarks): {full_mean:.3f} [{low:.3f}, {high:.3f}]")
    print(f"Grid mean minus full-fit mean: {grid_mean - full_mean:+.3f} ECI points")


def log_likelihood(scores, state):
    capabilities, benchmarks = parameters(state)
    # Observed cells are conditionally independent given the full parameter vector.
    return sum(
        beta_log_density(score, *beta_shapes(capability, *benchmark))
        for capability, row in zip(capabilities, scores)
        for benchmark, score in zip(benchmarks, row)
    )


def values_at(indices):
    return tuple(grid[index] for grid, index in zip(GRIDS, indices))


def grid_posterior(scores):
    log_weights = {}
    for indices in itertools.product(*(range(len(grid)) for grid in GRIDS)):
        state = values_at(indices)
        # The teaching prior is uniform over grid points with the anchors ordered.
        if state[0] < state[1]:
            log_weights[indices] = log_likelihood(scores, state)
    peak = max(log_weights.values())
    weights = {key: math.exp(value - peak) for key, value in log_weights.items()}
    total = math.fsum(weights.values())
    return log_weights, {key: weight / total for key, weight in weights.items()}


def metropolis(log_weights, draws, warmup=4_000):
    rng = random.Random(2026)
    state = max(log_weights, key=log_weights.get)
    counts = Counter()
    for step in range(warmup + draws):
        coordinate = rng.randrange(len(GRIDS))
        proposal = list(state)
        proposal[coordinate] += rng.choice((-1, 1))
        candidate = tuple(proposal)
        # Out-of-grid and unordered proposals are rejected. Valid moves are symmetric.
        if candidate in log_weights:
            delta = log_weights[candidate] - log_weights[state]
            if rng.random() < math.exp(min(0, delta)):
                state = candidate
        # A rejection still produces a draw: the chain stayed at its old state.
        if step >= warmup:
            counts[state] += 1
    return {state: count / draws for state, count in counts.items()}


def project_state(indices):
    capabilities, benchmarks = parameters(values_at(indices))
    c_s, c_g, c_x = capabilities
    (d_a, slope_a, noise_a), (d_b, slope_b, noise_b) = benchmarks
    eci_x = 130 + 20 * (c_x - c_s) / (c_g - c_s)
    return (*capabilities, d_a, d_b, slope_a, slope_b, noise_a, noise_b, eci_x)


def marginal_posteriors(weights):
    marginals = [Counter() for _ in LABELS]
    for state, weight in weights.items():
        for marginal, value in zip(marginals, project_state(state)):
            marginal[value] += weight
    return dict(zip(LABELS, marginals))


def quantile(distribution, probability):
    cumulative = 0.0
    for value, weight in sorted(distribution.items()):
        cumulative += weight
        if cumulative >= probability:
            return value
    return max(distribution)


def report(title, marginals):
    print(f"\n{title}")
    print(f"{'parameter':>9} {'mean':>9} {'5%':>9} {'95%':>9}")
    for name, distribution in marginals.items():
        mean = math.fsum(x * p for x, p in distribution.items())
        lower, upper = (quantile(distribution, p) for p in (0.05, 0.95))
        print(f"{name:>9} {mean:9.3f} {lower:9.3f} {upper:9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=0, help="optional retained Metropolis samples")
    parser.add_argument("--synthetic", action="store_true", help="use the original simulated scores instead")
    parser.add_argument("--csv", type=Path, help="optional CSV output of exact marginal posteriors")
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("--draws must be nonnegative")

    two_weights = [math.exp(beta_log_density(0.8, a, b)) for a, b in ((2, 2), (3, 1))]
    print("One score y=0.8, two equally likely candidates, Beta(2,2) and Beta(3,1):")
    print(f"  likelihood densities: {two_weights[0]:.2f}, {two_weights[1]:.2f}")
    print(f"  posterior probabilities: {two_weights[0]/sum(two_weights):.6f}, "
          f"{two_weights[1]/sum(two_weights):.6f}\n")

    if args.synthetic:
        scores = synthetic_scores((-1, 1, 0.5, 0.5, 1, 0.06, 0.16))
        models, benchmarks = ("S", "G", "X"), ("A", "B")
        print("Synthetic scores from Beta likelihood, seed=17:")
    else:
        scores = epoch_scores()
        models, benchmarks = MODELS, BENCHMARKS
        print("Epoch benchmark scores (normalized, 2026-12-08 snapshot):")
    print(f"{'Model':20} {benchmarks[0]:>14} {benchmarks[1]:>14}")
    for model, row in zip(models, scores):
        print(f"{model:20} {row[0]:14.6f} {row[1]:14.6f}")
    log_weights, posterior = grid_posterior(scores)
    print(f"\n{len(posterior):,} grid points; posterior weights sum to {math.fsum(posterior.values()):.12f}")
    marginals = marginal_posteriors(posterior)
    report("Exact posterior on the finite grid", marginals)
    if not args.synthetic:
        report_full_fit(marginals["ECI_X"])
    if args.draws:
        sampled = metropolis(log_weights, args.draws)
        report(f"Metropolis approximation ({args.draws:,} retained draws)", marginal_posteriors(sampled))
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("parameter", "value", "probability"))
            for name, distribution in marginals.items():
                writer.writerows((name, x, p) for x, p in sorted(distribution.items()))


if __name__ == "__main__":
    main()
