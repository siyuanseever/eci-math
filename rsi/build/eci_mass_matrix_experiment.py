"""Compare diagonal and pilot-estimated HMC metrics on a known posterior."""

import argparse
import math
import random
import statistics


def sample(rng, rho, covariance, draws, warmup=300):
    variance_x, cross_covariance, variance_y = covariance
    # q = L z, where L L^T is the estimated posterior covariance.
    a = math.sqrt(variance_x)
    b = cross_covariance / a
    c = math.sqrt(variance_y - b * b)
    determinant = 1 - rho * rho

    def to_original(z):
        x, y = z
        return a * x, b * x + c * y

    def gradient(z):
        x, y = to_original(z)
        dx = (x - rho * y) / determinant
        dy = (y - rho * x) / determinant
        return a * dx + b * dy, c * dy

    def energy(z, p):
        dx, dy = gradient(z)
        return (z[0] * dx + z[1] * dy + p[0] ** 2 + p[1] ** 2) / 2

    # Same step-size rule for every metric, measured against its stiffest
    # direction. This uses the known quadratic Hessian for the teaching case.
    hxx, hxy = gradient((1.0, 0.0))
    _, hyy = gradient((0.0, 1.0))
    max_curvature = (hxx + hyy + math.hypot(hxx - hyy, 2 * hxy)) / 2
    step = 0.45 / math.sqrt(max_curvature)
    z = (0.0, 0.0)
    samples = []
    accepted = 0
    for i in range(warmup + draws):
        p = (rng.gauss(0, 1), rng.gauss(0, 1))
        proposed = z
        px, py = p
        # Jitter trajectories to avoid a fixed-period resonance.
        for _ in range(rng.randint(6, 10)):
            dx, dy = gradient(proposed)
            px -= step * dx / 2
            py -= step * dy / 2
            proposed = (proposed[0] + step * px, proposed[1] + step * py)
            dx, dy = gradient(proposed)
            px -= step * dx / 2
            py -= step * dy / 2
        delta = energy(proposed, (px, py)) - energy(z, p)
        take = rng.random() < math.exp(min(0.0, -delta))
        if take:
            z = proposed
        if i >= warmup:
            samples.append(to_original(z))
            accepted += take
    return samples, accepted / draws, step


def wide_direction_stats(samples):
    wide = [(x + y) / math.sqrt(2) for x, y in samples]
    narrow = [(x - y) / math.sqrt(2) for x, y in samples]
    mean = statistics.mean(wide)
    centered = [value - mean for value in wide]
    lag_one = sum(x * y for x, y in zip(centered, centered[1:])) / sum(
        x * x for x in centered
    )
    return mean, statistics.stdev(wide), statistics.stdev(narrow), lag_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--rho", type=float, default=0.995)
    args = parser.parse_args()
    if not -1 < args.rho < 1:
        parser.error("--rho must be between -1 and 1")

    pilot, _, _ = sample(random.Random(args.seed), args.rho, (1, 0, 1), 1500)
    xs, ys = zip(*pilot)
    variance_x = statistics.variance(xs)
    variance_y = statistics.variance(ys)
    cross_covariance = statistics.covariance(xs, ys)
    print(f"Pilot correlation: {statistics.correlation(xs, ys):.4f}")
    print(f"Exact SD: sum={math.sqrt(1 + args.rho):.3f}, "
          f"difference={math.sqrt(1 - args.rho):.3f}")
    print("4000 retained draws each; identical random seeds and leapfrog counts")
    print("metric        step   accept    sum mean    sum SD   diff SD  sum lag-1")
    for name, cross in (("diagonal", 0.0), ("dense", 0.9 * cross_covariance)):
        draws, accept, step = sample(
            random.Random(args.seed + 1), args.rho, (variance_x, cross, variance_y), 4000
        )
        mean, wide_sd, narrow_sd, lag_one = wide_direction_stats(draws)
        print(f"{name:10} {step:7.3f} {accept:8.3f} {mean:11.3f} "
              f"{wide_sd:9.3f} {narrow_sd:9.3f} {lag_one:10.3f}")


if __name__ == "__main__":
    main()
