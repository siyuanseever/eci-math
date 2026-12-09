"""Compare Epoch's two Bayesian sampling strategies on one benchmark archive."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd
from eci import fit_bayesian_eci, prepare_benchmark_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--diagonal-only", action="store_true",
                        help="Run a diagonal sensitivity check at 4,000 draws per chain.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as archive:
        checksum = hashlib.file_digest(archive, "sha256").hexdigest()
    frame = prepare_benchmark_data(args.archive)
    metadata = {
        "archive_sha256": checksum,
        "rows": len(frame),
        "models": int(frame["model_id"].nunique()),
        "benchmarks": int(frame["benchmark_id"].nunique()),
        "seed": args.seed,
        "machine": platform.platform(),
        "packages": {name: version(name) for name in ("eci", "pymc", "pytensor", "arviz", "numpy")},
        "runs": {},
    }
    print(json.dumps(metadata, indent=2), flush=True)
    tables = {}
    modes = ("diagonal",) if args.diagonal_only else ("two_stage", "diagonal")
    for mode in modes:
        print(f"Starting {mode}", flush=True)
        start = perf_counter()
        scores, _, samples = fit_bayesian_eci(
            frame, dense_mass_matrix=mode == "two_stage",
            draws=4000 if args.diagonal_only else None,
            random_seed=args.seed, progressbar=False,
        )
        elapsed = perf_counter() - start
        final = samples["attempts"][-1]
        metadata["runs"][mode] = {
            "seconds": elapsed,
            "stage": samples["started_from"],
            "attempts": samples["attempts"],
            "passed": final["divergences"] == 0
            and final["min_ess"] >= 400
            and final["max_rhat"] <= 1.01,
        }
        print(json.dumps(metadata["runs"][mode], indent=2), flush=True)
        columns = ["model_id", "Model", "eci", "eci_ci_low", "eci_ci_high"]
        tables[mode] = scores[columns].set_index(["model_id", "Model"])
        scores.to_csv(args.output / f"{mode}.csv", index=False)
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        del samples

    if args.diagonal_only:
        return

    joined = pd.concat(tables, axis=1, verify_integrity=True)
    if set(tables["two_stage"].index) != set(tables["diagonal"].index):
        raise ValueError("The two fits returned different model sets")
    delta = joined["two_stage"] - joined["diagonal"]
    summary = {}
    for stat in delta:
        differences = delta[stat].abs().dropna()
        summary[stat] = {
            "median_abs_delta": float(differences.median()),
            "p95_abs_delta": float(differences.quantile(0.95)),
            "max_abs_delta": float(differences.max()),
            "max_model": differences.idxmax()[1],
        }
    metadata["differences"] = summary
    print(json.dumps(summary, indent=2), flush=True)
    joined.columns = [f"{mode}_{stat}" for mode, stat in joined.columns]
    joined.join(delta.add_prefix("delta_")).to_csv(args.output / "comparison.csv")
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
