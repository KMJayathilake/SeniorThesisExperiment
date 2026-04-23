"""Empirically benchmark local exhaustive limits on synthetic QUBOs."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from qubo.build import QUBOModel


def benchmark_exhaustive_threshold(
    sizes: list[int], repeats: int, seed: int, output_csv: str
) -> list[dict[str, float | int]]:
    """Measure exhaustive runtime by QUBO size on this machine."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    for n in sizes:
        for rep in range(repeats):
            model = _random_qubo_model(n=n, rng=rng)
            t0 = time.perf_counter()
            _ = solve_qubo(model, SolveConfig(method="exhaustive", exhaustive_max_variables=n))
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "n_variables": int(n),
                    "repeat": int(rep),
                    "runtime_sec": float(elapsed),
                    "state_count": int(1 << n),
                }
            )
    _write_csv(rows, Path(output_csv))
    return rows


def _random_qubo_model(n: int, rng: np.random.Generator) -> QUBOModel:
    model = QUBOModel(variable_count=n, offset=0.0, linear={}, quadratic={})
    for i in range(n):
        model.add_linear(i, float(rng.uniform(-1.0, 1.0)))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.15:
                model.add_quadratic(i, j, float(rng.uniform(-0.5, 0.5)))
    return model


def _write_csv(rows: list[dict[str, float | int]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local exhaustive threshold")
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 18, 20, 22])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--out",
        default="experiments/results/csv/benchmark_exhaustive_threshold.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()
    benchmark_exhaustive_threshold(
        sizes=list(args.sizes),
        repeats=int(args.repeats),
        seed=int(args.seed),
        output_csv=str(args.out),
    )


if __name__ == "__main__":
    _main()

