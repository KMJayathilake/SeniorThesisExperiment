"""Residual QUBO solver adapters (classical baseline first)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qubo.build import QUBOModel


@dataclass(frozen=True)
class SolveConfig:
    """Solver controls for residual QUBO."""

    method: str = "auto"  # auto|exhaustive|simulated
    exhaustive_max_variables: int = 22
    num_reads: int = 200
    steps_per_read: int = 120
    seed: int = 12345

    def validate(self) -> None:
        if self.method not in {"auto", "exhaustive", "simulated"}:
            raise ValueError("method must be one of auto|exhaustive|simulated")
        if self.exhaustive_max_variables <= 0:
            raise ValueError("exhaustive_max_variables must be positive")
        if self.num_reads <= 0 or self.steps_per_read <= 0:
            raise ValueError("num_reads and steps_per_read must be positive")


@dataclass(frozen=True)
class QUBOSolution:
    """Best found binary assignment and its energy."""

    assignment: np.ndarray
    energy: float
    method_used: str


def solve_qubo(model: QUBOModel, config: SolveConfig | None = None) -> QUBOSolution:
    """Solve QUBO with exhaustive search for tiny instances, SA otherwise."""
    cfg = config or SolveConfig()
    cfg.validate()
    n = model.variable_count
    if cfg.method == "exhaustive" or (cfg.method == "auto" and n <= cfg.exhaustive_max_variables):
        return _solve_exhaustive(model)
    return _solve_simulated(model, cfg)


def _solve_exhaustive(model: QUBOModel) -> QUBOSolution:
    n = model.variable_count
    best_e = float("inf")
    best_x = np.zeros(n, dtype=np.int8)
    for mask in range(1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.int8)
        e = model.evaluate(x)
        if e < best_e:
            best_e = e
            best_x = x
    return QUBOSolution(assignment=best_x, energy=best_e, method_used="exhaustive")


def _solve_simulated(model: QUBOModel, cfg: SolveConfig) -> QUBOSolution:
    rng = np.random.default_rng(cfg.seed)
    n = model.variable_count
    best_e = float("inf")
    best_x = np.zeros(n, dtype=np.int8)
    for _ in range(cfg.num_reads):
        x = rng.integers(0, 2, size=n, dtype=np.int8)
        e = model.evaluate(x)
        for step in range(cfg.steps_per_read):
            temp = 2.0 * (1.0 - step / cfg.steps_per_read) + 0.01
            i = int(rng.integers(0, n))
            x_new = x.copy()
            x_new[i] = 1 - x_new[i]
            e_new = model.evaluate(x_new)
            delta = e_new - e
            if delta <= 0 or rng.random() < float(np.exp(-delta / temp)):
                x, e = x_new, e_new
        if e < best_e:
            best_e, best_x = e, x.copy()
    return QUBOSolution(assignment=best_x, energy=best_e, method_used="simulated")

