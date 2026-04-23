"""LLR-domain belief-propagation decoder for sparse GF(2) checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bp.llr import check_channel_reliability, prior_llr_vector
from bp.sparse import build_tanner_graph
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ProblemInstance
from pipeline.verify import parity_syndrome_metrics
from qubo.residualize import build_residual_system


@dataclass(frozen=True)
class BPConfig:
    """Belief propagation runtime settings."""

    max_iterations: int = 50
    damping_alpha: float = 0.5
    confidence_threshold: float = 1.0
    stabilize_epsilon: float = 1e-4
    target_unsatisfied_rate: float | None = None
    atanh_clip_eps: float = 1e-12

    def validate(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if not (0.0 < self.damping_alpha <= 1.0):
            raise ValueError("damping_alpha must be in (0, 1]")
        if self.confidence_threshold < 0.0:
            raise ValueError("confidence_threshold must be non-negative")
        if self.stabilize_epsilon < 0.0:
            raise ValueError("stabilize_epsilon must be non-negative")
        if self.target_unsatisfied_rate is not None and not (0.0 <= self.target_unsatisfied_rate <= 1.0):
            raise ValueError("target_unsatisfied_rate must be in [0, 1]")
        if not (0.0 < self.atanh_clip_eps < 1e-2):
            raise ValueError("atanh_clip_eps must be in (0, 1e-2)")


def decode_bp(problem: ProblemInstance, config: BPConfig | None = None) -> BPResult:
    """Run damped LLR-domain BP and return hard decisions + confidence split."""
    problem.validate()
    cfg = config or BPConfig()
    cfg.validate()

    graph = build_tanner_graph(problem.parity_system)
    _, rho = check_channel_reliability(problem.parity_system.estimated_bsc_error or 0.0)
    prior = prior_llr_vector(bit_count=graph.bit_count)

    # Messages indexed by directed edge.
    v2c: dict[tuple[int, int], float] = {}
    c2v: dict[tuple[int, int], float] = {}
    for j, checks in enumerate(graph.col_neighbors):
        for i in checks:
            v2c[(j, i)] = float(prior[j])
            c2v[(i, j)] = 0.0

    posterior_prev = prior.copy()
    posterior = prior.copy()

    for _ in range(cfg.max_iterations):
        # Check-to-variable updates.
        for i, vars_i in enumerate(graph.row_neighbors):
            rhs_i = graph.rhs[i]
            for j in vars_i:
                prod = (-1.0 if rhs_i else 1.0) * rho
                for jp in vars_i:
                    if jp == j:
                        continue
                    prod *= np.tanh(v2c[(jp, i)] / 2.0)
                prod = float(np.clip(prod, -1.0 + cfg.atanh_clip_eps, 1.0 - cfg.atanh_clip_eps))
                undamped = 2.0 * np.arctanh(prod)
                c2v[(i, j)] = (1.0 - cfg.damping_alpha) * c2v[(i, j)] + cfg.damping_alpha * undamped

        # Variable-to-check updates.
        for j, checks_j in enumerate(graph.col_neighbors):
            for i in checks_j:
                incoming = 0.0
                for ip in checks_j:
                    if ip == i:
                        continue
                    incoming += c2v[(ip, j)]
                v2c[(j, i)] = float(prior[j] + incoming)

        # Posterior and stopping checks.
        posterior_prev = posterior.copy()
        for j, checks_j in enumerate(graph.col_neighbors):
            posterior[j] = prior[j] + sum(c2v[(i, j)] for i in checks_j)

        hard = (posterior < 0.0).astype(np.int8)
        metrics = parity_syndrome_metrics(problem.parity_system, hard)
        max_delta = float(np.max(np.abs(posterior - posterior_prev)))

        if cfg.target_unsatisfied_rate is not None and metrics.unsatisfied_rate <= cfg.target_unsatisfied_rate:
            break
        if max_delta < cfg.stabilize_epsilon:
            break

    hard = (posterior < 0.0).astype(np.int8)
    confidence = np.abs(posterior)
    fixed_indices = np.where(confidence >= cfg.confidence_threshold)[0].astype(np.int64)
    residual_indices = np.where(confidence < cfg.confidence_threshold)[0].astype(np.int64)
    final_metrics = parity_syndrome_metrics(problem.parity_system, hard)
    reduced_system, profile = build_residual_system(
        parity_system=problem.parity_system,
        hard_bits=hard,
        fixed_indices=fixed_indices,
        residual_indices=residual_indices,
    )

    stats = BPStats(
        residual_bit_count=int(residual_indices.size),
        retained_check_count=profile.retained_check_count,
        average_residual_row_weight=profile.average_residual_row_weight,
        unsatisfied_check_count=final_metrics.unsatisfied_count,
        unsatisfied_check_rate=final_metrics.unsatisfied_rate,
    )
    result = BPResult(
        posterior_llr=posterior.astype(np.float64, copy=False),
        hard_bits=hard,
        fixed_indices=fixed_indices,
        residual_indices=residual_indices,
        reduced_system=reduced_system,
        stats=stats,
    )
    result.validate()
    return result

