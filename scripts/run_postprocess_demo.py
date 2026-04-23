#!/usr/bin/env python3
"""Minimal demo: build tiny residual QUBO, sample with ExactSolver, run postprocess pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dimod  # noqa: E402
import numpy as np  # noqa: E402

from anneal.solve import SolveConfig, solve_qubo  # noqa: E402
from pipeline.constants import BIT_COUNT  # noqa: E402
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem  # noqa: E402
from postprocess.pipeline import postprocess_config_from_dict, run_postprocessing_pipeline  # noqa: E402
from qubo.build import QUBOBuildConfig, build_residual_qubo  # noqa: E402
from runner.run_qpu_pilot import _model_to_bqm  # noqa: E402


def main() -> None:
    reduced = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([0, 1], dtype=np.int64),
        unary_fixes={0: 1},
        dropped_row_count=0,
    )
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in {0, 1}], dtype=np.int64)
    residual = np.array([0, 1], dtype=np.int64)
    bp = BPResult(
        posterior_llr=np.zeros(BIT_COUNT, dtype=np.float64),
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced,
        stats=BPStats(
            residual_bit_count=2,
            retained_check_count=1,
            average_residual_row_weight=2.0,
            unsatisfied_check_count=0,
            unsatisfied_check_rate=0.0,
        ),
    )
    full_system = SparseParitySystem.from_rows(
        rows=(SparseParityRow(support=(0, 1), rhs=1),),
        estimated_bsc_error=0.0,
    )
    built = build_residual_qubo(bp, QUBOBuildConfig(bias_gamma=0.0))
    sol = solve_qubo(built.model, SolveConfig(method="exhaustive"))
    bqm = _model_to_bqm(built.model, dimod)
    rng = np.random.default_rng(0)
    rows = [sol.assignment, rng.integers(0, 2, size=built.model.variable_count, dtype=np.int8)]
    ss = dimod.SampleSet.from_samples(
        (np.asarray(rows, dtype=np.int8), list(range(built.model.variable_count))),
        dimod.BINARY,
        energy=[float(bqm.energy(dict(enumerate(map(int, r))))) for r in rows],
        sort_labels=False,
    )
    rep = run_postprocessing_pipeline(
        logical_bqm=bqm,
        built=built,
        bp_result=bp,
        full_system=full_system,
        x_true=None,
        logical_sampleset=ss,
        config=postprocess_config_from_dict({"enable_rmqc": False, "mqc_top_k_unique": 16}),
    )
    print(json.dumps({"winner_feasible": rep.winner.feasible if rep.winner else None, "timings": [t.__dict__ for t in rep.timings]}, indent=2))


if __name__ == "__main__":
    main()
