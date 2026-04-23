from __future__ import annotations

import numpy as np

import dimod
from anneal.solve import SolveConfig, solve_qubo
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from postprocess.pipeline import run_postprocessing_pipeline
from postprocess.types import PostprocessConfig
from qubo.build import QUBOBuildConfig, build_residual_qubo
from runner.run_qpu_pilot import _model_to_bqm


def _tiny_bp_and_built():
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
    return bp, full_system, built


def test_pipeline_finds_winner_on_exact_sampleset() -> None:
    bp, full_system, built = _tiny_bp_and_built()
    sol = solve_qubo(built.model, SolveConfig(method="exhaustive"))
    bqm = _model_to_bqm(built.model, dimod)
    # duplicate good sample + one random
    rng = np.random.default_rng(0)
    bad = rng.integers(0, 2, size=built.model.variable_count, dtype=np.int8)
    samples = np.vstack([sol.assignment, bad, sol.assignment])
    ss = dimod.SampleSet.from_samples(
        (samples, list(range(built.model.variable_count))),
        dimod.BINARY,
        energy=[bqm.energy(dict(enumerate(map(int, row)))) for row in samples],
        num_occurrences=[1, 1, 2],
        sort_labels=False,
    )
    rep = run_postprocessing_pipeline(
        logical_bqm=bqm,
        built=built,
        bp_result=bp,
        full_system=full_system,
        x_true=None,
        logical_sampleset=ss,
        config=PostprocessConfig(
            enable_rmqc=False,
            mqc_top_k_unique=8,
            deduplicate_before_mqc=True,
        ),
    )
    assert rep.winner is not None
    assert rep.legacy_eval is not None
    assert rep.winner.feasible
