"""Randomized MQC (RMQC): multiple shuffled MQC rounds then consolidation."""

from __future__ import annotations

from typing import Any

import numpy as np

from postprocess.mqc import energy_binary_array, mqc_reduce_samples


def rmqc(
    samples: list[np.ndarray],
    variable_ids: tuple[int, ...],
    bqm: Any,
    *,
    rounds: int = 5,
    pairing: str = "adjacent",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run deterministic MQC on shuffled copies, then MQC on round outputs.

    Parameters
    ----------
    samples : list of binary assignment arrays
    variable_ids : BQM variable order
    bqm : dimod.BinaryQuadraticModel
    rounds : number of shuffle rounds
    pairing : passed to mqc_reduce_samples
    rng : numpy Generator; default uses PCG64 with entropy if None
    """
    if not samples:
        raise ValueError("rmqc: empty samples")
    rng = rng or np.random.default_rng()
    round_out: list[np.ndarray] = []
    diag_rounds: list[dict[str, Any]] = []

    for r in range(int(rounds)):
        order = np.arange(len(samples))
        rng.shuffle(order)
        shuffled = [samples[int(i)].copy() for i in order]
        reduced, d = mqc_reduce_samples(shuffled, variable_ids, bqm, pairing=pairing)
        round_out.append(reduced)
        diag_rounds.append({"round": r, "mqc_diag": d})

    if len(round_out) == 1:
        final, d_final = round_out[0], {"layers": []}
    else:
        final, d_final = mqc_reduce_samples(round_out, variable_ids, bqm, pairing=pairing)

    return final, {
        "round_samples": round_out,
        "round_diagnostics": diag_rounds,
        "consolidate_diag": d_final,
        "final_energy": float(energy_binary_array(final, variable_ids, bqm)),
    }
