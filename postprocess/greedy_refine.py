"""Steepest descent refinement on logical BQM samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SteepestDescentRow:
    """Per-sample refinement summary."""

    input_energy: float
    output_energy: float
    delta_energy: float
    changed: bool


def refine_with_steepest_descent(
    bqm: Any,
    logical_sampleset: Any,
    *,
    num_reads: int | None = None,
) -> tuple[Any, list[SteepestDescentRow]]:
    """Run dwave SteepestDescentSolver from QPU samples as initial states.

    Parameters
    ----------
    bqm : dimod.BinaryQuadraticModel
    logical_sampleset : dimod.SampleSet
    num_reads : optional, passed through if the solver supports it

    Returns
    -------
    refined_sampleset, per_record_summary
    """
    try:
        from dwave.samplers import SteepestDescentSolver
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("dwave.samplers.SteepestDescentSolver not available") from exc

    if logical_sampleset is None or len(logical_sampleset) == 0:
        return logical_sampleset, []

    solver = SteepestDescentSolver()
    kwargs: dict[str, Any] = {"initial_states": logical_sampleset}
    if num_reads is not None:
        kwargs["num_reads"] = int(num_reads)

    try:
        out = solver.sample(bqm, **kwargs)
    except TypeError:
        # Older API may not take num_reads with initial_states
        out = solver.sample(bqm, initial_states=logical_sampleset)

    rows: list[SteepestDescentRow] = []
    in_recs = logical_sampleset.record
    out_recs = out.record
    if len(in_recs) != len(out_recs):
        # Fallback: match by length only for summary (should not happen)
        for ir, or_ in zip(in_recs, out_recs):
            ein = float(ir.energy)
            eout = float(or_.energy)
            rows.append(
                SteepestDescentRow(
                    input_energy=ein,
                    output_energy=eout,
                    delta_energy=eout - ein,
                    changed=tuple(ir.sample) != tuple(or_.sample),
                )
            )
        return out, rows

    for ir, or_ in zip(in_recs, out_recs):
        ein = float(ir.energy)
        eout = float(or_.energy)
        rows.append(
            SteepestDescentRow(
                input_energy=ein,
                output_energy=eout,
                delta_energy=eout - ein,
                changed=tuple(ir.sample) != tuple(or_.sample),
            )
        )
    return out, rows
