"""Lexicographic ranking: feasibility and constraints before energy."""

from __future__ import annotations

from postprocess.types import RankedCandidate, VerificationResult


def ranking_key(c: RankedCandidate) -> tuple:
    """Sort key: lower is better (all levels)."""
    return (
        0 if c.feasible else 1,
        int(c.num_original_violations),
        int(c.num_gadget_violations),
        float(c.logical_energy),
        float(c.chain_break_fraction if c.chain_break_fraction is not None else 1.0),
        -int(c.num_occurrences),
    )


def rank_candidates(candidates: list[RankedCandidate]) -> list[RankedCandidate]:
    return sorted(candidates, key=ranking_key)


def verification_to_ranked(
    *,
    candidate_id: str,
    stage: str,
    assignment: tuple[int, ...],
    variable_ids: tuple[int, ...],
    verification: VerificationResult,
    num_occurrences: int,
    chain_break_fraction: float | None,
    provenance: dict | None = None,
) -> RankedCandidate:
    return RankedCandidate(
        candidate_id=candidate_id,
        stage=stage,
        feasible=bool(verification.feasible),
        num_original_violations=int(verification.full_unsat_count),
        num_gadget_violations=int(verification.gadget_violation_count),
        logical_energy=float(verification.logical_energy or 0.0),
        chain_break_fraction=chain_break_fraction,
        num_occurrences=int(num_occurrences),
        verification=verification,
        assignment=assignment,
        variable_ids=variable_ids,
        provenance=provenance or {},
    )
