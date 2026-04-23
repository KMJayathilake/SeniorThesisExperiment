"""Typed contracts for QPU postprocessing (no D-Wave runtime logic here)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class ChainRepairMode(str, Enum):
    """How to resolve chain breaks when unembedding."""

    NONE = "none"  # logical samples only; no embedded unembed step
    MAJORITY_VOTE = "majority_vote"
    MINIMIZE_ENERGY = "minimize_energy"


@dataclass(frozen=True)
class LogicalSample:
    """One logical (source-space) binary assignment with metadata."""

    assignment: tuple[int, ...]  # per-variable order in `variable_ids`
    variable_ids: tuple[int, ...]
    energy: float
    num_occurrences: int
    chain_break_fraction: float | None = None
    origin: str = "qpu"
    parent_ids: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[int, int]:
        return {v: int(self.assignment[i]) for i, v in enumerate(self.variable_ids)}


@dataclass(frozen=True)
class RawEmbeddingResult:
    """Optional record of raw embedded QPU output before unembed (for diagnostics)."""

    has_embedded_samples: bool
    num_raw_samples: int
    note: str = ""


@dataclass(frozen=True)
class PostprocessConfig:
    """Pipeline hyperparameters."""

    chain_repair: ChainRepairMode = ChainRepairMode.NONE
    deduplicate_before_mqc: bool = True
    mqc_top_k_unique: int = 256
    mqc_pairing: str = "adjacent"  # adjacent | first_last (deterministic)
    enable_steepest_descent: bool = True
    enable_mqc: bool = True
    enable_rmqc: bool = False
    rmqc_rounds: int = 5
    rmqc_seed: int | None = 42
    require_encoding_validity: bool = True
    # Gadget / full parity optional stricter checks (diagnostics; ranking uses counts)
    check_full_parity: bool = False


@dataclass(frozen=True)
class VerificationResult:
    """Structured outcome after thesis-aligned verification."""

    feasible: bool
    accepted_thesis: bool  # same as verify_qubo_solution.accepted when using that path
    reduced_ok: bool
    unary_ok: bool
    encoding_ok: bool
    full_unsat_count: int
    full_unsat_rate: float
    gadget_violation_count: int
    reason: str
    logical_energy: float | None = None
    hamming_to_x_true: int | None = None


@dataclass(frozen=True)
class RankedCandidate:
    """One candidate after verification, ready for lexicographic ordering."""

    candidate_id: str
    stage: str
    feasible: bool
    num_original_violations: int
    num_gadget_violations: int
    logical_energy: float
    chain_break_fraction: float | None
    num_occurrences: int
    verification: VerificationResult
    assignment: tuple[int, ...]
    variable_ids: tuple[int, ...]
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class StageTiming:
    """Milliseconds spent in one stage."""

    stage: str
    duration_ms: float


@dataclass
class PostprocessReport:
    """End-to-end postprocessing output."""

    raw_sample_count: int
    after_chain_repair_count: int
    after_dedup_count: int
    after_steepest_count: int
    after_mqc_count: int
    after_rmqc_count: int
    winner: RankedCandidate | None
    ranked: list[RankedCandidate]
    timings: list[StageTiming]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    legacy_eval: dict[str, Any] | None = None  # rates compatible with runner CSV
