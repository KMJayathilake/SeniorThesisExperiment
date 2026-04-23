"""Chain-break repair and unembedding for embedded QPU sample sets."""

from __future__ import annotations

from typing import Any

import numpy as np

from postprocess.types import ChainRepairMode, LogicalSample, RawEmbeddingResult


def sampleset_to_logical_samples(
    sampleset: Any,
    *,
    origin: str = "qpu",
) -> tuple[list[LogicalSample], RawEmbeddingResult]:
    """Convert a dimod SampleSet in **logical** variable space to LogicalSample list.

    Use when samples are already unembedded (e.g. EmbeddingComposite output).
    """
    if sampleset is None or len(sampleset) == 0:
        return [], RawEmbeddingResult(has_embedded_samples=False, num_raw_samples=0, note="empty_sampleset")

    variables = tuple(int(v) for v in sampleset.variables)
    out: list[LogicalSample] = []
    records = sampleset.record
    has_cbf = "chain_break_fraction" in records.dtype.names
    for rec in records:
        sample = tuple(int(x) for x in rec.sample)
        cbf = float(rec.chain_break_fraction) if has_cbf else None
        out.append(
            LogicalSample(
                assignment=sample,
                variable_ids=variables,
                energy=float(rec.energy),
                num_occurrences=int(rec.num_occurrences),
                chain_break_fraction=cbf,
                origin=origin,
            )
        )
    return out, RawEmbeddingResult(
        has_embedded_samples=False,
        num_raw_samples=int(sum(int(rec.num_occurrences) for rec in records)),
        note="logical_sampleset",
    )


def unembed_and_repair(
    embedded_sampleset: Any,
    *,
    logical_bqm: Any,
    embedding: dict[Any, frozenset] | dict[int, frozenset],
    mode: ChainRepairMode,
) -> tuple[Any, RawEmbeddingResult]:
    """Unembed embedded samples to logical space with chain-break resolution.

    Parameters
    ----------
    embedded_sampleset:
        dimod SampleSet over **target** (hardware) variables.
    logical_bqm:
        Source dimod.BinaryQuadraticModel.
    embedding:
        dwave.embedding-style map: source_var -> frozenset of target qubits.
    mode:
        MINIMIZE_ENERGY (default for production), MAJORITY_VOTE, or NONE (invalid here).

    Returns
    -------
    logical_sampleset, raw_meta
    """
    import dwave.embedding as emb

    n_raw = len(embedded_sampleset) if embedded_sampleset is not None else 0
    if mode == ChainRepairMode.MAJORITY_VOTE:
        logical = emb.unembed_sampleset(
            embedded_sampleset,
            embedding,
            source_bqm=logical_bqm,
            chain_break_method=emb.majority_vote,
            chain_break_fraction=True,
        )
    elif mode == ChainRepairMode.MINIMIZE_ENERGY:
        cbm = emb.MinimizeEnergy(logical_bqm, embedding)
        logical = emb.unembed_sampleset(
            embedded_sampleset,
            embedding,
            source_bqm=logical_bqm,
            chain_break_method=cbm,
            chain_break_fraction=True,
        )
    else:
        raise ValueError(f"unembed_and_repair requires MAJORITY_VOTE or MINIMIZE_ENERGY, got {mode}")

    return logical, RawEmbeddingResult(has_embedded_samples=True, num_raw_samples=n_raw, note="unembedded")


def logical_samples_to_sampleset(logical_samples: list[LogicalSample], dimod: Any) -> Any:
    """Build a dimod SampleSet from LogicalSample list (must share variable_ids)."""
    if not logical_samples:
        return dimod.SampleSet.from_samples((np.zeros((0, 0), dtype=np.int8), []), dimod.BINARY, np.asarray([]))

    variables = logical_samples[0].variable_ids
    samples = []
    energies = []
    occ = []
    cbf_list = []
    has_cbf = all(s.chain_break_fraction is not None for s in logical_samples)
    for s in logical_samples:
        if s.variable_ids != variables:
            raise ValueError("all LogicalSample must share the same variable_ids order")
        samples.append(list(s.assignment))
        energies.append(s.energy)
        occ.append(s.num_occurrences)
        cbf_list.append(s.chain_break_fraction if s.chain_break_fraction is not None else 0.0)
    samples_arr = np.asarray(samples, dtype=np.int8)
    energy_arr = np.asarray(energies, dtype=float)
    occ_arr = np.asarray(occ, dtype=int)
    if has_cbf:
        return dimod.SampleSet.from_samples(
            (samples_arr, list(variables)),
            dimod.BINARY,
            energy_arr,
            num_occurrences=occ_arr,
            sort_labels=False,
            chain_break_fraction=np.asarray(cbf_list, dtype=float),
        )
    return dimod.SampleSet.from_samples(
        (samples_arr, list(variables)),
        dimod.BINARY,
        energy_arr,
        num_occurrences=occ_arr,
        sort_labels=False,
    )
