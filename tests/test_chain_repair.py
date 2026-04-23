from __future__ import annotations


def test_sampleset_to_logical_samples_roundtrip() -> None:
    import dimod

    from postprocess.chain_repair import logical_samples_to_sampleset, sampleset_to_logical_samples
    from postprocess.types import LogicalSample

    bqm = dimod.BinaryQuadraticModel.from_ising({0: 0.1, 1: -0.2}, {(0, 1): 0.3}).change_vartype(dimod.BINARY)
    ss = dimod.ExactSolver().sample(bqm)
    logical, raw = sampleset_to_logical_samples(ss)
    assert raw.has_embedded_samples is False
    assert len(logical) == len(ss)
    back = logical_samples_to_sampleset(logical, dimod)
    assert len(back) == len(ss)


def test_logical_samples_to_sampleset_empty() -> None:
    import dimod

    from postprocess.chain_repair import logical_samples_to_sampleset

    empty = logical_samples_to_sampleset([], dimod)
    assert len(empty) == 0
