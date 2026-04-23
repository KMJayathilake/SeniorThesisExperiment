from __future__ import annotations

from runner.run_qpu_pilot import (
    _classify_submit_failure,
    _coefficients_out_of_range,
    _expand_qpu_setting_grid,
    _filter_supported_sampler_kwargs,
)


def test_expand_qpu_setting_grid() -> None:
    grid = _expand_qpu_setting_grid(
        {
            "chain_strengths": [2, 4],
            "auto_scale_values": [True, False],
            "num_spin_reversal_transforms_values": [0, 4],
            "num_reads": 50,
        }
    )
    assert len(grid) == 8
    assert grid[0]["num_reads"] == 50


class _DummySampler:
    parameters = {"num_reads": [], "chain_strength": [], "auto_scale": []}


def test_filter_supported_sampler_kwargs() -> None:
    kwargs = {
        "num_reads": 100,
        "chain_strength": 2.0,
        "auto_scale": True,
        "num_spin_reversal_transforms": 4,
    }
    out = _filter_supported_sampler_kwargs(_DummySampler(), kwargs)
    assert "num_spin_reversal_transforms" not in out
    assert out["auto_scale"] is True


def test_coefficients_out_of_range() -> None:
    assert _coefficients_out_of_range(
        coeff_stats={"min_h": -5.0, "max_h": 1.0, "min_j": -0.5, "max_j": 0.5},
        h_range=(-4.0, 4.0),
        j_range=(-1.0, 1.0),
    )
    assert not _coefficients_out_of_range(
        coeff_stats={"min_h": -2.0, "max_h": 1.0, "min_j": -0.5, "max_j": 0.5},
        h_range=(-4.0, 4.0),
        j_range=(-1.0, 1.0),
    )


def test_classify_submit_failure() -> None:
    assert _classify_submit_failure(RuntimeError("Linear coefficients out of h_range")) == "submit_failed_out_of_range"
    assert _classify_submit_failure(RuntimeError("other failure")) == "submit_failed_other"

