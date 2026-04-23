"""Run a small QPU pilot on a fixed representative bank."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from postprocess.pipeline import (
    legacy_evaluate_sampleset,
    postprocess_config_from_dict,
    run_postprocessing_pipeline,
)
from qubo.build import QUBOBuildConfig, QUBOModel, build_residual_qubo
from runner.postprocess_hooks import merge_postprocess_report


def run_qpu_pilot(config_path: str) -> list[dict[str, Any]]:
    """Execute QPU pilot run over selected representative instances."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    pilot = json.loads(Path(cfg["pilot_bank_json"]).read_text(encoding="utf-8"))
    bank_dir = Path(cfg["bank_dir"])
    out_csv = Path(cfg["output"]["csv_path"])
    out_json_dir = Path(cfg["output"]["json_dir"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    token = cfg.get("dwave", {}).get("token") or os.environ.get(cfg.get("dwave", {}).get("token_env", "DWAVE_API_TOKEN"))
    if not token:
        raise ValueError("D-Wave token not provided (config token or environment token_env)")

    try:
        import dimod  # type: ignore
        from dwave.system import DWaveSampler, EmbeddingComposite  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"QPU dependencies missing: {exc}") from exc

    solver_name = cfg.get("dwave", {}).get("solver_name")
    raw_sampler = DWaveSampler(token=token, solver=solver_name) if solver_name else DWaveSampler(token=token)
    sampler = EmbeddingComposite(raw_sampler)
    h_range, j_range = _get_solver_ranges(raw_sampler)
    solver_identity = str(getattr(getattr(raw_sampler, "solver", None), "identity", ""))

    qubo_cfg = QUBOBuildConfig(**cfg["qubo"])
    rows: list[dict[str, Any]] = []
    qpu_grid = _expand_qpu_setting_grid(cfg.get("qpu", {}))
    for instance in pilot["instances"]:
        bank_id = str(instance["bank_id"])
        bank_file = _find_bank_file(bank_dir, bank_id)
        bank = json.loads(bank_file.read_text(encoding="utf-8"))
        full_system, bp_result, x_true = _reconstruct(bank)
        built = build_residual_qubo(bp_result, qubo_cfg)
        bqm = _model_to_bqm(built.model, dimod)
        coeff_stats = _compute_bqm_coeff_stats(bqm)

        for qpu_setting in qpu_grid:
            sample_kwargs: dict[str, Any] = {
                "num_reads": int(qpu_setting["num_reads"]),
                "chain_strength": float(qpu_setting["chain_strength"]),
            }
            nsrt = int(qpu_setting.get("num_spin_reversal_transforms", 0))
            if nsrt > 0:
                sample_kwargs["num_spin_reversal_transforms"] = nsrt
            if "auto_scale" in qpu_setting:
                sample_kwargs["auto_scale"] = bool(qpu_setting["auto_scale"])
            sample_kwargs = _filter_supported_sampler_kwargs(raw_sampler, sample_kwargs)
            auto_scale = bool(sample_kwargs.get("auto_scale", True))
            coeff_out_of_range = _coefficients_out_of_range(
                coeff_stats=coeff_stats,
                h_range=h_range,
                j_range=j_range,
            )

            base_row = {
                "bank_id": bank_id,
                "instance_source_type": str(bank.get("instance_source_type", "unknown")),
                "chain_strength": float(qpu_setting["chain_strength"]),
                "num_reads": int(sample_kwargs["num_reads"]),
                "num_spin_reversal_transforms": int(sample_kwargs.get("num_spin_reversal_transforms", 0)),
                "auto_scale": auto_scale,
                "qpu_solver_identity": solver_identity,
                "qpu_solver_id": solver_identity,  # kept for backward-compatibility in existing reports
                "qpu_runtime_sec": None,
                "qpu_best_energy": None,
                "qpu_found_verified": False,
                "qpu_best_verified_energy": None,
                "qpu_best_verified_hamming": None,
                "qpu_accepted_rate_samples": None,
                "qpu_reduced_pass_rate_samples": None,
                "qpu_mean_full_unsat_rate_samples": None,
                "qpu_mean_chain_break_fraction": None,
                "qubo_N_total": int(built.model.variable_count),
                "qubo_Achain": _ancilla_count(built, "chain_ancilla"),
                "qubo_Axor": _ancilla_count(built, "product_ancilla"),
                "qubo_Aenc": _ancilla_count(built, "encoding_ancilla"),
                "r": int(bp_result.residual_indices.size),
                "m_prime": len(bp_result.reduced_system.reduced_rows) if bp_result.reduced_system else 0,
                "coeff_min_h_before_submit": coeff_stats["min_h"],
                "coeff_max_h_before_submit": coeff_stats["max_h"],
                "coeff_min_j_before_submit": coeff_stats["min_j"],
                "coeff_max_j_before_submit": coeff_stats["max_j"],
                "max_abs_h_before_submit": coeff_stats["max_abs_h"],
                "max_abs_j_before_submit": coeff_stats["max_abs_j"],
                "solver_h_range_min": h_range[0] if h_range else None,
                "solver_h_range_max": h_range[1] if h_range else None,
                "solver_j_range_min": j_range[0] if j_range else None,
                "solver_j_range_max": j_range[1] if j_range else None,
                "coeff_out_of_range_before_submit": bool(coeff_out_of_range),
                "submit_status": "ok",
                "submit_error_type": "",
                "submit_error_message": "",
            }

            if coeff_out_of_range and not auto_scale:
                base_row["submit_status"] = "submit_failed_out_of_range_precheck"
                base_row["submit_error_type"] = "CoefficientOutOfRangePrecheck"
                base_row["submit_error_message"] = "coefficients exceed solver h/j range with auto_scale=false"
                rows.append(base_row)
                _write_detail_file(
                    out_json_dir=out_json_dir,
                    bank_id=bank_id,
                    qpu_setting=qpu_setting,
                    sample_kwargs=sample_kwargs,
                    summary=base_row,
                    solver_identity=solver_identity,
                )
                continue

            t0 = time.perf_counter()
            try:
                sampleset = sampler.sample(bqm, **sample_kwargs)
                elapsed = time.perf_counter() - t0
                evaluated = _evaluate_samples(
                    sampleset=sampleset,
                    built=built,
                    bp_result=bp_result,
                    full_system=full_system,
                    x_true=x_true,
                    logical_bqm=bqm,
                    postprocess=cfg.get("postprocess"),
                )
                base_row.update(
                    {
                        "qpu_runtime_sec": float(elapsed),
                        "qpu_best_energy": float(evaluated["best_energy"]),
                        "qpu_found_verified": bool(evaluated["found_verified"]),
                        "qpu_best_verified_energy": (
                            float(evaluated["best_verified_energy"])
                            if evaluated["best_verified_energy"] is not None
                            else None
                        ),
                        "qpu_best_verified_hamming": (
                            int(evaluated["best_verified_hamming"])
                            if evaluated["best_verified_hamming"] is not None
                            else None
                        ),
                        "qpu_accepted_rate_samples": float(evaluated["accepted_rate"]),
                        "qpu_reduced_pass_rate_samples": float(evaluated["reduced_pass_rate"]),
                        "qpu_mean_full_unsat_rate_samples": float(evaluated["mean_unsat_rate"]),
                        "qpu_mean_chain_break_fraction": (
                            float(evaluated["mean_chain_break_fraction"])
                            if evaluated["mean_chain_break_fraction"] is not None
                            else None
                        ),
                    }
                )
                # Keep postprocess metrics additive in the main CSV row.
                for k, v in evaluated.items():
                    if k.startswith("post_") or k.endswith("_post"):
                        base_row[k] = v
            except Exception as exc:
                base_row["submit_status"] = _classify_submit_failure(exc)
                base_row["submit_error_type"] = type(exc).__name__
                base_row["submit_error_message"] = str(exc)

            rows.append(base_row)
            _write_detail_file(
                out_json_dir=out_json_dir,
                bank_id=bank_id,
                qpu_setting=qpu_setting,
                sample_kwargs=sample_kwargs,
                summary=base_row,
                solver_identity=solver_identity,
            )

    _write_csv(rows, out_csv)
    return rows


def _evaluate_samples(
    *,
    sampleset,
    built,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    x_true: np.ndarray,
    logical_bqm: Any,
    postprocess: dict[str, Any] | None = None,
) -> dict[str, Any]:
    legacy = legacy_evaluate_sampleset(
        sampleset,
        built=built,
        bp_result=bp_result,
        full_system=full_system,
        x_true=x_true,
    )
    sec = postprocess or {}
    if not bool(sec.get("enabled", False)):
        legacy = dict(legacy)
        legacy["post_enabled"] = False
        return legacy

    rep = run_postprocessing_pipeline(
        logical_bqm=logical_bqm,
        built=built,
        bp_result=bp_result,
        full_system=full_system,
        x_true=x_true,
        logical_sampleset=sampleset,
        config=postprocess_config_from_dict(sec.get("config") or {}),
        export_csv=sec.get("export_report_csv"),
        export_json=sec.get("export_report_json"),
    )
    return merge_postprocess_report(legacy, rep)


def _model_to_bqm(model: QUBOModel, dimod_module):
    bqm = dimod_module.BinaryQuadraticModel({}, {}, model.offset, dimod_module.BINARY)
    for i, c in model.linear.items():
        bqm.add_variable(int(i), float(c))
    for (i, j), c in model.quadratic.items():
        bqm.add_interaction(int(i), int(j), float(c))
    return bqm


def _compute_bqm_coeff_stats(bqm) -> dict[str, float | None]:
    linear_vals = [float(v) for v in bqm.linear.values()]
    quad_vals = [float(v) for v in bqm.quadratic.values()]
    min_h = min(linear_vals) if linear_vals else 0.0
    max_h = max(linear_vals) if linear_vals else 0.0
    min_j = min(quad_vals) if quad_vals else 0.0
    max_j = max(quad_vals) if quad_vals else 0.0
    return {
        "min_h": float(min_h),
        "max_h": float(max_h),
        "min_j": float(min_j),
        "max_j": float(max_j),
        "max_abs_h": float(max(abs(min_h), abs(max_h))),
        "max_abs_j": float(max(abs(min_j), abs(max_j))),
    }


def _get_solver_ranges(raw_sampler) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    props = getattr(raw_sampler, "properties", {}) or {}
    h_raw = props.get("h_range")
    j_raw = props.get("j_range")
    h_range = None
    j_range = None
    if isinstance(h_raw, (list, tuple)) and len(h_raw) == 2:
        h_range = (float(h_raw[0]), float(h_raw[1]))
    if isinstance(j_raw, (list, tuple)) and len(j_raw) == 2:
        j_range = (float(j_raw[0]), float(j_raw[1]))
    return h_range, j_range


def _coefficients_out_of_range(
    *,
    coeff_stats: dict[str, float | None],
    h_range: tuple[float, float] | None,
    j_range: tuple[float, float] | None,
) -> bool:
    h_bad = False
    j_bad = False
    if h_range is not None:
        h_bad = bool(coeff_stats["min_h"] < h_range[0] or coeff_stats["max_h"] > h_range[1])
    if j_range is not None:
        j_bad = bool(coeff_stats["min_j"] < j_range[0] or coeff_stats["max_j"] > j_range[1])
    return h_bad or j_bad


def _classify_submit_failure(exc: Exception) -> str:
    msg = str(exc).lower()
    if "out of h_range" in msg or "out of j_range" in msg:
        return "submit_failed_out_of_range"
    return "submit_failed_other"


def _write_detail_file(
    *,
    out_json_dir: Path,
    bank_id: str,
    qpu_setting: dict[str, Any],
    sample_kwargs: dict[str, Any],
    summary: dict[str, Any],
    solver_identity: str,
) -> None:
    detail_file = out_json_dir / (
        f"{bank_id}-cs{qpu_setting['chain_strength']}"
        f"-as{int(bool(qpu_setting.get('auto_scale', True)))}"
        f"-sr{int(qpu_setting.get('num_spin_reversal_transforms', 0))}.json"
    )
    detail_file.write_text(
        json.dumps(
            {
                "bank_id": bank_id,
                "chain_strength": float(qpu_setting["chain_strength"]),
                "sample_kwargs": sample_kwargs,
                "summary": summary,
                "solver_identity": solver_identity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _expand_qpu_setting_grid(qpu_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    chain_strengths = qpu_cfg.get("chain_strengths", [2.0])
    auto_values = qpu_cfg.get("auto_scale_values")
    if auto_values is None:
        auto_values = [qpu_cfg.get("auto_scale", True)]
    nsrt_values = qpu_cfg.get("num_spin_reversal_transforms_values")
    if nsrt_values is None:
        nsrt_values = [qpu_cfg.get("num_spin_reversal_transforms", 0)]
    num_reads = int(qpu_cfg.get("num_reads", 100))

    out: list[dict[str, Any]] = []
    for cs in chain_strengths:
        for auto in auto_values:
            for nsrt in nsrt_values:
                out.append(
                    {
                        "chain_strength": float(cs),
                        "auto_scale": bool(auto),
                        "num_spin_reversal_transforms": int(nsrt),
                        "num_reads": num_reads,
                    }
                )
    return out


def _filter_supported_sampler_kwargs(raw_sampler, sample_kwargs: dict[str, Any]) -> dict[str, Any]:
    supported = set(getattr(raw_sampler, "parameters", {}).keys())
    if not supported:
        return sample_kwargs
    always_keep = {"num_reads", "chain_strength"}
    out: dict[str, Any] = {}
    for k, v in sample_kwargs.items():
        if k in always_keep or k in supported:
            out[k] = v
    return out


def _find_bank_file(bank_dir: Path, bank_id: str) -> Path:
    matches = list(bank_dir.glob(f"**/{bank_id}.json"))
    if not matches:
        raise FileNotFoundError(f"bank file not found for bank_id={bank_id} under {bank_dir}")
    return matches[0]


def _reconstruct(bank: dict[str, Any]) -> tuple[SparseParitySystem, BPResult, np.ndarray]:
    full_rows = tuple(
        SparseParityRow(
            support=tuple(int(x) for x in row["support"]),
            rhs=int(row["rhs"]),
            probe_id=row.get("probe_id"),
        )
        for row in bank["full_system"]["rows"]
    )
    full_system = SparseParitySystem.from_rows(
        rows=full_rows,
        bit_count=int(bank["full_system"]["bit_count"]),
        estimated_bsc_error=float(bank["full_system"]["estimated_bsc_error"]),
    )
    residual_rows = tuple(
        SparseParityRow(
            support=tuple(int(x) for x in row["support"]),
            rhs=int(row["rhs"]),
            probe_id=row.get("probe_id"),
        )
        for row in bank["residual"]["rows"]
    )
    residual = ResidualSystem(
        reduced_rows=residual_rows,
        residual_index_map=np.array(bank["residual"]["residual_index_map"], dtype=np.int64),
        unary_fixes={int(k): int(v) for k, v in bank["residual"]["unary_fixes"].items()},
        dropped_row_count=int(bank["residual"]["dropped_row_count"]),
    )
    bp = BPResult(
        posterior_llr=np.array(bank["bp"]["posterior_llr"], dtype=np.float64),
        hard_bits=np.array(bank["bp"]["hard_bits"], dtype=np.int8),
        fixed_indices=np.array(bank["bp"]["fixed_indices"], dtype=np.int64),
        residual_indices=np.array(bank["bp"]["residual_indices"], dtype=np.int64),
        reduced_system=residual,
        stats=BPStats(
            residual_bit_count=int(len(bank["bp"]["residual_indices"])),
            retained_check_count=len(residual_rows),
            average_residual_row_weight=(
                float(np.mean([len(r.support) for r in residual_rows])) if residual_rows else 0.0
            ),
            unsatisfied_check_count=0,
            unsatisfied_check_rate=float(bank["bp"]["bp_unsat_rate"]),
        ),
    )
    x_true = np.array(bank["synthetic"]["x_true"], dtype=np.int8)
    return full_system, bp, x_true


def _ancilla_count(built, kind: str) -> int:
    return sum(1 for d in built.instance.variable_map if d.kind == kind)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run QPU pilot on selected instances")
    parser.add_argument("--config", required=True, help="Path to qpu pilot config JSON")
    args = parser.parse_args()
    run_qpu_pilot(args.config)


if __name__ == "__main__":
    _main()

