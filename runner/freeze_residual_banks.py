"""Freeze calibrated BP regimes into residual bank artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from bp.decoder import BPConfig, decode_bp
from oracle.synthetic import generate_synthetic_thesis_instance
from pipeline.contracts import ProblemMetadata
from qubo.build import QUBOBuildConfig, build_residual_qubo


def freeze_residual_banks(config_path: str) -> list[dict[str, Any]]:
    """Generate frozen residual bank files and a summary CSV."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output"]["bank_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(cfg["output"]["summary_csv"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    survivors: list[dict[str, Any]] = []
    qubo_probe_raw = cfg.get("qubo_probe")
    if qubo_probe_raw is None:
        qubo_probe_raw = cfg.get("baseline_qubo")
    if qubo_probe_raw is None:
        raise ValueError("freeze config must include either 'qubo_probe' or 'baseline_qubo'")
    qubo_probe_cfg = QUBOBuildConfig(**qubo_probe_raw)
    freeze_filter = cfg.get("freeze_filter", {})
    oracle_gate = cfg.get("oracle_gate", {})
    keep_top_k = freeze_filter.get("keep_top_k")

    for regime in cfg["regimes"]:
        regime_id = str(regime["id"])
        for seed in cfg["seeds"]:
            seed = int(seed)
            synth = generate_synthetic_thesis_instance(
                row_count=int(regime["n_rows"]),
                min_weight=int(regime["row_weight_min"]),
                max_weight=int(regime["row_weight_max"]),
                bsc_error=float(regime["noise_e"]),
                coeff_method=str(regime.get("coeff_method", "exact_pmf")),
                metadata=ProblemMetadata(
                    probe_family=str(regime.get("generator_family", "sparse_affine_gf2")),
                    generator_version=str(regime.get("generator_version", "freeze-v1")),
                    seed=seed,
                    tags={"regime_id": regime_id},
                ),
                rng=np.random.default_rng(seed),
            )
            problem = synth.problem
            bp = decode_bp(
                problem,
                BPConfig(
                    max_iterations=int(regime["bp_max_iters"]),
                    damping_alpha=float(regime["bp_alpha"]),
                    confidence_threshold=float(regime["bp_tau"]),
                    stabilize_epsilon=float(regime.get("stop_epsilon", 1e-4)),
                    target_unsatisfied_rate=(
                        float(regime["target_unsat_rate"])
                        if regime.get("target_unsat_rate") is not None
                        else None
                    ),
                ),
            )
            if bp.reduced_system is None:
                raise ValueError("BP reduced system missing while freezing banks")
            residual = bp.reduced_system
            residual_weights = [len(r.support) for r in residual.reduced_rows]
            avg_residual_weight = float(np.mean(residual_weights)) if residual_weights else 0.0
            weight3plus_count = int(sum(1 for w in residual_weights if w >= 3))

            pre_reason = _prebuild_filter_reason(
                freeze_filter=freeze_filter,
                r=int(bp.residual_indices.size),
                m_prime=len(residual.reduced_rows),
                avg_residual_weight=avg_residual_weight,
                weight3plus_count=weight3plus_count,
            )
            if pre_reason is not None:
                rejected_rows.append(
                    _rejected_row(
                        regime=regime,
                        regime_id=regime_id,
                        seed=seed,
                        bp=bp,
                        m_prime=len(residual.reduced_rows),
                        avg_residual_weight=avg_residual_weight,
                        stage="prebuild",
                        reason=pre_reason,
                    )
                )
                continue

            built = build_residual_qubo(bp, qubo_probe_cfg)
            anc = _ancilla_counts(built)
            anc_total = int(anc["chain_ancilla"] + anc["product_ancilla"] + anc["encoding_ancilla"])
            qubo_n_total = int(built.model.variable_count)
            post_reason = _postbuild_filter_reason(
                oracle_gate=oracle_gate,
                qubo_n_total=qubo_n_total,
                ancilla_total=anc_total,
            )
            if post_reason is not None:
                rejected_rows.append(
                    _rejected_row(
                        regime=regime,
                        regime_id=regime_id,
                        seed=seed,
                        bp=bp,
                        m_prime=len(residual.reduced_rows),
                        avg_residual_weight=avg_residual_weight,
                        stage="postbuild",
                        reason=post_reason,
                        anc=anc,
                        qubo_n_total=qubo_n_total,
                    )
                )
                continue

            bank_payload = {
                "bank_id": f"{regime_id}-seed{seed}",
                "regime_id": regime_id,
                "seed": seed,
                "regime": regime,
                "full_system": {
                    "bit_count": problem.parity_system.bit_count,
                    "estimated_bsc_error": problem.parity_system.estimated_bsc_error,
                    "rows": [
                        {"support": list(row.support), "rhs": int(row.rhs), "probe_id": row.probe_id}
                        for row in problem.parity_system.rows
                    ],
                },
                "synthetic": {
                    "x_true": synth.x_true.tolist(),
                },
                "bp": {
                    "posterior_llr": bp.posterior_llr.tolist(),
                    "hard_bits": bp.hard_bits.tolist(),
                    "fixed_indices": bp.fixed_indices.tolist(),
                    "residual_indices": bp.residual_indices.tolist(),
                    "bp_unsat_rate": float(bp.stats.unsatisfied_check_rate),
                    "bp_fraction_fixed": float(bp.fixed_indices.size / len(bp.hard_bits)),
                    "bp_fraction_residual": float(bp.residual_indices.size / len(bp.hard_bits)),
                },
                "residual": {
                    "residual_index_map": residual.residual_index_map.tolist(),
                    "unary_fixes": {str(k): int(v) for k, v in residual.unary_fixes.items()},
                    "dropped_row_count": int(residual.dropped_row_count),
                    "rows": [
                        {"support": list(row.support), "rhs": int(row.rhs), "probe_id": row.probe_id}
                        for row in residual.reduced_rows
                    ],
                    "m_prime": len(residual.reduced_rows),
                    "avg_residual_weight": float(np.mean(residual_weights)) if residual_weights else 0.0,
                },
                "qubo_estimate": {
                    "Achain": anc["chain_ancilla"],
                    "Axor": anc["product_ancilla"],
                    "Aenc": anc["encoding_ancilla"],
                    "N_total": qubo_n_total,
                },
            }
            survivors.append(
                {
                    "bank_payload": bank_payload,
                    "summary_row": _summary_row(bank_payload, regime_id, regime, seed),
                    "ranking": (
                        qubo_n_total,
                        anc_total,
                        avg_residual_weight,
                        len(residual.reduced_rows),
                        int(bp.residual_indices.size),
                    ),
                }
            )

    survivors.sort(key=lambda s: s["ranking"])
    if keep_top_k is not None:
        kept = survivors[: int(keep_top_k)]
        for dropped in survivors[int(keep_top_k) :]:
            payload = dropped["bank_payload"]
            rejected_rows.append(
                {
                    "bank_id": payload["bank_id"],
                    "regime_id": payload["regime_id"],
                    "seed": int(payload["seed"]),
                    "noise_e": float(payload["regime"]["noise_e"]),
                    "bp_tau": float(payload["regime"]["bp_tau"]),
                    "bp_alpha": float(payload["regime"]["bp_alpha"]),
                    "bp_max_iters": int(payload["regime"]["bp_max_iters"]),
                    "n_rows": int(payload["regime"]["n_rows"]),
                    "r": int(len(payload["residual"]["residual_index_map"])),
                    "m_prime": int(payload["residual"]["m_prime"]),
                    "avg_residual_weight": float(payload["residual"]["avg_residual_weight"]),
                    "qubo_Achain": int(payload["qubo_estimate"]["Achain"]),
                    "qubo_Axor": int(payload["qubo_estimate"]["Axor"]),
                    "qubo_Aenc": int(payload["qubo_estimate"]["Aenc"]),
                    "qubo_N_total": int(payload["qubo_estimate"]["N_total"]),
                    "filter_stage": "selection",
                    "reject_reason": f"dropped_by_keep_top_k:{keep_top_k}",
                }
            )
    else:
        kept = survivors

    for item in kept:
        payload = item["bank_payload"]
        regime_dir = out_dir / str(payload["regime_id"])
        regime_dir.mkdir(parents=True, exist_ok=True)
        bank_file = regime_dir / f"{payload['regime_id']}-seed{payload['seed']}.json"
        bank_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows.append(item["summary_row"])

    _write_csv(rows, summary_path)
    rejected_path = Path(
        cfg["output"].get("rejected_csv", str(summary_path).replace(".csv", "_rejected.csv"))
    )
    _write_csv(rejected_rows, rejected_path)
    return rows


def _ancilla_counts(built_qubo) -> dict[str, int]:
    counts = {"chain_ancilla": 0, "product_ancilla": 0, "encoding_ancilla": 0}
    for descriptor in built_qubo.instance.variable_map:
        if descriptor.kind in counts:
            counts[descriptor.kind] += 1
    return counts


def _summary_row(bank_payload: dict[str, Any], regime_id: str, regime: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "bank_id": bank_payload["bank_id"],
        "regime_id": regime_id,
        "seed": seed,
        "noise_e": float(regime["noise_e"]),
        "bp_tau": float(regime["bp_tau"]),
        "bp_alpha": float(regime["bp_alpha"]),
        "bp_max_iters": int(regime["bp_max_iters"]),
        "n_rows": int(regime["n_rows"]),
        "bp_fraction_fixed": float(bank_payload["bp"]["bp_fraction_fixed"]),
        "r": len(bank_payload["residual"]["residual_index_map"]),
        "m_prime": int(bank_payload["residual"]["m_prime"]),
        "avg_residual_weight": float(bank_payload["residual"]["avg_residual_weight"]),
        "bp_unsat_rate": float(bank_payload["bp"]["bp_unsat_rate"]),
        "qubo_Achain": int(bank_payload["qubo_estimate"]["Achain"]),
        "qubo_Axor": int(bank_payload["qubo_estimate"]["Axor"]),
        "qubo_Aenc": int(bank_payload["qubo_estimate"]["Aenc"]),
        "qubo_N_total": int(bank_payload["qubo_estimate"]["N_total"]),
    }


def _rejected_row(
    *,
    regime: dict[str, Any],
    regime_id: str,
    seed: int,
    bp,
    m_prime: int,
    avg_residual_weight: float,
    stage: str,
    reason: str,
    anc: dict[str, int] | None = None,
    qubo_n_total: int | None = None,
) -> dict[str, Any]:
    anc = anc or {"chain_ancilla": 0, "product_ancilla": 0, "encoding_ancilla": 0}
    return {
        "bank_id": f"{regime_id}-seed{seed}",
        "regime_id": regime_id,
        "seed": seed,
        "noise_e": float(regime["noise_e"]),
        "bp_tau": float(regime["bp_tau"]),
        "bp_alpha": float(regime["bp_alpha"]),
        "bp_max_iters": int(regime["bp_max_iters"]),
        "n_rows": int(regime["n_rows"]),
        "r": int(bp.residual_indices.size),
        "m_prime": int(m_prime),
        "avg_residual_weight": float(avg_residual_weight),
        "qubo_Achain": int(anc["chain_ancilla"]),
        "qubo_Axor": int(anc["product_ancilla"]),
        "qubo_Aenc": int(anc["encoding_ancilla"]),
        "qubo_N_total": int(qubo_n_total) if qubo_n_total is not None else 0,
        "filter_stage": stage,
        "reject_reason": reason,
    }


def _prebuild_filter_reason(
    *,
    freeze_filter: dict[str, Any],
    r: int,
    m_prime: int,
    avg_residual_weight: float,
    weight3plus_count: int,
) -> str | None:
    max_r = freeze_filter.get("max_r")
    max_m_prime = freeze_filter.get("max_m_prime")
    max_avg_weight = freeze_filter.get("max_avg_residual_weight")
    max_weight3plus_rows = freeze_filter.get("max_weight3plus_rows")
    if max_r is not None and r > int(max_r):
        return f"r_gt_max:{r}>{int(max_r)}"
    if max_m_prime is not None and m_prime > int(max_m_prime):
        return f"m_prime_gt_max:{m_prime}>{int(max_m_prime)}"
    if max_avg_weight is not None and avg_residual_weight > float(max_avg_weight):
        return f"avg_residual_weight_gt_max:{avg_residual_weight:.4f}>{float(max_avg_weight):.4f}"
    if max_weight3plus_rows is not None and weight3plus_count > int(max_weight3plus_rows):
        return f"weight3plus_rows_gt_max:{weight3plus_count}>{int(max_weight3plus_rows)}"
    return None


def _postbuild_filter_reason(
    *,
    oracle_gate: dict[str, Any],
    qubo_n_total: int,
    ancilla_total: int,
) -> str | None:
    max_n = oracle_gate.get("max_qubo_n_total")
    max_ancilla = oracle_gate.get("max_ancilla_total")
    if max_n is not None and qubo_n_total > int(max_n):
        return f"qubo_n_total_gt_max:{qubo_n_total}>{int(max_n)}"
    if max_ancilla is not None and ancilla_total > int(max_ancilla):
        return f"ancilla_total_gt_max:{ancilla_total}>{int(max_ancilla)}"
    return None


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Freeze calibrated BP residual banks")
    parser.add_argument("--config", required=True, help="Path to freeze config JSON")
    args = parser.parse_args()
    freeze_residual_banks(args.config)


if __name__ == "__main__":
    _main()

