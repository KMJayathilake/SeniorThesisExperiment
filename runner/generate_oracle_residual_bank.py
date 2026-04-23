"""Generate dedicated ultra-tiny oracle residual banks for Tier A1 overlap."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow
from qubo.build import QUBOBuildConfig, build_residual_qubo


def generate_oracle_residual_bank(config_path: str) -> list[dict[str, Any]]:
    """Generate residual-first oracle bank artifacts compatible with frozen sweeps."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output"]["bank_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = Path(cfg["output"]["summary_csv"])
    rejected_csv = Path(cfg["output"]["rejected_csv"])
    summary_json = Path(cfg["output"]["summary_json"])
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    rejected_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    qubo_probe = QUBOBuildConfig(**cfg["qubo_probe"])
    freeze_filter = cfg.get("freeze_filter", {})
    oracle_gate = cfg.get("oracle_gate", {})
    selection_cfg = cfg.get("selection", {})
    keep_top_k = int(selection_cfg.get("keep_top_k", 0))
    base_seed = int(cfg.get("base_seed", 12345))
    rng = np.random.default_rng(base_seed)
    llr_magnitude = float(cfg.get("llr_magnitude", 2.0))

    survivors: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    funnel = {
        "candidates_generated": 0,
        "rejected_prebuild": 0,
        "rejected_postbuild": 0,
        "rejected_selection": 0,
        "kept": 0,
    }

    for family in cfg["families"]:
        family_id = str(family["id"])
        family_count = int(family["candidate_count"])
        for idx in range(family_count):
            funnel["candidates_generated"] += 1
            candidate_seed = int(rng.integers(0, 2**31 - 1))
            cand_rng = np.random.default_rng(candidate_seed)
            candidate = _sample_candidate(family=family, rng=cand_rng, llr_magnitude=llr_magnitude)
            pre_reason = _prebuild_filter_reason(
                freeze_filter=freeze_filter,
                r=candidate["r"],
                m_prime=candidate["m_prime"],
                avg_residual_weight=candidate["avg_residual_weight"],
                weight3plus_count=candidate["weight3plus_count"],
            )
            if pre_reason is not None:
                funnel["rejected_prebuild"] += 1
                rejected_rows.append(_candidate_reject_row(candidate, family_id, "prebuild", pre_reason))
                continue

            bp = _build_bp_result(candidate)
            built = build_residual_qubo(bp, qubo_probe)
            anc = _ancilla_counts(built)
            anc_total = int(anc["chain_ancilla"] + anc["product_ancilla"] + anc["encoding_ancilla"])
            qubo_n_total = int(built.model.variable_count)
            post_reason = _postbuild_filter_reason(
                oracle_gate=oracle_gate,
                qubo_n_total=qubo_n_total,
                ancilla_total=anc_total,
            )
            if post_reason is not None:
                funnel["rejected_postbuild"] += 1
                rejected_rows.append(
                    _candidate_reject_row(
                        candidate,
                        family_id,
                        "postbuild",
                        post_reason,
                        anc=anc,
                        qubo_n_total=qubo_n_total,
                    )
                )
                continue

            payload = _to_bank_payload(
                candidate=candidate,
                family_id=family_id,
                candidate_seed=candidate_seed,
                anc=anc,
                qubo_n_total=qubo_n_total,
            )
            survivors.append(
                {
                    "payload": payload,
                    "summary_row": _summary_row(payload),
                    "rank": _rank_tuple(
                        qubo_n_total=qubo_n_total,
                        anc_total=anc_total,
                        avg_residual_weight=float(candidate["avg_residual_weight"]),
                        m_prime=int(candidate["m_prime"]),
                        r=int(candidate["r"]),
                        selection_cfg=selection_cfg,
                    ),
                }
            )

    survivors.sort(key=lambda x: x["rank"])
    if keep_top_k > 0:
        kept = survivors[:keep_top_k]
        dropped = survivors[keep_top_k:]
        funnel["rejected_selection"] += len(dropped)
        for row in dropped:
            payload = row["payload"]
            rejected_rows.append(
                {
                    "bank_id": payload["bank_id"],
                    "instance_source_type": payload["instance_source_type"],
                    "family_id": payload["family_id"],
                    "seed": payload["seed"],
                    "r": payload["residual"]["r"],
                    "m_prime": payload["residual"]["m_prime"],
                    "avg_residual_weight": payload["residual"]["avg_residual_weight"],
                    "qubo_Achain": payload["qubo_estimate"]["Achain"],
                    "qubo_Axor": payload["qubo_estimate"]["Axor"],
                    "qubo_Aenc": payload["qubo_estimate"]["Aenc"],
                    "qubo_N_total": payload["qubo_estimate"]["N_total"],
                    "filter_stage": "selection",
                    "reject_reason": f"dropped_by_keep_top_k:{keep_top_k}",
                }
            )
    else:
        kept = survivors

    summary_rows: list[dict[str, Any]] = []
    for row in kept:
        payload = row["payload"]
        family_dir = out_dir / payload["family_id"]
        family_dir.mkdir(parents=True, exist_ok=True)
        out_path = family_dir / f"{payload['bank_id']}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary_rows.append(row["summary_row"])

    funnel["kept"] = len(summary_rows)
    _write_csv(summary_rows, summary_csv)
    _write_csv(rejected_rows, rejected_csv)
    summary_json.write_text(
        json.dumps(
            {
                "instance_source_type": "oracle_residual_generator",
                "base_seed": base_seed,
                "families": [f["id"] for f in cfg["families"]],
                "funnel": funnel,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_rows


def _sample_candidate(*, family: dict[str, Any], rng: np.random.Generator, llr_magnitude: float) -> dict[str, Any]:
    r = int(rng.integers(int(family["residual_bits_min"]), int(family["residual_bits_max"]) + 1))
    m_prime = int(rng.integers(int(family["rows_min"]), int(family["rows_max"]) + 1))
    full_triples = int(family.get("full_triple_count", 0))
    allow_all_planes = bool(family.get("allow_all_bit_planes", False))

    residual_globals = _sample_residual_globals(
        rng=rng,
        r=r,
        full_triples=full_triples,
        allow_all_planes=allow_all_planes,
    )
    planted = rng.integers(0, 2, size=r, dtype=np.int8)

    weight_choices = tuple(int(w) for w in family.get("weight_choices", [2]))
    weight_probs = family.get("weight_probs")
    if weight_probs is not None:
        probs = np.array(weight_probs, dtype=np.float64)
        probs = probs / probs.sum()
    else:
        probs = None
    rows: list[tuple[tuple[int, ...], int]] = []
    for _ in range(m_prime):
        w = int(rng.choice(weight_choices, p=probs))
        w = max(2, min(w, r))
        support = tuple(sorted(int(x) for x in rng.choice(r, size=w, replace=False)))
        rhs = int(np.bitwise_xor.reduce(planted[np.array(support, dtype=np.int64)]))
        rows.append((support, rhs))

    unary_fraction = float(family.get("unary_fraction", 0.0))
    unary_count = int(round(unary_fraction * r))
    unary_count = max(0, min(unary_count, r))
    unary_indices = (
        rng.choice(r, size=unary_count, replace=False).astype(np.int64).tolist() if unary_count > 0 else []
    )
    unary = {int(i): int(planted[int(i)]) for i in unary_indices}

    residual_weights = [len(s) for s, _ in rows]
    return {
        "r": r,
        "m_prime": len(rows),
        "residual_globals": residual_globals,
        "planted_residual": planted,
        "rows": rows,
        "unary": unary,
        "llr_magnitude": llr_magnitude,
        "avg_residual_weight": float(np.mean(residual_weights)) if residual_weights else 0.0,
        "weight3plus_count": int(sum(1 for w in residual_weights if w >= 3)),
    }


def _sample_residual_globals(
    *,
    rng: np.random.Generator,
    r: int,
    full_triples: int,
    allow_all_planes: bool,
) -> np.ndarray:
    coeff_count = BIT_COUNT // 3
    chosen: set[int] = set()
    if full_triples > 0:
        coeffs = rng.choice(coeff_count, size=min(full_triples, coeff_count), replace=False)
        for coeff in coeffs.tolist():
            base = int(coeff) * 3
            chosen.update({base, base + 1, base + 2})
    while len(chosen) < r:
        if allow_all_planes:
            idx = int(rng.integers(0, BIT_COUNT))
        else:
            coeff = int(rng.integers(0, coeff_count))
            idx = coeff * 3
        chosen.add(idx)
    arr = np.array(sorted(chosen), dtype=np.int64)
    if arr.size > r:
        arr = rng.choice(arr, size=r, replace=False).astype(np.int64)
        arr.sort()
    return arr


def _build_bp_result(candidate: dict[str, Any]) -> BPResult:
    residual_globals = candidate["residual_globals"]
    rows = tuple(
        SparseParityRow(support=tuple(int(x) for x in support), rhs=int(rhs), probe_id=f"oracle-r{rid}")
        for rid, (support, rhs) in enumerate(candidate["rows"])
    )
    reduced = ResidualSystem(
        reduced_rows=rows,
        residual_index_map=residual_globals,
        unary_fixes={int(k): int(v) for k, v in candidate["unary"].items()},
        dropped_row_count=0,
    )
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.setdiff1d(np.arange(BIT_COUNT, dtype=np.int64), residual_globals, assume_unique=False)
    llr = np.zeros(BIT_COUNT, dtype=np.float64)
    for local_idx, global_idx in enumerate(residual_globals.tolist()):
        bit = int(candidate["planted_residual"][local_idx])
        llr[int(global_idx)] = -candidate["llr_magnitude"] if bit == 1 else candidate["llr_magnitude"]
    stats = BPStats(
        residual_bit_count=int(residual_globals.size),
        retained_check_count=int(len(rows)),
        average_residual_row_weight=candidate["avg_residual_weight"],
        unsatisfied_check_count=0,
        unsatisfied_check_rate=0.0,
    )
    return BPResult(
        posterior_llr=llr,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual_globals.copy(),
        reduced_system=reduced,
        stats=stats,
    )


def _to_bank_payload(
    *,
    candidate: dict[str, Any],
    family_id: str,
    candidate_seed: int,
    anc: dict[str, int],
    qubo_n_total: int,
) -> dict[str, Any]:
    residual_globals = candidate["residual_globals"]
    planted = candidate["planted_residual"]
    x_true = np.zeros(BIT_COUNT, dtype=np.int8)
    x_true[residual_globals] = planted
    full_rows: list[dict[str, Any]] = []
    for rid, (support, rhs) in enumerate(candidate["rows"]):
        g_support = [int(residual_globals[int(u)]) for u in support]
        full_rows.append({"support": g_support, "rhs": int(rhs), "probe_id": f"oracle-full-r{rid}"})

    return {
        "bank_id": f"{family_id}-seed{candidate_seed}",
        "instance_source_type": "oracle_residual_generator",
        "family_id": family_id,
        "regime_id": family_id,
        "seed": int(candidate_seed),
        "regime": {
            "n_rows": int(candidate["m_prime"]),
            "noise_e": 0.0,
            "bp_tau": 0.0,
            "bp_alpha": 0.0,
            "bp_max_iters": 0,
        },
        "full_system": {
            "bit_count": BIT_COUNT,
            "estimated_bsc_error": 0.0,
            "rows": full_rows,
        },
        "synthetic": {
            "x_true": x_true.tolist(),
        },
        "bp": {
            "posterior_llr": _llr_from_candidate(candidate).tolist(),
            "hard_bits": np.zeros(BIT_COUNT, dtype=np.int8).tolist(),
            "fixed_indices": np.setdiff1d(np.arange(BIT_COUNT, dtype=np.int64), residual_globals).tolist(),
            "residual_indices": residual_globals.tolist(),
            "bp_unsat_rate": 0.0,
            "bp_fraction_fixed": float((BIT_COUNT - residual_globals.size) / BIT_COUNT),
            "bp_fraction_residual": float(residual_globals.size / BIT_COUNT),
        },
        "residual": {
            "residual_index_map": residual_globals.tolist(),
            "unary_fixes": {str(k): int(v) for k, v in candidate["unary"].items()},
            "dropped_row_count": 0,
            "rows": [
                {"support": [int(x) for x in support], "rhs": int(rhs), "probe_id": f"oracle-red-r{rid}"}
                for rid, (support, rhs) in enumerate(candidate["rows"])
            ],
            "m_prime": int(candidate["m_prime"]),
            "r": int(candidate["r"]),
            "avg_residual_weight": float(candidate["avg_residual_weight"]),
        },
        "qubo_estimate": {
            "Achain": int(anc["chain_ancilla"]),
            "Axor": int(anc["product_ancilla"]),
            "Aenc": int(anc["encoding_ancilla"]),
            "N_total": int(qubo_n_total),
        },
    }


def _llr_from_candidate(candidate: dict[str, Any]) -> np.ndarray:
    llr = np.zeros(BIT_COUNT, dtype=np.float64)
    residual_globals = candidate["residual_globals"]
    planted = candidate["planted_residual"]
    mag = float(candidate["llr_magnitude"])
    for local_idx, global_idx in enumerate(residual_globals.tolist()):
        llr[int(global_idx)] = -mag if int(planted[local_idx]) == 1 else mag
    return llr


def _summary_row(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "bank_id": payload["bank_id"],
        "instance_source_type": payload["instance_source_type"],
        "family_id": payload["family_id"],
        "seed": int(payload["seed"]),
        "r": int(payload["residual"]["r"]),
        "m_prime": int(payload["residual"]["m_prime"]),
        "avg_residual_weight": float(payload["residual"]["avg_residual_weight"]),
        "qubo_Achain": int(payload["qubo_estimate"]["Achain"]),
        "qubo_Axor": int(payload["qubo_estimate"]["Axor"]),
        "qubo_Aenc": int(payload["qubo_estimate"]["Aenc"]),
        "qubo_N_total": int(payload["qubo_estimate"]["N_total"]),
    }


def _candidate_reject_row(
    candidate: dict[str, Any],
    family_id: str,
    stage: str,
    reason: str,
    *,
    anc: dict[str, int] | None = None,
    qubo_n_total: int | None = None,
) -> dict[str, Any]:
    anc = anc or {"chain_ancilla": 0, "product_ancilla": 0, "encoding_ancilla": 0}
    return {
        "bank_id": f"{family_id}-candidate",
        "instance_source_type": "oracle_residual_generator",
        "family_id": family_id,
        "seed": -1,
        "r": int(candidate["r"]),
        "m_prime": int(candidate["m_prime"]),
        "avg_residual_weight": float(candidate["avg_residual_weight"]),
        "qubo_Achain": int(anc["chain_ancilla"]),
        "qubo_Axor": int(anc["product_ancilla"]),
        "qubo_Aenc": int(anc["encoding_ancilla"]),
        "qubo_N_total": int(qubo_n_total) if qubo_n_total is not None else 0,
        "filter_stage": stage,
        "reject_reason": reason,
    }


def _ancilla_counts(built_qubo) -> dict[str, int]:
    counts = {"chain_ancilla": 0, "product_ancilla": 0, "encoding_ancilla": 0}
    for descriptor in built_qubo.instance.variable_map:
        if descriptor.kind in counts:
            counts[descriptor.kind] += 1
    return counts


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
    min_n = oracle_gate.get("min_qubo_n_total")
    max_n = oracle_gate.get("max_qubo_n_total")
    max_anc = oracle_gate.get("max_ancilla_total")
    if min_n is not None and qubo_n_total < int(min_n):
        return f"qubo_n_total_lt_min:{qubo_n_total}<{int(min_n)}"
    if max_n is not None and qubo_n_total > int(max_n):
        return f"qubo_n_total_gt_max:{qubo_n_total}>{int(max_n)}"
    if max_anc is not None and ancilla_total > int(max_anc):
        return f"ancilla_total_gt_max:{ancilla_total}>{int(max_anc)}"
    return None


def _rank_tuple(
    *,
    qubo_n_total: int,
    anc_total: int,
    avg_residual_weight: float,
    m_prime: int,
    r: int,
    selection_cfg: dict[str, Any],
) -> tuple[float, ...]:
    target_n = selection_cfg.get("target_qubo_n_total")
    if target_n is not None:
        # Prefer candidates closest to transition boundary target, then fewer ancillas.
        return (
            abs(float(qubo_n_total) - float(target_n)),
            anc_total,
            avg_residual_weight,
            m_prime,
            r,
        )
    return (qubo_n_total, anc_total, avg_residual_weight, m_prime, r)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate dedicated oracle residual banks")
    parser.add_argument("--config", required=True, help="Path to oracle bank generation config")
    args = parser.parse_args()
    generate_oracle_residual_bank(args.config)


if __name__ == "__main__":
    _main()

