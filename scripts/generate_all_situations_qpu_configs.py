from __future__ import annotations

import argparse
import json
from pathlib import Path


SITUATIONS = [
    # (situation_id, pilot_bank_json, bank_dir, sa_csv)
    (
        "a1_easy",
        "experiments/results/json/pilot_bank_a1_easy.json",
        "experiments/frozen_banks_oracle_residual_ultra_tiny",
        "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_ultra_tiny.csv",
    ),
    (
        "a1_mixed",
        "experiments/results/json/pilot_bank_a1_mixed.json",
        "experiments/frozen_banks_oracle_residual_a1_mixed",
        "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_mixed.csv",
    ),
    (
        "a1_hard_small",
        "experiments/results/json/pilot_bank_a1_hard_small.json",
        "experiments/frozen_banks_oracle_residual_a1_hard_small",
        "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a1_hard_small.csv",
    ),
    (
        "a2_near_oracle",
        "experiments/results/json/pilot_bank_a2_near_oracle.json",
        "experiments/frozen_banks_oracle_residual_a2_near_oracle",
        "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv",
    ),
    (
        "a2_overlap_slice",
        "experiments/results/json/pilot_bank_a2_overlap_slice.json",
        "experiments/frozen_banks_oracle_residual_a2_overlap_slice",
        "experiments/results/csv/sweep_qubo_penalty_frozen_tier_a2_overlap_slice.csv",
    ),
]


QUBO_DEFAULT = {
    "lambda_xor": 12.0,
    "lambda_unary": 10.0,
    "mu_xor": 24.0,
    "lambda_encoding": 12.0,
    "mu_encoding": 12.0,
    "bias_gamma": 0.0,
    "bias_llr_clip": 6.0,
}


POSTPROCESS_FROZEN = {
    "enabled": True,
    "config": {
        "chain_repair": "minimize_energy",
        "deduplicate_before_mqc": True,
        "mqc_top_k_unique": 256,
        "enable_steepest_descent": True,
        "enable_mqc": True,
        "enable_rmqc": False,
        "rmqc_rounds": 5,
        "rmqc_seed": 42,
        "require_encoding_validity": True,
    },
}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate per-situation QPU/chain-aware/hybrid configs.")
    ap.add_argument("--out-dir", default="configs/all_situations")
    ap.add_argument("--num-reads", type=int, default=150)
    ap.add_argument("--chain-strengths", default="8.0,12.0", help="Comma-separated chain strengths for QPU branch runs.")
    ap.add_argument("--hybrid-time-limit", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cs = [float(x.strip()) for x in str(args.chain_strengths).split(",") if x.strip()]

    manifest: dict[str, dict[str, str]] = {}
    for sid, pilot_json, bank_dir, sa_csv in SITUATIONS:
        # Direct QPU pilot (post enabled) on this situation bank set.
        qpu_pilot_cfg = {
            "pilot_bank_json": pilot_json,
            "bank_dir": bank_dir,
            "qubo": dict(QUBO_DEFAULT),
            "qpu": {
                "chain_strengths": cs,
                "num_reads": int(args.num_reads),
                "num_spin_reversal_transforms": 0,
                "auto_scale": True,
            },
            "dwave": {"token_env": "DWAVE_API_TOKEN"},
            "output": {
                "csv_path": f"experiments/results/csv/qpu_pilot_results_{sid}_post.csv",
                "json_dir": f"experiments/results/json/qpu_pilot_results_{sid}_post/",
            },
            "postprocess": {
                **POSTPROCESS_FROZEN,
                "export_report_csv": f"experiments/results/csv/postprocess_candidates_{sid}_direct_qpu.csv",
                "export_report_json": f"experiments/results/json/postprocess_candidates_{sid}_direct_qpu.json",
            },
        }
        write_json(out_dir / f"qpu_direct_{sid}_post.json", qpu_pilot_cfg)

        # Chain-aware c=1 post
        c1_cfg = {
            "branch_depth": 1,
            "pilot_bank_json": pilot_json,
            "bank_dir": bank_dir,
            "qubo": dict(QUBO_DEFAULT),
            "qpu": {
                "chain_strengths": cs,
                "auto_scale_values": [True],
                "num_spin_reversal_transforms_values": [0],
                "num_reads": int(max(args.num_reads, 150)),
            },
            "dwave": {"token_env": "DWAVE_API_TOKEN"},
            "postprocess": dict(POSTPROCESS_FROZEN),
            "baselines": {
                "direct_qpu_csv": f"experiments/results/csv/qpu_pilot_results_{sid}_post.csv",
                "sa_csv": sa_csv,
            },
            "output": {
                "per_branch_csv": f"experiments/results/csv/chain_aware_c1_{sid}_post_per_branch.csv",
                "per_bank_csv": f"experiments/results/csv/chain_aware_c1_{sid}_post_per_bank.csv",
                "compare_csv": f"experiments/results/csv/chain_aware_c1_{sid}_post_vs_direct_qpu_vs_sa.csv",
                "summary_json": f"experiments/results/json/chain_aware_c1_{sid}_post_summary.json",
                "detail_json_dir": f"experiments/results/json/chain_aware_c1_{sid}_post_branch_details/",
            },
        }
        write_json(out_dir / f"qpu_chain_aware_c1_{sid}_post.json", c1_cfg)

        # Chain-aware c=2 post
        c2_cfg = dict(c1_cfg)
        c2_cfg["branch_depth"] = 2
        c2_cfg["output"] = {
            "per_branch_csv": f"experiments/results/csv/chain_aware_c2_{sid}_post_per_branch.csv",
            "per_bank_csv": f"experiments/results/csv/chain_aware_c2_{sid}_post_per_bank.csv",
            "compare_csv": f"experiments/results/csv/chain_aware_c2_{sid}_post_vs_direct_qpu_vs_sa.csv",
            "summary_json": f"experiments/results/json/chain_aware_c2_{sid}_post_summary.json",
            "detail_json_dir": f"experiments/results/json/chain_aware_c2_{sid}_post_branch_details/",
        }
        write_json(out_dir / f"qpu_chain_aware_c2_{sid}_post.json", c2_cfg)

        # Greedy restricted branching post
        greedy_cfg = {
            "greedy_top_k": 2,
            "greedy_log_pruned_rows": True,
            "pilot_bank_json": pilot_json,
            "bank_dir": bank_dir,
            "qubo": dict(QUBO_DEFAULT),
            "qpu": {
                "chain_strengths": cs,
                "auto_scale_values": [True],
                "num_spin_reversal_transforms_values": [0],
                "num_reads": int(max(args.num_reads, 150)),
            },
            "dwave": {"token_env": "DWAVE_API_TOKEN"},
            "postprocess": dict(POSTPROCESS_FROZEN),
            "baselines": {
                "direct_qpu_csv": f"experiments/results/csv/qpu_pilot_results_{sid}_post.csv",
                "sa_csv": sa_csv,
            },
            "output": {
                "per_branch_csv": f"experiments/results/csv/chain_aware_greedy_{sid}_post_per_branch.csv",
                "per_bank_csv": f"experiments/results/csv/chain_aware_greedy_{sid}_post_per_bank.csv",
                "compare_csv": f"experiments/results/csv/chain_aware_greedy_{sid}_post_vs_direct_qpu_vs_sa.csv",
                "summary_json": f"experiments/results/json/chain_aware_greedy_{sid}_post_summary.json",
                "detail_json_dir": f"experiments/results/json/chain_aware_greedy_{sid}_post_branch_details/",
            },
        }
        write_json(out_dir / f"qpu_chain_aware_greedy_{sid}_post.json", greedy_cfg)

        # Hybrid post
        hybrid_cfg = {
            "pilot_bank_json": pilot_json,
            "bank_dir": bank_dir,
            "qubo": dict(QUBO_DEFAULT),
            "hybrid": {"time_limit_s": float(args.hybrid_time_limit)},
            "dwave": {"token_env": "DWAVE_API_TOKEN"},
            "postprocess": dict(POSTPROCESS_FROZEN),
            "output": {
                "csv_path": f"experiments/results/csv/qpu_hybrid_{sid}_post.csv",
                "json_dir": f"experiments/results/json/qpu_hybrid_{sid}_post/",
            },
        }
        write_json(out_dir / f"qpu_hybrid_{sid}_post.json", hybrid_cfg)

        manifest[sid] = {
            "direct_qpu": str((out_dir / f"qpu_direct_{sid}_post.json").as_posix()),
            "chain_aware_c1": str((out_dir / f"qpu_chain_aware_c1_{sid}_post.json").as_posix()),
            "chain_aware_c2": str((out_dir / f"qpu_chain_aware_c2_{sid}_post.json").as_posix()),
            "chain_aware_greedy": str((out_dir / f"qpu_chain_aware_greedy_{sid}_post.json").as_posix()),
            "hybrid": str((out_dir / f"qpu_hybrid_{sid}_post.json").as_posix()),
        }

    write_json(out_dir / "manifest.json", {"situations": manifest})
    print(f"Wrote configs to {out_dir}")


if __name__ == "__main__":
    main()

