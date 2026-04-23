from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.chain_aware_c1_branch_analysis import build_chain_aware_c1_branch_analysis
from analysis.chain_aware_c2_branch_mining import mine_c2_branches
from analysis.chain_aware_cost_quality_summary import build_cost_quality_summary
from analysis.chain_aware_greedy_vs_c2_overlap import greedy_vs_c2_overlap
from analysis.hybrid_vs_chainaware_summary import build_hybrid_vs_chainaware_summary


def test_chain_aware_c1_branch_analysis_smoke(tmp_path: Path) -> None:
    bank = tmp_path / "bank.csv"
    direct = tmp_path / "direct.csv"
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 1,
                "winning_subproblem_N_total": 28,
                "chainaware_accepted_rate": 0.1,
                "chainaware_reduced_pass_rate": 0.1,
                "chainaware_full_unsat_rate": 0.4,
            }
        ]
    ).to_csv(bank, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "qubo_N_total": 30,
                "qubo_Achain": 6,
                "qubo_Axor": 6,
                "qubo_Aenc": 4,
                "qpu_accepted_rate_samples": 0.0,
                "qpu_reduced_pass_rate_samples": 0.0,
                "qpu_mean_full_unsat_rate_samples": 0.5,
            }
        ]
    ).to_csv(direct, index=False)
    out = build_chain_aware_c1_branch_analysis(
        per_bank_csv=str(bank),
        direct_qpu_csv=str(direct),
        out_csv=str(out_csv),
        out_json=str(out_json),
    )
    assert len(out) == 1
    assert float(out.iloc[0]["delta_accept_vs_direct"]) == 0.1


def test_chain_aware_cost_quality_smoke(tmp_path: Path) -> None:
    direct = tmp_path / "d.csv"
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    pd.DataFrame(
        [
            {"bank_id": "b1", "qpu_accepted_rate_samples": 0.0, "qpu_reduced_pass_rate_samples": 0.0, "qpu_mean_full_unsat_rate_samples": 0.5, "qpu_best_verified_hamming": None, "qpu_runtime_sec": 0.1},
            {"bank_id": "b1", "qpu_accepted_rate_samples": 0.0, "qpu_reduced_pass_rate_samples": 0.0, "qpu_mean_full_unsat_rate_samples": 0.5, "qpu_best_verified_hamming": None, "qpu_runtime_sec": 0.1},
        ]
    ).to_csv(direct, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 1,
                "chainaware_accepted_rate": 0.1,
                "chainaware_reduced_pass_rate": 0.1,
                "chainaware_full_unsat_rate": 0.4,
                "chainaware_hamming": 2.0,
                "qpu_submission_count": 4,
                "qpu_total_runtime_sec": 1.0,
            }
        ]
    ).to_csv(c1, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "chainaware_accepted_rate": 0.2,
                "chainaware_reduced_pass_rate": 0.2,
                "chainaware_full_unsat_rate": 0.35,
                "chainaware_hamming": 1.0,
                "qpu_submission_count": 8,
                "qpu_total_runtime_sec": 2.0,
            }
        ]
    ).to_csv(c2, index=False)
    out = build_cost_quality_summary(
        direct_qpu_csv=str(direct),
        chainaware_c1_per_bank_csv=str(c1),
        chainaware_c2_per_bank_csv=str(c2),
        out_csv=str(tmp_path / "o.csv"),
        out_json=str(tmp_path / "o.json"),
        out_md=str(tmp_path / "o.md"),
    )
    assert len(out) == 3
    assert "composite_verified_quality" in out.columns
    assert "quality_per_submission_proxy" in out.columns
    assert "quality_per_second_proxy" in out.columns


def test_chain_aware_cost_quality_with_greedy_smoke(tmp_path: Path) -> None:
    direct = tmp_path / "d.csv"
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    g = tmp_path / "g.csv"
    pd.DataFrame(
        [
            {"bank_id": "b1", "qpu_accepted_rate_samples": 0.0, "qpu_reduced_pass_rate_samples": 0.0, "qpu_mean_full_unsat_rate_samples": 0.5, "qpu_best_verified_hamming": None, "qpu_runtime_sec": 0.1},
        ]
    ).to_csv(direct, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 1,
                "chainaware_accepted_rate": 0.1,
                "chainaware_reduced_pass_rate": 0.1,
                "chainaware_full_unsat_rate": 0.4,
                "chainaware_hamming": 2.0,
                "qpu_submission_count": 4,
                "qpu_total_runtime_sec": 1.0,
            }
        ]
    ).to_csv(c1, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "chainaware_accepted_rate": 0.2,
                "chainaware_reduced_pass_rate": 0.2,
                "chainaware_full_unsat_rate": 0.35,
                "chainaware_hamming": 1.0,
                "qpu_submission_count": 8,
                "qpu_total_runtime_sec": 2.0,
            }
        ]
    ).to_csv(c2, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "chain_aware_mode": "greedy_score_top_k",
                "chainaware_accepted_rate": 0.15,
                "chainaware_reduced_pass_rate": 0.15,
                "chainaware_full_unsat_rate": 0.38,
                "chainaware_hamming": 1.5,
                "qpu_submission_count": 4,
                "qpu_total_runtime_sec": 1.1,
            }
        ]
    ).to_csv(g, index=False)
    out = build_cost_quality_summary(
        direct_qpu_csv=str(direct),
        chainaware_c1_per_bank_csv=str(c1),
        chainaware_c2_per_bank_csv=str(c2),
        chainaware_greedy_per_bank_csv=str(g),
        out_csv=str(tmp_path / "o.csv"),
        out_json=str(tmp_path / "o.json"),
        out_md=str(tmp_path / "o.md"),
    )
    assert len(out) == 4
    assert "chain_aware_greedy" in set(out["mode"])
    assert out.loc[out["mode"] == "chain_aware_greedy", "quality_per_submission_proxy"].notna().all()


def test_mine_c2_branches_smoke(tmp_path: Path) -> None:
    per = tmp_path / "pb.csv"
    out_json = tmp_path / "m.json"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "submit_status": "ok",
                "is_winning_branch": True,
                "branch_value": 0,
                "branch_value_2": 1,
                "subproblem_N_total": 20,
                "subproblem_Achain": 2,
                "subproblem_Axor": 2,
                "subproblem_Aenc": 1,
                "qpu_mean_full_unsat_rate_samples": 0.1,
            },
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "submit_status": "ok",
                "is_winning_branch": False,
                "branch_value": 1,
                "branch_value_2": 0,
                "subproblem_N_total": 22,
                "subproblem_Achain": 2,
                "subproblem_Axor": 2,
                "subproblem_Aenc": 1,
                "qpu_mean_full_unsat_rate_samples": 0.2,
            },
        ]
    ).to_csv(per, index=False)
    s = mine_c2_branches(per_branch_csv=str(per), out_json=str(out_json))
    assert s["winner_rows"] == 1
    assert len(s["winner_branch_pair_counts"]) >= 1


def test_cost_quality_align_bank_ids_smoke(tmp_path: Path) -> None:
    direct = tmp_path / "d.csv"
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    pd.DataFrame(
        [
            {"bank_id": "b1", "qpu_accepted_rate_samples": 0.0, "qpu_reduced_pass_rate_samples": 0.0, "qpu_mean_full_unsat_rate_samples": 0.5, "qpu_best_verified_hamming": None, "qpu_runtime_sec": 0.1},
            {"bank_id": "b2", "qpu_accepted_rate_samples": 0.1, "qpu_reduced_pass_rate_samples": 0.1, "qpu_mean_full_unsat_rate_samples": 0.4, "qpu_best_verified_hamming": None, "qpu_runtime_sec": 0.1},
        ]
    ).to_csv(direct, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "branch_depth": 1, "chainaware_accepted_rate": 0.2, "chainaware_reduced_pass_rate": 0.2, "chainaware_full_unsat_rate": 0.3, "chainaware_hamming": 1, "qpu_submission_count": 4, "qpu_total_runtime_sec": 1.0},
            {"bank_id": "b2", "branch_depth": 1, "chainaware_accepted_rate": 0.3, "chainaware_reduced_pass_rate": 0.3, "chainaware_full_unsat_rate": 0.2, "chainaware_hamming": 1, "qpu_submission_count": 4, "qpu_total_runtime_sec": 1.0},
        ]
    ).to_csv(c1, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "branch_depth": 2, "chainaware_accepted_rate": 0.1, "chainaware_reduced_pass_rate": 0.1, "chainaware_full_unsat_rate": 0.35, "chainaware_hamming": 2, "qpu_submission_count": 8, "qpu_total_runtime_sec": 2.0},
            {"bank_id": "bx", "branch_depth": 2, "chainaware_accepted_rate": 0.9, "chainaware_reduced_pass_rate": 0.9, "chainaware_full_unsat_rate": 0.1, "chainaware_hamming": 0, "qpu_submission_count": 8, "qpu_total_runtime_sec": 2.0},
        ]
    ).to_csv(c2, index=False)
    out = build_cost_quality_summary(
        direct_qpu_csv=str(direct),
        chainaware_c1_per_bank_csv=str(c1),
        chainaware_c2_per_bank_csv=str(c2),
        out_csv=str(tmp_path / "o.csv"),
        out_json=str(tmp_path / "o.json"),
        out_md=str(tmp_path / "o.md"),
        align_bank_ids=True,
    )
    # Only b1 is common across direct/c1/c2.
    assert (out["bank_count"] == 1).all()


def test_greedy_vs_c2_overlap_smoke(tmp_path: Path) -> None:
    c2 = tmp_path / "c2_pb.csv"
    g = tmp_path / "g_pb.csv"
    out_csv = tmp_path / "ov.csv"
    out_json = tmp_path / "ov.json"
    pd.DataFrame(
        [
            {"bank_id": "b1", "branch_depth": 2, "submit_status": "ok", "is_winning_branch": True, "branch_value": 1, "branch_value_2": 0},
            {"bank_id": "b1", "branch_depth": 2, "submit_status": "ok", "is_winning_branch": False, "branch_value": 0, "branch_value_2": 0},
        ]
    ).to_csv(c2, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "branch_depth": 2, "chain_aware_mode": "greedy_score_top_k", "greedy_kept_for_qpu": True, "submit_status": "ok", "is_winning_branch": True, "branch_value": 1, "branch_value_2": 0},
            {"bank_id": "b1", "branch_depth": 2, "chain_aware_mode": "greedy_score_top_k", "greedy_kept_for_qpu": False, "submit_status": "greedy_pruned", "is_winning_branch": False, "branch_value": 0, "branch_value_2": 1},
        ]
    ).to_csv(g, index=False)
    ov = greedy_vs_c2_overlap(
        c2_per_branch_csv=str(c2),
        greedy_per_branch_csv=str(g),
        out_csv=str(out_csv),
        out_json=str(out_json),
    )
    assert len(ov) == 1
    assert bool(ov.iloc[0]["greedy_kept_full_c2_winner"]) is True
    assert bool(ov.iloc[0]["greedy_winner_matches_c2_winner"]) is True


def test_hybrid_vs_chainaware_summary_smoke(tmp_path: Path) -> None:
    hybrid = tmp_path / "hy.csv"
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    g = tmp_path / "g.csv"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "submit_status": "ok",
                "qpu_accepted_rate_samples": 0.2,
                "qpu_reduced_pass_rate_samples": 0.2,
                "qpu_mean_full_unsat_rate_samples": 0.2,
                "qpu_best_verified_hamming": 1,
                "qpu_runtime_sec": 1.0,
                "post_winner_accepted_thesis": True,
                "qpu_found_verified_post": True,
            }
        ]
    ).to_csv(hybrid, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 1,
                "chainaware_accepted_rate": 0.1,
                "chainaware_reduced_pass_rate": 0.1,
                "chainaware_full_unsat_rate": 0.3,
                "chainaware_hamming": 2,
                "qpu_total_runtime_sec": 1.1,
                "qpu_submission_count": 4,
                "chainaware_post_winner_accepted_thesis": True,
                "chainaware_post_found_verified": True,
            }
        ]
    ).to_csv(c1, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "chainaware_accepted_rate": 0.15,
                "chainaware_reduced_pass_rate": 0.15,
                "chainaware_full_unsat_rate": 0.25,
                "chainaware_hamming": 1,
                "qpu_total_runtime_sec": 1.5,
                "qpu_submission_count": 8,
                "chainaware_post_winner_accepted_thesis": True,
                "chainaware_post_found_verified": True,
            }
        ]
    ).to_csv(c2, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "branch_depth": 2,
                "chain_aware_mode": "greedy_score_top_k",
                "chainaware_accepted_rate": 0.12,
                "chainaware_reduced_pass_rate": 0.12,
                "chainaware_full_unsat_rate": 0.28,
                "chainaware_hamming": 2,
                "qpu_total_runtime_sec": 1.0,
                "qpu_submission_count": 4,
                "chainaware_post_winner_accepted_thesis": False,
                "chainaware_post_found_verified": False,
            }
        ]
    ).to_csv(g, index=False)
    out = build_hybrid_vs_chainaware_summary(
        hybrid_csv=str(hybrid),
        chainaware_c1_per_bank_csv=str(c1),
        chainaware_c2_per_bank_csv=str(c2),
        chainaware_greedy_per_bank_csv=str(g),
        out_csv=str(tmp_path / "o.csv"),
        out_json=str(tmp_path / "o.json"),
        out_md=str(tmp_path / "o.md"),
    )
    assert len(out) == 4
    assert "hybrid" in set(out["mode"])
