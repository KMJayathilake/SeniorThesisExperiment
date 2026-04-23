#!/usr/bin/env python3
"""Run postprocessing pipeline from a JSON config (bank JSON + serialized dimod sampleset JSON)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dimod  # noqa: E402

from postprocess.io import write_report_csv_json  # noqa: E402
from postprocess.pipeline import postprocess_config_from_dict, run_postprocessing_pipeline  # noqa: E402
from qubo.build import QUBOBuildConfig, build_residual_qubo  # noqa: E402
from runner.run_qpu_pilot import _model_to_bqm, _reconstruct  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Postprocess from JSON config")
    p.add_argument("--config", required=True, help="JSON config path")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    bank = json.loads(Path(cfg["bank_json"]).read_text(encoding="utf-8"))
    full_system, bp_result, x_true = _reconstruct(bank)
    built = build_residual_qubo(bp_result, QUBOBuildConfig(**cfg.get("qubo", {})))
    bqm = _model_to_bqm(built.model, dimod)

    sampleset = dimod.SampleSet.from_serializable(json.loads(Path(cfg["sampleset_json"]).read_text(encoding="utf-8")))

    sec = cfg.get("postprocess") or {}
    rep = run_postprocessing_pipeline(
        logical_bqm=bqm,
        built=built,
        bp_result=bp_result,
        full_system=full_system,
        x_true=x_true,
        logical_sampleset=sampleset,
        config=postprocess_config_from_dict(sec.get("config") or {}),
        partial_fixed_assignments=cfg.get("partial_fixed_assignments"),
        legacy_metrics=cfg.get("legacy_metrics"),
        export_csv=sec.get("export_report_csv"),
        export_json=sec.get("export_report_json"),
    )
    out_csv = cfg.get("out_csv")
    out_json = cfg.get("out_json")
    if out_csv or out_json:
        write_report_csv_json(rep, csv_path=out_csv or "", json_path=out_json or "")

    summary_path = Path(cfg.get("summary_json", "postprocess_summary.json"))
    summary_path.write_text(
        json.dumps(
            {
                "winner": rep.winner.candidate_id if rep.winner else None,
                "feasible": rep.winner.feasible if rep.winner else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
