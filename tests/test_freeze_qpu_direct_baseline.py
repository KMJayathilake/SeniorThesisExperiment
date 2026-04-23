from __future__ import annotations

import json
from pathlib import Path

from analysis.freeze_qpu_direct_baseline import build_qpu_direct_baseline_checkpoint


def test_freeze_qpu_direct_baseline_smoke(tmp_path: Path) -> None:
    tuning = tmp_path / "tuning.json"
    chainbreak = tmp_path / "chainbreak.json"
    qpu_vs_sa = tmp_path / "qpu_vs_sa.json"
    easy = tmp_path / "easy.json"
    out_md = tmp_path / "checkpoint.md"
    out_json = tmp_path / "manifest.json"

    tuning.write_text(json.dumps({"rows": 4}), encoding="utf-8")
    chainbreak.write_text(json.dumps({"rows": 36}), encoding="utf-8")
    qpu_vs_sa.write_text(json.dumps({"sample_count": 9}), encoding="utf-8")
    easy.write_text(json.dumps({"sample_count": 5}), encoding="utf-8")

    out = build_qpu_direct_baseline_checkpoint(
        out_markdown=str(out_md),
        out_json=str(out_json),
        tuning_summary_json=str(tuning),
        chainbreak_summary_json=str(chainbreak),
        qpu_vs_sa_summary_json=str(qpu_vs_sa),
        easy_replay_summary_json=str(easy),
        extra_artifact_paths=[str(tmp_path / "missing.csv")],
    )
    assert out["input_summaries"]["qpu_tuning_summary"]["rows"] == 4
    assert out_md.exists()
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["decision"].startswith("Direct QPU deprioritized")

