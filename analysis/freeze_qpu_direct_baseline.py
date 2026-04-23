"""Freeze the direct-QPU baseline checkpoint and artifact manifest."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_qpu_direct_baseline_checkpoint(
    *,
    out_markdown: str,
    out_json: str,
    tuning_summary_json: str,
    chainbreak_summary_json: str,
    qpu_vs_sa_summary_json: str,
    easy_replay_summary_json: str,
    extra_artifact_paths: list[str] | None = None,
) -> dict[str, Any]:
    tuning = _read_json_if_exists(tuning_summary_json)
    chainbreak = _read_json_if_exists(chainbreak_summary_json)
    qpu_vs_sa = _read_json_if_exists(qpu_vs_sa_summary_json)
    easy_replay = _read_json_if_exists(easy_replay_summary_json)

    artifacts = [
        tuning_summary_json,
        chainbreak_summary_json,
        qpu_vs_sa_summary_json,
        easy_replay_summary_json,
    ]
    if extra_artifact_paths:
        artifacts.extend(extra_artifact_paths)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "promoted_practical_default": {
            "lambda_xor": 12.0,
            "lambda_unary": 10.0,
            "mu_xor": 24.0,
            "lambda_encoding": 12.0,
            "mu_encoding": 12.0,
            "bias_gamma": 0.0,
            "bias_llr_clip": 6.0,
        },
        "decision": "Direct QPU deprioritized for full promoted practical family.",
        "input_summaries": {
            "qpu_tuning_summary": tuning,
            "qpu_chainbreak_summary": chainbreak,
            "qpu_vs_sa_summary": qpu_vs_sa,
            "qpu_easy_subset_replay_summary": easy_replay,
        },
        "artifacts": [_artifact_entry(path) for path in artifacts],
    }

    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(_json_sanitize(manifest), indent=2), encoding="utf-8")

    out_md_path = Path(out_markdown)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text(_render_markdown(manifest), encoding="utf-8")
    return manifest


def _read_json_if_exists(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {"exists": False, "path": path_str}
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_entry(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {"path": path_str, "exists": False}
    stat = path.stat()
    return {
        "path": path_str,
        "exists": True,
        "size_bytes": int(stat.st_size),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def _render_markdown(manifest: dict[str, Any]) -> str:
    tuning = manifest["input_summaries"]["qpu_tuning_summary"]
    chainbreak = manifest["input_summaries"]["qpu_chainbreak_summary"]
    qpu_vs_sa = manifest["input_summaries"]["qpu_vs_sa_summary"]
    easy_replay = manifest["input_summaries"]["qpu_easy_subset_replay_summary"]
    artifacts = manifest["artifacts"]

    lines = [
        "# Direct-QPU Baseline Checkpoint",
        "",
        f"- Generated (UTC): `{manifest['timestamp_utc']}`",
        f"- Decision: **{manifest['decision']}**",
        "",
        "## Promoted Practical Default",
        "",
        "- `lambda_xor=12`, `lambda_unary=10`, `mu_xor=24`",
        "- `lambda_encoding=12`, `mu_encoding=12`",
        "- `bias_gamma=0.0`, `bias_llr_clip=6.0`",
        "",
        "## Key Summary Signals",
        "",
        f"- QPU tuning rows: `{tuning.get('rows', 'n/a')}`",
        f"- Chain-break diagnostic rows: `{chainbreak.get('rows', 'n/a')}`",
        f"- QPU vs SA sample count: `{qpu_vs_sa.get('sample_count', 'n/a')}`",
        f"- Easy replay sample count: `{easy_replay.get('sample_count', 'n/a')}`",
        "",
        "## Direct-QPU Outcome Snapshot",
        "",
        f"- Mean delta accept (QPU-SA): `{qpu_vs_sa.get('mean_delta_accepted_rate_qpu_minus_sa', 'n/a')}`",
        f"- Mean delta reduced-pass (QPU-SA): `{qpu_vs_sa.get('mean_delta_reduced_rate_qpu_minus_sa', 'n/a')}`",
        f"- Mean delta unsat (QPU-SA): `{qpu_vs_sa.get('mean_delta_unsat_qpu_minus_sa', 'n/a')}`",
        f"- Easy replay mean delta accept: `{easy_replay.get('mean_delta_accepted_rate_qpu_minus_sa', 'n/a')}`",
        "",
        "## Immutable Artifacts",
        "",
    ]
    for item in artifacts:
        if item.get("exists"):
            lines.append(f"- `{item['path']}` (size={item['size_bytes']} bytes)")
        else:
            lines.append(f"- `{item['path']}` (missing)")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Direct QPU workflow is operational and reproducible.",
            "- Verified-quality performance remains below local SA on the promoted practical family.",
            "- This checkpoint is frozen as the baseline for chain-aware and hybrid follow-on tracks.",
            "",
        ]
    )
    return "\n".join(lines)


def _json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _main() -> None:
    parser = argparse.ArgumentParser(description="Freeze direct-QPU baseline checkpoint and artifact manifest")
    parser.add_argument("--out-markdown", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--tuning-summary-json", required=True)
    parser.add_argument("--chainbreak-summary-json", required=True)
    parser.add_argument("--qpu-vs-sa-summary-json", required=True)
    parser.add_argument("--easy-replay-summary-json", required=True)
    parser.add_argument("--extra-artifact", action="append", default=[])
    args = parser.parse_args()
    build_qpu_direct_baseline_checkpoint(
        out_markdown=args.out_markdown,
        out_json=args.out_json,
        tuning_summary_json=args.tuning_summary_json,
        chainbreak_summary_json=args.chainbreak_summary_json,
        qpu_vs_sa_summary_json=args.qpu_vs_sa_summary_json,
        easy_replay_summary_json=args.easy_replay_summary_json,
        extra_artifact_paths=list(args.extra_artifact),
    )


if __name__ == "__main__":
    _main()

