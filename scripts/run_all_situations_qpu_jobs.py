from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


RUNNERS = {
    "direct_qpu": ["python", "-m", "runner.run_qpu_pilot", "--config"],
    "chain_aware_c1": ["python", "-m", "runner.run_qpu_chain_aware_branch", "--config"],
    "chain_aware_c2": ["python", "-m", "runner.run_qpu_chain_aware_branch", "--config"],
    "chain_aware_greedy": ["python", "-m", "runner.run_qpu_chain_aware_greedy", "--config"],
    "hybrid": ["python", "-m", "runner.run_qpu_hybrid_pilot", "--config"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all situation QPU jobs from manifest.json")
    ap.add_argument("--manifest", default="configs/all_situations/manifest.json")
    ap.add_argument("--out-status-json", default="experiments/results/json/all_situations_qpu_run_status.json")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    out_status = Path(args.out_status_json)
    out_status.parent.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("DWAVE_API_TOKEN"):
        out_status.write_text(
            json.dumps(
                {
                    "status": "skipped",
                    "reason": "DWAVE_API_TOKEN not set in environment",
                    "manifest": str(manifest_path).replace("\\", "/"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Skipped: DWAVE_API_TOKEN not set. Set token and rerun.")
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    situations: dict = manifest.get("situations") or {}
    status: dict = {"status": "ok", "runs": []}

    for sid, cfgs in situations.items():
        for kind, cfg_path in cfgs.items():
            cmd = (RUNNERS.get(kind) or []) + [cfg_path]
            rec = {"situation": sid, "kind": kind, "config": cfg_path, "cmd": cmd, "returncode": None}
            try:
                p = subprocess.run(cmd, check=False, capture_output=True, text=True)
                rec["returncode"] = int(p.returncode)
                rec["stdout_tail"] = p.stdout[-2000:]
                rec["stderr_tail"] = p.stderr[-2000:]
            except Exception as exc:
                rec["returncode"] = -1
                rec["stderr_tail"] = str(exc)
            status["runs"].append(rec)

    out_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Wrote status to {out_status}")


if __name__ == "__main__":
    main()

