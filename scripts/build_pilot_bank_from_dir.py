from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a pilot_bank_json from a bank directory of *.json files.")
    ap.add_argument("--bank-dir", required=True, help="Directory containing bank JSON files (recursively).")
    ap.add_argument("--out-json", required=True, help="Output pilot bank JSON path.")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of banks (0 = no limit).")
    args = ap.parse_args()

    bank_dir = Path(args.bank_dir)
    files = sorted(bank_dir.glob("**/*.json"))
    if args.limit and args.limit > 0:
        files = files[: args.limit]

    instances = [{"bank_id": p.stem} for p in files]
    out = {"instances": instances, "bank_dir": str(bank_dir).replace("\\", "/"), "count": len(instances)}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {len(instances)} instances to {out_path}")


if __name__ == "__main__":
    main()

