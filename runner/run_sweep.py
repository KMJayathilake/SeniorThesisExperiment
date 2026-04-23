"""Grid sweep runner for thesis experiments."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from runner.run_one import run_one


def run_sweep(config_path: str) -> list[dict[str, object]]:
    """Run config sweep and persist CSV/JSON artifacts."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    seeds = [int(s) for s in config.get("seeds", [0])]
    expanded_configs = expand_grid(config)
    all_rows: list[dict[str, object]] = []

    for cfg in expanded_configs:
        output_cfg = cfg["output"]
        csv_path = Path(output_cfg["csv_path"])
        json_dir = Path(output_cfg["json_dir"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        json_dir.mkdir(parents=True, exist_ok=True)

        for seed in seeds:
            rows, rich_json = run_one(cfg, seed=seed)
            append_rows_to_csv([r.data for r in rows], csv_path)
            json_path = json_dir / f"{rich_json['run_id']}.json"
            json_path.write_text(json.dumps(rich_json, indent=2), encoding="utf-8")
            all_rows.extend([r.data for r in rows])
    return all_rows


def expand_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand list-valued parameters across instance/bp/qubo sections."""
    section_names = ["instance", "bp", "qubo"]
    grid_items: list[tuple[tuple[str, str], list[Any]]] = []
    for section in section_names:
        for key, value in config[section].items():
            if isinstance(value, list):
                grid_items.append(((section, key), value))

    if not grid_items:
        return [deepcopy(config)]

    keys = [item[0] for item in grid_items]
    value_lists = [item[1] for item in grid_items]
    expanded: list[dict[str, Any]] = []
    for combo in itertools.product(*value_lists):
        cfg = deepcopy(config)
        for (section, key), v in zip(keys, combo):
            cfg[section][key] = v
        expanded.append(cfg)
    return expanded


def append_rows_to_csv(rows: list[dict[str, object]], path: Path) -> None:
    """Append rows to CSV, writing header on first write."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run thesis pipeline sweep from JSON config")
    parser.add_argument("--config", required=True, help="Path to JSON config")
    args = parser.parse_args()
    run_sweep(args.config)


if __name__ == "__main__":
    _main()

