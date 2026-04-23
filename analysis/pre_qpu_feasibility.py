"""Pre-D-Wave feasibility report for promoted practical instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_pre_qpu_feasibility_report(
    *,
    bank_csv: str,
    out_json: str,
    representative_count: int = 12,
) -> dict[str, object]:
    bank = pd.read_csv(bank_csv)
    if bank.empty:
        raise ValueError("bank_csv has no rows")

    reps = bank.sort_values("qubo_N_total").head(representative_count).copy()
    summary = {
        "sample_count": int(len(bank)),
        "representative_count": int(len(reps)),
        "logical_n_total": {
            "min": int(bank["qubo_N_total"].min()),
            "median": float(bank["qubo_N_total"].median()),
            "max": int(bank["qubo_N_total"].max()),
        },
        "ancilla_breakdown": {
            "Achain_median": float(bank["qubo_Achain"].median()),
            "Axor_median": float(bank["qubo_Axor"].median()),
            "Aenc_median": float(bank["qubo_Aenc"].median()),
        },
        "embedding_attempted": False,
        "embedding_backend": None,
        "embedding_summary": {
            "success_count": 0,
            "failure_count": int(len(reps)),
            "mean_chain_length": None,
            "max_chain_length": None,
            "mean_physical_qubits": None,
        },
        "notes": [],
    }

    # Optional embedding probe if available.
    try:
        import minorminer  # type: ignore
        import networkx as nx  # type: ignore
        import dwave_networkx as dnx  # type: ignore

        summary["embedding_attempted"] = True
        summary["embedding_backend"] = "minorminer+dwave_networkx.pegasus_graph(16)"
        target = dnx.pegasus_graph(16)
        chain_lengths: list[int] = []
        phys_sizes: list[int] = []
        success = 0
        fail = 0

        for row in reps.itertuples(index=False):
            n = int(row.qubo_N_total)
            # Conservative surrogate: sparse Erdos-Renyi with modest density.
            source = nx.erdos_renyi_graph(n=n, p=0.15, seed=42)
            emb = minorminer.find_embedding(source.edges(), target.edges())
            if not emb:
                fail += 1
                continue
            success += 1
            lengths = [len(chain) for chain in emb.values()]
            chain_lengths.extend(lengths)
            phys_sizes.append(sum(lengths))

        summary["embedding_summary"] = {
            "success_count": int(success),
            "failure_count": int(fail),
            "mean_chain_length": float(sum(chain_lengths) / len(chain_lengths)) if chain_lengths else None,
            "max_chain_length": int(max(chain_lengths)) if chain_lengths else None,
            "mean_physical_qubits": float(sum(phys_sizes) / len(phys_sizes)) if phys_sizes else None,
        }
        summary["notes"].append(
            "Embedding uses surrogate random graph per logical size; treat as screening signal, not final embedding guarantee."
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        summary["notes"].append(f"Embedding probe skipped: {exc.__class__.__name__}")

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build pre-QPU feasibility report")
    parser.add_argument("--bank-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--representative-count", type=int, default=12)
    args = parser.parse_args()
    build_pre_qpu_feasibility_report(
        bank_csv=args.bank_csv,
        out_json=args.out_json,
        representative_count=int(args.representative_count),
    )


if __name__ == "__main__":
    _main()

