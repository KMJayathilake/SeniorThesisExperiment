"""Stage metrics and provenance for postprocessing experiments."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from postprocess.types import PostprocessReport, StageTiming


@dataclass
class MetricsCollector:
    """Accumulate counters while the pipeline runs."""

    raw_count: int = 0
    after_chain_repair: int = 0
    after_dedup: int = 0
    after_steepest: int = 0
    after_mqc: int = 0
    after_rmqc: int = 0
    unique_before_mqc: int = 0
    timings: list[StageTiming] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)

    def time_stage(self, name: str) -> Any:
        return _StageTimer(self, name)


class _StageTimer:
    def __init__(self, coll: MetricsCollector, name: str) -> None:
        self._coll = coll
        self._name = name
        self._t0 = 0.0

    def __enter__(self) -> None:
        self._t0 = time.perf_counter()

    def __exit__(self, *args: Any) -> None:
        dt = (time.perf_counter() - self._t0) * 1000.0
        self._coll.timings.append(StageTiming(stage=self._name, duration_ms=float(dt)))


def report_from_collector(
    coll: MetricsCollector,
    *,
    winner: Any,
    ranked: list[Any],
    legacy_eval: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None = None,
) -> PostprocessReport:
    return PostprocessReport(
        raw_sample_count=int(coll.raw_count),
        after_chain_repair_count=int(coll.after_chain_repair),
        after_dedup_count=int(coll.after_dedup),
        after_steepest_count=int(coll.after_steepest),
        after_mqc_count=int(coll.after_mqc),
        after_rmqc_count=int(coll.after_rmqc),
        winner=winner,
        ranked=ranked,
        timings=list(coll.timings),
        diagnostics={**(diagnostics or {}), **coll.extras},
        legacy_eval=legacy_eval,
    )
