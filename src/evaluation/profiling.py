"""Inference latency (mean, median, p95) and peak memory profiling."""

from __future__ import annotations

import resource
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence

import numpy as np


def profile_inference(
    predict_fn: Callable[[Any], Any],
    inputs: Sequence[Any],
    warmup_runs: int = 5,
) -> Dict[str, float]:
    """Measure per-item inference latency (ms) and peak Python memory allocation (MB)."""
    if len(inputs) == 0:
        raise ValueError("Cannot profile empty input sequence.")

    for i in range(min(warmup_runs, len(inputs))):
        predict_fn(inputs[i])

    tracemalloc.start()
    latencies_ms: List[float] = []
    for item in inputs:
        t0 = time.perf_counter()
        predict_fn(item)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    arr = np.asarray(latencies_ms, dtype=np.float64)

    return {
        "n_runs": int(len(arr)),
        "latency_mean_ms": float(np.mean(arr)),
        "latency_median_ms": float(np.median(arr)),
        "latency_p95_ms": float(np.percentile(arr, 95.0)),
        "latency_std_ms": float(np.std(arr)),
        "tracemalloc_current_mb": float(current_bytes / (1024.0 * 1024.0)),
        "tracemalloc_peak_mb": float(peak_bytes / (1024.0 * 1024.0)),
        "process_max_rss_mb": float(rss_kb / 1024.0),
    }
