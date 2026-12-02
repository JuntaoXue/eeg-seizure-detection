"""Window-level and event-level seizure-detection metrics."""
from __future__ import annotations

import numpy as np


def smooth(prob: np.ndarray, k: int) -> np.ndarray:
    """Centered moving average over k consecutive windows (k=1: no smoothing)."""
    if k <= 1 or len(prob) == 0:
        return prob
    pad = np.pad(prob, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def detections(alarm: np.ndarray, win_s: float, stride_s: float) -> list[tuple[float, float]]:
    """Merge runs of consecutive positive windows into (start_s, end_s) events."""
    events, start = [], None
    for i, a in enumerate(np.append(alarm, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            events.append((start * stride_s, (i - 1) * stride_s + win_s))
            start = None
    return events


def event_metrics(events: list[tuple[float, float]], seizures: list[tuple[int, int]]) -> dict:
    """Seizures hit by any event, false-alarm events, and onset latency per detected seizure."""
    detected, latencies = 0, []
    for s, e in seizures:
        hits = [a for a, b in events if a < e and b > s]
        if hits:
            detected += 1
            latencies.append(max(0.0, min(hits) - s))
    fp = sum(not any(a < e and b > s for s, e in seizures) for a, b in events)
    return {"n_seizures": len(seizures), "detected": detected, "false_alarms": fp, "latencies": latencies}


def window_metrics(y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    both = len(np.unique(y)) == 2
    return {
        "auroc": float(roc_auc_score(y, prob)) if both else float("nan"),
        "auprc": float(average_precision_score(y, prob)) if both else float("nan"),
        "sensitivity": sens,
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": prec,
        "f1": 2 * prec * sens / (prec + sens) if tp else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
