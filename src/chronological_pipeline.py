"""Leakage-free chronological windowing and imbalance-aware evaluation helpers."""

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class BinaryMetrics:
    """Imbalance-aware binary classification metrics."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    mcc: float
    fpr: float


def make_chronological_windows(
    timestamps: Sequence[float],
    n_windows: int,
) -> List[List[int]]:
    """Partition sample indices into ``n_windows`` strictly time-ordered windows.

    Args:
        timestamps: Sequence of numeric timestamps for each record.
        n_windows: Number of chronological windows (>= 2).

    Returns:
        List of index lists ordered from earliest to latest timestamps.
    """
    if n_windows < 2:
        raise ValueError("n_windows must be at least 2")
    n_samples = len(timestamps)
    if n_samples < n_windows:
        raise ValueError("Number of samples must be >= n_windows")

    sorted_indices = sorted(range(n_samples), key=lambda idx: timestamps[idx])
    base_size, remainder = divmod(n_samples, n_windows)
    windows: List[List[int]] = []
    start = 0
    for w in range(n_windows):
        size = base_size + (1 if w < remainder else 0)
        windows.append(sorted_indices[start : start + size])
        start += size
    return windows


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute precision, recall, F1, MCC, and FPR at a fixed probability threshold."""
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have identical length")
    if not y_true:
        raise ValueError("y_true must be non-empty")

    tp = fp = tn = fn = 0
    for label, prob in zip(y_true, y_prob):
        pred = 1 if prob >= threshold else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    return BinaryMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mcc=mcc,
        fpr=fpr,
    )


def recall_at_target_fpr(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    target_fpr: float = 0.02,
) -> float:
    """Compute recall at the exact empirical threshold matching ``target_fpr`` on negatives."""
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have identical length")
    pos_scores = [float(p) for y, p in zip(y_true, y_prob) if y == 1]
    neg_scores = sorted(float(p) for y, p in zip(y_true, y_prob) if y == 0)
    if not pos_scores or not neg_scores:
        return 0.0
    neg_count = len(neg_scores)
    # Match (1 - target_fpr) quantile on negative scores cleanly with strict >=
    k = max(0, min(neg_count - 1, int(math.floor((1.0 - target_fpr) * (neg_count - 1)))))
    cutoff = neg_scores[k]
    hits = sum(1 for p in pos_scores if p >= cutoff)
    return hits / len(pos_scores)
