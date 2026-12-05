"""Cross-layer feature taxonomy and leakage-free device-network signal builders."""

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

FEATURE_MODES = ("transaction_only", "device_network_only", "combined")

TRANSACTION_BASE_COLS: Tuple[str, ...] = (
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
)

DEVICE_IDENTITY_BASE_COLS = ("DeviceType", "DeviceInfo")


def is_device_network_column(col: str) -> bool:
    """Return True if ``col`` belongs strictly to device or application-network identity telemetry."""
    if col in DEVICE_IDENTITY_BASE_COLS:
        return True
    if col.startswith("id_") and col[3:].isdigit():
        return True
    if col.startswith("dn_"):
        return True
    return False


def is_transaction_column(col: str) -> bool:
    """Return True if ``col`` belongs to core transaction/card/email/Vesta attributes."""
    if col in TRANSACTION_BASE_COLS:
        return True
    if col.startswith("tx_"):
        return True
    for prefix in ("C", "D", "M", "V"):
        if col.startswith(prefix) and col[1:].isdigit():
            return True
    return False


def select_feature_columns(all_columns: Iterable[str], mode: str) -> List[str]:
    """Select feature columns for an ablation mode without including target or time IDs."""
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {FEATURE_MODES}")

    excluded: Set[str] = {"TransactionID", "TransactionDT", "isFraud"}
    selected: List[str] = []
    for col in all_columns:
        if col in excluded:
            continue
        is_dn = is_device_network_column(col)
        is_tx = is_transaction_column(col)
        if mode == "transaction_only" and is_tx:
            selected.append(col)
        elif mode == "device_network_only" and is_dn:
            selected.append(col)
        elif mode == "combined" and (is_tx or is_dn):
            selected.append(col)
    return selected


def compute_causal_entity_velocity(
    timestamps: Sequence[float],
    entity_keys: Sequence[str],
    lookback_seconds: float = 86400.0,
) -> List[int]:
    """Count prior occurrences of each entity within ``lookback_seconds`` strictly before ``t``.

    Inputs need not be pre-sorted; outputs align with the original index order and
    guarantee zero future leakage (ties in timestamp are excluded).
    """
    if len(timestamps) != len(entity_keys):
        raise ValueError("timestamps and entity_keys must have identical length")
    if lookback_seconds <= 0:
        raise ValueError("lookback_seconds must be positive")

    order = sorted(range(len(timestamps)), key=lambda idx: timestamps[idx])
    history: Dict[str, List[float]] = defaultdict(list)
    counts = [0] * len(timestamps)

    # Process records in groups sharing the exact same timestamp so ties never leak.
    i = 0
    n = len(order)
    while i < n:
        current_t = timestamps[order[i]]
        j = i
        while j < n and timestamps[order[j]] == current_t:
            j += 1

        cutoff = current_t - lookback_seconds
        for k in range(i, j):
            idx = order[k]
            key = entity_keys[idx]
            if not key:
                counts[idx] = 0
                continue
            prev_times = [t for t in history[key] if t >= cutoff]
            history[key] = prev_times
            counts[idx] = len(prev_times)

        for k in range(i, j):
            idx = order[k]
            key = entity_keys[idx]
            if key:
                history[key].append(current_t)

        i = j

    return counts
