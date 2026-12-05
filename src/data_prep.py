"""Dataset loading, synthetic drift fixture, and leakage-free preprocessing."""

import gc
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.feature_taxonomy import (
    compute_causal_entity_velocity,
    is_device_network_column,
)


def _downcast_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns in-place to reduce memory footprint on large tables."""
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == np.float64:
            df[col] = df[col].astype(np.float32)
        elif dtype == np.int64:
            df[col] = df[col].astype(np.int32)
    return df


def derive_device_network_signals(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """Derive leakage-free device and network identity signals strictly causally."""
    out = df if inplace else df.copy()
    dn_raw_cols = [c for c in out.columns if is_device_network_column(c) and not c.startswith("dn_")]
    derived: Dict[str, np.ndarray] = {}

    if dn_raw_cols:
        missing_counts = out[dn_raw_cols].isna().sum(axis=1).to_numpy(dtype=np.int32)
        derived["dn_identity_missing_count"] = missing_counts
        derived["dn_has_identity"] = (missing_counts < len(dn_raw_cols)).astype(np.int8)
    else:
        derived["dn_identity_missing_count"] = np.zeros(len(out), dtype=np.int32)
        derived["dn_has_identity"] = np.zeros(len(out), dtype=np.int8)

    if "DeviceType" in out.columns:
        derived["dn_is_mobile"] = (
            out["DeviceType"].astype(str).str.lower() == "mobile"
        ).to_numpy(dtype=np.int8)
    else:
        derived["dn_is_mobile"] = np.zeros(len(out), dtype=np.int8)

    if "P_emaildomain" in out.columns and "R_emaildomain" in out.columns:
        p_dom = out["P_emaildomain"].fillna("").astype(str)
        r_dom = out["R_emaildomain"].fillna("").astype(str)
        derived["tx_email_domain_mismatch"] = (
            (p_dom != "") & (r_dom != "") & (p_dom != r_dom)
        ).to_numpy(dtype=np.int8)
    else:
        derived["tx_email_domain_mismatch"] = np.zeros(len(out), dtype=np.int8)

    timestamps = out["TransactionDT"].astype(float).tolist()
    if "DeviceInfo" in out.columns:
        dev_keys = out["DeviceInfo"].fillna("").astype(str).tolist()
        derived["dn_device_velocity_24h"] = np.array(
            compute_causal_entity_velocity(timestamps, dev_keys, lookback_seconds=86400.0),
            dtype=np.int32,
        )
    else:
        derived["dn_device_velocity_24h"] = np.zeros(len(out), dtype=np.int32)

    if "card1" in out.columns:
        card_keys = out["card1"].fillna("").astype(str).tolist()
        derived["tx_card_velocity_24h"] = np.array(
            compute_causal_entity_velocity(timestamps, card_keys, lookback_seconds=86400.0),
            dtype=np.int32,
        )
    else:
        derived["tx_card_velocity_24h"] = np.zeros(len(out), dtype=np.int32)

    return pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)


def load_ieee_cis_data(
    raw_dir: Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load IEEE-CIS transaction + identity tables sorted chronologically by TransactionDT."""
    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"
    if not tx_path.exists():
        raise FileNotFoundError(
            f"Missing {tx_path}. Place IEEE-CIS train_transaction.csv and train_identity.csv in {raw_dir}."
        )

    cache_name = f"ieee_cis_prepared_v2_{max_rows}.parquet" if max_rows else "ieee_cis_prepared_v2.parquet"
    cache_candidates = [Path("data/processed") / cache_name, raw_dir.parent / "processed" / cache_name]
    for candidate in cache_candidates:
        if candidate.exists():
            return pd.read_parquet(candidate)

    chunks: List[pd.DataFrame] = []
    remaining = max_rows
    for chunk in pd.read_csv(tx_path, chunksize=100_000, low_memory=False):
        if remaining is not None:
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining]
            remaining -= len(chunk)
        chunks.append(_downcast_frame(chunk))

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    if id_path.exists():
        id_df = _downcast_frame(pd.read_csv(id_path, low_memory=False))
        df = df.merge(id_df, on="TransactionID", how="left")
        del id_df
        gc.collect()

    df.sort_values("TransactionDT", kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df = derive_device_network_signals(df, inplace=True)
    gc.collect()

    for candidate in cache_candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(candidate, index=False)
            break
        except Exception:
            continue
    return df


def generate_synthetic_ieee_cis(n_rows: int = 3600, seed: int = 42) -> pd.DataFrame:
    """Create a realistic IEEE-CIS-schema synthetic dataset with temporal concept drift."""
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.uniform(86400, 86400 * 180, size=n_rows))
    progress = np.linspace(0.0, 1.0, n_rows)

    tx_amt = rng.lognormal(mean=4.2, sigma=0.9, size=n_rows).round(2)
    product_cd = rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.6, 0.18, 0.1, 0.07, 0.05])
    card1 = rng.integers(1000, 1800, size=n_rows)
    card4 = rng.choice(["visa", "mastercard", "discover"], size=n_rows, p=[0.65, 0.3, 0.05])
    p_email = rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "proton.me"], size=n_rows, p=[0.55, 0.25, 0.15, 0.05])
    r_email = np.where(rng.random(n_rows) < 0.78, p_email, "temp-mail.org")

    has_id = rng.random(n_rows) < (0.35 + 0.25 * progress)

    def _masked_choice(values: np.ndarray) -> pd.Series:
        return pd.Series(values, dtype="object").where(has_id, np.nan)

    device_type = _masked_choice(rng.choice(["desktop", "mobile"], size=n_rows, p=[0.45, 0.55]))
    device_pool = [f"SM-G99{i}" for i in range(15)] + ["Windows", "iOS Device", "Android-Proxy"]
    device_info = _masked_choice(rng.choice(device_pool, size=n_rows))
    id_01 = np.where(has_id, rng.normal(-5.0, 6.0, size=n_rows), np.nan)
    id_12 = _masked_choice(rng.choice(["Found", "NotFound"], size=n_rows, p=[0.7, 0.3]))
    id_31 = _masked_choice(rng.choice(["chrome 120", "safari", "firefox", "headless"], size=n_rows, p=[0.5, 0.25, 0.15, 0.1]))
    v1 = rng.normal(0.0, 1.0, size=n_rows)
    v2 = rng.normal(0.0, 1.0, size=n_rows)

    # Concept drift: early period fraud relies on high amount & V1; later period shifts to mobile/headless/mismatch.
    early_logit = -4.0 + 0.008 * tx_amt + 1.4 * (v1 > 1.3)
    late_logit = (
        -4.2
        + 1.8 * (device_info == "Android-Proxy")
        + 1.5 * (id_31 == "headless")
        + 1.2 * (p_email != r_email)
        + 0.7 * (id_12 == "NotFound")
    )
    logit = (1.0 - progress) * early_logit + progress * late_logit + rng.normal(0, 0.35, size=n_rows)
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(n_rows) < prob).astype(np.int8)

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n_rows + 1),
            "TransactionDT": timestamps,
            "TransactionAmt": tx_amt,
            "ProductCD": product_cd,
            "card1": card1,
            "card4": card4,
            "P_emaildomain": p_email,
            "R_emaildomain": r_email,
            "DeviceType": device_type,
            "DeviceInfo": device_info,
            "id_01": id_01,
            "id_12": id_12,
            "id_31": id_31,
            "V1": v1,
            "V2": v2,
            "isFraud": is_fraud,
        }
    )
    return derive_device_network_signals(df)


def fit_transform_preprocessor(
    train_df: pd.DataFrame,
    eval_dfs: Sequence[pd.DataFrame],
    feature_cols: Sequence[str],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Fit median imputation and ordinal encoding strictly on ``train_df``."""
    num_cols = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(train_df[c])
    ]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    medians: Dict[str, float] = {}
    for c in num_cols:
        med = train_df[c].median()
        medians[c] = float(0.0 if pd.isna(med) else med)

    cat_maps: Dict[str, Dict[str, int]] = {}
    for c in cat_cols:
        cats = train_df[c].dropna().astype(str).unique().tolist()
        cat_maps[c] = {val: idx for idx, val in enumerate(sorted(cats))}

    def _transform(frame: pd.DataFrame) -> np.ndarray:
        arrays: List[np.ndarray] = []
        for c in feature_cols:
            if c in medians:
                col_arr = pd.to_numeric(frame[c], errors="coerce").fillna(medians[c]).to_numpy(dtype=np.float32)
            else:
                col_arr = (
                    frame[c]
                    .fillna("__MISSING__")
                    .astype(str)
                    .map(cat_maps[c])
                    .fillna(-1)
                    .to_numpy(dtype=np.float32)
                )
            arrays.append(col_arr)
        return np.column_stack(arrays) if arrays else np.empty((len(frame), 0), dtype=np.float32)

    return _transform(train_df), [_transform(edf) for edf in eval_dfs]
