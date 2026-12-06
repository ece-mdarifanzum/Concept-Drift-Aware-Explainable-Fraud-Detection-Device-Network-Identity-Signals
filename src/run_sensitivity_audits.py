"""Run memory-safe sensitivity audits: label-delay (d=1,2,4), matched 2%-FPR recall, and bootstrap SHAP refit control."""

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.chronological_pipeline import (
    compute_binary_metrics,
    make_chronological_windows,
    recall_at_target_fpr,
)
from src.data_prep import fit_transform_preprocessor, load_ieee_cis_data
from src.drift_runner import (
    _compute_mean_abs_shap,
    build_model,
    calibrate_threshold_at_fpr,
)
from src.feature_taxonomy import select_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run label-delay, equal-FPR, and SHAP bootstrap refit audits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/ieee_cis"))
    parser.add_argument("--n-windows", type=int, default=12)
    parser.add_argument("--train-windows", type=int, default=3)
    return parser.parse_args()


def compute_window_diagnostics(window_dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Compute per-window fraud prevalence, identity-logging rate, and M4 missingness."""
    rows: List[Dict[str, Any]] = []
    for idx, wdf in enumerate(window_dfs):
        rows.append(
            {
                "window_id": idx,
                "n_samples": len(wdf),
                "fraud_rate": float(wdf["isFraud"].mean()),
                "id_logged_rate": float(wdf["dn_has_identity"].mean()) if "dn_has_identity" in wdf else 0.0,
                "M4_missing_rate": float(wdf["M4"].isna().mean()) if "M4" in wdf else float("nan"),
                "dn_device_vel_mean": float(wdf["dn_device_velocity_24h"].mean()) if "dn_device_velocity_24h" in wdf else 0.0,
                "tx_card_vel_mean": float(wdf["tx_card_velocity_24h"].mean()) if "tx_card_velocity_24h" in wdf else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_delay_and_fpr_audit(
    window_dfs: List[pd.DataFrame],
    feat_cols: List[str],
    target_col: str,
    train_windows: int,
    seeds: List[int],
) -> pd.DataFrame:
    """Evaluate static, expanding, and sliding LightGBM for d in (1,2,4) fitting once per unique slice."""
    n_win = len(window_dfs)
    # Collect unique (train_indices, val_idx) -> list of (delay, strategy, test_idx)
    schedule: Dict[Tuple[Tuple[int, ...], int], List[Tuple[int, str, int]]] = {}
    for delay in (1, 2, 4):
        first_test = train_windows + 1 + delay
        for test_idx in range(first_test, n_win):
            # Static always uses initial [0..train_windows-1], val=train_windows
            st_key = (tuple(range(train_windows)), train_windows)
            schedule.setdefault(st_key, []).append((delay, "static", test_idx))
            if test_idx == first_test:
                schedule.setdefault(st_key, []).append((delay, "expanding_window", test_idx))
                schedule.setdefault(st_key, []).append((delay, "sliding_window", test_idx))
            else:
                val_idx = test_idx - 1 - delay
                exp_tr = tuple(range(0, val_idx))
                sld_tr = tuple(range(max(0, val_idx - train_windows), val_idx))
                schedule.setdefault((exp_tr, val_idx), []).append((delay, "expanding_window", test_idx))
                schedule.setdefault((sld_tr, val_idx), []).append((delay, "sliding_window", test_idx))

    rows: List[Dict[str, Any]] = []
    for (train_tup, val_idx), jobs in sorted(schedule.items()):
        unique_tests = sorted({t for _, _, t in jobs})
        train_df = pd.concat([window_dfs[i] for i in train_tup], ignore_index=True)
        eval_frames = [window_dfs[val_idx]] + [window_dfs[t] for t in unique_tests]
        x_tr, eval_mats = fit_transform_preprocessor(train_df, eval_frames, feat_cols)
        y_tr = train_df[target_col].to_numpy(dtype=np.int32)
        del train_df
        x_val, y_val = eval_mats[0], eval_frames[0][target_col].to_numpy(dtype=np.int32)
        test_map = {t: (mat, frm[target_col].to_numpy(dtype=np.int32)) for t, mat, frm in zip(unique_tests, eval_mats[1:], eval_frames[1:])}
        spw = float(np.sum(y_tr == 0) / max(int(np.sum(y_tr == 1)), 1))

        for seed in seeds:
            model = build_model("lightgbm", seed=seed, scale_pos_weight=spw)
            model.fit(x_tr, y_tr)
            val_probs = model.predict_proba(x_val)[:, 1]
            thresh = calibrate_threshold_at_fpr(y_val, val_probs, target_fpr=0.02)

            # Predict once per unique test window
            preds_cache: Dict[int, Tuple[float, float, float, float, float, float]] = {}
            for t in unique_tests:
                x_te, y_te = test_map[t]
                probs = model.predict_proba(x_te)[:, 1]
                pr = float(average_precision_score(y_te, probs))
                roc = float(roc_auc_score(y_te, probs))
                bm = compute_binary_metrics(y_te.tolist(), probs.tolist(), threshold=thresh)
                eq_rec = recall_at_target_fpr(y_te.tolist(), probs.tolist(), target_fpr=0.02)
                preds_cache[t] = (pr, roc, bm.mcc, bm.recall, bm.fpr, eq_rec)

            for delay, strategy, t in jobs:
                pr, roc, mcc, rec, fpr, eq_rec = preds_cache[t]
                rows.append(
                    {
                        "label_delay_windows": delay,
                        "strategy": strategy,
                        "seed": seed,
                        "window_id": t,
                        "pr_auc": pr,
                        "roc_auc": roc,
                        "mcc": mcc,
                        "recall": rec,
                        "fpr": fpr,
                        "recall_at_2pct_fpr": eq_rec,
                    }
                )
        del x_tr, x_val, eval_mats, test_map
        gc.collect()
        print(f"[AUDIT] Completed slice train={train_tup[0]}..{train_tup[-1]} val={val_idx} tests={unique_tests}", flush=True)
    return pd.DataFrame(rows)


def run_bootstrap_refit_shap(
    window_dfs: List[pd.DataFrame],
    feat_cols: List[str],
    target_col: str,
    n_boot: int = 5,
) -> pd.DataFrame:
    """Quantify within-window SHAP variation from bootstrap refitting vs. cross-time refitting."""
    slices = [
        ("W0..W2_eval_W5", [0, 1, 2], 5),
        ("W6..W8_eval_W11", [6, 7, 8], 11),
    ]
    rows: List[Dict[str, Any]] = []
    for label, train_idxs, eval_idx in slices:
        train_df = pd.concat([window_dfs[i] for i in train_idxs], ignore_index=True)
        eval_df = window_dfs[eval_idx]
        x_tr, [x_ev] = fit_transform_preprocessor(train_df, [eval_df], feat_cols)
        y_tr = train_df[target_col].to_numpy(dtype=np.int32)
        y_ev = eval_df[target_col].to_numpy(dtype=np.int32)
        del train_df
        for b in range(n_boot):
            rng = np.random.default_rng(1000 + b)
            sub_idx = rng.choice(len(x_tr), size=int(0.8 * len(x_tr)), replace=False)
            xb, yb = x_tr[sub_idx], y_tr[sub_idx]
            spw = float(np.sum(yb == 0) / max(int(np.sum(yb == 1)), 1))
            model = build_model("lightgbm", seed=42 + b, scale_pos_weight=spw)
            model.fit(xb, yb)
            smap = _compute_mean_abs_shap(model, x_ev, y_ev, feat_cols, seed=42, sample_size=1000)
            if smap:
                for feat, val in smap.items():
                    rows.append({"slice": label, "boot": b, "feature": feat, "mean_abs_shap": val})
        del x_tr, x_ev
        gc.collect()
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_ieee_cis_data(args.data_dir)
    idx_windows = make_chronological_windows(df["TransactionDT"].tolist(), n_windows=args.n_windows)
    window_dfs = [df.iloc[idxs].reset_index(drop=True) for idxs in idx_windows]
    feat_cols = select_feature_columns(list(df.columns), "combined")
    del df
    gc.collect()

    diag_df = compute_window_diagnostics(window_dfs)
    diag_df.to_csv(args.output_dir / "window_diagnostics.csv", index=False)

    seeds = [42, 101, 202, 303, 404]
    sens_df = run_delay_and_fpr_audit(window_dfs, feat_cols, "isFraud", args.train_windows, seeds)
    sens_df.to_csv(args.output_dir / "delay_and_fpr_sensitivity.csv", index=False)

    print("\n=== EQUAL-FPR RECALL (W6..W11, d=1) ===")
    d1 = sens_df[(sens_df["label_delay_windows"] == 1) & (sens_df["window_id"] >= 6)]
    print(d1.groupby("strategy")[["pr_auc", "mcc", "recall", "fpr", "recall_at_2pct_fpr"]].mean().round(4).to_string())

    print("\n=== DELAY SENSITIVITY (COMMON LATE WINDOWS W8..W11) ===")
    common = sens_df[sens_df["window_id"] >= 8]
    print(
        common.groupby(["label_delay_windows", "strategy"], as_index=False)[
            ["pr_auc", "mcc", "recall", "fpr", "recall_at_2pct_fpr"]
        ]
        .mean()
        .round(4)
        .to_string(index=False)
    )

    boot_df = run_bootstrap_refit_shap(window_dfs, feat_cols, "isFraud", n_boot=5)
    boot_df.to_csv(args.output_dir / "shap_refit_control.csv", index=False)
    print("\n=== WITHIN-WINDOW BOOTSTRAP REFIT SHAP CONTROL ===")
    piv = boot_df.pivot_table(index="feature", columns="slice", values="mean_abs_shap", aggfunc=["mean", "std"])
    for f in ("M4", "C5", "C14", "dn_device_velocity_24h", "V70", "addr1"):
        if f in piv.index:
            m1, s1 = piv.loc[f, ("mean", "W0..W2_eval_W5")], piv.loc[f, ("std", "W0..W2_eval_W5")]
            m2, s2 = piv.loc[f, ("mean", "W6..W8_eval_W11")], piv.loc[f, ("std", "W6..W8_eval_W11")]
            print(f"{f:24s}: W0..W2={m1:.4f}+/-{s1:.4f} | W6..W8={m2:.4f}+/-{s2:.4f} | diff={m2-m1:+.4f}")


if __name__ == "__main__":
    main()
