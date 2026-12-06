"""CLI runner for IEEE-CIS concept-drift, device-network ablation, stats, and plots."""

import argparse
from dataclasses import asdict
import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

from src.chronological_pipeline import make_chronological_windows
from src.data_prep import generate_synthetic_ieee_cis, load_ieee_cis_data
from src.drift_runner import (
    DRIFT_STRATEGIES,
    available_model_names,
    run_chronological_strategy,
)
from src.feature_taxonomy import FEATURE_MODES, select_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run chronological concept-drift & device-network fraud experiments."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run on synthetic IEEE-CIS-schema drift fixture.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick local runs.")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of models to evaluate.")
    return parser.parse_args()


def _paired_wilcoxon(
    sub_a: pd.DataFrame,
    sub_b: pd.DataFrame,
    metric_col: str = "pr_auc",
    min_window_id: int = 0,
) -> float:
    """Run paired Wilcoxon signed-rank test aligned by (seed, window_id)."""
    a = sub_a[sub_a["window_id"] >= min_window_id].sort_values(["seed", "window_id"])
    b = sub_b[sub_b["window_id"] >= min_window_id].sort_values(["seed", "window_id"])
    if len(a) != len(b) or len(a) < 5:
        return float("nan")
    vals_a = a[metric_col].to_numpy()
    vals_b = b[metric_col].to_numpy()
    valid = ~(np.isnan(vals_a) | np.isnan(vals_b))
    if np.sum(valid) < 5:
        return float("nan")
    diff = vals_a[valid] - vals_b[valid]
    if not np.any(diff != 0):
        return 1.0
    _, p_val = wilcoxon(diff)
    return float(p_val)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment, preserving NaNs."""
    indexed = [(i, p) for i, p in enumerate(p_values) if not np.isnan(p)]
    if not indexed:
        return [float("nan")] * len(p_values)
    m = len(indexed)
    indexed.sort(key=lambda x: x[1])
    adjusted = [float("nan")] * len(p_values)
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _window_mean_wilcoxon(
    sub_a: pd.DataFrame,
    sub_b: pd.DataFrame,
    metric_col: str = "pr_auc",
    min_window_id: int = 0,
) -> Tuple[float, str]:
    """Run paired Wilcoxon across window-level seed means to avoid seed pseudo-replication."""
    a = sub_a[sub_a["window_id"] >= min_window_id].groupby("window_id", as_index=False)[metric_col].mean()
    b = sub_b[sub_b["window_id"] >= min_window_id].groupby("window_id", as_index=False)[metric_col].mean()
    merged = a.merge(b, on="window_id", suffixes=("_a", "_b")).dropna()
    n_win = len(merged)
    if n_win == 0:
        return float("nan"), "0/0"
    diff = (merged[f"{metric_col}_a"] - merged[f"{metric_col}_b"]).to_numpy()
    wins = int(np.sum(diff > 0))
    win_str = f"{wins}/{n_win}"
    if n_win < 5:
        return float("nan"), win_str
    if not np.any(diff != 0):
        return 1.0, win_str
    _, p_val = wilcoxon(diff)
    return float(p_val), win_str


def summarize_and_test(window_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Mean +/- Std across seeds/windows and run Holm-adjusted Wilcoxon tests."""
    group_cols = ["strategy", "feature_mode", "model_name"]
    agg = (
        window_df.groupby(group_cols, as_index=False)
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            mcc_mean=("mcc", "mean"),
            mcc_std=("mcc", "std"),
            f1_mean=("f1", "mean"),
            recall_mean=("recall", "mean"),
            fpr_mean=("fpr", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            pr_auc_id_logged_mean=("pr_auc_id_logged", "mean"),
            roc_auc_id_logged_mean=("roc_auc_id_logged", "mean"),
            latency_ms_mean=("latency_ms_per_tx", "mean"),
            single_tx_latency_ms_mean=("single_tx_latency_ms", "mean"),
            feature_psi_max_mean=("feature_psi_max", "mean"),
            retrains_max=("retrain_count", "max"),
        )
    )

    p_vs_tx: List[float] = []
    p_id_vs_tx: List[float] = []
    p_vs_static: List[float] = []
    win_p_vs_static: List[float] = []
    win_p_vs_tx: List[float] = []
    win_rates_vs_static: List[str] = []

    first_w = int(window_df["window_id"].min()) if not window_df.empty else 3
    for _, row in agg.iterrows():
        cur = window_df[
            (window_df["strategy"] == row["strategy"])
            & (window_df["model_name"] == row["model_name"])
            & (window_df["feature_mode"] == row["feature_mode"])
        ]
        if row["feature_mode"] == "combined":
            tx_base = window_df[
                (window_df["strategy"] == row["strategy"])
                & (window_df["model_name"] == row["model_name"])
                & (window_df["feature_mode"] == "transaction_only")
            ]
            p_vs_tx.append(_paired_wilcoxon(cur, tx_base, metric_col="pr_auc"))
            p_id_vs_tx.append(_paired_wilcoxon(cur, tx_base, metric_col="pr_auc_id_logged"))
            wp_tx, _ = _window_mean_wilcoxon(cur, tx_base, metric_col="pr_auc")
            win_p_vs_tx.append(wp_tx)
        else:
            p_vs_tx.append(float("nan"))
            p_id_vs_tx.append(float("nan"))
            win_p_vs_tx.append(float("nan"))

        if row["strategy"] != "static":
            st_base = window_df[
                (window_df["strategy"] == "static")
                & (window_df["model_name"] == row["model_name"])
                & (window_df["feature_mode"] == row["feature_mode"])
            ]
            # Exclude first_w where static and adaptive models share identical initial fit
            p_vs_static.append(_paired_wilcoxon(cur, st_base, metric_col="pr_auc", min_window_id=first_w + 1))
            wp_st, wr_st = _window_mean_wilcoxon(cur, st_base, metric_col="pr_auc", min_window_id=first_w + 1)
            win_p_vs_static.append(wp_st)
            win_rates_vs_static.append(wr_st)
        else:
            p_vs_static.append(float("nan"))
            win_p_vs_static.append(float("nan"))
            win_rates_vs_static.append("--")

    agg["wilcoxon_p_vs_tx_only"] = p_vs_tx
    agg["holm_p_vs_tx_only"] = holm_bonferroni(p_vs_tx)
    agg["win_holm_p_vs_tx_only"] = holm_bonferroni(win_p_vs_tx)
    agg["wilcoxon_p_id_logged_vs_tx"] = p_id_vs_tx
    agg["holm_p_id_logged_vs_tx"] = holm_bonferroni(p_id_vs_tx)
    agg["wilcoxon_p_vs_static"] = p_vs_static
    agg["holm_p_vs_static"] = holm_bonferroni(p_vs_static)
    agg["win_holm_p_vs_static"] = holm_bonferroni(win_p_vs_static)
    agg["win_rate_vs_static"] = win_rates_vs_static
    return agg.sort_values(["pr_auc_mean", "mcc_mean"], ascending=False).reset_index(drop=True)


def generate_figures(
    window_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    output_dir: Path,
    logged_summary_df: pd.DataFrame | None = None,
) -> None:
    """Create 300-DPI IEEE-ready plots for drift curves, ablations, and SHAP shift."""
    import matplotlib.pyplot as plt

    model_labels = {
        "lightgbm": "LightGBM",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "logistic_regression": "SGD-LR",
    }
    strat_labels = {
        "static": "Static",
        "expanding_window": "Expanding Window",
        "sliding_window": "Sliding Window",
        "feature_drift_triggered": "Feature+Score PSI",
    }
    mode_labels = {
        "combined": "Combined",
        "transaction_only": "Transaction-Only",
        "device_network_only": "Device-Network Only",
    }

    # 1. Concept drift curve (PR-AUC across chronological future windows for combined features)
    comb = window_df[window_df["feature_mode"] == "combined"]
    if not comb.empty:
        best_model = str(summary_df.iloc[0]["model_name"])
        sub = comb[comb["model_name"] == best_model]
        style_map = {
            "static": ("o", "-"),
            "expanding_window": ("^", "-."),
            "sliding_window": ("D", "-"),
            "feature_drift_triggered": ("s", "--"),
        }
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
        for strat in DRIFT_STRATEGIES:
            grp = sub[sub["strategy"] == strat]
            if grp.empty:
                continue
            marker, linestyle = style_map.get(strat, ("o", "-"))
            curve = grp.groupby("window_id")["pr_auc"].agg(["mean", "std"]).reset_index()
            ax.plot(
                curve["window_id"],
                curve["mean"],
                marker=marker,
                linestyle=linestyle,
                label=strat_labels.get(strat, strat),
            )
            if curve["std"].notna().any():
                ax.fill_between(
                    curve["window_id"],
                    curve["mean"] - curve["std"].fillna(0),
                    curve["mean"] + curve["std"].fillna(0),
                    alpha=0.12,
                )
        windows_sorted = sorted(int(w) for w in sub["window_id"].unique())
        ax.set_xticks(windows_sorted)
        ax.set_xticklabels([f"W{w}" for w in windows_sorted])
        ax.set_title(
            f"Chronological Concept Drift ({model_labels.get(best_model, best_model)}, Combined Features)"
        )
        ax.set_xlabel("Chronological Test Window")
        ax.set_ylabel("PR-AUC")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "fig_drift_curves.png")
        plt.close(fig)

    # 2. Feature ablation bar chart (global vs dedicated logged-only cohort)
    if not summary_df.empty:
        has_logged = logged_summary_df is not None and not logged_summary_df.empty
        ncols = 2 if has_logged else 1
        fig, axes = plt.subplots(1, ncols, figsize=(9.6 if has_logged else 6.8, 4.4), dpi=300, sharey=False)
        ax_list = list(axes) if has_logged else [axes]
        datasets = [(ax_list[0], summary_df, "(a) Global Cohort (All Traffic)")]
        if has_logged and logged_summary_df is not None:
            datasets.append((ax_list[1], logged_summary_df, "(b) Dedicated Logged-Only Models"))

        for ax_cur, cur_df, subtitle in datasets:
            piv = cur_df.pivot_table(
                index="model_name", columns="feature_mode", values="pr_auc_mean", aggfunc="max"
            )
            ordered_models = [
                m for m in ("lightgbm", "xgboost", "random_forest", "logistic_regression") if m in piv.index
            ]
            ordered_modes = [m for m in ("combined", "transaction_only", "device_network_only") if m in piv.columns]
            piv = piv.reindex(index=ordered_models, columns=ordered_modes)
            piv.index = [model_labels.get(str(m), str(m)) for m in piv.index]
            piv.columns = [mode_labels.get(str(c), str(c)) for c in piv.columns]
            piv.plot(kind="bar", ax=ax_cur, rot=0, legend=False)
            ax_cur.set_title(subtitle, pad=10)
            ax_cur.set_ylabel("PR-AUC")
            ax_cur.set_xlabel("Model")
            top_lim = max(0.56, float(piv.max().max()) * 1.15)
            ax_cur.set_ylim(0.0, top_lim)
            ax_cur.grid(True, axis="y", linestyle="--", alpha=0.4)

        handles, labels = ax_list[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Feature Mode",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3,
            frameon=True,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
        fig.savefig(output_dir / "fig_ablation_pr_auc.png")
        plt.close(fig)

    # 3. 5-Seed Static vs. Sliding-Window TreeSHAP side-by-side comparison
    if not shap_df.empty:
        target_model = "lightgbm" if "lightgbm" in shap_df["model_name"].values else str(shap_df["model_name"].iloc[0])
        sub_m = shap_df[shap_df["model_name"] == target_model]
        has_both = {"static", "sliding_window"}.issubset(set(sub_m["strategy"].unique()))
        if has_both:
            sl = sub_m[sub_m["strategy"] == "sliding_window"]
            st = sub_m[sub_m["strategy"] == "static"]
            early_w = int(sl["window_id"].min())
            late_w = int(sl["window_id"].max())
            sl_e = sl[sl["window_id"] == early_w].groupby("feature")["mean_abs_shap"].mean()
            sl_l = sl[sl["window_id"] == late_w].groupby("feature")["mean_abs_shap"].mean()
            st_e = st[st["window_id"] == early_w].groupby("feature")["mean_abs_shap"].mean()
            st_l = st[st["window_id"] == late_w].groupby("feature")["mean_abs_shap"].mean()
            top_feats = (sl_l - sl_e).abs().fillna(0).sort_values(ascending=False).head(10).index

            comp_st = pd.DataFrame(
                {f"W{early_w}": st_e.reindex(top_feats).fillna(0), f"W{late_w}": st_l.reindex(top_feats).fillna(0)}
            )
            comp_sl = pd.DataFrame(
                {f"W{early_w}": sl_e.reindex(top_feats).fillna(0), f"W{late_w}": sl_l.reindex(top_feats).fillna(0)}
            )
            fig, (ax_st, ax_sl) = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=300, sharey=True)
            comp_st.iloc[::-1].plot(kind="barh", ax=ax_st)
            comp_sl.iloc[::-1].plot(kind="barh", ax=ax_sl, legend=False)
            xmax = max(float(comp_st.max().max()), float(comp_sl.max().max())) * 1.12
            ax_st.set_xlim(0.0, xmax)
            ax_sl.set_xlim(0.0, xmax)
            ax_st.set_title(f"(a) Static Control ({model_labels.get(target_model, target_model)})")
            ax_sl.set_title(f"(b) Sliding Window ({model_labels.get(target_model, target_model)})")
            ax_st.set_xlabel("Mean |SHAP value|")
            ax_sl.set_xlabel("Mean |SHAP value|")
            ax_st.set_ylabel("Feature")
            ax_st.grid(True, axis="x", linestyle="--", alpha=0.4)
            ax_sl.grid(True, axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(output_dir / "fig_shap_drift.png")
            plt.close(fig)
        else:
            target_strat = "sliding_window" if "sliding_window" in sub_m["strategy"].values else str(sub_m["strategy"].iloc[0])
            sl = sub_m[sub_m["strategy"] == target_strat]
            if not sl.empty:
                early_w = int(sl["window_id"].min())
                late_w = int(sl["window_id"].max())
                early = sl[sl["window_id"] == early_w].groupby("feature")["mean_abs_shap"].mean()
                late = sl[sl["window_id"] == late_w].groupby("feature")["mean_abs_shap"].mean()
                top_feats = (late - early).abs().fillna(0).sort_values(ascending=False).head(10).index
                comp = pd.DataFrame(
                    {
                        f"Early (W{early_w})": early.reindex(top_feats).fillna(0),
                        f"Late (W{late_w})": late.reindex(top_feats).fillna(0),
                    }
                )
                fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
                comp.iloc[::-1].plot(kind="barh", ax=ax)
                ax.set_title(
                    f"Top-10 TreeSHAP Shifts ({model_labels.get(target_model, target_model)}, {strat_labels.get(target_strat, target_strat)})"
                )
                ax.set_xlabel("Mean |SHAP value|")
                ax.set_ylabel("Feature")
                ax.grid(True, axis="x", linestyle="--", alpha=0.4)
                fig.tight_layout()
                fig.savefig(output_dir / "fig_shap_drift.png")
                plt.close(fig)


def run_logged_only_cohort(
    window_dfs: List[pd.DataFrame],
    all_columns: List[str],
    target_col: str,
    models: List[str],
    seeds: List[int],
    train_windows: int,
    val_windows: int,
    label_delay_windows: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train and evaluate separate models exclusively on identity-logged transactions (dn_has_identity == 1)."""
    if not window_dfs or "dn_has_identity" not in window_dfs[0].columns:
        return pd.DataFrame(), pd.DataFrame()
    logged_windows = [w[w["dn_has_identity"] == 1].reset_index(drop=True) for w in window_dfs]
    if any(len(w) < 30 or w[target_col].nunique() < 2 for w in logged_windows):
        return pd.DataFrame(), pd.DataFrame()

    cohort_models = [m for m in ("lightgbm", "xgboost") if m in models] or models[:2]
    cohort_strategies = ("static", "expanding_window", "sliding_window")
    rows: List[Dict[str, Any]] = []
    for mode in FEATURE_MODES:
        feat_cols = select_feature_columns(all_columns, mode)
        if not feat_cols:
            continue
        prep_cache: Dict[Any, Any] = {}
        for strategy in cohort_strategies:
            for model_name in cohort_models:
                for seed in seeds:
                    print(
                        f"[LOGGED-COHORT] mode={mode} strategy={strategy} model={model_name} seed={seed}",
                        flush=True,
                    )
                    evals, _ = run_chronological_strategy(
                        window_dfs=logged_windows,
                        feature_cols=feat_cols,
                        target_col=target_col,
                        strategy=strategy,
                        feature_mode=mode,
                        model_name=model_name,
                        seed=seed,
                        train_window_count=train_windows,
                        val_window_offset=val_windows,
                        label_delay_windows=label_delay_windows,
                        compute_shap=False,
                        prep_cache=prep_cache,
                    )
                    rows.extend(asdict(e) for e in evals)
        prep_cache.clear()
        gc.collect()
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    logged_wdf = pd.DataFrame(rows)
    return logged_wdf, summarize_and_test(logged_wdf)


def main() -> None:
    args = parse_args()
    cfg: Dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        df = generate_synthetic_ieee_cis(n_rows=args.max_rows or 3000, seed=42)
        seeds = cfg["experiment"]["seeds"][:2]
        models = args.models or [m for m in ("random_forest", "lightgbm") if m in available_model_names()]
    else:
        df = load_ieee_cis_data(args.data_dir, max_rows=args.max_rows)
        seeds = cfg["experiment"]["seeds"]
        models = args.models or [
            m for m in ("logistic_regression", "random_forest", "lightgbm", "xgboost") if m in available_model_names()
        ]

    n_windows = int(cfg["data"]["n_chronological_windows"])
    train_windows = int(cfg["data"]["train_windows"])
    val_windows = int(cfg["data"].get("val_windows", 1))
    label_delay_windows = int(cfg["data"].get("label_delay_windows", 0))
    time_col = str(cfg["data"]["time_column"])
    target_col = str(cfg["data"]["target_column"])

    idx_windows = make_chronological_windows(df[time_col].tolist(), n_windows=n_windows)
    window_dfs = [df.iloc[idxs].reset_index(drop=True) for idxs in idx_windows]
    all_columns = list(df.columns)
    del df
    gc.collect()

    eval_rows: List[Dict[str, Any]] = []
    shap_rows: List[Dict[str, Any]] = []

    for mode in FEATURE_MODES:
        feat_cols = select_feature_columns(all_columns, mode)
        if not feat_cols:
            continue
        prep_cache: Dict[Any, Any] = {}
        for strategy in DRIFT_STRATEGIES:
            for model_name in models:
                for seed in seeds:
                    print(f"[RUN] mode={mode} strategy={strategy} model={model_name} seed={seed}", flush=True)
                    compute_shap = (
                        mode == "combined"
                        and model_name in ("lightgbm", "xgboost")
                        and strategy in ("static", "sliding_window")
                    )
                    evals, shaps = run_chronological_strategy(
                        window_dfs=window_dfs,
                        feature_cols=feat_cols,
                        target_col=target_col,
                        strategy=strategy,
                        feature_mode=mode,
                        model_name=model_name,
                        seed=seed,
                        train_window_count=train_windows,
                        val_window_offset=val_windows,
                        label_delay_windows=label_delay_windows,
                        compute_shap=compute_shap,
                        prep_cache=prep_cache,
                    )
                    eval_rows.extend(asdict(e) for e in evals)
                    shap_rows.extend(shaps)
        prep_cache.clear()
        gc.collect()

    window_df = pd.DataFrame(eval_rows)
    summary_df = summarize_and_test(window_df)
    shap_df = pd.DataFrame(shap_rows)

    window_df.to_csv(args.output_dir / "window_metrics.csv", index=False)
    summary_df.to_csv(args.output_dir / "summary_stats.csv", index=False)
    if not shap_df.empty:
        shap_df.to_csv(args.output_dir / "shap_drift.csv", index=False)

    logged_wdf, logged_sdf = run_logged_only_cohort(
        window_dfs=window_dfs,
        all_columns=all_columns,
        target_col=target_col,
        models=models,
        seeds=seeds,
        train_windows=train_windows,
        val_windows=val_windows,
        label_delay_windows=label_delay_windows,
    )
    if not logged_wdf.empty:
        logged_wdf.to_csv(args.output_dir / "logged_only_window_metrics.csv", index=False)
        logged_sdf.to_csv(args.output_dir / "logged_only_summary_stats.csv", index=False)
        print("\n=== DEDICATED LOGGED-ONLY COHORT ===")
        print(logged_sdf.to_string(index=False))

    generate_figures(window_df, summary_df, shap_df, args.output_dir, logged_summary_df=logged_sdf)
    print("\n=== GLOBAL COHORT ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
