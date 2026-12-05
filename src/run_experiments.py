"""CLI runner for IEEE-CIS concept-drift, device-network ablation, stats, and plots."""

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List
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


def _paired_wilcoxon(sub_a: pd.DataFrame, sub_b: pd.DataFrame) -> float:
    """Run paired Wilcoxon signed-rank test on PR-AUC aligned by (seed, window_id)."""
    a = sub_a.sort_values(["seed", "window_id"])
    b = sub_b.sort_values(["seed", "window_id"])
    if len(a) != len(b) or len(a) < 5:
        return float("nan")
    diff = a["pr_auc"].to_numpy() - b["pr_auc"].to_numpy()
    if not np.any(diff != 0):
        return 1.0
    _, p_val = wilcoxon(diff)
    return float(p_val)


def summarize_and_test(window_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Mean +/- Std across seeds/windows and run Wilcoxon tests."""
    group_cols = ["strategy", "feature_mode", "model_name"]
    agg = (
        window_df.groupby(group_cols, as_index=False)
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            mcc_mean=("mcc", "mean"),
            mcc_std=("mcc", "std"),
            f1_mean=("f1", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            latency_ms_mean=("latency_ms_per_tx", "mean"),
            retrains_max=("retrain_count", "max"),
        )
    )

    p_vs_tx: List[float] = []
    p_vs_static: List[float] = []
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
            p_vs_tx.append(_paired_wilcoxon(cur, tx_base))
        else:
            p_vs_tx.append(float("nan"))

        if row["strategy"] != "static":
            st_base = window_df[
                (window_df["strategy"] == "static")
                & (window_df["model_name"] == row["model_name"])
                & (window_df["feature_mode"] == row["feature_mode"])
            ]
            p_vs_static.append(_paired_wilcoxon(cur, st_base))
        else:
            p_vs_static.append(float("nan"))

    agg["wilcoxon_p_vs_tx_only"] = p_vs_tx
    agg["wilcoxon_p_vs_static"] = p_vs_static
    return agg.sort_values(["pr_auc_mean", "mcc_mean"], ascending=False).reset_index(drop=True)


def generate_figures(
    window_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create 300-DPI IEEE-ready plots for drift curves, ablations, and SHAP shift."""
    import matplotlib.pyplot as plt

    # 1. Concept drift curve (PR-AUC across chronological future windows for combined features)
    comb = window_df[window_df["feature_mode"] == "combined"]
    if not comb.empty:
        best_model = summary_df.iloc[0]["model_name"]
        sub = comb[comb["model_name"] == best_model]
        fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=300)
        for strat, grp in sub.groupby("strategy"):
            curve = grp.groupby("window_id")["pr_auc"].agg(["mean", "std"]).reset_index()
            linestyle = "--" if strat == "drift_triggered" else "-"
            marker = "s" if strat == "drift_triggered" else "o"
            ax.plot(curve["window_id"], curve["mean"], marker=marker, linestyle=linestyle, label=strat)
            if curve["std"].notna().any():
                ax.fill_between(
                    curve["window_id"],
                    curve["mean"] - curve["std"].fillna(0),
                    curve["mean"] + curve["std"].fillna(0),
                    alpha=0.15,
                )
        ax.set_title(f"Chronological Concept Drift ({best_model}, Combined Features)")
        ax.set_xlabel("Chronological Test Window")
        ax.set_ylabel("PR-AUC")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "fig_drift_curves.png")
        plt.close(fig)

    # 2. Feature ablation bar chart
    if not summary_df.empty:
        fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
        piv = summary_df.pivot_table(
            index="model_name", columns="feature_mode", values="pr_auc_mean", aggfunc="max"
        )
        piv.plot(kind="bar", ax=ax)
        ax.set_title("Feature Group Ablation (Peak Mean PR-AUC)", pad=26)
        ax.set_ylabel("PR-AUC")
        ax.set_xlabel("Model")
        ax.set_ylim(0.0, max(0.55, float(piv.max().max()) * 1.12))
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(title="Feature Mode", loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=True)
        fig.tight_layout()
        fig.savefig(output_dir / "fig_ablation_pr_auc.png")
        plt.close(fig)

    # 3. SHAP drift comparison between earliest and latest evaluated windows
    if not shap_df.empty:
        early_w = int(shap_df["window_id"].min())
        late_w = int(shap_df["window_id"].max())
        early = shap_df[shap_df["window_id"] == early_w].groupby("feature")["mean_abs_shap"].mean()
        late = shap_df[shap_df["window_id"] == late_w].groupby("feature")["mean_abs_shap"].mean()
        top_feats = (early + late).fillna(0).sort_values(ascending=False).head(10).index
        comp = pd.DataFrame({"Early Window": early.reindex(top_feats).fillna(0), "Late Window": late.reindex(top_feats).fillna(0)})
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
        comp.iloc[::-1].plot(kind="barh", ax=ax)
        ax.set_title("SHAP Attribution Shift (Early vs. Late Window)")
        ax.set_xlabel("Mean |SHAP value|")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(output_dir / "fig_shap_drift.png")
        plt.close(fig)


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
    time_col = str(cfg["data"]["time_column"])
    target_col = str(cfg["data"]["target_column"])

    idx_windows = make_chronological_windows(df[time_col].tolist(), n_windows=n_windows)
    window_dfs = [df.iloc[idxs].reset_index(drop=True) for idxs in idx_windows]
    all_columns = list(df.columns)
    import gc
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
                    print(f"[RUN] mode={mode} model={model_name} strategy={strategy} seed={seed}", flush=True)
                    compute_shap = mode == "combined" and seed == seeds[0] and strategy in ("static", "sliding_window")
                    evals, shaps = run_chronological_strategy(
                        window_dfs=window_dfs,
                        feature_cols=feat_cols,
                        target_col=target_col,
                        strategy=strategy,
                        feature_mode=mode,
                        model_name=model_name,
                        seed=seed,
                        train_window_count=train_windows,
                        compute_shap=compute_shap,
                        prep_cache=prep_cache,
                    )
                    eval_rows.extend(asdict(e) for e in evals)
                    shap_rows.extend(shaps)
        prep_cache.clear()

    window_df = pd.DataFrame(eval_rows)
    summary_df = summarize_and_test(window_df)
    shap_df = pd.DataFrame(shap_rows)

    window_df.to_csv(args.output_dir / "window_metrics.csv", index=False)
    summary_df.to_csv(args.output_dir / "summary_stats.csv", index=False)
    if not shap_df.empty:
        shap_df.to_csv(args.output_dir / "shap_drift.csv", index=False)

    generate_figures(window_df, summary_df, shap_df, args.output_dir)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
