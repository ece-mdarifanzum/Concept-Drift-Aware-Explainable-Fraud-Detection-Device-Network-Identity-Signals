"""Convert experiment CSV outputs into IEEE-ready LaTeX tables."""

import argparse
from pathlib import Path
import pandas as pd


def format_summary_latex(
    summary_df: pd.DataFrame,
    caption: str = "Chronological Performance, Identity-Logged PR-AUC, Latency, and Holm-Adjusted Significance Across Ablations and Strategies",
    label: str = "tab:main_results",
) -> str:
    """Format ``summary_stats.csv`` into an IEEE two-column booktabs LaTeX table."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Strategy & Feature Mode & Model & PR-AUC ($\mu \pm \sigma$) & ID-Logged PR & MCC ($\mu \pm \sigma$) & 1-Tx (ms) & $p_{\text{Holm}}$ vs. Tx \\",
        r"\midrule",
    ]

    for _, r in summary_df.iterrows():
        strat = str(r["strategy"]).replace("_", r"\_")
        mode = str(r["feature_mode"]).replace("_", r"\_")
        model = str(r["model_name"]).replace("_", r"\_")
        pr_std = 0.0 if pd.isna(r["pr_auc_std"]) else float(r["pr_auc_std"])
        mcc_std = 0.0 if pd.isna(r["mcc_std"]) else float(r["mcc_std"])
        pr_cell = f"{float(r['pr_auc_mean']):.4f} $\\pm$ {pr_std:.4f}"
        id_raw = r.get("pr_auc_id_logged_mean")
        id_cell = "--" if pd.isna(id_raw) else f"{float(id_raw):.4f}"
        mcc_cell = f"{float(r['mcc_mean']):.4f} $\\pm$ {mcc_std:.4f}"
        lat_raw = r.get("single_tx_latency_ms_mean", r.get("latency_ms_mean"))
        lat_cell = f"{float(lat_raw):.4f}"
        p_raw = r.get("holm_p_vs_tx_only", r.get("wilcoxon_p_vs_tx_only"))
        if pd.isna(p_raw):
            p_cell = "--"
        elif float(p_raw) < 1e-4:
            p_cell = r"$<10^{-4}$"
        else:
            p_cell = f"{float(p_raw):.4f}"
        lines.append(
            f"{strat} & {mode} & {model} & {pr_cell} & {id_cell} & {mcc_cell} & {lat_cell} & {p_cell} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def generate_tables(results_dir: Path, tables_dir: Path) -> Path:
    """Read summary CSVs from ``results_dir`` and write IEEE LaTeX tables."""
    summary_path = results_dir / "summary_stats.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")

    summary_df = pd.read_csv(summary_path)
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_path = tables_dir / "tab_main_results.tex"
    out_path.write_text(format_summary_latex(summary_df), encoding="utf-8")

    logged_path = results_dir / "logged_only_summary_stats.csv"
    if logged_path.exists():
        logged_df = pd.read_csv(logged_path)
        logged_out = tables_dir / "tab_logged_only_results.tex"
        logged_out.write_text(
            format_summary_latex(
                logged_df,
                caption="Dedicated Identity-Logged Cohort Models (Trained and Evaluated Exclusively on dn\\_has\\_identity=1)",
                label="tab:logged_only_results",
            ),
            encoding="utf-8",
        )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE LaTeX tables from experiment CSVs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/smoke"))
    parser.add_argument("--tables-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()
    out_path = generate_tables(args.results_dir, args.tables_dir)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
