"""Unit tests for IEEE LaTeX table generation."""

from pathlib import Path
import tempfile
import unittest
import pandas as pd

from src.generate_paper_tables import format_summary_latex, generate_tables


class TestGeneratePaperTables(unittest.TestCase):
    def test_format_summary_latex_produces_valid_booktabs_table(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "strategy": "sliding_window",
                    "feature_mode": "combined",
                    "model_name": "lightgbm",
                    "pr_auc_mean": 0.5123,
                    "pr_auc_std": 0.0123,
                    "mcc_mean": 0.4456,
                    "mcc_std": 0.0211,
                    "latency_ms_mean": 0.0254,
                    "wilcoxon_p_vs_tx_only": 0.0312,
                }
            ]
        )
        tex = format_summary_latex(df)
        self.assertIn(r"\begin{table*}[t]", tex)
        self.assertIn(r"sliding\_window", tex)
        self.assertIn("0.5123", tex)
        self.assertIn("0.0312", tex)

    def test_generate_tables_writes_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            tab_dir = Path(tmp) / "tab"
            res_dir.mkdir()
            pd.DataFrame(
                [
                    {
                        "strategy": "static",
                        "feature_mode": "transaction_only",
                        "model_name": "random_forest",
                        "pr_auc_mean": 0.4,
                        "pr_auc_std": 0.01,
                        "mcc_mean": 0.3,
                        "mcc_std": 0.02,
                        "latency_ms_mean": 0.1,
                        "wilcoxon_p_vs_tx_only": float("nan"),
                    }
                ]
            ).to_csv(res_dir / "summary_stats.csv", index=False)
            out = generate_tables(res_dir, tab_dir)
            self.assertTrue(out.exists())
            self.assertIn("--", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
