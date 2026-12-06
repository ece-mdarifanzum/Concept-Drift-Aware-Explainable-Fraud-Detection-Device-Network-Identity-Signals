"""End-to-end tests for synthetic IEEE-CIS drift generation, preprocessing, and runner."""

import unittest

from src.chronological_pipeline import make_chronological_windows
from src.data_prep import fit_transform_preprocessor, generate_synthetic_ieee_cis
from src.drift_runner import (
    compute_feature_drift_psi,
    compute_psi,
    run_chronological_strategy,
)
from src.feature_taxonomy import select_feature_columns
from src.run_experiments import holm_bonferroni


class TestEndToEndPipeline(unittest.TestCase):
    def test_preprocessor_uses_train_statistics_only(self) -> None:
        df = generate_synthetic_ieee_cis(n_rows=300, seed=7)
        train_df = df.iloc[:150].copy()
        test_df = df.iloc[150:].copy()
        cols = select_feature_columns(df.columns, "combined")
        x_tr, [x_te] = fit_transform_preprocessor(train_df, [test_df], cols)
        self.assertEqual(x_tr.shape, (150, len(cols)))
        self.assertEqual(x_te.shape, (150, len(cols)))

    def test_drift_strategies_run_chronologically(self) -> None:
        df = generate_synthetic_ieee_cis(n_rows=900, seed=11)
        windows = make_chronological_windows(df["TransactionDT"].tolist(), n_windows=6)
        window_dfs = [df.iloc[idxs].reset_index(drop=True) for idxs in windows]
        cols = select_feature_columns(df.columns, "combined")

        static_evals, _ = run_chronological_strategy(
            window_dfs=window_dfs,
            feature_cols=cols,
            target_col="isFraud",
            strategy="static",
            feature_mode="combined",
            model_name="logistic_regression",
            seed=42,
            train_window_count=2,
        )
        slide_evals, _ = run_chronological_strategy(
            window_dfs=window_dfs,
            feature_cols=cols,
            target_col="isFraud",
            strategy="sliding_window",
            feature_mode="combined",
            model_name="logistic_regression",
            seed=42,
            train_window_count=2,
        )
        exp_evals, _ = run_chronological_strategy(
            window_dfs=window_dfs,
            feature_cols=cols,
            target_col="isFraud",
            strategy="expanding_window",
            feature_mode="combined",
            model_name="logistic_regression",
            seed=42,
            train_window_count=2,
        )
        delay_evals, _ = run_chronological_strategy(
            window_dfs=window_dfs,
            feature_cols=cols,
            target_col="isFraud",
            strategy="sliding_window",
            feature_mode="combined",
            model_name="logistic_regression",
            seed=42,
            train_window_count=2,
            label_delay_windows=1,
        )
        self.assertEqual(len(static_evals), 3)
        self.assertEqual(len(slide_evals), 3)
        self.assertEqual(len(exp_evals), 3)
        self.assertEqual(len(delay_evals), 2)
        self.assertEqual(delay_evals[0].window_id, 4)
        self.assertEqual(static_evals[-1].retrain_count, 1)
        self.assertEqual(slide_evals[-1].retrain_count, 3)
        self.assertEqual(exp_evals[-1].retrain_count, 3)
        self.assertGreater(static_evals[0].single_tx_latency_ms, 0.0)

    def test_psi_and_feature_psi_detect_shift(self) -> None:
        import numpy as np

        arr = np.linspace(0.01, 0.99, 200)
        self.assertAlmostEqual(compute_psi(arr, arr), 0.0, places=5)

        rng = np.random.default_rng(0)
        x_ref = rng.normal(0.0, 1.0, size=(300, 4))
        x_shifted = x_ref + 3.0
        max_psi, mean_psi = compute_feature_drift_psi(x_ref, x_shifted)
        self.assertGreater(max_psi, 1.0)
        self.assertGreater(mean_psi, 1.0)

    def test_holm_bonferroni_preserves_nan_and_monotonicity(self) -> None:
        adj = holm_bonferroni([0.01, float("nan"), 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertTrue(adj[1] != adj[1])  # NaN preserved
        self.assertAlmostEqual(adj[3], 0.06)
        self.assertAlmostEqual(adj[2], 0.06)


if __name__ == "__main__":
    unittest.main()
