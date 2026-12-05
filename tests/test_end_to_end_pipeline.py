"""End-to-end tests for synthetic IEEE-CIS drift generation, preprocessing, and runner."""

import unittest

from src.chronological_pipeline import make_chronological_windows
from src.data_prep import fit_transform_preprocessor, generate_synthetic_ieee_cis
from src.drift_runner import compute_psi, run_chronological_strategy
from src.feature_taxonomy import select_feature_columns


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
        self.assertEqual(len(static_evals), 3)
        self.assertEqual(len(slide_evals), 3)
        self.assertEqual(static_evals[-1].retrain_count, 1)
        self.assertEqual(slide_evals[-1].retrain_count, 3)

    def test_psi_is_near_zero_for_identical_distributions(self) -> None:
        import numpy as np

        arr = np.linspace(0.01, 0.99, 200)
        self.assertAlmostEqual(compute_psi(arr, arr), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
