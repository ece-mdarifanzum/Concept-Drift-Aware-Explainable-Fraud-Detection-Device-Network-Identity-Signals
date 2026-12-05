"""Chronological drift adaptation strategies, latency benchmarking, and SHAP attribution."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.chronological_pipeline import compute_binary_metrics
from src.data_prep import fit_transform_preprocessor

DRIFT_STRATEGIES = ("static", "sliding_window", "drift_triggered")


@dataclass(frozen=True)
class WindowEvaluation:
    """Metrics recorded on a single chronological evaluation window."""

    strategy: str
    feature_mode: str
    model_name: str
    seed: int
    window_id: int
    n_samples: int
    fraud_rate: float
    pr_auc: float
    roc_auc: float
    mcc: float
    f1: float
    precision: float
    recall: float
    fpr: float
    psi_score: float
    retrained: bool
    retrain_count: int
    latency_ms_per_tx: float


def available_model_names() -> List[str]:
    """Return supported baseline model names based on installed libraries."""
    names = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    try:
        import lightgbm  # noqa: F401
        names.append("lightgbm")
    except ImportError:
        pass
    try:
        import xgboost  # noqa: F401
        names.append("xgboost")
    except ImportError:
        pass
    return names


def build_model(model_name: str, seed: int, scale_pos_weight: float) -> Any:
    """Instantiate a classifier with reproducible random seed."""
    if model_name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=200, tol=1e-3, random_state=seed),
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            max_samples=0.25,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            class_weight="balanced",
            random_state=seed,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=4,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between two score distributions."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    exp_counts, _ = np.histogram(np.clip(expected, 0.0, 1.0), bins=edges)
    act_counts, _ = np.histogram(np.clip(actual, 0.0, 1.0), bins=edges)
    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(len(expected), 1), eps)
    act_pct = np.maximum(act_counts / max(len(actual), 1), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def calibrate_threshold_at_fpr(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_fpr: float = 0.02,
) -> float:
    """Pick probability cutoff on validation scores to keep negative FPR near ``target_fpr``."""
    neg_probs = val_probs[y_val == 0]
    if len(neg_probs) == 0:
        return 0.5
    cutoff = float(np.quantile(neg_probs, 1.0 - target_fpr))
    return min(max(cutoff, 0.05), 0.95)


def _predict_probs_with_latency(model: Any, x_mat: np.ndarray) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    probs = model.predict_proba(x_mat)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_tx = elapsed_ms / max(len(x_mat), 1)
    return probs.astype(np.float64), float(per_tx)


def _compute_mean_abs_shap(
    model: Any,
    x_sample: np.ndarray,
    feature_names: Sequence[str],
) -> Optional[Dict[str, float]]:
    if len(x_sample) == 0 or len(feature_names) == 0:
        return None
    try:
        import shap

        if hasattr(model, "named_steps"):
            return None
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(x_sample)
        if isinstance(vals, list):
            vals = vals[1] if len(vals) > 1 else vals[0]
        arr = np.asarray(vals)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        mean_abs = np.mean(np.abs(arr), axis=0)
        return {name: float(score) for name, score in zip(feature_names, mean_abs)}
    except Exception:
        return None


def _get_preprocessed_matrices(
    window_dfs: Sequence[pd.DataFrame],
    train_indices: Sequence[int],
    eval_indices: Sequence[int],
    feature_cols: Sequence[str],
    target_col: str,
    cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Preprocess train and eval windows once per (train_indices, eval_indices, feature_cols)."""
    key = (tuple(train_indices), tuple(eval_indices), tuple(feature_cols))
    if cache is not None and key in cache:
        return cache[key]

    train_df = pd.concat([window_dfs[i] for i in train_indices], ignore_index=True)
    eval_dfs = [window_dfs[i] for i in eval_indices]
    x_train, x_evals = fit_transform_preprocessor(train_df, eval_dfs, feature_cols)
    y_train = train_df[target_col].to_numpy(dtype=np.int32)
    eval_pairs = [
        (x_eval, df_eval[target_col].to_numpy(dtype=np.int32))
        for x_eval, df_eval in zip(x_evals, eval_dfs)
    ]
    result = (x_train, y_train, eval_pairs)
    if cache is not None:
        if len(cache) >= 2:
            cache.clear()
        cache[key] = result
    return result


def _fit_on_windows(
    window_dfs: Sequence[pd.DataFrame],
    train_indices: Sequence[int],
    val_index: int,
    feature_cols: Sequence[str],
    target_col: str,
    model_name: str,
    seed: int,
    target_fpr: float,
    cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[Any, Tuple[int, ...], float, np.ndarray]:
    x_train, y_train, [(x_val, y_val)] = _get_preprocessed_matrices(
        window_dfs, train_indices, [val_index], feature_cols, target_col, cache
    )

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw = float(n_neg / max(n_pos, 1))

    model = build_model(model_name, seed=seed, scale_pos_weight=spw)
    model.fit(x_train, y_train)
    val_probs, _ = _predict_probs_with_latency(model, x_val)
    threshold = calibrate_threshold_at_fpr(y_val, val_probs, target_fpr=target_fpr)
    return model, tuple(train_indices), threshold, val_probs


def run_chronological_strategy(
    window_dfs: Sequence[pd.DataFrame],
    feature_cols: Sequence[str],
    target_col: str,
    strategy: str,
    feature_mode: str,
    model_name: str,
    seed: int,
    train_window_count: int = 2,
    val_window_offset: int = 1,
    psi_threshold: float = 0.10,
    target_fpr: float = 0.02,
    compute_shap: bool = False,
    prep_cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[List[WindowEvaluation], List[Dict[str, Any]]]:
    """Run one strategy across sequential future test windows without temporal leakage."""
    if strategy not in DRIFT_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'")
    first_test_idx = train_window_count + val_window_offset
    if len(window_dfs) <= first_test_idx:
        raise ValueError("Not enough chronological windows for train + val + test.")

    initial_train = list(range(train_window_count))
    initial_val = train_window_count
    model, active_train_indices, threshold, ref_probs = _fit_on_windows(
        window_dfs,
        initial_train,
        initial_val,
        feature_cols,
        target_col,
        model_name,
        seed,
        target_fpr,
        cache=prep_cache,
    )

    retrain_count = 1
    evaluations: List[WindowEvaluation] = []
    shap_records: List[Dict[str, Any]] = []

    for w_idx in range(first_test_idx, len(window_dfs)):
        retrained = False

        # Score current window first to detect score distribution shift (no label peeking)
        _, _, [(x_test, y_test)] = _get_preprocessed_matrices(
            window_dfs, active_train_indices, [w_idx], feature_cols, target_col, prep_cache
        )
        probs, latency_ms = _predict_probs_with_latency(model, x_test)
        psi_val = compute_psi(ref_probs, probs)

        should_retrain = (
            strategy == "sliding_window"
            or (strategy == "drift_triggered" and psi_val >= psi_threshold)
        )
        if should_retrain and w_idx > first_test_idx:
            val_idx = w_idx - 1
            train_start = max(0, val_idx - train_window_count)
            train_indices = list(range(train_start, val_idx))
            model, active_train_indices, threshold, ref_probs = _fit_on_windows(
                window_dfs,
                train_indices,
                val_idx,
                feature_cols,
                target_col,
                model_name,
                seed,
                target_fpr,
                cache=prep_cache,
            )
            retrained = True
            retrain_count += 1
            _, _, [(x_test, y_test)] = _get_preprocessed_matrices(
                window_dfs, active_train_indices, [w_idx], feature_cols, target_col, prep_cache
            )
            probs, latency_ms = _predict_probs_with_latency(model, x_test)

        pr_auc = float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0
        roc_auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
        bm = compute_binary_metrics(y_test.tolist(), probs.tolist(), threshold=threshold)

        evaluations.append(
            WindowEvaluation(
                strategy=strategy,
                feature_mode=feature_mode,
                model_name=model_name,
                seed=seed,
                window_id=w_idx,
                n_samples=len(y_test),
                fraud_rate=float(np.mean(y_test)),
                pr_auc=pr_auc,
                roc_auc=roc_auc,
                mcc=bm.mcc,
                f1=bm.f1,
                precision=bm.precision,
                recall=bm.recall,
                fpr=bm.fpr,
                psi_score=psi_val,
                retrained=retrained,
                retrain_count=retrain_count,
                latency_ms_per_tx=latency_ms,
            )
        )

        if compute_shap and w_idx in (first_test_idx, len(window_dfs) - 1):
            sample_n = min(300, len(x_test))
            shap_map = _compute_mean_abs_shap(model, x_test[:sample_n], feature_cols)
            if shap_map:
                for feat, val in shap_map.items():
                    shap_records.append(
                        {
                            "strategy": strategy,
                            "feature_mode": feature_mode,
                            "model_name": model_name,
                            "seed": seed,
                            "window_id": w_idx,
                            "feature": feat,
                            "mean_abs_shap": val,
                        }
                    )

    return evaluations, shap_records
