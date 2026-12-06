"""Chronological drift adaptation strategies, latency benchmarking, and SHAP attribution."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.chronological_pipeline import compute_binary_metrics, recall_at_target_fpr
from src.data_prep import fit_transform_preprocessor

DRIFT_STRATEGIES = (
    "static",
    "expanding_window",
    "sliding_window",
    "feature_drift_triggered",
)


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
    recall_at_2pct_fpr: float
    n_id_logged: int
    pr_auc_id_logged: float
    roc_auc_id_logged: float
    mcc_id_logged: float
    pr_auc_no_id: float
    roc_auc_no_id: float
    psi_score: float
    feature_psi_max: float
    feature_psi_mean: float
    retrained: bool
    retrain_count: int
    latency_ms_per_tx: float
    single_tx_latency_ms: float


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
            SGDClassifier(
                loss="log_loss",
                alpha=1e-4,
                class_weight="balanced",
                max_iter=60,
                tol=1e-3,
                random_state=seed,
            ),
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            max_samples=0.25,
            class_weight="balanced_subsample",
            n_jobs=4,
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
    """Compute Population Stability Index (PSI) between two 1D distributions."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return _psi_from_edges(expected, actual, edges)


def _psi_from_edges(expected: np.ndarray, actual: np.ndarray, edges: np.ndarray) -> float:
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(len(expected), 1), eps)
    act_pct = np.maximum(act_counts / max(len(actual), 1), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_feature_drift_psi(
    x_ref: np.ndarray,
    x_cur: np.ndarray,
    top_k: int = 12,
    n_bins: int = 10,
) -> Tuple[float, float]:
    """Compute max and mean quantile-binned PSI across the top-k highest-variance features."""
    if x_ref.shape[1] == 0 or len(x_ref) == 0 or len(x_cur) == 0:
        return 0.0, 0.0
    stds = np.std(x_ref, axis=0)
    active = np.where(stds > 1e-8)[0]
    if len(active) == 0:
        return 0.0, 0.0
    ranked = active[np.argsort(stds[active])[::-1][:top_k]]
    psis: List[float] = []
    q_grid = np.linspace(0.0, 1.0, n_bins + 1)
    for col_idx in ranked:
        edges = np.unique(np.quantile(x_ref[:, col_idx], q_grid))
        if len(edges) < 3:
            continue
        edges[0] = -np.inf
        edges[-1] = np.inf
        psis.append(_psi_from_edges(x_ref[:, col_idx], x_cur[:, col_idx], edges))
    if not psis:
        return 0.0, 0.0
    return float(np.max(psis)), float(np.mean(psis))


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


def _predict_probs_with_latency(
    model: Any,
    x_mat: np.ndarray,
    single_tx_probes: int = 30,
) -> Tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    probs = model.predict_proba(x_mat)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    batch_per_tx = elapsed_ms / max(len(x_mat), 1)

    n_probes = min(single_tx_probes, len(x_mat))
    if n_probes > 0:
        restore_jobs = None
        if isinstance(model, RandomForestClassifier):
            restore_jobs = model.n_jobs
            model.n_jobs = 1
        try:
            ts0 = time.perf_counter()
            for i in range(n_probes):
                model.predict_proba(x_mat[i : i + 1])
            single_ms = ((time.perf_counter() - ts0) * 1000.0) / n_probes
        finally:
            if restore_jobs is not None:
                model.n_jobs = restore_jobs
    else:
        single_ms = batch_per_tx
    return probs.astype(np.float64), float(batch_per_tx), float(single_ms)


def _subset_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> Tuple[int, float, float, float]:
    count = int(np.sum(mask))
    if count < 20 or len(np.unique(y_true[mask])) < 2:
        return count, float("nan"), float("nan"), float("nan")
    ys = y_true[mask]
    ps = probs[mask]
    pr = float(average_precision_score(ys, ps))
    roc = float(roc_auc_score(ys, ps))
    bm = compute_binary_metrics(ys.tolist(), ps.tolist(), threshold=threshold)
    return count, pr, roc, float(bm.mcc)


def _compute_mean_abs_shap(
    model: Any,
    x_mat: np.ndarray,
    y_true: np.ndarray,
    feature_names: Sequence[str],
    seed: int,
    sample_size: int = 1000,
) -> Optional[Dict[str, float]]:
    if len(x_mat) == 0 or len(feature_names) == 0:
        return None
    try:
        import shap

        if hasattr(model, "named_steps"):
            return None
        n = min(sample_size, len(x_mat))
        rng = np.random.default_rng(seed)
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        if len(pos_idx) > 0 and len(neg_idx) > 0 and n < len(x_mat):
            n_pos = min(len(pos_idx), max(1, int(round(n * len(pos_idx) / len(x_mat)))))
            n_neg = min(len(neg_idx), n - n_pos)
            chosen = np.concatenate([
                rng.choice(pos_idx, size=n_pos, replace=False),
                rng.choice(neg_idx, size=n_neg, replace=False),
            ])
        else:
            chosen = rng.choice(len(x_mat), size=n, replace=False) if n < len(x_mat) else np.arange(len(x_mat))

        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(x_mat[chosen])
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
    cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Preprocess train and eval windows once per (train_indices, eval_indices, feature_cols)."""
    key = (tuple(train_indices), tuple(eval_indices), tuple(feature_cols))
    if cache is not None and key in cache:
        return cache[key]

    train_df = pd.concat([window_dfs[i] for i in train_indices], ignore_index=True)
    eval_dfs = [window_dfs[i] for i in eval_indices]
    x_train, x_evals = fit_transform_preprocessor(train_df, eval_dfs, feature_cols)
    y_train = train_df[target_col].to_numpy(dtype=np.int32)
    eval_tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for x_eval, df_eval in zip(x_evals, eval_dfs):
        y_eval = df_eval[target_col].to_numpy(dtype=np.int32)
        if "dn_has_identity" in df_eval.columns:
            id_mask = df_eval["dn_has_identity"].to_numpy(dtype=np.int8) == 1
        else:
            id_mask = np.ones(len(df_eval), dtype=bool)
        eval_tuples.append((x_eval, y_eval, id_mask))

    result = (x_train, y_train, eval_tuples)
    if cache is not None:
        while len(cache) >= 6:
            cache.pop(next(iter(cache)))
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
    cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[Any, Tuple[int, ...], float, np.ndarray, np.ndarray]:
    x_train, y_train, [(x_val, y_val, _)] = _get_preprocessed_matrices(
        window_dfs, train_indices, [val_index], feature_cols, target_col, cache
    )

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw = float(n_neg / max(n_pos, 1))

    model = build_model(model_name, seed=seed, scale_pos_weight=spw)
    model.fit(x_train, y_train)
    val_probs, _, _ = _predict_probs_with_latency(model, x_val, single_tx_probes=0)
    threshold = calibrate_threshold_at_fpr(y_val, val_probs, target_fpr=target_fpr)
    return model, tuple(train_indices), threshold, val_probs, x_val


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
    label_delay_windows: int = 0,
    psi_threshold: float = 0.10,
    feature_psi_threshold: float = 0.05,
    target_fpr: float = 0.02,
    compute_shap: bool = False,
    prep_cache: Optional[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = None,
) -> Tuple[List[WindowEvaluation], List[Dict[str, Any]]]:
    """Run one strategy across sequential future test windows without temporal leakage."""
    if strategy not in DRIFT_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'")
    if label_delay_windows < 0:
        raise ValueError("label_delay_windows must be >= 0")
    first_test_idx = train_window_count + val_window_offset + label_delay_windows
    if len(window_dfs) <= first_test_idx:
        raise ValueError("Not enough chronological windows for train + val + label_delay + test.")

    initial_train = list(range(train_window_count))
    initial_val = train_window_count + val_window_offset - 1
    model, active_train_indices, threshold, ref_probs, ref_x_val = _fit_on_windows(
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

        _, _, [(x_test, y_test, id_mask)] = _get_preprocessed_matrices(
            window_dfs, active_train_indices, [w_idx], feature_cols, target_col, prep_cache
        )
        probs, latency_ms, single_tx_ms = _predict_probs_with_latency(model, x_test)
        psi_val = compute_psi(ref_probs, probs)
        feat_psi_max, feat_psi_mean = compute_feature_drift_psi(ref_x_val, x_test)

        should_retrain = (
            strategy in ("sliding_window", "expanding_window")
            or (
                strategy == "feature_drift_triggered"
                and (feat_psi_max >= feature_psi_threshold or psi_val >= psi_threshold)
            )
        )
        if should_retrain and w_idx > first_test_idx:
            val_idx = w_idx - 1 - label_delay_windows
            train_start = 0 if strategy == "expanding_window" else max(0, val_idx - train_window_count)
            train_indices = list(range(train_start, val_idx))
            model, active_train_indices, threshold, ref_probs, ref_x_val = _fit_on_windows(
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
            _, _, [(x_test, y_test, id_mask)] = _get_preprocessed_matrices(
                window_dfs, active_train_indices, [w_idx], feature_cols, target_col, prep_cache
            )
            probs, latency_ms, single_tx_ms = _predict_probs_with_latency(model, x_test)

        pr_auc = float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0
        roc_auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
        bm = compute_binary_metrics(y_test.tolist(), probs.tolist(), threshold=threshold)
        eq_rec = recall_at_target_fpr(y_test.tolist(), probs.tolist(), target_fpr=target_fpr)

        n_id, pr_id, roc_id, mcc_id = _subset_metrics(y_test, probs, id_mask, threshold)
        _, pr_no_id, roc_no_id, _ = _subset_metrics(y_test, probs, ~id_mask, threshold)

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
                recall_at_2pct_fpr=eq_rec,
                n_id_logged=n_id,
                pr_auc_id_logged=pr_id,
                roc_auc_id_logged=roc_id,
                mcc_id_logged=mcc_id,
                pr_auc_no_id=pr_no_id,
                roc_auc_no_id=roc_no_id,
                psi_score=psi_val,
                feature_psi_max=feat_psi_max,
                feature_psi_mean=feat_psi_mean,
                retrained=retrained,
                retrain_count=retrain_count,
                latency_ms_per_tx=latency_ms,
                single_tx_latency_ms=single_tx_ms,
            )
        )

        if compute_shap and w_idx in (first_test_idx, len(window_dfs) - 1):
            shap_map = _compute_mean_abs_shap(model, x_test, y_test, feature_cols, seed=seed)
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
