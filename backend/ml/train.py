import json
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from backend.ml.config import (
    ACCIDENT_ONLY_CANDIDATES,
    ALL_CANDIDATE_FEATURES,
    ALPHA_CANDIDATES,
    ARTIFACTS_DIR,
    CATEGORICAL_CANDIDATES,
    DEFAULT_MAX_TRAIN_ROWS,
    DEFAULT_SEARCH_TRAIN_ROWS,
    NUMERIC_CANDIDATES,
    SEVERITY_ORDER,
    TEST_YEAR,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
    VAL_YEAR,
    VEHICLE_CANDIDATES,
    VEHICLE_CONTINUOUS_CANDIDATES,
)
from backend.ml.feature_selection import (
    aggregate_feature_importances,
    run_stage1_and_stage2,
    save_feature_selection_report,
)


def build_preprocessor(
    selected_features: List[str],
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Create ColumnTransformer for selected categorical and numeric features."""
    cat_cols = [c for c in CATEGORICAL_CANDIDATES if c in selected_features]
    num_cols = [c for c in NUMERIC_CANDIDATES if c in selected_features]

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
    )
    return preprocessor, cat_cols, num_cols


def compute_alpha_weights(
    y: np.ndarray, alpha: float
) -> Tuple[Dict[int, float], np.ndarray]:
    """Compute parametric class weights w_c = (N / (K * n_c)) ** alpha."""
    n_total = len(y)
    n_classes = len(SEVERITY_ORDER)
    counts = np.bincount(y, minlength=n_classes)
    class_weight_dict: Dict[int, float] = {}
    for cls_idx in range(n_classes):
        cnt = max(int(counts[cls_idx]), 1)
        class_weight_dict[cls_idx] = float((n_total / (n_classes * cnt)) ** alpha)
    sample_weights = np.array([class_weight_dict[int(v)] for v in y], dtype=np.float32)
    return class_weight_dict, sample_weights


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute 3-class Macro-F1 using vectorized NumPy bincount."""
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
    return float(f1.mean())


def predict_with_multipliers(
    probs: np.ndarray, multipliers: Tuple[float, float, float]
) -> np.ndarray:
    """Predict class indices using argmax(probs * [1.0, m_serious, m_fatal])."""
    mult = np.asarray(multipliers, dtype=np.float64)
    return np.argmax(probs * mult, axis=1).astype(np.int32)


def optimize_multipliers(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    coarse_only: bool = False,
) -> Tuple[Tuple[float, float, float], float]:
    """Find class multipliers (1.0, m_serious, m_fatal) maximizing Macro-F1 on validation data."""
    if coarse_only:
        ms_grid = np.unique(np.concatenate(([1.0], np.geomspace(0.3, 5.5, 13))))
        mf_grid = np.unique(np.concatenate(([1.0], np.geomspace(0.1, 28.0, 19))))
    else:
        ms_grid = np.unique(np.concatenate(([1.0], np.geomspace(0.25, 6.5, 22))))
        mf_grid = np.unique(np.concatenate(([1.0], np.geomspace(0.08, 35.0, 32))))

    p0 = probs_val[:, 0]
    p1 = probs_val[:, 1]
    p2 = probs_val[:, 2]

    best_f1 = -1.0
    best_ms = 1.0
    best_mf = 1.0

    for ms in ms_grid:
        s1 = p1 * ms
        c01 = np.where(s1 > p0, 1, 0)
        m01 = np.maximum(p0, s1)
        for mf in mf_grid:
            pred = np.where(p2 * mf > m01, 2, c01)
            score = _fast_macro_f1(y_val, pred)
            if score > best_f1:
                best_f1 = score
                best_ms = float(ms)
                best_mf = float(mf)

    if not coarse_only:
        ms_fine = np.linspace(max(0.05, best_ms * 0.72), best_ms * 1.28, 17)
        mf_fine = np.linspace(max(0.05, best_mf * 0.72), best_mf * 1.28, 17)
        for ms in ms_fine:
            s1 = p1 * ms
            c01 = np.where(s1 > p0, 1, 0)
            m01 = np.maximum(p0, s1)
            for mf in mf_fine:
                pred = np.where(p2 * mf > m01, 2, c01)
                score = _fast_macro_f1(y_val, pred)
                if score > best_f1:
                    best_f1 = score
                    best_ms = float(ms)
                    best_mf = float(mf)

    return (1.0, round(best_ms, 4), round(best_mf, 4)), round(float(best_f1), 4)


def compute_eval_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute metrics, per-class scores, and confusion matrix for a prediction vector."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=SEVERITY_ORDER,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        sev: {
            "precision": round(float(cls_rep[sev]["precision"]), 4),
            "recall": round(float(cls_rep[sev]["recall"]), 4),
            "f1": round(float(cls_rep[sev]["f1-score"]), 4),
            "support": int(cls_rep[sev]["support"]),
        }
        for sev in SEVERITY_ORDER
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_list = cm.tolist()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, np.round(cm / row_sums * 100, 2), 0.0).tolist()

    return {
        "metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "weighted_f1": round(weighted_f1, 4),
            "weighted_precision": round(weighted_prec, 4),
            "weighted_recall": round(weighted_rec, 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": SEVERITY_ORDER,
            "counts": cm_list,
            "normalized_pct": cm_norm,
        },
    }


def _extract_feature_importances(
    pipeline: Pipeline, cat_cols: List[str], num_cols: List[str]
) -> List[Dict[str, Any]]:
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    feat_names = pre.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw_imp = np.mean(np.abs(clf.coef_), axis=0)
    else:
        raw_imp = np.zeros(len(feat_names))
    return aggregate_feature_importances(feat_names, raw_imp, cat_cols, num_cols)


def _prepare_model_df(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype(str)
    return out


def _sample_unique_trials(
    param_grid: Dict[str, List[Any]],
    n_trials: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample unique random trials ensuring full coverage of alpha candidates."""
    rng = random.Random(seed)
    other_keys = [k for k in param_grid.keys() if k != "alpha"]
    alphas = param_grid.get("alpha", [1.0])

    trials: List[Dict[str, Any]] = []
    seen = set()

    for idx in range(n_trials):
        alpha_val = alphas[idx % len(alphas)]
        for _ in range(50):
            cand = {"alpha": alpha_val}
            for k in other_keys:
                cand[k] = rng.choice(param_grid[k])
            key_tuple = tuple(sorted((k, str(v)) for k, v in cand.items()))
            if key_tuple not in seen:
                seen.add(key_tuple)
                trials.append(cand)
                break
    return trials


def _build_lr_estimator(
    C: float, class_weight_dict: Dict[int, float], max_iter: int = 500
) -> LogisticRegression:
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        class_weight=class_weight_dict,
        random_state=42,
    )


def _build_rf_estimator(
    params: Dict[str, Any], class_weight_dict: Dict[int, float]
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        class_weight=class_weight_dict,
        n_jobs=-1,
        random_state=42,
    )


def _build_xgb_estimator(params: Dict[str, Any]) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        min_child_weight=params["min_child_weight"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_lambda=params["reg_lambda"],
        tree_method="hist",
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )


def _bundle_deltas(after: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, float]:
    return {
        "macro_f1": round(after["metrics"]["macro_f1"] - before["metrics"]["macro_f1"], 4),
        "accuracy": round(after["metrics"]["accuracy"] - before["metrics"]["accuracy"], 4),
        "weighted_f1": round(
            after["metrics"]["weighted_f1"] - before["metrics"]["weighted_f1"], 4
        ),
        "Slight_f1": round(
            after["per_class"]["Slight"]["f1"] - before["per_class"]["Slight"]["f1"], 4
        ),
        "Serious_f1": round(
            after["per_class"]["Serious"]["f1"] - before["per_class"]["Serious"]["f1"], 4
        ),
        "Fatal_f1": round(
            after["per_class"]["Fatal"]["f1"] - before["per_class"]["Fatal"]["f1"], 4
        ),
        "Fatal_precision": round(
            after["per_class"]["Fatal"]["precision"]
            - before["per_class"]["Fatal"]["precision"],
            4,
        ),
        "Fatal_recall": round(
            after["per_class"]["Fatal"]["recall"] - before["per_class"]["Fatal"]["recall"],
            4,
        ),
    }


def _finalize_model_result(
    model_key: str,
    display_name: str,
    base_pipe: Pipeline,
    opt_pipe: Pipeline,
    best_params: Dict[str, Any],
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cat_cols: List[str],
    num_cols: List[str],
    train_seconds: float,
    search_seconds: float,
    trials_evaluated: int,
) -> Tuple[Dict[str, Any], Pipeline, Dict[str, Any]]:
    """Compare baseline vs optimized on validation split, pick winner, evaluate both on holdout test."""
    base_val_probs = base_pipe.predict_proba(X_val)
    base_val_pred = np.argmax(base_val_probs, axis=1).astype(np.int32)
    base_val_f1 = round(_fast_macro_f1(y_val, base_val_pred), 4)
    base_tuned_mults, base_tuned_val_f1 = optimize_multipliers(
        base_val_probs, y_val, coarse_only=False
    )

    base_test_probs = base_pipe.predict_proba(X_test)
    base_test_pred = np.argmax(base_test_probs, axis=1).astype(np.int32)
    baseline_bundle = compute_eval_bundle(y_test, base_test_pred)

    opt_val_probs = opt_pipe.predict_proba(X_val)
    opt_mults, opt_val_f1 = optimize_multipliers(opt_val_probs, y_val, coarse_only=False)

    used_baseline_fallback = False
    if opt_val_f1 >= max(base_val_f1, base_tuned_val_f1):
        winner_pipe = opt_pipe
        winner_mults = opt_mults
        winner_val_f1 = opt_val_f1
        winner_params = best_params
    elif base_tuned_val_f1 >= base_val_f1:
        winner_pipe = base_pipe
        winner_mults = base_tuned_mults
        winner_val_f1 = base_tuned_val_f1
        winner_params = {"fallback": "baseline_with_threshold_tuning", "alpha": 1.0}
        used_baseline_fallback = True
    else:
        winner_pipe = base_pipe
        winner_mults = (1.0, 1.0, 1.0)
        winner_val_f1 = base_val_f1
        winner_params = {"fallback": "baseline_default", "alpha": 1.0}
        used_baseline_fallback = True

    winner_test_probs = winner_pipe.predict_proba(X_test)
    winner_test_pred = predict_with_multipliers(winner_test_probs, winner_mults)
    opt_bundle = compute_eval_bundle(y_test, winner_test_pred)
    feat_imp = _extract_feature_importances(winner_pipe, cat_cols, num_cols)

    alpha_used = winner_params.get("alpha", 1.0)
    mult_dict = {
        "Slight": round(float(winner_mults[0]), 4),
        "Serious": round(float(winner_mults[1]), 4),
        "Fatal": round(float(winner_mults[2]), 4),
    }

    result = {
        "model_key": model_key,
        "display_name": display_name,
        "imbalance_method": f"alpha={alpha_used} + validation-tuned multipliers",
        "training_time_sec": round(train_seconds, 2),
        "search_time_sec": round(search_seconds, 2),
        "metrics": opt_bundle["metrics"],
        "per_class": opt_bundle["per_class"],
        "confusion_matrix": opt_bundle["confusion_matrix"],
        "baseline_metrics": baseline_bundle,
        "best_params": winner_params,
        "class_multipliers": mult_dict,
        "validation_metrics": {
            "baseline_val_macro_f1": base_val_f1,
            "optimized_val_macro_f1": winner_val_f1,
            "trials_evaluated": trials_evaluated,
            "used_baseline_fallback": used_baseline_fallback,
        },
        "feature_importances": feat_imp,
    }
    return result, winner_pipe, baseline_bundle


def _run_model_suite(
    suite_label: str,
    selected_features: List[str],
    train_df: pd.DataFrame,
    search_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lr_alphas: List[float],
    rf_n_trials: int,
    xgb_n_trials: int,
    save_joblib: bool = False,
) -> Dict[str, Any]:
    """Train & tune LR, RF, and XGBoost on a given feature list using train/val/test."""
    print(f"\n=== Model Seti: {suite_label} ({len(selected_features)} özellik) ===")
    X_train = _prepare_model_df(train_df, selected_features)
    y_train = train_df["target"].to_numpy(dtype=np.int32)
    X_search = _prepare_model_df(search_df, selected_features)
    y_search = search_df["target"].to_numpy(dtype=np.int32)
    X_val = _prepare_model_df(val_df, selected_features)
    y_val = val_df["target"].to_numpy(dtype=np.int32)
    X_test = _prepare_model_df(test_df, selected_features)
    y_test = test_df["target"].to_numpy(dtype=np.int32)

    search_pre, cat_cols, num_cols = build_preprocessor(selected_features)
    X_search_mat = search_pre.fit_transform(X_search)
    X_val_mat = search_pre.transform(X_val)

    all_alphas_needed = sorted(set(ALPHA_CANDIDATES) | set(lr_alphas))
    search_weights = {a: compute_alpha_weights(y_search, a) for a in all_alphas_needed}
    full_weights = {a: compute_alpha_weights(y_train, a) for a in all_alphas_needed}
    base_xgb_sw = compute_sample_weight(class_weight="balanced", y=y_train)

    results: Dict[str, Dict[str, Any]] = {}
    baselines: Dict[str, Dict[str, Any]] = {}

    # 1. Logistic Regression
    print(f"   -> [{suite_label}] [1/3] Lojistik Regresyon...")
    pre_lr_base, _, _ = build_preprocessor(selected_features)
    base_lr = Pipeline(
        steps=[
            ("preprocessor", pre_lr_base),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=42)),
        ]
    )
    base_lr.fit(X_train, y_train)

    lr_trials = [{"C": c, "alpha": a} for c in [0.05, 0.2, 1.0, 5.0] for a in lr_alphas]
    t_s0 = time.perf_counter()
    best_lr_val_f1 = -1.0
    best_lr_params: Dict[str, Any] = {"C": 1.0, "alpha": 1.0}
    for trial in lr_trials:
        cw, _ = search_weights[trial["alpha"]]
        clf = _build_lr_estimator(trial["C"], cw, max_iter=300)
        clf.fit(X_search_mat, y_search)
        probs_v = clf.predict_proba(X_val_mat)
        _, v_f1 = optimize_multipliers(probs_v, y_val, coarse_only=True)
        if v_f1 > best_lr_val_f1:
            best_lr_val_f1 = v_f1
            best_lr_params = trial
    lr_search_sec = time.perf_counter() - t_s0

    t_f0 = time.perf_counter()
    pre_lr_opt, _, _ = build_preprocessor(selected_features)
    cw_lr_opt, _ = full_weights[best_lr_params["alpha"]]
    opt_lr = Pipeline(
        steps=[
            ("preprocessor", pre_lr_opt),
            ("model", _build_lr_estimator(best_lr_params["C"], cw_lr_opt, max_iter=500)),
        ]
    )
    opt_lr.fit(X_train, y_train)
    lr_train_sec = time.perf_counter() - t_f0

    res_lr, win_lr, base_lr_b = _finalize_model_result(
        "logistic_regression",
        "Lojistik Regresyon (Baseline)",
        base_lr,
        opt_lr,
        best_lr_params,
        X_val,
        y_val,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        lr_train_sec,
        lr_search_sec,
        len(lr_trials),
    )
    results["logistic_regression"] = res_lr
    baselines["logistic_regression"] = base_lr_b
    if save_joblib:
        joblib.dump(win_lr, ARTIFACTS_DIR / "model_logistic_regression.joblib", compress=3)

    # 2. Random Forest
    print(f"   -> [{suite_label}] [2/3] Random Forest...")
    pre_rf_base, _, _ = build_preprocessor(selected_features)
    base_rf = Pipeline(
        steps=[
            ("preprocessor", pre_rf_base),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=16,
                    min_samples_leaf=15,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    base_rf.fit(X_train, y_train)

    rf_grid = {
        "max_depth": [12, 16, 22, None],
        "min_samples_leaf": [5, 15, 30],
        "max_features": ["sqrt", 0.5],
        "n_estimators": [150, 250],
        "alpha": ALPHA_CANDIDATES,
    }
    rf_trials = _sample_unique_trials(rf_grid, n_trials=rf_n_trials, seed=42)

    t_s0 = time.perf_counter()
    best_rf_val_f1 = -1.0
    best_rf_params: Dict[str, Any] = rf_trials[0]
    for trial in rf_trials:
        cw, _ = search_weights[trial["alpha"]]
        clf = _build_rf_estimator(trial, cw)
        clf.fit(X_search_mat, y_search)
        probs_v = clf.predict_proba(X_val_mat)
        _, v_f1 = optimize_multipliers(probs_v, y_val, coarse_only=True)
        if v_f1 > best_rf_val_f1:
            best_rf_val_f1 = v_f1
            best_rf_params = trial
    rf_search_sec = time.perf_counter() - t_s0

    t_f0 = time.perf_counter()
    pre_rf_opt, _, _ = build_preprocessor(selected_features)
    cw_rf_opt, _ = full_weights[best_rf_params["alpha"]]
    opt_rf = Pipeline(
        steps=[
            ("preprocessor", pre_rf_opt),
            ("model", _build_rf_estimator(best_rf_params, cw_rf_opt)),
        ]
    )
    opt_rf.fit(X_train, y_train)
    rf_train_sec = time.perf_counter() - t_f0

    res_rf, win_rf, base_rf_b = _finalize_model_result(
        "random_forest",
        "Random Forest",
        base_rf,
        opt_rf,
        best_rf_params,
        X_val,
        y_val,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        rf_train_sec,
        rf_search_sec,
        len(rf_trials),
    )
    results["random_forest"] = res_rf
    baselines["random_forest"] = base_rf_b
    if save_joblib:
        joblib.dump(win_rf, ARTIFACTS_DIR / "model_random_forest.joblib", compress=3)

    # 3. XGBoost
    print(f"   -> [{suite_label}] [3/3] XGBoost...")
    pre_xgb_base, _, _ = build_preprocessor(selected_features)
    base_xgb = Pipeline(
        steps=[
            ("preprocessor", pre_xgb_base),
            (
                "model",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=7,
                    learning_rate=0.08,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    base_xgb.fit(X_train, y_train, model__sample_weight=base_xgb_sw)

    xgb_grid = {
        "max_depth": [5, 7, 9],
        "learning_rate": [0.03, 0.06, 0.1],
        "min_child_weight": [5, 15, 30],
        "subsample": [0.7, 0.85],
        "colsample_bytree": [0.7, 0.85],
        "reg_lambda": [1.0, 5.0],
        "n_estimators": [200, 350],
        "alpha": ALPHA_CANDIDATES,
    }
    xgb_trials = _sample_unique_trials(xgb_grid, n_trials=xgb_n_trials, seed=42)

    t_s0 = time.perf_counter()
    best_xgb_val_f1 = -1.0
    best_xgb_params: Dict[str, Any] = xgb_trials[0]
    for trial in xgb_trials:
        _, sw = search_weights[trial["alpha"]]
        clf = _build_xgb_estimator(trial)
        clf.fit(X_search_mat, y_search, sample_weight=sw)
        probs_v = clf.predict_proba(X_val_mat)
        _, v_f1 = optimize_multipliers(probs_v, y_val, coarse_only=True)
        if v_f1 > best_xgb_val_f1:
            best_xgb_val_f1 = v_f1
            best_xgb_params = trial
    xgb_search_sec = time.perf_counter() - t_s0

    t_f0 = time.perf_counter()
    pre_xgb_opt, _, _ = build_preprocessor(selected_features)
    _, sw_xgb_opt = full_weights[best_xgb_params["alpha"]]
    opt_xgb = Pipeline(
        steps=[
            ("preprocessor", pre_xgb_opt),
            ("model", _build_xgb_estimator(best_xgb_params)),
        ]
    )
    opt_xgb.fit(X_train, y_train, model__sample_weight=sw_xgb_opt)
    xgb_train_sec = time.perf_counter() - t_f0

    res_xgb, win_xgb, base_xgb_b = _finalize_model_result(
        "xgboost",
        "XGBoost",
        base_xgb,
        opt_xgb,
        best_xgb_params,
        X_val,
        y_val,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        xgb_train_sec,
        xgb_search_sec,
        len(xgb_trials),
    )
    results["xgboost"] = res_xgb
    baselines["xgboost"] = base_xgb_b
    if save_joblib:
        joblib.dump(win_xgb, ARTIFACTS_DIR / "model_xgboost.joblib", compress=3)

    return {
        "results": results,
        "baselines": baselines,
        "full_weights": full_weights,
        "base_xgb_sw": base_xgb_sw,
        "trials": {
            "logistic_regression": len(lr_trials),
            "random_forest": len(rf_trials),
            "xgboost": len(xgb_trials),
        },
    }


def run_training_pipeline(
    df: pd.DataFrame,
    train_start_year: int = TRAIN_START_YEAR,
    train_end_year: int = TRAIN_END_YEAR,
    val_year: int = VAL_YEAR,
    test_year: int = TEST_YEAR,
    max_train_rows: int = DEFAULT_MAX_TRAIN_ROWS,
    search_train_rows: int = DEFAULT_SEARCH_TRAIN_ROWS,
    preprocess_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run 3-way temporal split and 3-stage progression training (Accident-Only -> + Vehicle)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_pool = df[(df["Year"] >= train_start_year) & (df["Year"] <= train_end_year)].copy()
    val_df = df[df["Year"] == val_year].copy()
    test_df = df[df["Year"] == test_year].copy()

    if len(train_pool) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Temporal split empty: train_pool={len(train_pool)}, val_df={len(val_df)}, test_df={len(test_df)}"
        )

    train_pool_rows = int(len(train_pool))
    if max_train_rows and max_train_rows > 0 and len(train_pool) > max_train_rows:
        _, train_df = train_test_split(
            train_pool,
            test_size=max_train_rows,
            stratify=train_pool["target"],
            random_state=42,
        )
        sampling_applied = True
    else:
        train_df = train_pool
        sampling_applied = False

    if search_train_rows and search_train_rows > 0 and len(train_df) > search_train_rows:
        _, search_df = train_test_split(
            train_df,
            test_size=search_train_rows,
            stratify=train_df["target"],
            random_state=42,
        )
    else:
        search_df = train_df

    compact_search_n = min(150_000, len(search_df))
    if compact_search_n < len(search_df):
        _, search_df_compact = train_test_split(
            search_df,
            test_size=compact_search_n,
            stratify=search_df["target"],
            random_state=42,
        )
    else:
        search_df_compact = search_df

    # Compute train-split medians for continuous vehicle defaults (leakage-free)
    vehicle_defaults: Dict[str, float] = {}
    for vc in VEHICLE_CONTINUOUS_CANDIDATES:
        if vc in train_df.columns and train_df[vc].notna().any():
            vehicle_defaults[vc] = round(float(train_df[vc].median()), 1)

    # -------------------------------------------------------------------------
    # Pass A: Accident-Only (Stages 1 & 2 for apples-to-apples 2016 comparison)
    # -------------------------------------------------------------------------
    fs_acc = run_stage1_and_stage2(train_df, candidate_features=ACCIDENT_ONLY_CANDIDATES)
    acc_selected_features = fs_acc["stage2"]["selected_features"]

    pass_a = _run_model_suite(
        suite_label="Sadece Yol/Cevre",
        selected_features=acc_selected_features,
        train_df=train_df,
        search_df=search_df_compact,
        val_df=val_df,
        test_df=test_df,
        lr_alphas=[0.0, 0.4, 0.7, 1.0],
        rf_n_trials=6,
        xgb_n_trials=8,
        save_joblib=False,
    )

    # -------------------------------------------------------------------------
    # Pass B: Accident + Vehicle (Stage 3 Production Models)
    # -------------------------------------------------------------------------
    has_vehicle_cols = all(c in df.columns for c in VEHICLE_CANDIDATES)
    full_candidates = ALL_CANDIDATE_FEATURES if has_vehicle_cols else ACCIDENT_ONLY_CANDIDATES
    fs_report = run_stage1_and_stage2(train_df, candidate_features=full_candidates)
    selected_features = fs_report["stage2"]["selected_features"]
    veh_selected_features = [f for f in selected_features if f in VEHICLE_CANDIDATES]

    pass_b = _run_model_suite(
        suite_label="Yol/Cevre + Arac",
        selected_features=selected_features,
        train_df=train_df,
        search_df=search_df,
        val_df=val_df,
        test_df=test_df,
        lr_alphas=ALPHA_CANDIDATES,
        rf_n_trials=10,
        xgb_n_trials=14,
        save_joblib=True,
    )

    res_lr = pass_b["results"]["logistic_regression"]
    res_rf = pass_b["results"]["random_forest"]
    res_xgb = pass_b["results"]["xgboost"]
    y_train = train_df["target"].to_numpy(dtype=np.int32)
    y_test = test_df["target"].to_numpy(dtype=np.int32)

    # -------------------------------------------------------------------------
    # Stage 3 Embedded Feature Selection & Ablation Check (winning XGBoost)
    # -------------------------------------------------------------------------
    rf_imp_map = {x["feature"]: x["importance_pct"] for x in res_rf["feature_importances"]}
    xgb_imp_map = {x["feature"]: x["importance_pct"] for x in res_xgb["feature_importances"]}
    combined_stage3 = []
    for feat in selected_features:
        rf_p = rf_imp_map.get(feat, 0.0)
        xgb_p = xgb_imp_map.get(feat, 0.0)
        combined_stage3.append(
            {
                "feature": feat,
                "source": "vehicle" if feat in VEHICLE_CANDIDATES else "accident",
                "rf_importance_pct": rf_p,
                "xgb_importance_pct": xgb_p,
                "mean_importance_pct": round((rf_p + xgb_p) / 2, 2),
            }
        )
    combined_stage3.sort(key=lambda x: x["mean_importance_pct"], reverse=True)

    lowest_two = [x["feature"] for x in combined_stage3[-2:]] if len(combined_stage3) > 4 else []
    ablation_result = None
    if lowest_two:
        reduced_features = [f for f in selected_features if f not in lowest_two]
        pre_abl, _, _ = build_preprocessor(reduced_features)
        xgb_win_params = res_xgb["best_params"]
        if "fallback" in xgb_win_params:
            abl_clf = XGBClassifier(
                n_estimators=220,
                max_depth=7,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )
            abl_sw = pass_b["base_xgb_sw"]
        else:
            abl_clf = _build_xgb_estimator(xgb_win_params)
            _, abl_sw = pass_b["full_weights"][xgb_win_params["alpha"]]

        pipe_abl = Pipeline(steps=[("preprocessor", pre_abl), ("model", abl_clf)])
        X_tr_abl = _prepare_model_df(train_df, reduced_features)
        X_te_abl = _prepare_model_df(test_df, reduced_features)
        pipe_abl.fit(X_tr_abl, y_train, model__sample_weight=abl_sw)
        abl_probs = pipe_abl.predict_proba(X_te_abl)
        xgb_mults = (
            res_xgb["class_multipliers"]["Slight"],
            res_xgb["class_multipliers"]["Serious"],
            res_xgb["class_multipliers"]["Fatal"],
        )
        y_pred_abl = predict_with_multipliers(abl_probs, xgb_mults)
        abl_acc = round(float(accuracy_score(y_test, y_pred_abl)), 4)
        abl_mf1 = round(float(f1_score(y_test, y_pred_abl, average="macro", zero_division=0)), 4)
        ablation_result = {
            "dropped_lowest_features": lowest_two,
            "model_used": "XGBoost",
            "full_accuracy": res_xgb["metrics"]["accuracy"],
            "reduced_accuracy": abl_acc,
            "accuracy_delta": round(abl_acc - res_xgb["metrics"]["accuracy"], 4),
            "full_macro_f1": res_xgb["metrics"]["macro_f1"],
            "reduced_macro_f1": abl_mf1,
            "macro_f1_delta": round(abl_mf1 - res_xgb["metrics"]["macro_f1"], 4),
        }

    fs_report["stage3"] = {
        "description": "Random Forest ve XGBoost gömülü (embedded) özellik önem sıralaması (Yol/Çevre + Araç) ve ablation kontrolü.",
        "combined_importances": combined_stage3,
        "ablation_check": ablation_result,
        "final_model_features": selected_features,
        "vehicle_selected_features": veh_selected_features,
    }
    save_feature_selection_report(fs_report)

    # -------------------------------------------------------------------------
    # Build 3-stage progression_comparison & enriched models payload
    # -------------------------------------------------------------------------
    progression_models: Dict[str, Any] = {}
    final_models: Dict[str, Any] = {}

    for mk in ["logistic_regression", "random_forest", "xgboost"]:
        s1 = pass_a["baselines"][mk]
        s2_full = pass_a["results"][mk]
        s3_full = pass_b["results"][mk]

        s2_compact = {
            "metrics": s2_full["metrics"],
            "per_class": s2_full["per_class"],
            "confusion_matrix": s2_full["confusion_matrix"],
            "best_params": s2_full["best_params"],
            "class_multipliers": s2_full["class_multipliers"],
        }
        s3_compact = {
            "metrics": s3_full["metrics"],
            "per_class": s3_full["per_class"],
            "confusion_matrix": s3_full["confusion_matrix"],
            "best_params": s3_full["best_params"],
            "class_multipliers": s3_full["class_multipliers"],
        }

        d_vs_s2 = _bundle_deltas(s3_full, s2_full)
        d_vs_s1 = _bundle_deltas(s3_full, s1)

        progression_models[mk] = {
            "display_name": s3_full["display_name"],
            "accident_only_baseline": s1,
            "accident_only_optimized": s2_compact,
            "with_vehicle_optimized": s3_compact,
            "deltas_vs_stage2": d_vs_s2,
            "deltas_vs_stage1": d_vs_s1,
        }

        final_models[mk] = {
            **s3_full,
            "baseline_metrics": s1,
            "accident_only_optimized_metrics": s2_compact,
            "improvement": {
                "macro_f1_delta": d_vs_s1["macro_f1"],
                "accuracy_delta": d_vs_s1["accuracy"],
                "weighted_f1_delta": d_vs_s1["weighted_f1"],
                "fatal_precision_delta": d_vs_s1["Fatal_precision"],
                "fatal_recall_delta": d_vs_s1["Fatal_recall"],
                "slight_f1_delta": d_vs_s1["Slight_f1"],
                "serious_f1_delta": d_vs_s1["Serious_f1"],
                "fatal_f1_delta": d_vs_s1["Fatal_f1"],
                "vs_accident_only_optimized": d_vs_s2,
            },
        }

    def _dist_dict(y_arr: np.ndarray) -> Dict[str, int]:
        vals, counts = np.unique(y_arr, return_counts=True)
        mapping = dict(zip(vals.tolist(), counts.tolist()))
        return {sev: int(mapping.get(i, 0)) for i, sev in enumerate(SEVERITY_ORDER)}

    best_model = max(
        final_models.values(), key=lambda m: m["metrics"]["macro_f1"]
    )["model_key"]

    veh_integration = (preprocess_summary or {}).get("vehicle_integration")

    metrics_payload = {
        "split_info": {
            "split_strategy": "Veri Sızıntısız 3'lü Zamansal Ayrım (Train / Validation / Holdout Test)",
            "train_years": f"{train_start_year}-{train_end_year}",
            "val_year": val_year,
            "test_year": test_year,
            "total_dataset_rows": int(len(df)),
            "train_pool_rows": train_pool_rows,
            "train_used_rows": int(len(train_df)),
            "search_train_rows": int(len(search_df)),
            "sampling_applied": sampling_applied,
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_class_distribution": _dist_dict(y_train),
            "val_class_distribution": _dist_dict(val_df["target"].to_numpy(dtype=np.int32)),
            "test_class_distribution": _dist_dict(y_test),
            "selected_features_count": len(selected_features),
            "selected_features": selected_features,
            "accident_only_selected_features": acc_selected_features,
            "vehicle_selected_features": veh_selected_features,
            "vehicle_defaults": vehicle_defaults,
            "vehicle_integration": veh_integration,
        },
        "optimization_summary": {
            "objective": "macro_f1",
            "validation_year": val_year,
            "holdout_test_year": test_year,
            "vehicle_features_added": bool(veh_selected_features),
            "alpha_formula": "w_c = (N / (K * n_c)) ** alpha",
            "alpha_candidates": ALPHA_CANDIDATES,
            "threshold_rule": "argmax(probs * [1.0, m_serious, m_fatal])",
            "trials_per_model": pass_b["trials"],
            "note": (
                "Vehicle_Information.csv 2004-2016 dönemini kapsadığı ve 2017'de %0 eşleşmeye "
                "sahip olduğu için 3 aşamalı adil karşılaştırma 2005-2014 eğitim, 2015 doğrulama "
                "(%100 araç eşleşmesi) ve 2016 nihai test (%100 araç eşleşmesi) ayrımında yapılmıştır."
            ),
        },
        "progression_comparison": {
            "test_year": test_year,
            "stages": [
                {"key": "accident_only_baseline", "label": "1. Sadece Yol/Çevre (Baseline)"},
                {"key": "accident_only_optimized", "label": "2. Sadece Yol/Çevre (Optimize)"},
                {"key": "with_vehicle_optimized", "label": "3. Yol/Çevre + Araç (Optimize)"},
            ],
            "models": progression_models,
        },
        "best_model_by_macro_f1": best_model,
        "models": final_models,
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload
