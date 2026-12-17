import json
import random
import time
from typing import Any, Dict, List, Tuple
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
    """Sample unique random trials ensuring full coverage of ALPHA_CANDIDATES."""
    rng = random.Random(seed)
    other_keys = [k for k in param_grid.keys() if k != "alpha"]
    alphas = param_grid.get("alpha", [1.0])

    trials: List[Dict[str, Any]] = []
    seen = set()

    # First ensure every alpha candidate gets at least one trial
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


def _build_lr_estimator(C: float, class_weight_dict: Dict[int, float], max_iter: int = 500) -> LogisticRegression:
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        class_weight=class_weight_dict,
        random_state=42,
    )


def _build_rf_estimator(params: Dict[str, Any], class_weight_dict: Dict[int, float]) -> RandomForestClassifier:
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
) -> Tuple[Dict[str, Any], Pipeline]:
    """Compare baseline vs optimized on 2016 validation, pick winner, and evaluate both on 2017 test."""
    # Baseline evaluation on 2016 validation & 2017 test (default argmax)
    base_val_probs = base_pipe.predict_proba(X_val)
    base_val_pred = np.argmax(base_val_probs, axis=1).astype(np.int32)
    base_val_f1 = round(_fast_macro_f1(y_val, base_val_pred), 4)
    base_tuned_mults, base_tuned_val_f1 = optimize_multipliers(
        base_val_probs, y_val, coarse_only=False
    )

    base_test_probs = base_pipe.predict_proba(X_test)
    base_test_pred = np.argmax(base_test_probs, axis=1).astype(np.int32)
    baseline_bundle = compute_eval_bundle(y_test, base_test_pred)

    # Optimized model threshold tuning strictly on 2016 validation
    opt_val_probs = opt_pipe.predict_proba(X_val)
    opt_mults, opt_val_f1 = optimize_multipliers(opt_val_probs, y_val, coarse_only=False)

    # Validation fallback guard: ensure chosen final model is the best on 2016 validation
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

    # Final untouched 2017 holdout test evaluation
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

    improvement = {
        "macro_f1_delta": round(
            opt_bundle["metrics"]["macro_f1"] - baseline_bundle["metrics"]["macro_f1"], 4
        ),
        "accuracy_delta": round(
            opt_bundle["metrics"]["accuracy"] - baseline_bundle["metrics"]["accuracy"], 4
        ),
        "weighted_f1_delta": round(
            opt_bundle["metrics"]["weighted_f1"] - baseline_bundle["metrics"]["weighted_f1"], 4
        ),
        "fatal_precision_delta": round(
            opt_bundle["per_class"]["Fatal"]["precision"]
            - baseline_bundle["per_class"]["Fatal"]["precision"],
            4,
        ),
        "fatal_recall_delta": round(
            opt_bundle["per_class"]["Fatal"]["recall"]
            - baseline_bundle["per_class"]["Fatal"]["recall"],
            4,
        ),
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
        "improvement": improvement,
        "feature_importances": feat_imp,
    }
    return result, winner_pipe


def run_training_pipeline(
    df: pd.DataFrame,
    train_start_year: int = TRAIN_START_YEAR,
    train_end_year: int = TRAIN_END_YEAR,
    val_year: int = VAL_YEAR,
    test_year: int = TEST_YEAR,
    max_train_rows: int = DEFAULT_MAX_TRAIN_ROWS,
    search_train_rows: int = DEFAULT_SEARCH_TRAIN_ROWS,
) -> Dict[str, Any]:
    """Run 3-way temporal split (train/val/test), optimization, and save artifacts."""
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

    # Stage 1 & Stage 2 Feature Selection (strictly on train_df)
    fs_report = run_stage1_and_stage2(train_df)
    selected_features = fs_report["stage2"]["selected_features"]

    X_train = _prepare_model_df(train_df, selected_features)
    y_train = train_df["target"].to_numpy(dtype=np.int32)
    X_search = _prepare_model_df(search_df, selected_features)
    y_search = search_df["target"].to_numpy(dtype=np.int32)
    X_val = _prepare_model_df(val_df, selected_features)
    y_val = val_df["target"].to_numpy(dtype=np.int32)
    X_test = _prepare_model_df(test_df, selected_features)
    y_test = test_df["target"].to_numpy(dtype=np.int32)

    # Pre-fit preprocessor ONCE for fast hyperparameter search
    search_pre, cat_cols, num_cols = build_preprocessor(selected_features)
    X_search_mat = search_pre.fit_transform(X_search)
    X_val_mat = search_pre.transform(X_val)

    # Precompute alpha weights on search split and full train split
    search_weights = {a: compute_alpha_weights(y_search, a) for a in ALPHA_CANDIDATES}
    full_weights = {a: compute_alpha_weights(y_train, a) for a in ALPHA_CANDIDATES}
    base_xgb_sw = compute_sample_weight(class_weight="balanced", y=y_train)

    # =========================================================================
    # 1. Logistic Regression (Baseline + Grid Search over C x alpha)
    # =========================================================================
    print("   -> [1/3] Lojistik Regresyon baseline ve hiperparametre araması...")
    pre_lr_base, _, _ = build_preprocessor(selected_features)
    base_lr = Pipeline(
        steps=[
            ("preprocessor", pre_lr_base),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=42)),
        ]
    )
    base_lr.fit(X_train, y_train)

    lr_trials = [{"C": c, "alpha": a} for c in [0.05, 0.2, 1.0, 5.0] for a in ALPHA_CANDIDATES]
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

    res_lr, win_lr = _finalize_model_result(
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
    joblib.dump(win_lr, ARTIFACTS_DIR / "model_logistic_regression.joblib", compress=3)

    # =========================================================================
    # 2. Random Forest (Baseline + Controlled Random Search)
    # =========================================================================
    print("   -> [2/3] Random Forest baseline ve hiperparametre araması...")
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
    rf_trials = _sample_unique_trials(rf_grid, n_trials=10, seed=42)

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

    res_rf, win_rf = _finalize_model_result(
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
    joblib.dump(win_rf, ARTIFACTS_DIR / "model_random_forest.joblib", compress=3)

    # =========================================================================
    # 3. XGBoost (Baseline + Controlled Random Search)
    # =========================================================================
    print("   -> [3/3] XGBoost baseline ve hiperparametre araması...")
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
    xgb_trials = _sample_unique_trials(xgb_grid, n_trials=14, seed=42)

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

    res_xgb, win_xgb = _finalize_model_result(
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
    joblib.dump(win_xgb, ARTIFACTS_DIR / "model_xgboost.joblib", compress=3)

    # =========================================================================
    # Stage 3 Embedded Feature Selection & Ablation Check (using winning XGBoost)
    # =========================================================================
    rf_imp_map = {x["feature"]: x["importance_pct"] for x in res_rf["feature_importances"]}
    xgb_imp_map = {x["feature"]: x["importance_pct"] for x in res_xgb["feature_importances"]}
    combined_stage3 = []
    for feat in selected_features:
        rf_p = rf_imp_map.get(feat, 0.0)
        xgb_p = xgb_imp_map.get(feat, 0.0)
        combined_stage3.append(
            {
                "feature": feat,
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
            abl_sw = base_xgb_sw
        else:
            abl_clf = _build_xgb_estimator(xgb_win_params)
            _, abl_sw = full_weights[xgb_win_params["alpha"]]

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
        "description": "Random Forest ve XGBoost gömülü (embedded) özellik önem sıralaması ve en düşük katkılı değişkenlerin çıkarılmasıyla performans etkisi (ablation) kontrolü.",
        "combined_importances": combined_stage3,
        "ablation_check": ablation_result,
        "final_model_features": selected_features,
    }
    save_feature_selection_report(fs_report)

    def _dist_dict(y_arr: np.ndarray) -> Dict[str, int]:
        vals, counts = np.unique(y_arr, return_counts=True)
        mapping = dict(zip(vals.tolist(), counts.tolist()))
        return {sev: int(mapping.get(i, 0)) for i, sev in enumerate(SEVERITY_ORDER)}

    models_list = [res_lr, res_rf, res_xgb]
    best_model = max(models_list, key=lambda m: m["metrics"]["macro_f1"])["model_key"]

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
            "val_class_distribution": _dist_dict(y_val),
            "test_class_distribution": _dist_dict(y_test),
            "selected_features_count": len(selected_features),
            "selected_features": selected_features,
        },
        "optimization_summary": {
            "objective": "macro_f1",
            "validation_year": val_year,
            "holdout_test_year": test_year,
            "alpha_formula": "w_c = (N / (K * n_c)) ** alpha",
            "alpha_candidates": ALPHA_CANDIDATES,
            "threshold_rule": "argmax(probs * [1.0, m_serious, m_fatal])",
            "trials_per_model": {
                "logistic_regression": len(lr_trials),
                "random_forest": len(rf_trials),
                "xgboost": len(xgb_trials),
            },
            "note": (
                "Hiperparametre araması, ılımlı sınıf ağırlığı (alpha) seçimi ve karar eşiği "
                "optimizasyonu yalnızca 2016 doğrulama seti üzerinde yapılmış; 2017 test seti "
                "yalnızca nihai Önce/Sonra değerlendirmesinde kullanılmıştır."
            ),
        },
        "best_model_by_macro_f1": best_model,
        "models": {m["model_key"]: m for m in models_list},
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload
