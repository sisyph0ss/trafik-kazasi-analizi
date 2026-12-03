import json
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
    ARTIFACTS_DIR,
    CATEGORICAL_CANDIDATES,
    DEFAULT_MAX_TRAIN_ROWS,
    NUMERIC_CANDIDATES,
    SEVERITY_ORDER,
    TEST_YEAR,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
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


def evaluate_model(
    model_key: str,
    display_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cat_cols: List[str],
    num_cols: List[str],
    train_seconds: float,
    imbalance_method: str,
) -> Dict[str, Any]:
    """Compute metrics, confusion matrix, and aggregated feature importances on test data."""
    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    weighted_prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

    cls_rep = classification_report(
        y_test,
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

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    cm_list = cm.tolist()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, np.round(cm / row_sums * 100, 2), 0.0).tolist()

    # Feature importances / coefficients
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    feat_names = pre.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw_imp = np.mean(np.abs(clf.coef_), axis=0)
    else:
        raw_imp = np.zeros(len(feat_names))

    aggregated_imp = aggregate_feature_importances(feat_names, raw_imp, cat_cols, num_cols)

    return {
        "model_key": model_key,
        "display_name": display_name,
        "imbalance_method": imbalance_method,
        "training_time_sec": round(train_seconds, 2),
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
        "feature_importances": aggregated_imp,
    }


def _prepare_model_df(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype(str)
    return out


def run_training_pipeline(
    df: pd.DataFrame,
    train_start_year: int = TRAIN_START_YEAR,
    train_end_year: int = TRAIN_END_YEAR,
    test_year: int = TEST_YEAR,
    max_train_rows: int = DEFAULT_MAX_TRAIN_ROWS,
) -> Dict[str, Any]:
    """Run temporal split, 3-stage feature selection, train 3 models, and save artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_pool = df[(df["Year"] >= train_start_year) & (df["Year"] <= train_end_year)].copy()
    test_df = df[df["Year"] == test_year].copy()

    if len(train_pool) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Temporal split empty: train_pool={len(train_pool)}, test_df={len(test_df)}"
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

    # Stage 1 & Stage 2 Feature Selection (strictly on train_df)
    fs_report = run_stage1_and_stage2(train_df)
    selected_features = fs_report["stage2"]["selected_features"]

    X_train = _prepare_model_df(train_df, selected_features)
    y_train = train_df["target"].to_numpy(dtype=np.int32)
    X_test = _prepare_model_df(test_df, selected_features)
    y_test = test_df["target"].to_numpy(dtype=np.int32)

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # 1. Logistic Regression (Baseline)
    pre_lr, cat_cols, num_cols = build_preprocessor(selected_features)
    pipe_lr = Pipeline(
        steps=[
            ("preprocessor", pre_lr),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    C=1.0,
                    random_state=42,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_lr.fit(X_train, y_train)
    lr_time = time.perf_counter() - t0
    res_lr = evaluate_model(
        "logistic_regression",
        "Lojistik Regresyon (Baseline)",
        pipe_lr,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        lr_time,
        'class_weight="balanced"',
    )
    joblib.dump(pipe_lr, ARTIFACTS_DIR / "model_logistic_regression.joblib", compress=3)

    # 2. Random Forest
    pre_rf, _, _ = build_preprocessor(selected_features)
    pipe_rf = Pipeline(
        steps=[
            ("preprocessor", pre_rf),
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
    t0 = time.perf_counter()
    pipe_rf.fit(X_train, y_train)
    rf_time = time.perf_counter() - t0
    res_rf = evaluate_model(
        "random_forest",
        "Random Forest",
        pipe_rf,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        rf_time,
        'class_weight="balanced_subsample"',
    )
    joblib.dump(pipe_rf, ARTIFACTS_DIR / "model_random_forest.joblib", compress=3)

    # 3. XGBoost
    pre_xgb, _, _ = build_preprocessor(selected_features)
    pipe_xgb = Pipeline(
        steps=[
            ("preprocessor", pre_xgb),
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
    t0 = time.perf_counter()
    pipe_xgb.fit(X_train, y_train, model__sample_weight=sample_weights)
    xgb_time = time.perf_counter() - t0
    res_xgb = evaluate_model(
        "xgboost",
        "XGBoost",
        pipe_xgb,
        X_test,
        y_test,
        cat_cols,
        num_cols,
        xgb_time,
        'compute_sample_weight("balanced")',
    )
    joblib.dump(pipe_xgb, ARTIFACTS_DIR / "model_xgboost.joblib", compress=3)

    # Stage 3 Embedded Feature Selection analysis & ablation check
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
        pre_abl, cat_a, num_a = build_preprocessor(reduced_features)
        pipe_abl = Pipeline(
            steps=[
                ("preprocessor", pre_abl),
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
        X_tr_abl = _prepare_model_df(train_df, reduced_features)
        X_te_abl = _prepare_model_df(test_df, reduced_features)
        pipe_abl.fit(X_tr_abl, y_train, model__sample_weight=sample_weights)
        y_pred_abl = pipe_abl.predict(X_te_abl)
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
            "split_strategy": "Zamansal Ayrım (Temporal Split)",
            "train_years": f"{train_start_year}-{train_end_year}",
            "test_year": test_year,
            "total_dataset_rows": int(len(df)),
            "train_pool_rows": train_pool_rows,
            "train_used_rows": int(len(train_df)),
            "sampling_applied": sampling_applied,
            "test_rows": int(len(test_df)),
            "train_class_distribution": _dist_dict(y_train),
            "test_class_distribution": _dist_dict(y_test),
            "selected_features_count": len(selected_features),
            "selected_features": selected_features,
        },
        "best_model_by_macro_f1": best_model,
        "models": {m["model_key"]: m for m in models_list},
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload
