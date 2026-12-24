import json
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from backend.ml.analysis import run_chi_square_test
from backend.ml.config import (
    ACCIDENT_NUMERIC_CANDIDATES,
    ALL_CANDIDATE_FEATURES,
    ARTIFACTS_DIR,
    CATEGORICAL_CANDIDATES,
    NUMERIC_CANDIDATES,
    STAGE1_EXCLUSIONS,
    VEHICLE_BINARY_CANDIDATES,
    VEHICLE_CONTINUOUS_CANDIDATES,
)


def run_stage1_and_stage2(
    train_df: pd.DataFrame,
    cramers_v_threshold: float = 0.008,
    mi_threshold: float = 0.0003,
    candidate_features: List[str] = None,
) -> Dict[str, Any]:
    """Run Stage 1 (domain/leakage exclusions) and Stage 2 (Chi-Square, Cramér's V, MI) on train_df."""
    candidates = list(candidate_features) if candidate_features is not None else list(ALL_CANDIDATE_FEATURES)

    # Stage 2: Chi-square & Cramér's V on training split
    stat_df = train_df.copy()
    if "Number_of_Vehicles" in stat_df.columns and "Number_of_Vehicles" in candidates:
        stat_df["Number_of_Vehicles"] = (
            stat_df["Number_of_Vehicles"].clip(upper=5).astype(int).astype(str)
        )

    # Bin continuous vehicle features for Chi-Square contingency tables (NaN -> "Missing")
    for cont_col in VEHICLE_CONTINUOUS_CANDIDATES:
        if cont_col in candidates and cont_col in stat_df.columns:
            s = stat_df[cont_col]
            binned = pd.Series("Missing", index=stat_df.index, dtype="object")
            valid_mask = s.notna()
            if valid_mask.any():
                binned.loc[valid_mask] = (
                    pd.qcut(s.loc[valid_mask], q=6, duplicates="drop").astype(str)
                )
            stat_df[cont_col] = binned

    chi2_results = []
    for col in candidates:
        res = run_chi_square_test(stat_df, col)
        chi2_results.append(res)

    sample_n = min(100_000, len(train_df))
    if sample_n < len(train_df):
        _, mi_df = train_test_split(
            train_df,
            test_size=sample_n,
            stratify=train_df["target"],
            random_state=42,
        )
    else:
        mi_df = train_df

    X_enc = pd.DataFrame(index=mi_df.index)
    discrete_mask = []
    cat_cols_present = [c for c in CATEGORICAL_CANDIDATES if c in candidates and c in mi_df.columns]
    num_cols_present = [c for c in NUMERIC_CANDIDATES if c in candidates and c in mi_df.columns]

    if cat_cols_present:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_cat = enc.fit_transform(mi_df[cat_cols_present].astype(str))
        for i, c in enumerate(cat_cols_present):
            X_enc[c] = X_cat[:, i].astype(int)
            discrete_mask.append(True)

    discrete_num_set = set(ACCIDENT_NUMERIC_CANDIDATES) | set(VEHICLE_BINARY_CANDIDATES)
    for c in num_cols_present:
        col_vals = mi_df[c].astype(float)
        if col_vals.isna().any():
            med = float(train_df[c].median()) if train_df[c].notna().any() else 0.0
            col_vals = col_vals.fillna(med)
        X_enc[c] = col_vals.values
        discrete_mask.append(c in discrete_num_set)

    ordered_cols = cat_cols_present + num_cols_present
    mi_scores = mutual_info_classif(
        X_enc[ordered_cols].values,
        mi_df["target"].values,
        discrete_features=discrete_mask,
        random_state=42,
    )
    mi_map = {col: round(float(score), 6) for col, score in zip(ordered_cols, mi_scores)}

    stage2_rows: List[Dict[str, Any]] = []
    selected_features: List[str] = []
    eliminated_stage2: List[Dict[str, Any]] = []

    for row in chi2_results:
        col = row["variable"]
        mi_val = mi_map.get(col, 0.0)
        keep = row["significant"] and (
            row["cramers_v"] >= cramers_v_threshold or mi_val >= mi_threshold
        )
        entry = {
            **row,
            "mutual_info": mi_val,
            "kept": bool(keep),
            "decision_reason": (
                "İstatistiksel olarak anlamlı ve etki eşiği üzerinde"
                if keep
                else f"Düşük etki/katkı (Cramér's V={row['cramers_v']}, MI={mi_val})"
            ),
        }
        stage2_rows.append(entry)
        if keep:
            selected_features.append(col)
        else:
            eliminated_stage2.append(entry)

    stage2_rows.sort(key=lambda x: x["cramers_v"], reverse=True)

    return {
        "stage1": {
            "description": "Alan bilgisi, kimlik/idari kodlar, aşırı eksik veri (>%40) ve kaza sonrası veri sızıntısı (Data Leakage) elemesi.",
            "excluded_count": len(STAGE1_EXCLUSIONS),
            "excluded_features": STAGE1_EXCLUSIONS,
            "remaining_candidates": candidates,
        },
        "stage2": {
            "description": "Eğitim seti üzerinde Ki-Kare Bağımsızlık Testi, Cramér's V etki büyüklüğü ve Mutual Information kontrolü.",
            "thresholds": {
                "p_value_max": 0.05,
                "cramers_v_min": cramers_v_threshold,
                "mutual_info_min": mi_threshold,
            },
            "mi_sample_size": int(len(mi_df)),
            "results": stage2_rows,
            "selected_features": selected_features,
            "eliminated_features": eliminated_stage2,
        },
    }


def aggregate_feature_importances(
    feature_names_out: np.ndarray,
    importances: np.ndarray,
    original_categorical: List[str],
    original_numeric: List[str],
) -> List[Dict[str, Any]]:
    """Aggregate OneHotEncoder-expanded feature importances back to original feature names."""
    totals: Dict[str, float] = {f: 0.0 for f in original_categorical + original_numeric}

    for fname, imp in zip(feature_names_out, importances):
        # ColumnTransformer prefixes: "cat__<col>_<val>" or "num__<col>"
        clean_name = fname.split("__", 1)[-1]
        matched = None
        if clean_name in totals:
            matched = clean_name
        else:
            # Match longest original categorical feature prefix followed by '_'
            for cat_col in sorted(original_categorical, key=len, reverse=True):
                if clean_name.startswith(f"{cat_col}_"):
                    matched = cat_col
                    break
        if matched is not None:
            totals[matched] += float(abs(imp))

    total_sum = sum(totals.values()) or 1.0
    ranked = [
        {
            "feature": feat,
            "importance": round(val, 6),
            "importance_pct": round(val / total_sum * 100, 2),
        }
        for feat, val in totals.items()
    ]
    ranked.sort(key=lambda x: x["importance"], reverse=True)
    return ranked


def save_feature_selection_report(report: Dict[str, Any]) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "feature_selection.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
