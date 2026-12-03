import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from backend.ml.config import (
    ANALYSIS_DIMENSIONS,
    ARTIFACTS_DIR,
    SEVERITY_ORDER,
    TARGET_COL,
)


DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def compute_cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    """Compute Cramér's V effect size for a contingency table."""
    min_dim = min(r - 1, c - 1)
    if n <= 0 or min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def _effect_size_label(v: float, df_star: int = 2) -> str:
    """Interpret Cramér's V magnitude for df* = 2 (Cohen 1988)."""
    if df_star >= 2:
        if v < 0.07:
            return "Çok Zayıf / İhmal Edilebilir"
        if v < 0.21:
            return "Zayıf"
        if v < 0.35:
            return "Orta"
        return "Güçlü"
    if v < 0.10:
        return "Çok Zayıf / İhmal Edilebilir"
    if v < 0.30:
        return "Zayıf"
    if v < 0.50:
        return "Orta"
    return "Güçlü"


def _crosstab_records(
    df: pd.DataFrame,
    group_col: str,
    ordered_keys: List[Any] = None,
) -> List[Dict[str, Any]]:
    """Build crosstab count & rate records for a grouping column vs Accident_Severity."""
    ct = pd.crosstab(df[group_col], df[TARGET_COL])
    for sev in SEVERITY_ORDER:
        if sev not in ct.columns:
            ct[sev] = 0
    ct = ct[SEVERITY_ORDER]
    ct["Total"] = ct.sum(axis=1)

    if ordered_keys is not None:
        existing = [k for k in ordered_keys if k in ct.index]
        extra = [k for k in ct.index if k not in existing]
        ct = ct.loc[existing + extra]
    else:
        ct = ct.sort_values("Total", ascending=False)

    grand_total = int(ct["Total"].sum())
    rows: List[Dict[str, Any]] = []
    for idx, row in ct.iterrows():
        total = int(row["Total"])
        if total == 0:
            continue
        slight = int(row["Slight"])
        serious = int(row["Serious"])
        fatal = int(row["Fatal"])
        rows.append(
            {
                "category": str(idx),
                "total": total,
                "share_pct": round(total / grand_total * 100, 2) if grand_total else 0.0,
                "Slight": slight,
                "Serious": serious,
                "Fatal": fatal,
                "slight_rate": round(slight / total * 100, 2),
                "serious_rate": round(serious / total * 100, 2),
                "fatal_rate": round(fatal / total * 100, 2),
                "serious_fatal_rate": round((serious + fatal) / total * 100, 2),
            }
        )
    return rows


def run_chi_square_test(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Run Pearson Chi-Square test of independence and Cramér's V excluding Missing values."""
    series = df[col]
    if pd.api.types.is_numeric_dtype(series):
        valid_mask = series.notna()
        s_valid = series[valid_mask].astype(int).astype(str)
    else:
        s_str = series.astype(str)
        valid_mask = s_str != "Missing"
        s_valid = s_str[valid_mask]

    y_valid = df.loc[valid_mask, TARGET_COL]
    ct = pd.crosstab(s_valid, y_valid)
    # Remove any zero-sum rows/cols just in case
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    n_obs = int(ct.values.sum())
    chi2, p_val, dof, _ = chi2_contingency(ct)
    r, c = ct.shape
    v = compute_cramers_v(chi2, n_obs, r, c)
    df_star = min(r - 1, c - 1)
    return {
        "variable": col,
        "n_observations": n_obs,
        "n_categories": int(r),
        "chi2": round(float(chi2), 2),
        "p_value": float(p_val),
        "p_value_display": "< 0.0001" if p_val < 1e-4 else f"{p_val:.4f}",
        "dof": int(dof),
        "cramers_v": round(v, 4),
        "effect_size": _effect_size_label(v, df_star),
        "significant": bool(p_val < 0.05),
    }


def generate_analytics(
    df: pd.DataFrame,
    preprocess_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exploratory & statistical summaries and write analytics.json."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    total = int(len(df))
    sev_counts = df[TARGET_COL].value_counts()
    severity_distribution = [
        {
            "severity": sev,
            "count": int(sev_counts.get(sev, 0)),
            "percentage": round(int(sev_counts.get(sev, 0)) / total * 100, 2),
        }
        for sev in SEVERITY_ORDER
    ]

    yearly_rows = _crosstab_records(
        df,
        "Year",
        ordered_keys=sorted(df["Year"].unique().tolist()),
    )
    for r in yearly_rows:
        r["year"] = int(r["category"])

    hourly_rows = _crosstab_records(
        df,
        "Hour",
        ordered_keys=list(range(24)),
    )
    for r in hourly_rows:
        r["hour"] = int(r["category"])

    daily_rows = _crosstab_records(
        df,
        "Day_of_Week",
        ordered_keys=DAY_ORDER,
    )

    dimensions: Dict[str, List[Dict[str, Any]]] = {}
    for dim in ANALYSIS_DIMENSIONS:
        ordered = None
        if dim == "Day_of_Week":
            ordered = DAY_ORDER
        elif dim == "Speed_limit":
            ordered = sorted(df["Speed_limit"].dropna().unique().tolist())
        rows = _crosstab_records(df, dim, ordered_keys=ordered)
        if dim == "Speed_limit":
            for r in rows:
                r["category"] = f"{int(float(r['category']))} mph"
        dimensions[dim] = rows

    # Statistical independence tests across all analysis dimensions + crossing/time variables
    test_cols = ANALYSIS_DIMENSIONS + [
        "Junction_Control",
        "Pedestrian_Crossing-Human_Control",
        "Pedestrian_Crossing-Physical_Facilities",
        "Hour",
        "Month",
    ]
    chi_square_tests = [run_chi_square_test(df, col) for col in test_cols]
    chi_square_tests.sort(key=lambda x: x["cramers_v"], reverse=True)

    # Filter options for UI (map + prediction form)
    speed_limits = sorted([int(x) for x in df["Speed_limit"].dropna().unique().tolist()])
    years = sorted([int(x) for x in df["Year"].unique().tolist()])

    def _clean_opts(col: str) -> List[str]:
        vals = [str(v) for v in df[col].dropna().unique().tolist() if str(v) != "Missing"]
        return sorted(vals)

    analytics = {
        "overview": {
            "total_accidents": total,
            "year_min": int(df["Year"].min()),
            "year_max": int(df["Year"].max()),
            "years_count": len(years),
            "severity_distribution": severity_distribution,
            "preprocess_summary": preprocess_summary,
        },
        "yearly_trends": yearly_rows,
        "hourly_distribution": hourly_rows,
        "daily_distribution": daily_rows,
        "dimensions": dimensions,
        "chi_square_tests": chi_square_tests,
        "filter_options": {
            "severities": SEVERITY_ORDER,
            "years": years,
            "speed_limits": speed_limits,
            "weather_conditions": _clean_opts("Weather_Conditions"),
            "road_surface_conditions": _clean_opts("Road_Surface_Conditions"),
            "light_conditions": _clean_opts("Light_Conditions"),
            "road_types": _clean_opts("Road_Type"),
            "urban_or_rural": _clean_opts("Urban_or_Rural_Area"),
            "road_classes": _clean_opts("1st_Road_Class"),
            "junction_details": _clean_opts("Junction_Detail"),
            "junction_controls": _clean_opts("Junction_Control"),
            "days_of_week": DAY_ORDER,
            "pedestrian_human_control": _clean_opts("Pedestrian_Crossing-Human_Control"),
            "pedestrian_physical_facilities": _clean_opts("Pedestrian_Crossing-Physical_Facilities"),
        },
    }

    out_path = ARTIFACTS_DIR / "analytics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analytics, f, ensure_ascii=False, indent=2)

    return analytics
