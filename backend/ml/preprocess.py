import sqlite3
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd

from backend.ml.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_CANDIDATES,
    DATA_PATH,
    DB_PATH,
    MISSING_STRINGS,
    SEVERITY_TO_INT,
    TARGET_COL,
)


RAW_USECOLS = [
    "Accident_Index",
    "1st_Road_Class",
    "Accident_Severity",
    "Date",
    "Day_of_Week",
    "Junction_Control",
    "Junction_Detail",
    "Latitude",
    "Light_Conditions",
    "Longitude",
    "Number_of_Vehicles",
    "Pedestrian_Crossing-Human_Control",
    "Pedestrian_Crossing-Physical_Facilities",
    "Road_Surface_Conditions",
    "Road_Type",
    "Speed_limit",
    "Time",
    "Urban_or_Rural_Area",
    "Weather_Conditions",
    "Year",
]


def _clean_categorical_series(s: pd.Series) -> Tuple[pd.Series, int]:
    """Normalize missing/unknown string codes into 'Missing' and return cleaned categorical series."""
    as_str = s.astype(str).str.strip()
    is_missing = s.isna() | as_str.isin(MISSING_STRINGS)
    missing_count = int(is_missing.sum())
    cleaned = as_str.where(~is_missing, "Missing")
    return cleaned.astype("category"), missing_count


def _clean_code_categorical(s: pd.Series) -> Tuple[pd.Series, int]:
    """Convert numeric crossing code columns (0.0, 1.0, ...) into clean string categories."""
    is_missing = s.isna()
    missing_count = int(is_missing.sum())
    cleaned = s.fillna(-1).astype(int).astype(str)
    cleaned = cleaned.where(~is_missing, "Missing")
    return cleaned.astype("category"), missing_count


def load_and_preprocess(
    build_sqlite: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Accident_Information.csv with memory-efficient types, clean values, and optionally build SQLite."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    dtype_hints = {
        "Accident_Index": "string",
        "1st_Road_Class": "category",
        "Accident_Severity": "string",
        "Date": "string",
        "Day_of_Week": "category",
        "Junction_Control": "string",
        "Junction_Detail": "string",
        "Latitude": "float32",
        "Light_Conditions": "string",
        "Longitude": "float32",
        "Number_of_Vehicles": "int16",
        "Pedestrian_Crossing-Human_Control": "float32",
        "Pedestrian_Crossing-Physical_Facilities": "float32",
        "Road_Surface_Conditions": "string",
        "Road_Type": "string",
        "Speed_limit": "float32",
        "Time": "string",
        "Urban_or_Rural_Area": "string",
        "Weather_Conditions": "string",
        "Year": "int16",
    }

    df = pd.read_csv(
        DATA_PATH,
        usecols=RAW_USECOLS,
        dtype=dtype_hints,
        low_memory=False,
    )

    total_raw_rows = int(len(df))

    # Target encoding
    df = df[df[TARGET_COL].isin(SEVERITY_TO_INT.keys())].copy()
    df["target"] = df[TARGET_COL].map(SEVERITY_TO_INT).astype("int8")

    # Derive Month from Date (YYYY-MM-DD)
    parsed_month = pd.to_numeric(df["Date"].str.slice(5, 7), errors="coerce")
    month_missing = int(parsed_month.isna().sum())
    df["Month"] = parsed_month.fillna(parsed_month.median()).astype("int8")

    # Derive Hour from Time (HH:MM)
    parsed_hour = pd.to_numeric(df["Time"].str.slice(0, 2), errors="coerce")
    parsed_hour = parsed_hour.where((parsed_hour >= 0) & (parsed_hour <= 23))
    hour_missing = int(parsed_hour.isna().sum())
    df["Hour"] = parsed_hour.fillna(parsed_hour.median()).astype("int8")

    # Clean Speed_limit (0.0 or missing -> NaN -> median imputed, kept float32 for pipeline)
    invalid_speed = df["Speed_limit"].isna() | (df["Speed_limit"] <= 0)
    speed_missing = int(invalid_speed.sum())
    df["Speed_limit"] = df["Speed_limit"].where(~invalid_speed, np.nan).astype("float32")
    df["Speed_limit"] = df["Speed_limit"].fillna(df["Speed_limit"].median()).astype("float32")

    missing_report: Dict[str, int] = {
        "Month_from_Date": month_missing,
        "Hour_from_Time": hour_missing,
        "Speed_limit": speed_missing,
        "Latitude": int(df["Latitude"].isna().sum()),
        "Longitude": int(df["Longitude"].isna().sum()),
    }

    # Clean categorical candidate features
    for col in CATEGORICAL_CANDIDATES:
        if col.startswith("Pedestrian_Crossing-"):
            cleaned_col, m_cnt = _clean_code_categorical(df[col])
        else:
            cleaned_col, m_cnt = _clean_categorical_series(df[col])
        df[col] = cleaned_col
        missing_report[col] = m_cnt

    # Distinguish "Not at junction" inside Junction_Control if missing & Junction_Detail says not at junction
    not_junc_mask = (
        (df["Junction_Detail"] == "Not at junction or within 20 metres")
        & (df["Junction_Control"] == "Missing")
    )
    if not_junc_mask.any():
        jc_str = df["Junction_Control"].astype(str)
        jc_str = jc_str.where(~not_junc_mask, "Not at junction or within 20 metres")
        df["Junction_Control"] = jc_str.astype("category")

    preprocess_summary = {
        "total_raw_rows": total_raw_rows,
        "total_clean_rows": int(len(df)),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "missing_and_invalid_counts": missing_report,
    }

    if build_sqlite:
        _build_sqlite_db(df)

    return df, preprocess_summary


def _build_sqlite_db(df: pd.DataFrame) -> None:
    """Persist geospatial and filterable accident records to SQLite for fast map queries."""
    valid_geo = df[df["Latitude"].notna() & df["Longitude"].notna()].copy()

    db_cols = [
        "Accident_Index",
        "Year",
        "Accident_Severity",
        "Latitude",
        "Longitude",
        "Speed_limit",
        "Weather_Conditions",
        "Road_Surface_Conditions",
        "Light_Conditions",
        "Road_Type",
        "Urban_or_Rural_Area",
        "1st_Road_Class",
        "Day_of_Week",
        "Hour",
        "Number_of_Vehicles",
    ]
    export_df = valid_geo[db_cols].copy()
    for c in export_df.select_dtypes(include=["category"]).columns:
        export_df[c] = export_df[c].astype(str)
    export_df["Accident_Index"] = export_df["Accident_Index"].astype(str)
    export_df["Accident_Severity"] = export_df["Accident_Severity"].astype(str)
    export_df["Speed_limit"] = export_df["Speed_limit"].astype("int16")
    export_df["Latitude"] = export_df["Latitude"].astype("float64").round(6)
    export_df["Longitude"] = export_df["Longitude"].astype("float64").round(6)

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        export_df.to_sql("accidents", conn, if_exists="replace", index=False, chunksize=50_000)
        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_acc_severity ON accidents(Accident_Severity)")
        cur.execute("CREATE INDEX idx_acc_weather ON accidents(Weather_Conditions)")
        cur.execute("CREATE INDEX idx_acc_speed ON accidents(Speed_limit)")
        cur.execute("CREATE INDEX idx_acc_year ON accidents(Year)")
        cur.execute("CREATE INDEX idx_acc_sev_year ON accidents(Accident_Severity, Year)")
        conn.commit()
    finally:
        conn.close()
