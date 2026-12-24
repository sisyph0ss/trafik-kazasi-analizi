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
    VEHICLE_BINARY_CANDIDATES,
    VEHICLE_CONTINUOUS_CANDIDATES,
    VEHICLE_DATA_PATH,
)


AGE_BAND_MIDPOINTS = {
    "0 - 5": 2.5,
    "6 - 10": 8.0,
    "11 - 15": 13.0,
    "16 - 20": 18.0,
    "21 - 25": 23.0,
    "26 - 35": 30.5,
    "36 - 45": 40.5,
    "46 - 55": 50.5,
    "56 - 65": 60.5,
    "66 - 75": 70.5,
    "Over 75": 80.0,
}

MOTORCYCLE_TYPES = {
    "Motorcycle over 500cc",
    "Motorcycle 125cc and under",
    "Motorcycle 50cc and under",
    "Motorcycle over 125cc and up to 500cc",
    "Motorcycle - unknown cc",
    "Electric motorcycle",
}

HGV_OR_BUS_TYPES = {
    "Bus or coach (17 or more pass seats)",
    "Minibus (8 - 16 passenger seats)",
    "Goods 7.5 tonnes mgw and over",
    "Goods over 3.5t. and under 7.5t",
    "Goods vehicle - unknown weight",
}

SKIDDING_OVERTURNING_VALUES = {
    "Skidded",
    "Skidded and overturned",
    "Overturned",
    "Jackknifed",
    "Jackknifed and overturned",
}

NOT_LEFT_CARRIAGEWAY_VALUES = {
    "Did not leave carriageway",
    "Data missing or out of range",
    "",
    "NA",
    "None",
}

VEHICLE_USECOLS = [
    "Accident_Index",
    "Vehicle_Type",
    "Age_Band_of_Driver",
    "Age_of_Vehicle",
    "Engine_Capacity_.CC.",
    "Skidding_and_Overturning",
    "Vehicle_Leaving_Carriageway",
    "X1st_Point_of_Impact",
    "Year",
]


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


def load_and_aggregate_vehicles() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Vehicle_Information.csv (latin1, preserving 'None') and aggregate to 1 row per Accident_Index."""
    vdf = pd.read_csv(
        VEHICLE_DATA_PATH,
        usecols=VEHICLE_USECOLS,
        encoding="latin1",
        keep_default_na=False,
        dtype=str,
        low_memory=False,
    )
    raw_rows = int(len(vdf))
    vdf["Year"] = pd.to_numeric(vdf["Year"], errors="coerce")
    vdf = vdf[vdf["Year"] >= 2005].copy()
    filtered_rows = int(len(vdf))

    vtype = vdf["Vehicle_Type"].str.strip()
    skid = vdf["Skidding_and_Overturning"].str.strip()
    leave = vdf["Vehicle_Leaving_Carriageway"].str.strip()
    impact = vdf["X1st_Point_of_Impact"].str.strip()
    age_band = vdf["Age_Band_of_Driver"].str.strip()

    vdf["has_motorcycle"] = vtype.isin(MOTORCYCLE_TYPES).astype("int8")
    vdf["has_bicycle"] = (vtype == "Pedal cycle").astype("int8")
    vdf["has_hgv_or_bus"] = vtype.isin(HGV_OR_BUS_TYPES).astype("int8")
    vdf["any_skidding_or_overturning"] = skid.isin(SKIDDING_OVERTURNING_VALUES).astype("int8")
    vdf["any_left_carriageway"] = (~leave.isin(NOT_LEFT_CARRIAGEWAY_VALUES)).astype("int8")
    vdf["has_front_impact"] = (impact == "Front").astype("int8")

    driver_age = age_band.map(AGE_BAND_MIDPOINTS).astype("float32")
    veh_age = pd.to_numeric(vdf["Age_of_Vehicle"], errors="coerce")
    veh_age = veh_age.where((veh_age >= 1) & (veh_age <= 50), np.nan).astype("float32")
    eng_cc = pd.to_numeric(vdf["Engine_Capacity_.CC."], errors="coerce")
    eng_cc = eng_cc.where((eng_cc >= 50) & (eng_cc <= 16000), np.nan).astype("float32")

    vdf["driver_age_num"] = driver_age
    vdf["vehicle_age_num"] = veh_age
    vdf["engine_cc_num"] = eng_cc

    agg_df = (
        vdf.groupby("Accident_Index", sort=False)
        .agg(
            has_motorcycle=("has_motorcycle", "max"),
            has_bicycle=("has_bicycle", "max"),
            has_hgv_or_bus=("has_hgv_or_bus", "max"),
            any_skidding_or_overturning=("any_skidding_or_overturning", "max"),
            any_left_carriageway=("any_left_carriageway", "max"),
            has_front_impact=("has_front_impact", "max"),
            mean_driver_age=("driver_age_num", "mean"),
            mean_vehicle_age=("vehicle_age_num", "mean"),
            max_engine_cc=("engine_cc_num", "max"),
        )
        .reset_index()
    )
    agg_df["Accident_Index"] = agg_df["Accident_Index"].astype("string")
    agg_df["_veh_matched"] = np.int8(1)
    for col in VEHICLE_CONTINUOUS_CANDIDATES:
        agg_df[col] = agg_df[col].astype("float32")

    raw_stats = {
        "vehicle_file": VEHICLE_DATA_PATH.name,
        "vehicle_raw_rows": raw_rows,
        "vehicle_rows_2005_plus": filtered_rows,
        "unique_accidents_in_vehicle": int(len(agg_df)),
        "encoding": "latin1 (keep_default_na=False)",
    }
    return agg_df, raw_stats


def load_and_preprocess(
    build_sqlite: bool = True,
    include_vehicles: bool = True,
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

    # Hedef değişken encodelanması
    df = df[df[TARGET_COL].isin(SEVERITY_TO_INT.keys())].copy()
    df["target"] = df[TARGET_COL].map(SEVERITY_TO_INT).astype("int8")

    # Date sütunundan ay üretme kısmı
    parsed_month = pd.to_numeric(df["Date"].str.slice(5, 7), errors="coerce")
    month_missing = int(parsed_month.isna().sum())
    df["Month"] = parsed_month.fillna(parsed_month.median()).astype("int8")

    # HH:MM formatındaki time'dan saat üretme
    parsed_hour = pd.to_numeric(df["Time"].str.slice(0, 2), errors="coerce")
    parsed_hour = parsed_hour.where((parsed_hour >= 0) & (parsed_hour <= 23))
    hour_missing = int(parsed_hour.isna().sum())
    df["Hour"] = parsed_hour.fillna(parsed_hour.median()).astype("int8")

    # NaN speedlimitlerin medyan ile doldurulması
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

    if include_vehicles and VEHICLE_DATA_PATH.exists():
        pre_merge_rows = len(df)
        veh_agg, veh_stats = load_and_aggregate_vehicles()
        df["Accident_Index"] = df["Accident_Index"].astype("string")
        df = df.merge(veh_agg, on="Accident_Index", how="left")
        if len(df) != pre_merge_rows:
            raise ValueError(
                f"Vehicle merge row count mismatch: before={pre_merge_rows}, after={len(df)}"
            )

        matched_mask = df["_veh_matched"].notna()
        matched_total = int(matched_mask.sum())
        match_rate_by_year = {}
        for yr, grp in df.groupby("Year"):
            yr_cnt = int(len(grp))
            yr_match = int(grp["_veh_matched"].notna().sum())
            match_rate_by_year[str(int(yr))] = {
                "matched": yr_match,
                "total": yr_cnt,
                "rate_pct": round(yr_match / yr_cnt * 100, 2) if yr_cnt else 0.0,
            }
        df.drop(columns=["_veh_matched"], inplace=True)

        # Unmatched accidents get 0 for binary flags; continuous features stay NaN
        # so sklearn Pipeline SimpleImputer(strategy="median") imputes strictly from train split.
        for col in VEHICLE_BINARY_CANDIDATES:
            df[col] = df[col].fillna(0).astype("int8")
        for col in VEHICLE_CONTINUOUS_CANDIDATES:
            missing_report[col] = int(df[col].isna().sum())
            df[col] = df[col].astype("float32")

        preprocess_summary["vehicle_integration"] = {
            **veh_stats,
            "matched_accidents": matched_total,
            "total_accidents": int(len(df)),
            "overall_match_rate_pct": round(matched_total / len(df) * 100, 2),
            "match_rate_by_year": match_rate_by_year,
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
