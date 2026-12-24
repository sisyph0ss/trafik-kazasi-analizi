import json
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.db import query_map_accidents
from backend.ml.config import ARTIFACTS_DIR, DB_PATH, INT_TO_SEVERITY, SEVERITY_ORDER


STATE: Dict[str, Any] = {
    "analytics": None,
    "feature_selection": None,
    "metrics": None,
    "models": {},
}


def _load_json(name: str) -> Dict[str, Any]:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Artifact dosyası bulunamadı: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts() -> None:
    STATE["analytics"] = _load_json("analytics.json")
    STATE["feature_selection"] = _load_json("feature_selection.json")
    STATE["metrics"] = _load_json("metrics.json")

    models = {}
    for key in ["logistic_regression", "random_forest", "xgboost"]:
        model_path = ARTIFACTS_DIR / f"model_{key}.joblib"
        if model_path.exists():
            models[key] = joblib.load(model_path)
    STATE["models"] = models


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        load_artifacts()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="UK STATS19 Trafik Kazası Şiddeti Analiz ve Tahmin API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_loaded() -> None:
    if STATE["analytics"] is None or STATE["metrics"] is None:
        load_artifacts()


class PredictRequest(BaseModel):
    model_key: str = Field(default="xgboost", description="logistic_regression | random_forest | xgboost")
    road_class: str = Field(default="A", alias="1st_Road_Class")
    road_type: str = Field(default="Single carriageway", alias="Road_Type")
    speed_limit: float = Field(default=30.0, alias="Speed_limit")
    junction_detail: str = Field(default="Not at junction or within 20 metres", alias="Junction_Detail")
    junction_control: str = Field(default="Not at junction or within 20 metres", alias="Junction_Control")
    light_conditions: str = Field(default="Daylight", alias="Light_Conditions")
    weather_conditions: str = Field(default="Fine no high winds", alias="Weather_Conditions")
    road_surface_conditions: str = Field(default="Dry", alias="Road_Surface_Conditions")
    urban_or_rural_area: str = Field(default="Urban", alias="Urban_or_Rural_Area")
    day_of_week: str = Field(default="Friday", alias="Day_of_Week")
    number_of_vehicles: int = Field(default=2, ge=1, le=50, alias="Number_of_Vehicles")
    hour: int = Field(default=17, ge=0, le=23, alias="Hour")
    month: int = Field(default=6, ge=1, le=12, alias="Month")
    ped_human_control: str = Field(default="0", alias="Pedestrian_Crossing-Human_Control")
    ped_physical_facilities: str = Field(default="0", alias="Pedestrian_Crossing-Physical_Facilities")
    # Vehicle_Information.csv aggregated features
    has_motorcycle: int = Field(default=0, ge=0, le=1)
    has_bicycle: int = Field(default=0, ge=0, le=1)
    has_hgv_or_bus: int = Field(default=0, ge=0, le=1)
    mean_driver_age: float = Field(default=38.0, ge=10.0, le=95.0)
    mean_vehicle_age: float = Field(default=7.0, ge=0.0, le=50.0)
    max_engine_cc: float = Field(default=1600.0, ge=50.0, le=16000.0)
    any_skidding_or_overturning: int = Field(default=0, ge=0, le=1)
    any_left_carriageway: int = Field(default=0, ge=0, le=1)
    has_front_impact: int = Field(default=1, ge=0, le=1)

    model_config = {"populate_by_name": True, "protected_namespaces": ()}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    _ensure_loaded()
    return {
        "status": "ok",
        "sqlite_ready": DB_PATH.exists(),
        "loaded_models": list(STATE["models"].keys()),
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    _ensure_loaded()
    a = STATE["analytics"]
    return {
        "overview": a["overview"],
        "yearly_trends": a["yearly_trends"],
        "hourly_distribution": a["hourly_distribution"],
        "daily_distribution": a["daily_distribution"],
        "filter_options": a["filter_options"],
    }


@app.get("/api/analysis")
def get_analysis() -> Dict[str, Any]:
    _ensure_loaded()
    a = STATE["analytics"]
    return {
        "dimensions": a["dimensions"],
        "chi_square_tests": a["chi_square_tests"],
        "filter_options": a["filter_options"],
    }


@app.get("/api/map")
def get_map_points(
    severity: Optional[str] = Query(default="ALL"),
    weather: Optional[str] = Query(default="ALL"),
    speed_limit: Optional[int] = Query(default=None),
    year: Optional[int] = Query(default=None),
    limit: int = Query(default=1000, ge=50, le=3000),
) -> Dict[str, Any]:
    try:
        return query_map_accidents(
            severity=severity,
            weather=weather,
            speed_limit=speed_limit,
            year=year,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/models")
def get_models() -> Dict[str, Any]:
    _ensure_loaded()
    return {
        "metrics": STATE["metrics"],
        "feature_selection": STATE["feature_selection"],
    }


@app.post("/api/predict")
def predict_severity(payload: PredictRequest) -> Dict[str, Any]:
    _ensure_loaded()
    model_key = payload.model_key
    if model_key not in STATE["models"]:
        raise HTTPException(
            status_code=400,
            detail=f"Geçersiz veya yüklenmemiş model: {model_key}. Seçenekler: {list(STATE['models'].keys())}",
        )

    selected_features = STATE["metrics"]["split_info"]["selected_features"]
    raw_row = {
        "1st_Road_Class": payload.road_class,
        "Road_Type": payload.road_type,
        "Speed_limit": float(payload.speed_limit),
        "Junction_Detail": payload.junction_detail,
        "Junction_Control": payload.junction_control,
        "Light_Conditions": payload.light_conditions,
        "Weather_Conditions": payload.weather_conditions,
        "Road_Surface_Conditions": payload.road_surface_conditions,
        "Urban_or_Rural_Area": payload.urban_or_rural_area,
        "Day_of_Week": payload.day_of_week,
        "Number_of_Vehicles": int(payload.number_of_vehicles),
        "Hour": int(payload.hour),
        "Month": int(payload.month),
        "Pedestrian_Crossing-Human_Control": payload.ped_human_control,
        "Pedestrian_Crossing-Physical_Facilities": payload.ped_physical_facilities,
        "has_motorcycle": int(payload.has_motorcycle),
        "has_bicycle": int(payload.has_bicycle),
        "has_hgv_or_bus": int(payload.has_hgv_or_bus),
        "mean_driver_age": float(payload.mean_driver_age),
        "mean_vehicle_age": float(payload.mean_vehicle_age),
        "max_engine_cc": float(payload.max_engine_cc),
        "any_skidding_or_overturning": int(payload.any_skidding_or_overturning),
        "any_left_carriageway": int(payload.any_left_carriageway),
        "has_front_impact": int(payload.has_front_impact),
    }

    input_df = pd.DataFrame([{col: raw_row[col] for col in selected_features}])
    pipeline = STATE["models"][model_key]
    probs = pipeline.predict_proba(input_df)[0]

    model_info = STATE["metrics"]["models"][model_key]
    multipliers = model_info.get(
        "class_multipliers",
        {"Slight": 1.0, "Serious": 1.0, "Fatal": 1.0},
    )

    adjusted_scores = [
        float(probs[i]) * float(multipliers.get(SEVERITY_ORDER[i], 1.0))
        for i in range(len(SEVERITY_ORDER))
    ]
    pred_idx = int(max(range(len(SEVERITY_ORDER)), key=lambda i: adjusted_scores[i]))
    pred_label = INT_TO_SEVERITY[pred_idx]

    prob_dict = {
        SEVERITY_ORDER[i]: round(float(probs[i]), 4)
        for i in range(len(SEVERITY_ORDER))
    }
    adjusted_dict = {
        SEVERITY_ORDER[i]: round(float(adjusted_scores[i]), 4)
        for i in range(len(SEVERITY_ORDER))
    }

    return {
        "model_key": model_key,
        "model_display_name": model_info["display_name"],
        "predicted_severity": pred_label,
        "probabilities": prob_dict,
        "class_multipliers": {
            sev: round(float(multipliers.get(sev, 1.0)), 4)
            for sev in SEVERITY_ORDER
        },
        "adjusted_scores": adjusted_dict,
        "input_used": {col: raw_row[col] for col in selected_features},
        "methodological_note": (
            "Bu tahmin, seçilen koşullarda kaza olma ihtimalini değil, gerçekleşmiş bir "
            "kazanın olası şiddet sınıfını geçmiş verilere dayanarak tahmin eder."
        ),
    }
