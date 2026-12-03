import sqlite3
from typing import Any, Dict, List, Optional
from backend.ml.config import DB_PATH


def query_map_accidents(
    severity: Optional[str] = None,
    weather: Optional[str] = None,
    speed_limit: Optional[int] = None,
    year: Optional[int] = None,
    limit: int = 1000,
) -> Dict[str, Any]:
    """Query filtered accident coordinates from SQLite with bounded result size."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"SQLite veritabanı bulunamadı: {DB_PATH}")

    limit = max(50, min(int(limit), 3000))
    clauses: List[str] = []
    params: List[Any] = []

    if severity and severity != "ALL":
        clauses.append("Accident_Severity = ?")
        params.append(severity)
    if weather and weather != "ALL":
        clauses.append("Weather_Conditions = ?")
        params.append(weather)
    if speed_limit is not None:
        clauses.append("Speed_limit = ?")
        params.append(int(speed_limit))
    if year is not None:
        clauses.append("Year = ?")
        params.append(int(year))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        count_sql = f"SELECT COUNT(*) AS cnt FROM accidents {where_sql}"
        total_matching = int(cur.execute(count_sql, params).fetchone()["cnt"])

        data_sql = f"""
            SELECT
                Accident_Index,
                Year,
                Accident_Severity,
                Latitude,
                Longitude,
                Speed_limit,
                Weather_Conditions,
                Road_Surface_Conditions,
                Light_Conditions,
                Road_Type,
                Urban_or_Rural_Area,
                "1st_Road_Class" AS Road_Class,
                Day_of_Week,
                Hour,
                Number_of_Vehicles
            FROM accidents
            {where_sql}
            ORDER BY Year DESC
            LIMIT ?
        """
        rows = cur.execute(data_sql, params + [limit]).fetchall()
        points = [
            {
                "id": r["Accident_Index"],
                "year": r["Year"],
                "severity": r["Accident_Severity"],
                "lat": r["Latitude"],
                "lng": r["Longitude"],
                "speed_limit": r["Speed_limit"],
                "weather": r["Weather_Conditions"],
                "road_surface": r["Road_Surface_Conditions"],
                "light": r["Light_Conditions"],
                "road_type": r["Road_Type"],
                "urban_rural": r["Urban_or_Rural_Area"],
                "road_class": r["Road_Class"],
                "day_of_week": r["Day_of_Week"],
                "hour": r["Hour"],
                "vehicles": r["Number_of_Vehicles"],
            }
            for r in rows
        ]
        return {
            "total_matching": total_matching,
            "returned_count": len(points),
            "limit": limit,
            "points": points,
        }
    finally:
        conn.close()
