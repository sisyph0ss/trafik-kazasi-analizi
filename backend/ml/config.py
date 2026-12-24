from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "Accident_Information.csv"
VEHICLE_DATA_PATH = ROOT_DIR / "data" / "Vehicle_Information.csv"
ARTIFACTS_DIR = ROOT_DIR / "backend" / "artifacts"
DB_PATH = ARTIFACTS_DIR / "accidents.db"

TARGET_COL = "Accident_Severity"
SEVERITY_ORDER = ["Slight", "Serious", "Fatal"]
SEVERITY_TO_INT = {"Slight": 0, "Serious": 1, "Fatal": 2}
INT_TO_SEVERITY = {0: "Slight", 1: "Serious", 2: "Fatal"}

# Temporal split & configurable training volume
# Vehicle_Information.csv covers 2004-2016 (0% match in 2017; 100% match in 2015 & 2016).
TRAIN_START_YEAR = 2005
TRAIN_END_YEAR = 2014
VAL_YEAR = 2015
TEST_YEAR = 2016
DEFAULT_MAX_TRAIN_ROWS = 400_000
DEFAULT_SEARCH_TRAIN_ROWS = 180_000
ALPHA_CANDIDATES = [0.0, 0.25, 0.4, 0.55, 0.7, 1.0]

MISSING_STRINGS = {
    "Data missing or out of range",
    "Unknown",
    "Unallocated",
    "NA",
    "NULL",
    "nan",
    "None",
    "",
}

# Stage 1: Domain knowledge, excessive missingness, and data leakage exclusions
STAGE1_EXCLUSIONS = [
    {
        "feature": "Accident_Index",
        "category": "Kimlik (ID)",
        "reason": "Her kazaya ait benzersiz kayıt kimliğidir; genellenebilir örüntü taşımaz.",
    },
    {
        "feature": "Number_of_Casualties",
        "category": "Veri Sızıntısı (Data Leakage)",
        "reason": "Kaza gerçekleştikten sonra ortaya çıkan yaralı/ölü sayısıdır; kaza şiddetini doğrudan ele verir.",
    },
    {
        "feature": "Did_Police_Officer_Attend_Scene_of_Accident",
        "category": "Veri Sızıntısı (Data Leakage)",
        "reason": "Olay sonrası polis intikal bilgisidir; ciddi ve ölümlü kazalarda polisin intikali neredeyse kesin olduğundan hedef sızıntısı oluşturur.",
    },
    {
        "feature": "Carriageway_Hazards",
        "category": "Aşırı Eksik Veri",
        "reason": "%98,07 oranında eksik (NaN) değer içermektedir.",
    },
    {
        "feature": "Special_Conditions_at_Site",
        "category": "Aşırı Eksik Veri",
        "reason": "%97,45 oranında eksik (NaN) değer içermektedir.",
    },
    {
        "feature": "2nd_Road_Class",
        "category": "Aşırı Eksik Veri",
        "reason": "%41,24 oranında eksik (NaN) değer içermektedir (kavşak dışı yollarda tanımsız).",
    },
    {
        "feature": "Local_Authority_(District)",
        "category": "İdari Kod / Yüksek Kardinalite",
        "reason": "416 farklı yerel ilçe kodu içerir; yol/çevre mekanizması yerine bölgesel ezberlemeye yol açar.",
    },
    {
        "feature": "Local_Authority_(Highway)",
        "category": "İdari Kod / Yüksek Kardinalite",
        "reason": "207 farklı yerel karayolu otoritesi kodu içerir.",
    },
    {
        "feature": "Police_Force",
        "category": "İdari Kod",
        "reason": "51 polis bölgesi idari kodudur; fiziksel yol veya çevre koşulu değildir.",
    },
    {
        "feature": "LSOA_of_Accident_Location",
        "category": "İdari Kod / Yüksek Kardinalite",
        "reason": "35.564 benzersiz istatistiksel bölge kodu ve %7,08 eksik değer içerir.",
    },
    {
        "feature": "InScotland",
        "category": "İdari Kod",
        "reason": "İdari bölge göstergesidir (İskoçya / Diğer).",
    },
    {
        "feature": "1st_Road_Number",
        "category": "Yüksek Kardinalite",
        "reason": "7.160 benzersiz yol numarası içerir; yol hiyerarşisi 1st_Road_Class ile zaten temsil edilmektedir.",
    },
    {
        "feature": "2nd_Road_Number",
        "category": "Yüksek Kardinalite",
        "reason": "7.512 benzersiz yol numarası ve %0,86 eksik değer içerir.",
    },
    {
        "feature": "Location_Easting_OSGR",
        "category": "Coğrafi Koordinat",
        "reason": "OSGR doğu koordinatı; modelin mekan ezberlemesini önlemek için dışlanmıştır.",
    },
    {
        "feature": "Location_Northing_OSGR",
        "category": "Coğrafi Koordinat",
        "reason": "OSGR kuzey koordinatı; modelin mekan ezberlemesini önlemek için dışlanmıştır.",
    },
    {
        "feature": "Latitude",
        "category": "Coğrafi Koordinat (Harita İçin Saklandı)",
        "reason": "Leaflet haritası ve SQLite için korunur; coğrafi ezberlemeyi önlemek için ML modeline verilmez.",
    },
    {
        "feature": "Longitude",
        "category": "Coğrafi Koordinat (Harita İçin Saklandı)",
        "reason": "Leaflet haritası ve SQLite için korunur; coğrafi ezberlemeyi önlemek için ML modeline verilmez.",
    },
    {
        "feature": "Date",
        "category": "Ham Tarih (Türetim Kaynağı)",
        "reason": "Doğrudan modele girmez; mevsimsellik için Month (Ay) değişkeni türetilmiştir.",
    },
    {
        "feature": "Time",
        "category": "Ham Saat (Türetim Kaynağı)",
        "reason": "Doğrudan modele girmez; gün içi zaman için Hour (Saat 0-23) türetilmiştir.",
    },
    {
        "feature": "Year",
        "category": "Zamansal Ayrım Değişkeni",
        "reason": "2005-2014 eğitim / 2015 doğrulama / 2016 test ayrımında kullanılır (Vehicle_Information.csv 2004-2016 dönemini kapsadığı için); gelecek yıllara genelleme için modele dahil edilmez.",
    },
]

# Candidate features entering Stage 2 (Statistical Filtering) and Stage 3 (Embedded)
CATEGORICAL_CANDIDATES = [
    "1st_Road_Class",
    "Road_Type",
    "Junction_Detail",
    "Junction_Control",
    "Light_Conditions",
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Urban_or_Rural_Area",
    "Day_of_Week",
    "Pedestrian_Crossing-Human_Control",
    "Pedestrian_Crossing-Physical_Facilities",
]

ACCIDENT_NUMERIC_CANDIDATES = [
    "Speed_limit",
    "Number_of_Vehicles",
    "Hour",
    "Month",
]

VEHICLE_BINARY_CANDIDATES = [
    "has_motorcycle",
    "has_bicycle",
    "has_hgv_or_bus",
    "any_skidding_or_overturning",
    "any_left_carriageway",
    "has_front_impact",
]

VEHICLE_CONTINUOUS_CANDIDATES = [
    "mean_driver_age",
    "mean_vehicle_age",
    "max_engine_cc",
]

VEHICLE_CANDIDATES = VEHICLE_BINARY_CANDIDATES + VEHICLE_CONTINUOUS_CANDIDATES
NUMERIC_CANDIDATES = ACCIDENT_NUMERIC_CANDIDATES + VEHICLE_CANDIDATES
ACCIDENT_ONLY_CANDIDATES = CATEGORICAL_CANDIDATES + ACCIDENT_NUMERIC_CANDIDATES
ALL_CANDIDATE_FEATURES = CATEGORICAL_CANDIDATES + NUMERIC_CANDIDATES

ANALYSIS_DIMENSIONS = [
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Light_Conditions",
    "Speed_limit",
    "Road_Type",
    "Urban_or_Rural_Area",
    "1st_Road_Class",
    "Junction_Detail",
    "Day_of_Week",
]
