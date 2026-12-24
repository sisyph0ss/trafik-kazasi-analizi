export const SEVERITY_COLORS = {
  Slight: "#0284c7",
  Serious: "#d97706",
  Fatal: "#dc2626",
};

export const SEVERITY_BADGE_CLASSES = {
  Slight: "bg-sky-100 text-sky-800 border-sky-200",
  Serious: "bg-amber-100 text-amber-800 border-amber-200",
  Fatal: "bg-red-100 text-red-800 border-red-200",
};

export const SEVERITY_TR = {
  Slight: "Hafif (Slight)",
  Serious: "Ciddi (Serious)",
  Fatal: "Ölümlü (Fatal)",
};

export const FEATURE_TR = {
  Weather_Conditions: "Hava Koşulları",
  Road_Surface_Conditions: "Yol Yüzeyi Koşulları",
  Light_Conditions: "Işık Koşulları",
  Speed_limit: "Hız Limiti (mph)",
  Road_Type: "Yol Türü",
  Urban_or_Rural_Area: "Kentsel / Kırsal Alan",
  "1st_Road_Class": "1. Yol Sınıfı",
  Junction_Detail: "Kavşak Detayı",
  Junction_Control: "Kavşak Kontrolü",
  Day_of_Week: "Haftanın Günü",
  Number_of_Vehicles: "Karışan Araç Sayısı",
  Hour: "Günün Saati",
  Month: "Ay",
  "Pedestrian_Crossing-Human_Control": "Yaya Geçidi (İnsan Kontrolü)",
  "Pedestrian_Crossing-Physical_Facilities": "Yaya Geçidi (Fiziksel Tesis)",
  has_motorcycle: "Motosiklet Karıştı",
  has_bicycle: "Bisiklet Karıştı",
  has_hgv_or_bus: "Ağır Vasıta / Otobüs",
  mean_driver_age: "Ort. Sürücü Yaşı",
  mean_vehicle_age: "Ort. Araç Yaşı",
  max_engine_cc: "Maks. Motor Hacmi (cc)",
  any_skidding_or_overturning: "Savrulma / Takla",
  any_left_carriageway: "Yoldan Çıkma",
  has_front_impact: "Önden Çarpışma",
};

export const VALUE_TR = {
  Monday: "Pazartesi",
  Tuesday: "Salı",
  Wednesday: "Çarşamba",
  Thursday: "Perşembe",
  Friday: "Cuma",
  Saturday: "Cumartesi",
  Sunday: "Pazar",
  Urban: "Kentsel (Urban)",
  Rural: "Kırsal (Rural)",
  Dry: "Kuru",
  "Wet or damp": "Islak / Nemli",
  "Frost or ice": "Don / Buzlanma",
  Snow: "Karlı",
  "Flood over 3cm. deep": "Su Baskını (>3cm)",
  Daylight: "Gündüz",
  "Darkness - lights lit": "Gece - Aydınlatma Var",
  "Darkness - no lighting": "Gece - Aydınlatma Yok",
  "Darkness - lights unlit": "Gece - Lambalar Sönük",
  "Darkness - lighting unknown": "Gece - Aydınlatma Bilinmiyor",
  "Fine no high winds": "Açık (Rüzgarsız)",
  "Raining no high winds": "Yağmurlu (Rüzgarsız)",
  "Raining + high winds": "Yağmurlu + Şiddetli Rüzgar",
  "Fine + high winds": "Açık + Şiddetli Rüzgar",
  "Snowing no high winds": "Karlı (Rüzgarsız)",
  "Snowing + high winds": "Karlı + Şiddetli Rüzgar",
  "Fog or mist": "Sis / Pus",
  Other: "Diğer",
  "Single carriageway": "Tek Şeritli / Bölünmemiş Yol",
  "Dual carriageway": "Bölünmüş Yol (Çift Anayol)",
  Roundabout: "Dönel Kavşak",
  "One way street": "Tek Yönlü Sokak",
  "Slip road": "Bağlantı Yolu",
  "Not at junction or within 20 metres": "Kavşak Dışı (>20m)",
  "T or staggered junction": "T / Kademeli Kavşak",
  Crossroads: "Dört Yol Kavşağı",
  "Private drive or entrance": "Özel Giriş / Çıkış",
  "Other junction": "Diğer Kavşak",
  "More than 4 arms (not roundabout)": "4+ Kollu Kavşak",
  "Mini-roundabout": "Mini Dönel Kavşak",
  "Give way or uncontrolled": "Yol Ver / Kontrolsüz",
  "Auto traffic signal": "Otomatik Trafik Işığı",
  "Stop sign": "Dur İşareti",
  "Authorised person": "Yetkili Trafik Görevlisi",
  Unclassified: "Sınıflandırılmamış Yol",
  Missing: "Eksik / Bilinmiyor",
};

export function translateFeature(name) {
  return FEATURE_TR[name] || name;
}

export function translateValue(val) {
  if (val === null || val === undefined) return "-";
  return VALUE_TR[String(val)] || String(val);
}

export function formatNumber(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "-";
  return Number(n).toLocaleString("tr-TR");
}
