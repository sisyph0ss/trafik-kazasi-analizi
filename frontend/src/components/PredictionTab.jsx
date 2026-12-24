import React, { useState } from "react";
import { AlertCircle, Calculator, Loader2 } from "lucide-react";
import { api } from "../api";
import {
  SEVERITY_BADGE_CLASSES,
  SEVERITY_COLORS,
  SEVERITY_TR,
  translateValue,
} from "../labels";

export default function PredictionTab({
  filterOptions,
  bestModelKey = "xgboost",
  valYear = 2015,
  vehicleDefaults = null,
}) {
  const [form, setForm] = useState({
    model_key: bestModelKey || "xgboost",
    "1st_Road_Class": "A",
    Road_Type: "Single carriageway",
    Speed_limit: 30,
    Junction_Detail: "Not at junction or within 20 metres",
    Junction_Control: "Not at junction or within 20 metres",
    Light_Conditions: "Daylight",
    Weather_Conditions: "Fine no high winds",
    Road_Surface_Conditions: "Dry",
    Urban_or_Rural_Area: "Urban",
    Day_of_Week: "Friday",
    Number_of_Vehicles: 2,
    Hour: 17,
    Month: 6,
    "Pedestrian_Crossing-Human_Control": "0",
    "Pedestrian_Crossing-Physical_Facilities": "0",
    has_motorcycle: 0,
    has_bicycle: 0,
    has_hgv_or_bus: 0,
    any_skidding_or_overturning: 0,
    any_left_carriageway: 0,
    has_front_impact: 1,
    mean_driver_age: vehicleDefaults?.mean_driver_age ?? 38,
    mean_vehicle_age: vehicleDefaults?.mean_vehicle_age ?? 7,
    max_engine_cc: vehicleDefaults?.max_engine_cc ?? 1600,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const opts = filterOptions || {};

  const updateField = (key, value) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const res = await api.predictSeverity({
        ...form,
        Speed_limit: Number(form.Speed_limit),
        Number_of_Vehicles: Number(form.Number_of_Vehicles),
        Hour: Number(form.Hour),
        Month: Number(form.Month),
        has_motorcycle: Number(form.has_motorcycle),
        has_bicycle: Number(form.has_bicycle),
        has_hgv_or_bus: Number(form.has_hgv_or_bus),
        any_skidding_or_overturning: Number(form.any_skidding_or_overturning),
        any_left_carriageway: Number(form.any_left_carriageway),
        has_front_impact: Number(form.has_front_impact),
        mean_driver_age: Number(form.mean_driver_age),
        mean_vehicle_age: Number(form.mean_vehicle_age),
        max_engine_cc: Number(form.max_engine_cc),
      });
      setResult(res);
    } catch (err) {
      setError(err.message || "Tahmin isteği başarısız oldu.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      {/* Form */}
      <form
        onSubmit={handleSubmit}
        className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4"
      >
        <div>
          <h3 className="text-base font-semibold text-slate-800">
            Kaza Şiddeti Tahmini (Etkileşimli Model Çıkarımı)
          </h3>
          <p className="text-xs text-slate-500">
            Yol, çevre ve zaman koşullarını seçerek eğitilmiş modeller üzerinden sınıf olasılıklarını hesaplayın.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3 text-xs">
          <div className="sm:col-span-2 md:col-span-3">
            <label className="block font-semibold text-slate-700 mb-1">
              Tahmin Modeli
            </label>
            <select
              value={form.model_key}
              onChange={(e) => updateField("model_key", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 bg-slate-50 font-medium"
            >
              <option value="random_forest">
                Random Forest{bestModelKey === "random_forest" ? " (En Yüksek Macro-F1)" : ""}
              </option>
              <option value="xgboost">
                XGBoost{bestModelKey === "xgboost" ? " (En Yüksek Macro-F1)" : ""}
              </option>
              <option value="logistic_regression">
                Lojistik Regresyon (Baseline){bestModelKey === "logistic_regression" ? " (En Yüksek Macro-F1)" : ""}
              </option>
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">1. Yol Sınıfı</label>
            <select
              value={form["1st_Road_Class"]}
              onChange={(e) => updateField("1st_Road_Class", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.road_classes || ["A", "B", "C", "Motorway", "Unclassified"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Yol Türü</label>
            <select
              value={form.Road_Type}
              onChange={(e) => updateField("Road_Type", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.road_types || ["Single carriageway"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Hız Limiti (mph)</label>
            <select
              value={form.Speed_limit}
              onChange={(e) => updateField("Speed_limit", Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.speed_limits || [20, 30, 40, 50, 60, 70]).map((v) => (
                <option key={v} value={v}>{v} mph</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Hava Koşulları</label>
            <select
              value={form.Weather_Conditions}
              onChange={(e) => updateField("Weather_Conditions", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.weather_conditions || ["Fine no high winds"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Yol Yüzeyi</label>
            <select
              value={form.Road_Surface_Conditions}
              onChange={(e) => updateField("Road_Surface_Conditions", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.road_surface_conditions || ["Dry"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Işık Koşulları</label>
            <select
              value={form.Light_Conditions}
              onChange={(e) => updateField("Light_Conditions", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.light_conditions || ["Daylight"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Kentsel / Kırsal</label>
            <select
              value={form.Urban_or_Rural_Area}
              onChange={(e) => updateField("Urban_or_Rural_Area", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.urban_or_rural || ["Urban", "Rural"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Kavşak Detayı</label>
            <select
              value={form.Junction_Detail}
              onChange={(e) => updateField("Junction_Detail", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.junction_details || ["Not at junction or within 20 metres"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Kavşak Kontrolü</label>
            <select
              value={form.Junction_Control}
              onChange={(e) => updateField("Junction_Control", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.junction_controls || ["Not at junction or within 20 metres"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Haftanın Günü</label>
            <select
              value={form.Day_of_Week}
              onChange={(e) => updateField("Day_of_Week", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            >
              {(opts.days_of_week || ["Monday", "Friday"]).map((v) => (
                <option key={v} value={v}>{translateValue(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Saat (0–23)</label>
            <input
              type="number"
              min={0}
              max={23}
              value={form.Hour}
              onChange={(e) => updateField("Hour", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            />
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Ay (1–12)</label>
            <input
              type="number"
              min={1}
              max={12}
              value={form.Month}
              onChange={(e) => updateField("Month", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            />
          </div>

          <div>
            <label className="block font-medium text-slate-600 mb-1">Karışan Araç Sayısı</label>
            <input
              type="number"
              min={1}
              max={20}
              value={form.Number_of_Vehicles}
              onChange={(e) => updateField("Number_of_Vehicles", e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
            />
          </div>
        </div>

        {/* Vehicle & Collision Details */}
        <div className="border-t border-slate-200 pt-4 space-y-3">
          <div>
            <h4 className="text-xs font-semibold text-slate-800">
              Araç ve Çarpışma Bilgileri (Vehicle_Information.csv)
            </h4>
            <p className="text-[11px] text-slate-500">
              İsteğe bağlı araç tipi, çarpışma dinamiği ve sürücü/araç profili seçimleri
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3 text-xs">
            <div>
              <label className="block font-medium text-slate-600 mb-1">Motosiklet Karıştı mı?</label>
              <select
                value={form.has_motorcycle}
                onChange={(e) => updateField("has_motorcycle", Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={0}>Hayır</option>
                <option value={1}>Evet</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Bisiklet Karıştı mı?</label>
              <select
                value={form.has_bicycle}
                onChange={(e) => updateField("has_bicycle", Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={0}>Hayır</option>
                <option value={1}>Evet</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Ağır Vasıta / Otobüs?</label>
              <select
                value={form.has_hgv_or_bus}
                onChange={(e) => updateField("has_hgv_or_bus", Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={0}>Hayır</option>
                <option value={1}>Evet</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Savrulma / Takla?</label>
              <select
                value={form.any_skidding_or_overturning}
                onChange={(e) =>
                  updateField("any_skidding_or_overturning", Number(e.target.value))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={0}>Hayır</option>
                <option value={1}>Evet</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Yoldan Çıkma?</label>
              <select
                value={form.any_left_carriageway}
                onChange={(e) => updateField("any_left_carriageway", Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={0}>Hayır</option>
                <option value={1}>Evet</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Ort. Sürücü Yaşı</label>
              <input
                type="number"
                min={10}
                max={90}
                step={1}
                value={form.mean_driver_age}
                onChange={(e) => updateField("mean_driver_age", e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Ort. Araç Yaşı (Yıl)</label>
              <input
                type="number"
                min={1}
                max={50}
                step={1}
                value={form.mean_vehicle_age}
                onChange={(e) => updateField("mean_vehicle_age", e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Önden Çarpışma?</label>
              <select
                value={form.has_front_impact}
                onChange={(e) => updateField("has_front_impact", Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              >
                <option value={1}>Evet</option>
                <option value={0}>Hayır</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-600 mb-1">Maks. Motor Hacmi (cc)</label>
              <input
                type="number"
                min={50}
                max={16000}
                step={50}
                value={form.max_engine_cc}
                onChange={(e) => updateField("max_engine_cc", e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 bg-white"
              />
            </div>
          </div>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 rounded-lg p-3 text-xs">
            {error}
          </div>
        )}

        <div className="pt-2 flex flex-col gap-3">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium px-5 py-2.5 rounded-lg transition disabled:opacity-60 self-start"
          >
            {loading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Calculator className="w-4 h-4" />
            )}
            Şiddet Sınıfını Tahmin Et
          </button>

          <div className="bg-amber-50 border border-amber-200 rounded-lg p-3 text-xs text-amber-900 flex items-start gap-2">
            <AlertCircle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <span>
              Bu tahmin, seçilen koşullarda kaza olma ihtimalini değil, gerçekleşmiş bir
              kazanın olası şiddet sınıfını geçmiş verilere dayanarak tahmin eder.
            </span>
          </div>
        </div>
      </form>

      {/* Prediction Output */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-800 mb-1">
            Tahmin Sonucu
          </h3>
          <p className="text-xs text-slate-500">
            Seçilen modelin ürettiği sınıf ve olasılık dağılımı (predict_proba)
          </p>

          {!result ? (
            <div className="mt-8 text-center text-xs text-slate-400 border border-dashed border-slate-200 rounded-xl p-8">
              Soldaki koşulları seçip &ldquo;Şiddet Sınıfını Tahmin Et&rdquo; butonuna tıklayın.
            </div>
          ) : (
            <div className="mt-5 space-y-5">
              <div className="text-xs text-slate-500">
                Kullanılan Model:{" "}
                <strong className="text-slate-800">{result.model_display_name}</strong>
              </div>

              <div
                className={`border rounded-xl p-4 text-center ${
                  SEVERITY_BADGE_CLASSES[result.predicted_severity] || "bg-slate-100"
                }`}
              >
                <div className="text-xs uppercase tracking-wide opacity-80">
                  Tahmini Kaza Şiddeti
                </div>
                <div className="text-2xl font-bold mt-1">
                  {SEVERITY_TR[result.predicted_severity] || result.predicted_severity}
                </div>
              </div>

              <div className="space-y-3">
                <div className="text-xs font-semibold text-slate-700">
                  Sınıf Olasılık Dağılımı
                </div>
                {["Slight", "Serious", "Fatal"].map((sev) => {
                  const p = (result.probabilities?.[sev] || 0) * 100;
                  return (
                    <div key={sev} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-slate-700">
                          {SEVERITY_TR[sev]}
                        </span>
                        <span className="font-mono font-semibold">
                          %{p.toFixed(1)}
                        </span>
                      </div>
                      <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden">
                        <div
                          className="h-2.5 rounded-full transition-all duration-300"
                          style={{
                            width: `${Math.min(100, p)}%`,
                            backgroundColor: SEVERITY_COLORS[sev],
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              {result.class_multipliers && (
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-2.5 text-[11px] text-slate-600 space-y-1">
                  <div className="font-semibold text-slate-700">
                    Uygulanan Karar Eşiği Çarpanları ({valYear || 2015} Doğrulama Ayarlı)
                  </div>
                  <div className="font-mono">
                    Slight ×{result.class_multipliers.Slight} • Serious ×
                    {result.class_multipliers.Serious} • Fatal ×
                    {result.class_multipliers.Fatal}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="text-[11px] text-slate-400 border-t border-slate-100 pt-3">
          Not: Sınıf dengesizliğini yönetmek amacıyla modeller parametrik{" "}
          <code className="text-slate-600">alpha</code> sınıf ağırlıklarıyla eğitilmiş ve
          karar eşiği {valYear || 2015} doğrulama setinde Macro-F1 hedefiyle kalibre edilmiştir.
        </div>
      </div>
    </div>
  );
}
