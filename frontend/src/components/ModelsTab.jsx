import React, { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Cell,
} from "recharts";
import {
  Award,
  Layers,
  CheckCircle2,
  XCircle,
  TrendingUp,
  Info,
  Car,
} from "lucide-react";
import {
  SEVERITY_COLORS,
  SEVERITY_TR,
  formatNumber,
  translateFeature,
} from "../labels";

function formatDeltaPts(delta) {
  if (delta === null || delta === undefined || Number.isNaN(Number(delta))) return "-";
  const pts = (Number(delta) * 100).toFixed(2);
  return `${Number(delta) >= 0 ? "+" : ""}${pts} puan`;
}

function fmtPct(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
  return `%${(Number(val) * 100).toFixed(digits)}`;
}

const VEHICLE_FEATURE_SET = new Set([
  "has_motorcycle",
  "has_bicycle",
  "has_hgv_or_bus",
  "mean_driver_age",
  "mean_vehicle_age",
  "max_engine_cc",
  "any_skidding_or_overturning",
  "any_left_carriageway",
  "has_front_impact",
]);

const CLASS_CARD_STYLES = {
  Slight: {
    border: "border-sky-200",
    bg: "bg-sky-50/60",
    title: "text-sky-900",
    value: "text-sky-700",
    dot: "bg-sky-600",
  },
  Serious: {
    border: "border-amber-200",
    bg: "bg-amber-50/60",
    title: "text-amber-900",
    value: "text-amber-700",
    dot: "bg-amber-600",
  },
  Fatal: {
    border: "border-red-200",
    bg: "bg-red-50/60",
    title: "text-red-900",
    value: "text-red-700",
    dot: "bg-red-600",
  },
};

export default function ModelsTab({ data }) {
  const defaultBest = data?.metrics?.best_model_by_macro_f1 || "xgboost";
  const [selectedModelKey, setSelectedModelKey] = useState(defaultBest);
  const [cmMode, setCmMode] = useState("stage3"); // "stage3" | "stage2" | "stage1"

  if (!data) return null;
  const { metrics, feature_selection } = data;
  const split = metrics.split_info || {};
  const optSummary = metrics.optimization_summary;
  const progComp = metrics.progression_comparison;
  const modelsObj = metrics.models || {};
  const modelList = ["logistic_regression", "random_forest", "xgboost"]
    .map((k) => modelsObj[k])
    .filter(Boolean);

  const activeModel = modelsObj[selectedModelKey] || modelList[0];
  const activeProg = progComp?.models?.[activeModel?.model_key];

  const vehicleFeatList = split.vehicle_selected_features || [];
  const vehIntegration = split.vehicle_integration;
  const valMatchPct = vehIntegration?.match_rate_by_year?.[String(split.val_year)]?.rate_pct;
  const testMatchPct = vehIntegration?.match_rate_by_year?.[String(split.test_year)]?.rate_pct;

  const progressionChartData = activeProg
    ? [
        {
          stage: "1. Yol/Çevre Base",
          "Slight F1": Number((activeProg.accident_only_baseline.per_class.Slight.f1 * 100).toFixed(2)),
          "Serious F1": Number((activeProg.accident_only_baseline.per_class.Serious.f1 * 100).toFixed(2)),
          "Fatal F1": Number((activeProg.accident_only_baseline.per_class.Fatal.f1 * 100).toFixed(2)),
          "Macro-F1": Number((activeProg.accident_only_baseline.metrics.macro_f1 * 100).toFixed(2)),
        },
        {
          stage: "2. Yol/Çevre Opt",
          "Slight F1": Number((activeProg.accident_only_optimized.per_class.Slight.f1 * 100).toFixed(2)),
          "Serious F1": Number((activeProg.accident_only_optimized.per_class.Serious.f1 * 100).toFixed(2)),
          "Fatal F1": Number((activeProg.accident_only_optimized.per_class.Fatal.f1 * 100).toFixed(2)),
          "Macro-F1": Number((activeProg.accident_only_optimized.metrics.macro_f1 * 100).toFixed(2)),
        },
        {
          stage: "3. +Araç Opt",
          "Slight F1": Number((activeProg.with_vehicle_optimized.per_class.Slight.f1 * 100).toFixed(2)),
          "Serious F1": Number((activeProg.with_vehicle_optimized.per_class.Serious.f1 * 100).toFixed(2)),
          "Fatal F1": Number((activeProg.with_vehicle_optimized.per_class.Fatal.f1 * 100).toFixed(2)),
          "Macro-F1": Number((activeProg.with_vehicle_optimized.metrics.macro_f1 * 100).toFixed(2)),
        },
      ]
    : [];

  const comparisonChartData = modelList.map((m) => ({
    name: m.display_name,
    "Slight F1": Number(((m.per_class?.Slight?.f1 ?? 0) * 100).toFixed(2)),
    "Serious F1": Number(((m.per_class?.Serious?.f1 ?? 0) * 100).toFixed(2)),
    "Fatal F1": Number(((m.per_class?.Fatal?.f1 ?? 0) * 100).toFixed(2)),
    "Macro-F1": Number((m.metrics.macro_f1 * 100).toFixed(2)),
  }));

  const vehSet = new Set([...VEHICLE_FEATURE_SET, ...vehicleFeatList]);
  const impChartData = (activeModel?.feature_importances || [])
    .map((f) => {
      const isVehicle = vehSet.has(f.feature);
      return {
        feature: `${translateFeature(f.feature)}${isVehicle ? " [Araç]" : ""}`,
        raw: f.feature,
        pct: f.importance_pct,
        isVehicle,
      };
    })
    .reverse();

  let activeEval = activeModel;
  if (cmMode === "stage1" && (activeProg?.accident_only_baseline || activeModel?.baseline_metrics)) {
    activeEval = activeProg?.accident_only_baseline || activeModel.baseline_metrics;
  } else if (
    cmMode === "stage2" &&
    (activeProg?.accident_only_optimized || activeModel?.accident_only_optimized_metrics)
  ) {
    activeEval =
      activeProg?.accident_only_optimized || activeModel.accident_only_optimized_metrics;
  }

  const cm = activeEval?.confusion_matrix;
  const perClass = activeEval?.per_class || {};
  const stage1 = feature_selection?.stage1;
  const stage2 = feature_selection?.stage2;
  const stage3 = feature_selection?.stage3;

  return (
    <div className="space-y-6">
      {/* Experiment Design Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-slate-800">
            Deney Tasarımı: 3&apos;lü Zamansal Ayrım ve Araç Verisi Entegrasyonu
          </h3>
          <span className="inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-50 text-emerald-800 border border-emerald-200 px-3 py-1 rounded-full">
            <Award className="w-3.5 h-3.5" />
            En İyi Macro-F1: {modelsObj[metrics.best_model_by_macro_f1]?.display_name}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Eğitim Dönemi (Train)</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.train_years}
            </div>
            <div className="text-slate-500 mt-0.5">
              {formatNumber(split.train_used_rows)} / {formatNumber(split.train_pool_rows)}
              {split.sampling_applied ? " (stratified)" : ""}
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Doğrulama (Validation)</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.val_year ?? "-"} (Tam Yıl)
            </div>
            <div className="text-slate-500 mt-0.5">
              {formatNumber(split.val_rows)} kayıt
              {valMatchPct !== undefined ? ` • %${valMatchPct} araç` : ""}
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Nihai Test (Holdout)</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.test_year} (Tam Yıl)
            </div>
            <div className="text-slate-500 mt-0.5">
              {formatNumber(split.test_rows)} kayıt
              {testMatchPct !== undefined ? ` • %${testMatchPct} araç` : ""}
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Seçilen Özellik Sayısı</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.selected_features_count} değişken
            </div>
            <div className="text-slate-500 mt-0.5">
              {vehicleFeatList.length > 0
                ? `${split.selected_features_count - vehicleFeatList.length} yol/çevre + ${vehicleFeatList.length} araç`
                : "3 aşamalı eleme sonrası"}
            </div>
          </div>

          <div className="bg-indigo-50/70 rounded-lg p-3 border border-indigo-100">
            <div className="text-indigo-700 flex items-center gap-1">
              <Car className="w-3.5 h-3.5" />
              <span>Araç Tablosu Eşleşmesi</span>
            </div>
            <div className="font-semibold text-indigo-950 text-sm mt-0.5">
              {vehIntegration ? `%${vehIntegration.overall_match_rate_pct}` : "-"}
            </div>
            <div className="text-indigo-700/80 mt-0.5">
              {vehIntegration
                ? `${formatNumber(vehIntegration.matched_accidents)} eşleşen kaza`
                : "Vehicle_Information.csv"}
            </div>
          </div>
        </div>

        <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-xs text-blue-900 flex items-start gap-2">
          <Info className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
          <span>
            {optSummary?.note ||
              "Hiperparametre ve karar eşiği optimizasyonu doğrulama setinde Macro-F1 hedefiyle yapılmış, nihai değerlendirme hiç dokunulmamış test setinde gerçekleştirilmiştir."}
          </span>
        </div>
      </div>

      {/* Class-wise Performance Cards (Slight, Serious, Fatal) */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-800">
              Sınıf Bazlı Performans Kartları (Test: {split.test_year}) —{" "}
              {activeModel?.display_name}
            </h3>
            <p className="text-xs text-slate-500">
              Slight, Serious ve Fatal sınıflarının ayrı ayrı Precision, Recall ve F1-Score değerleri
            </p>
          </div>
          <select
            value={selectedModelKey}
            onChange={(e) => setSelectedModelKey(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs bg-white font-medium"
          >
            {modelList.map((m) => (
              <option key={m.model_key} value={m.model_key}>
                {m.display_name}
              </option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {["Slight", "Serious", "Fatal"].map((cls) => {
            const pc = activeModel?.per_class?.[cls] || {
              precision: 0,
              recall: 0,
              f1: 0,
              support: 0,
            };
            const st = CLASS_CARD_STYLES[cls];
            const dVsS2 = activeProg?.deltas_vs_stage2?.[`${cls}_f1`];
            const dVsS1 = activeProg?.deltas_vs_stage1?.[`${cls}_f1`];

            return (
              <div
                key={cls}
                className={`rounded-xl border p-4 space-y-3 ${st.border} ${st.bg}`}
              >
                <div className="flex items-center justify-between">
                  <div className={`font-semibold text-sm flex items-center gap-2 ${st.title}`}>
                    <span className={`w-2.5 h-2.5 rounded-full ${st.dot}`} />
                    <span>{SEVERITY_TR[cls]}</span>
                  </div>
                  <span className="text-[11px] text-slate-600 font-mono">
                    n={formatNumber(pc.support)}
                  </span>
                </div>

                <div className="flex items-end justify-between">
                  <div>
                    <div className="text-[11px] uppercase tracking-wide text-slate-500">
                      F1-Score
                    </div>
                    <div className={`text-3xl font-bold font-mono ${st.value}`}>
                      {fmtPct(pc.f1)}
                    </div>
                  </div>
                  <div className="text-right space-y-1">
                    {dVsS2 !== undefined && (
                      <div
                        className={`text-[10px] font-semibold px-2 py-0.5 rounded-full inline-block ${
                          dVsS2 >= 0
                            ? "bg-emerald-100 text-emerald-800"
                            : "bg-rose-100 text-rose-800"
                        }`}
                      >
                        Araç etkisi: {formatDeltaPts(dVsS2)}
                      </div>
                    )}
                    {dVsS1 !== undefined && (
                      <div className="text-[10px] text-slate-600 block">
                        Baseline&apos;a göre: <strong>{formatDeltaPts(dVsS1)}</strong>
                      </div>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-2 border-t border-white/80 text-xs">
                  <div className="bg-white/90 rounded-lg p-2 border border-slate-200/70">
                    <div className="text-[10px] text-slate-500 uppercase">Precision</div>
                    <div className="font-mono font-bold text-slate-900 text-sm">
                      {fmtPct(pc.precision)}
                    </div>
                  </div>
                  <div className="bg-white/90 rounded-lg p-2 border border-slate-200/70">
                    <div className="text-[10px] text-slate-500 uppercase">Recall</div>
                    <div className="font-mono font-bold text-slate-900 text-sm">
                      {fmtPct(pc.recall)}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* 3-Stage Progression Comparison */}
      {progComp && activeProg && (
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <TrendingUp className="w-5 h-5 text-emerald-600" />
              <div>
                <h3 className="text-base font-semibold text-slate-800">
                  3 Aşamalı Model Gelişimi (Test: {progComp.test_year}) —{" "}
                  {activeProg.display_name}
                </h3>
                <p className="text-xs text-slate-500">
                  Yol/Çevre Baseline → Yol/Çevre Optimize → + Araç Tablosu Optimize
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {modelList.map((m) => (
                <button
                  key={m.model_key}
                  type="button"
                  onClick={() => setSelectedModelKey(m.model_key)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium border transition ${
                    selectedModelKey === m.model_key
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  {m.display_name}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-center">
            <div className="xl:col-span-2 overflow-x-auto border border-slate-200 rounded-lg">
              <table className="min-w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-600 uppercase">
                  <tr>
                    <th className="px-3 py-2.5">Aşama</th>
                    <th className="px-3 py-2.5 text-right">Slight F1 (P/R)</th>
                    <th className="px-3 py-2.5 text-right">Serious F1 (P/R)</th>
                    <th className="px-3 py-2.5 text-right">Fatal F1 (P/R)</th>
                    <th className="px-3 py-2.5 text-right">Macro-F1</th>
                    <th className="px-3 py-2.5 text-right">Accuracy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {progComp.stages.map((stMeta, idx) => {
                    const stData = activeProg[stMeta.key];
                    if (!stData) return null;
                    const pc = stData.per_class;
                    const isFinal = idx === 2;
                    return (
                      <tr
                        key={stMeta.key}
                        className={isFinal ? "bg-emerald-50/50 font-medium" : ""}
                      >
                        <td className="px-3 py-2.5 text-slate-900">{stMeta.label}</td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <div className="font-bold text-sky-700">{fmtPct(pc.Slight.f1)}</div>
                          <div className="text-[10px] text-slate-500">
                            {(pc.Slight.precision * 100).toFixed(1)} /{" "}
                            {(pc.Slight.recall * 100).toFixed(1)}%
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <div className="font-bold text-amber-700">{fmtPct(pc.Serious.f1)}</div>
                          <div className="text-[10px] text-slate-500">
                            {(pc.Serious.precision * 100).toFixed(1)} /{" "}
                            {(pc.Serious.recall * 100).toFixed(1)}%
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <div className="font-bold text-red-700">{fmtPct(pc.Fatal.f1)}</div>
                          <div className="text-[10px] text-slate-500">
                            {(pc.Fatal.precision * 100).toFixed(1)} /{" "}
                            {(pc.Fatal.recall * 100).toFixed(1)}%
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-slate-900">
                          {fmtPct(stData.metrics.macro_f1)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          {fmtPct(stData.metrics.accuracy)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={progressionChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="stage" tick={{ fontSize: 10 }} />
                  <YAxis unit="%" domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => [`%${v}`, ""]} />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="Slight F1" fill={SEVERITY_COLORS.Slight} radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Serious F1" fill={SEVERITY_COLORS.Serious} radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Fatal F1" fill={SEVERITY_COLORS.Fatal} radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Macro-F1" fill="#059669" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Main Class-Wise Model Comparison Table & Confusion Matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div>
            <h3 className="text-base font-semibold text-slate-800">
              Model Karşılaştırması: Sınıf Bazlı P / R / F1 (Test: {split.test_year})
            </h3>
            <p className="text-xs text-slate-500">
              Yol/Çevre + Araç verisiyle optimize edilmiş 3 algoritmanın yan yana sınıf performansı
            </p>
          </div>
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="min-w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5 text-right">Slight F1 (P/R)</th>
                  <th className="px-3 py-2.5 text-right">Serious F1 (P/R)</th>
                  <th className="px-3 py-2.5 text-right">Fatal F1 (P/R)</th>
                  <th className="px-3 py-2.5 text-right">Macro-F1</th>
                  <th className="px-3 py-2.5 text-right">Accuracy</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modelList.map((m) => {
                  const isBest = m.model_key === metrics.best_model_by_macro_f1;
                  const pc = m.per_class || {};
                  return (
                    <tr
                      key={m.model_key}
                      onClick={() => setSelectedModelKey(m.model_key)}
                      className={`cursor-pointer transition ${
                        selectedModelKey === m.model_key
                          ? "bg-sky-50"
                          : "hover:bg-slate-50"
                      }`}
                    >
                      <td className="px-3 py-2.5 font-medium text-slate-900">
                        {m.display_name}
                        {isBest && (
                          <span className="ml-1.5 text-[10px] bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded">
                            En İyi
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        <div className="font-bold text-sky-700">{fmtPct(pc.Slight?.f1)}</div>
                        <div className="text-[10px] text-slate-500">
                          {((pc.Slight?.precision ?? 0) * 100).toFixed(1)} /{" "}
                          {((pc.Slight?.recall ?? 0) * 100).toFixed(1)}%
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        <div className="font-bold text-amber-700">{fmtPct(pc.Serious?.f1)}</div>
                        <div className="text-[10px] text-slate-500">
                          {((pc.Serious?.precision ?? 0) * 100).toFixed(1)} /{" "}
                          {((pc.Serious?.recall ?? 0) * 100).toFixed(1)}%
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        <div className="font-bold text-red-700">{fmtPct(pc.Fatal?.f1)}</div>
                        <div className="text-[10px] text-slate-500">
                          {((pc.Fatal?.precision ?? 0) * 100).toFixed(1)} /{" "}
                          {((pc.Fatal?.recall ?? 0) * 100).toFixed(1)}%
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-bold text-emerald-700">
                        {fmtPct(m.metrics.macro_f1)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        {fmtPct(m.metrics.accuracy)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis unit="%" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => [`%${v}`, ""]} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Slight F1" fill={SEVERITY_COLORS.Slight} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Serious F1" fill={SEVERITY_COLORS.Serious} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Fatal F1" fill={SEVERITY_COLORS.Fatal} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Macro-F1" fill="#059669" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix + 3-Way Stage Toggle */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-slate-800">
              Confusion Matrix &amp; Sınıf Bazlı Metrikler
            </h3>
            <select
              value={selectedModelKey}
              onChange={(e) => setSelectedModelKey(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs bg-white font-medium"
            >
              {modelList.map((m) => (
                <option key={m.model_key} value={m.model_key}>
                  {m.display_name}
                </option>
              ))}
            </select>
          </div>

          <div className="inline-flex flex-wrap rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-[11px]">
            <button
              type="button"
              onClick={() => setCmMode("stage3")}
              className={`px-2.5 py-1 rounded-md font-medium transition ${
                cmMode === "stage3"
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              3. Yol+Araç Optimize
            </button>
            <button
              type="button"
              onClick={() => setCmMode("stage2")}
              className={`px-2.5 py-1 rounded-md font-medium transition ${
                cmMode === "stage2"
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              2. Yol/Çevre Optimize
            </button>
            <button
              type="button"
              onClick={() => setCmMode("stage1")}
              className={`px-2.5 py-1 rounded-md font-medium transition ${
                cmMode === "stage1"
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              1. Baseline
            </button>
          </div>

          {cm && (
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500 border border-slate-200 bg-slate-50">
                      Gerçek \ Tahmin
                    </th>
                    {cm.labels.map((lbl) => (
                      <th
                        key={lbl}
                        className="p-2 text-center font-semibold border border-slate-200 bg-slate-50"
                      >
                        {lbl}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cm.labels.map((rowLbl, i) => (
                    <tr key={rowLbl}>
                      <td className="p-2 font-semibold border border-slate-200 bg-slate-50">
                        {rowLbl}
                      </td>
                      {cm.counts[i].map((cnt, j) => {
                        const pct = cm.normalized_pct[i][j];
                        const isDiag = i === j;
                        return (
                          <td
                            key={j}
                            className="p-2.5 text-center border border-slate-200"
                            style={{
                              backgroundColor: isDiag
                                ? `rgba(2, 132, 199, ${Math.max(0.12, pct / 120)})`
                                : `rgba(220, 38, 38, ${Math.min(0.28, pct / 150)})`,
                            }}
                          >
                            <div className="font-bold text-slate-900">
                              {formatNumber(cnt)}
                            </div>
                            <div className="text-[11px] text-slate-600">%{pct}</div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="min-w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th className="px-3 py-2">Sınıf</th>
                  <th className="px-3 py-2 text-right">Precision</th>
                  <th className="px-3 py-2 text-right">Recall</th>
                  <th className="px-3 py-2 text-right">F1-Score</th>
                  <th className="px-3 py-2 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(perClass).map(([cls, vals]) => (
                  <tr key={cls}>
                    <td className="px-3 py-2 font-medium">{SEVERITY_TR[cls] || cls}</td>
                    <td className="px-3 py-2 text-right font-mono">{fmtPct(vals.precision)}</td>
                    <td className="px-3 py-2 text-right font-mono">{fmtPct(vals.recall)}</td>
                    <td className="px-3 py-2 text-right font-mono font-semibold">
                      {fmtPct(vals.f1)}
                    </td>
                    <td className="px-3 py-2 text-right">{formatNumber(vals.support)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Feature Importance Chart (highlighting vehicle features) */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-800">
              Özellik Önemi (Feature Importance) — {activeModel?.display_name}
            </h3>
            <p className="text-xs text-slate-500">
              One-Hot kodlanmış alt kategoriler orijinal değişken düzeyinde toplanıp normalize edilmiştir (%).
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-600">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded bg-teal-700 inline-block" />
              Yol / Çevre
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded bg-indigo-600 inline-block" />
              Araç Tablosu (Vehicle_Information)
            </span>
          </div>
        </div>
        <div className="h-[460px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={impChartData} layout="vertical" margin={{ left: 30, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
              <YAxis
                type="category"
                dataKey="feature"
                width={235}
                tick={{ fontSize: 11 }}
              />
              <Tooltip formatter={(v) => [`%${v}`, "Göreceli Önem"]} />
              <Bar dataKey="pct" name="Önem Payı (%)" radius={[0, 4, 4, 0]}>
                {impChartData.map((entry) => (
                  <Cell
                    key={entry.raw}
                    fill={entry.isVehicle ? "#4f46e5" : "#0f766e"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 3-Stage Feature Selection Report */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-5">
        <div className="flex items-center gap-2">
          <Layers className="w-5 h-5 text-sky-600" />
          <div>
            <h3 className="text-base font-semibold text-slate-800">
              3 Aşamalı Özellik Seçimi (Feature Selection) Raporu
            </h3>
            <p className="text-xs text-slate-500">
              Veri sızıntısı önleme, istatistiksel filtreleme (Yol/Çevre + Araç) ve model tabanlı ablation değerlendirmesi
            </p>
          </div>
        </div>

        <div className="space-y-2">
          <h4 className="text-sm font-semibold text-slate-800">
            1. Aşama: Alan Bilgisi, Eksik Veri ve Veri Sızıntısı Elemesi ({stage1?.excluded_count} elenen sütun)
          </h4>
          <p className="text-xs text-slate-600">{stage1?.description}</p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 max-h-64 overflow-y-auto pr-1">
            {(stage1?.excluded_features || []).map((item) => (
              <div
                key={item.feature}
                className="text-xs border border-slate-200 rounded-lg p-2.5 bg-slate-50"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-slate-800">
                    {item.feature}
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded bg-rose-100 text-rose-800 font-medium">
                    {item.category}
                  </span>
                </div>
                <p className="text-slate-600 mt-1">{item.reason}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <h4 className="text-sm font-semibold text-slate-800">
            2. Aşama: İstatistiksel Filtre Kontrolü (Ki-Kare, Cramér&apos;s V, Mutual Information)
          </h4>
          <p className="text-xs text-slate-600">{stage2?.description}</p>
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="min-w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th className="px-3 py-2">Aday Özellik</th>
                  <th className="px-3 py-2">Kaynak</th>
                  <th className="px-3 py-2 text-right">Cramér&apos;s V</th>
                  <th className="px-3 py-2 text-right">Mutual Info</th>
                  <th className="px-3 py-2 text-right">p-değeri</th>
                  <th className="px-3 py-2">Durum</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(stage2?.results || []).map((r) => {
                  const isVeh = vehSet.has(r.variable);
                  return (
                    <tr key={r.variable}>
                      <td className="px-3 py-2 font-medium text-slate-800">
                        {translateFeature(r.variable)}
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                            isVeh
                              ? "bg-indigo-100 text-indigo-800"
                              : "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {isVeh ? "Araç" : "Yol/Çevre"}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-right font-mono">{r.cramers_v.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right font-mono">{r.mutual_info.toFixed(5)}</td>
                      <td className="px-3 py-2 text-right font-mono">{r.p_value_display}</td>
                      <td className="px-3 py-2">
                        {r.kept ? (
                          <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Tutuldu
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-700 font-medium">
                            <XCircle className="w-3.5 h-3.5" /> Elendi
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {stage3?.ablation_check && (
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4 text-xs space-y-1.5">
            <div className="font-semibold text-slate-800">
              3. Aşama: Gömülü Önem ve Düşük Katkılı Değişken Etkisi (Ablation Kontrolü)
            </div>
            <p className="text-slate-600">
              RF + XGBoost ortalama önemine göre en düşük katkılı 2 değişken (
              <span className="font-mono font-semibold">
                {stage3.ablation_check.dropped_lowest_features.join(", ")}
              </span>
              ) çıkarıldığında {stage3.ablation_check.model_used} performansı: Macro-F1{" "}
              <strong>{fmtPct(stage3.ablation_check.full_macro_f1)}</strong> →{" "}
              <strong>{fmtPct(stage3.ablation_check.reduced_macro_f1)}</strong> (fark:{" "}
              <span className="font-mono">
                {formatDeltaPts(stage3.ablation_check.macro_f1_delta)}
              </span>
              ), Accuracy <strong>{fmtPct(stage3.ablation_check.full_accuracy)}</strong> →{" "}
              <strong>{fmtPct(stage3.ablation_check.reduced_accuracy)}</strong>.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
