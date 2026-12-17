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
} from "recharts";
import {
  Award,
  Layers,
  CheckCircle2,
  XCircle,
  Sliders,
  TrendingUp,
  Info,
} from "lucide-react";
import { formatNumber, translateFeature } from "../labels";

function formatDeltaPct(delta) {
  if (delta === null || delta === undefined) return "-";
  const pts = (delta * 100).toFixed(2);
  return `${delta >= 0 ? "+" : ""}${pts} puan`;
}

export default function ModelsTab({ data }) {
  const defaultBest = data?.metrics?.best_model_by_macro_f1 || "xgboost";
  const [selectedModelKey, setSelectedModelKey] = useState(defaultBest);
  const [cmMode, setCmMode] = useState("optimized"); // "optimized" | "baseline"

  if (!data) return null;
  const { metrics, feature_selection } = data;
  const split = metrics.split_info || {};
  const optSummary = metrics.optimization_summary;
  const modelsObj = metrics.models || {};
  const modelList = ["logistic_regression", "random_forest", "xgboost"]
    .map((k) => modelsObj[k])
    .filter(Boolean);

  const activeModel = modelsObj[selectedModelKey] || modelList[0];

  const comparisonChartData = modelList.map((m) => ({
    name: m.display_name,
    Accuracy: Number((m.metrics.accuracy * 100).toFixed(2)),
    "Macro-F1": Number((m.metrics.macro_f1 * 100).toFixed(2)),
    "Weighted-F1": Number((m.metrics.weighted_f1 * 100).toFixed(2)),
    "Macro-Recall": Number((m.metrics.macro_recall * 100).toFixed(2)),
  }));

  const hasOptimization = modelList.some((m) => Boolean(m.baseline_metrics));

  const beforeAfterChartData = modelList.map((m) => ({
    name: m.display_name,
    "Önceki Macro-F1": Number(
      (((m.baseline_metrics?.metrics?.macro_f1 ?? m.metrics.macro_f1) || 0) * 100).toFixed(2)
    ),
    "Optimize Macro-F1": Number((m.metrics.macro_f1 * 100).toFixed(2)),
  }));

  const impChartData = (activeModel?.feature_importances || [])
    .slice(0, 15)
    .map((f) => ({
      feature: translateFeature(f.feature),
      raw: f.feature,
      pct: f.importance_pct,
    }))
    .reverse();

  const activeEval =
    cmMode === "baseline" && activeModel?.baseline_metrics
      ? activeModel.baseline_metrics
      : activeModel;

  const cm = activeEval?.confusion_matrix;
  const perClass = activeEval?.per_class || {};
  const stage1 = feature_selection?.stage1;
  const stage2 = feature_selection?.stage2;
  const stage3 = feature_selection?.stage3;

  return (
    <div className="space-y-6">
      {/* Temporal Split & Imbalance Summary */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-slate-800">
            Deney Tasarımı: 3&apos;lü Zamansal Ayrım ve Sınıf Dengesizliği Stratejisi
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
              {formatNumber(split.train_used_rows)} /{" "}
              {formatNumber(split.train_pool_rows)}
              {split.sampling_applied ? " (stratified)" : ""}
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Doğrulama (Validation)</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.val_year ?? "-"} (Tam Yıl)
            </div>
            <div className="text-slate-500 mt-0.5">
              {split.val_rows ? `${formatNumber(split.val_rows)} doğrulama kaydı` : "Hiperparametre & eşik ayarı"}
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Nihai Test (Holdout)</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.test_year} (Tam Yıl)
            </div>
            <div className="text-slate-500 mt-0.5">
              {formatNumber(split.test_rows)} gerçek test kaydı
            </div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Seçilen Özellik Sayısı</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.selected_features_count} değişken
            </div>
            <div className="text-slate-500 mt-0.5">3 aşamalı eleme sonrası</div>
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Sınıf Dengesizliği Çözümü</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              Ilımlı Alpha + Eşik Çarpanı
            </div>
            <div className="text-slate-500 mt-0.5">
              Parametrik ağırlık &amp; olasılık çarpanı
            </div>
          </div>
        </div>

        <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-xs text-blue-900 flex items-start gap-2">
          <Info className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
          <span>
            Hiperparametre ve karar eşiği optimizasyonu 2016 doğrulama setinde Macro-F1
            hedefiyle yapılmış, nihai değerlendirme hiç dokunulmamış 2017 test setinde
            gerçekleştirilmiştir.
          </span>
        </div>
      </div>

      {/* Before vs After Optimization Panel */}
      {hasOptimization && (
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <TrendingUp className="w-5 h-5 text-emerald-600" />
              <div>
                <h3 className="text-base font-semibold text-slate-800">
                  Optimizasyon Öncesi (Varsayılan) vs. Sonrası Karşılaştırması (Test: {split.test_year})
                </h3>
                <p className="text-xs text-slate-500">
                  Önce: varsayılan balanced ağırlık + argmax • Sonra:{" "}
                  <code className="text-slate-700">{optSummary?.alpha_formula || "w_c = (N/(K*n_c))^alpha"}</code>{" "}
                  + doğrulama seti eşik çarpanları
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-center">
            <div className="xl:col-span-2 overflow-x-auto border border-slate-200 rounded-lg">
              <table className="min-w-full text-xs text-left">
                <thead className="bg-slate-50 text-slate-600 uppercase">
                  <tr>
                    <th className="px-3 py-2.5">Model</th>
                    <th className="px-3 py-2.5 text-right">Macro-F1 (Önce → Sonra)</th>
                    <th className="px-3 py-2.5 text-right">Accuracy (Önce → Sonra)</th>
                    <th className="px-3 py-2.5 text-right">Fatal P / R (Önce → Sonra)</th>
                    <th className="px-3 py-2.5">Alpha &amp; Çarpanlar (S / Se / F)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {modelList.map((m) => {
                    const base = m.baseline_metrics;
                    const baseMt = base?.metrics;
                    const optMt = m.metrics;
                    const imp = m.improvement || {};
                    const mult = m.class_multipliers || {};
                    const alphaVal = m.best_params?.alpha ?? "-";
                    const deltaPositive = (imp.macro_f1_delta ?? 0) >= 0;
                    const baseFatal = base?.per_class?.Fatal;
                    const optFatal = m.per_class?.Fatal;

                    return (
                      <tr
                        key={m.model_key}
                        onClick={() => setSelectedModelKey(m.model_key)}
                        className={`cursor-pointer transition ${
                          selectedModelKey === m.model_key
                            ? "bg-sky-50/70"
                            : "hover:bg-slate-50"
                        }`}
                      >
                        <td className="px-3 py-2.5 font-semibold text-slate-900">
                          {m.display_name}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <span>
                            %{((baseMt?.macro_f1 ?? 0) * 100).toFixed(2)} →{" "}
                            <strong className="text-slate-900">
                              %{(optMt.macro_f1 * 100).toFixed(2)}
                            </strong>
                          </span>
                          <span
                            className={`ml-1.5 inline-block px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                              deltaPositive
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-rose-100 text-rose-800"
                            }`}
                          >
                            {formatDeltaPct(imp.macro_f1_delta)}
                          </span>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          %{((baseMt?.accuracy ?? 0) * 100).toFixed(2)} →{" "}
                          <strong>%{(optMt.accuracy * 100).toFixed(2)}</strong>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-[11px]">
                          {baseFatal && optFatal
                            ? `${(baseFatal.precision * 100).toFixed(1)}%/${(
                                baseFatal.recall * 100
                              ).toFixed(1)}% → ${(optFatal.precision * 100).toFixed(
                                1
                              )}%/${(optFatal.recall * 100).toFixed(1)}%`
                            : "-"}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11px] text-slate-700">
                          <div>α = {alphaVal}</div>
                          <div className="text-slate-500">
                            ×({mult.Slight ?? 1} / {mult.Serious ?? 1} / {mult.Fatal ?? 1})
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={beforeAfterChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis unit="%" domain={[0, 60]} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => [`%${v}`, ""]} />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="Önceki Macro-F1" fill="#94a3b8" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="Optimize Macro-F1" fill="#059669" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Best Hyperparameters Summary for Active Model */}
          {activeModel?.best_params && (
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3.5 text-xs space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                  <Sliders className="w-4 h-4 text-sky-600" />
                  <span>
                    Seçilen Model En İyi Hiperparametreler — {activeModel.display_name}
                  </span>
                </div>
                {activeModel.validation_metrics && (
                  <span className="text-slate-600">
                    2016 Doğrulama Macro-F1:{" "}
                    <strong>
                      %{(activeModel.validation_metrics.baseline_val_macro_f1 * 100).toFixed(2)}
                    </strong>{" "}
                    →{" "}
                    <strong className="text-emerald-700">
                      %{(activeModel.validation_metrics.optimized_val_macro_f1 * 100).toFixed(2)}
                    </strong>{" "}
                    ({activeModel.validation_metrics.trials_evaluated} deneme, arama{" "}
                    {activeModel.search_time_sec} sn)
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(activeModel.best_params).map(([k, v]) => (
                  <span
                    key={k}
                    className="bg-white border border-slate-200 px-2.5 py-1 rounded-md font-mono text-[11px] text-slate-800"
                  >
                    <span className="text-slate-500">{k}:</span>{" "}
                    <strong>{v === null ? "None" : String(v)}</strong>
                  </span>
                ))}
                {activeModel.class_multipliers && (
                  <span className="bg-sky-50 border border-sky-200 px-2.5 py-1 rounded-md font-mono text-[11px] text-sky-900">
                    <span className="text-sky-700">çarpanlar:</span>{" "}
                    <strong>
                      Slight={activeModel.class_multipliers.Slight}, Serious=
                      {activeModel.class_multipliers.Serious}, Fatal=
                      {activeModel.class_multipliers.Fatal}
                    </strong>
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Model Comparison Table & Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="text-base font-semibold text-slate-800">
            Optimize Model Performans Karşılaştırması (Test: {split.test_year})
          </h3>
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="min-w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5 text-right">Accuracy</th>
                  <th className="px-3 py-2.5 text-right">Macro-F1</th>
                  <th className="px-3 py-2.5 text-right">Weighted-F1</th>
                  <th className="px-3 py-2.5 text-right">Macro-Recall</th>
                  <th className="px-3 py-2.5 text-right">Süre (sn)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modelList.map((m) => {
                  const isBest = m.model_key === metrics.best_model_by_macro_f1;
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
                        %{(m.metrics.accuracy * 100).toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono font-bold text-sky-700">
                        %{(m.metrics.macro_f1 * 100).toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        %{(m.metrics.weighted_f1 * 100).toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        %{(m.metrics.macro_recall * 100).toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-500">
                        {m.training_time_sec}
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
                <Legend />
                <Bar dataKey="Accuracy" fill="#64748b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Macro-F1" fill="#0284c7" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Weighted-F1" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix + Per-Class Metrics */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-slate-800">
              Confusion Matrix &amp; Sınıf Bazlı Metrikler
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              {activeModel?.baseline_metrics && (
                <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setCmMode("optimized")}
                    className={`px-2.5 py-1 rounded-md font-medium transition ${
                      cmMode === "optimized"
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    Optimize Edilmiş
                  </button>
                  <button
                    type="button"
                    onClick={() => setCmMode("baseline")}
                    className={`px-2.5 py-1 rounded-md font-medium transition ${
                      cmMode === "baseline"
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    Önceki (Varsayılan)
                  </button>
                </div>
              )}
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

          {/* Per-class table */}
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
                    <td className="px-3 py-2 font-medium">{cls}</td>
                    <td className="px-3 py-2 text-right font-mono">{vals.precision.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right font-mono">{vals.recall.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right font-mono font-semibold">{vals.f1.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right">{formatNumber(vals.support)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Feature Importance Chart */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
        <div>
          <h3 className="text-base font-semibold text-slate-800">
            Özellik Önemi (Feature Importance) — {activeModel?.display_name}
          </h3>
          <p className="text-xs text-slate-500">
            One-Hot kodlanmış alt kategorilerin önem skorları orijinal değişken düzeyinde toplanarak normalize edilmiştir (%).
          </p>
        </div>
        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={impChartData} layout="vertical" margin={{ left: 30, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
              <YAxis
                type="category"
                dataKey="feature"
                width={200}
                tick={{ fontSize: 11 }}
              />
              <Tooltip formatter={(v) => [`%${v}`, "Göreceli Önem"]} />
              <Bar dataKey="pct" name="Önem Payı (%)" fill="#0f766e" radius={[0, 4, 4, 0]} />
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
              Veri sızıntısı önleme, istatistiksel filtreleme ve model tabanlı ablation değerlendirmesi
            </p>
          </div>
        </div>

        {/* Stage 1 */}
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

        {/* Stage 2 */}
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
                  <th className="px-3 py-2 text-right">Cramér&apos;s V</th>
                  <th className="px-3 py-2 text-right">Mutual Info</th>
                  <th className="px-3 py-2 text-right">p-değeri</th>
                  <th className="px-3 py-2">Durum</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(stage2?.results || []).map((r) => (
                  <tr key={r.variable}>
                    <td className="px-3 py-2 font-medium text-slate-800">
                      {translateFeature(r.variable)}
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
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Stage 3 Ablation */}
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
              <strong>
                %{(stage3.ablation_check.full_macro_f1 * 100).toFixed(2)}
              </strong>{" "}
              →{" "}
              <strong>
                %{(stage3.ablation_check.reduced_macro_f1 * 100).toFixed(2)}
              </strong>{" "}
              (fark:{" "}
              <span className="font-mono">
                {stage3.ablation_check.macro_f1_delta >= 0 ? "+" : ""}
                {(stage3.ablation_check.macro_f1_delta * 100).toFixed(2)} puan
              </span>
              ), Accuracy{" "}
              <strong>
                %{(stage3.ablation_check.full_accuracy * 100).toFixed(2)}
              </strong>{" "}
              →{" "}
              <strong>
                %{(stage3.ablation_check.reduced_accuracy * 100).toFixed(2)}
              </strong>.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
