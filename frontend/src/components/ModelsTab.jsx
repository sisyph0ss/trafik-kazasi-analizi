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
import { Award, Layers, CheckCircle2, XCircle } from "lucide-react";
import { formatNumber, translateFeature } from "../labels";

export default function ModelsTab({ data }) {
  const [selectedModelKey, setSelectedModelKey] = useState("xgboost");

  if (!data) return null;
  const { metrics, feature_selection } = data;
  const split = metrics.split_info;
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

  const impChartData = (activeModel?.feature_importances || [])
    .slice(0, 15)
    .map((f) => ({
      feature: translateFeature(f.feature),
      raw: f.feature,
      pct: f.importance_pct,
    }))
    .reverse();

  const cm = activeModel?.confusion_matrix;
  const stage1 = feature_selection?.stage1;
  const stage2 = feature_selection?.stage2;
  const stage3 = feature_selection?.stage3;

  return (
    <div className="space-y-6">
      {/* Temporal Split & Imbalance Summary */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-base font-semibold text-slate-800">
            Deney Tasarımı: Zamansal Ayrım ve Sınıf Dengesizliği Stratejisi
          </h3>
          <span className="inline-flex items-center gap-1.5 text-xs font-medium bg-emerald-50 text-emerald-800 border border-emerald-200 px-3 py-1 rounded-full">
            <Award className="w-3.5 h-3.5" />
            En İyi Macro-F1: {modelsObj[metrics.best_model_by_macro_f1]?.display_name}
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Eğitim Dönemi</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              {split.train_years}
            </div>
            <div className="text-slate-500 mt-0.5">
              Kullanılan: {formatNumber(split.train_used_rows)} /{" "}
              {formatNumber(split.train_pool_rows)}
              {split.sampling_applied ? " (stratified)" : ""}
            </div>
          </div>
          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Test Dönemi (Holdout)</div>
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
            <div className="text-slate-500 mt-0.5">
              3 aşamalı eleme sonrası
            </div>
          </div>
          <div className="bg-slate-50 rounded-lg p-3 border border-slate-100">
            <div className="text-slate-500">Sınıf Dengesizliği Çözümü</div>
            <div className="font-semibold text-slate-900 text-sm mt-0.5">
              Balanced Sınıf Ağırlığı
            </div>
            <div className="text-slate-500 mt-0.5">
              Azınlık sınıflar (Fatal/Serious) ağırlıklandırıldı
            </div>
          </div>
        </div>
      </div>

      {/* Model Comparison Table & Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="text-base font-semibold text-slate-800">
            Model Performans Karşılaştırması (Test: {split.test_year})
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
                {Object.entries(activeModel?.per_class || {}).map(([cls, vals]) => (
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
