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
import { Info } from "lucide-react";
import { formatNumber, translateFeature, translateValue } from "../labels";

const DIMENSION_ORDER = [
  "Weather_Conditions",
  "Road_Surface_Conditions",
  "Light_Conditions",
  "Speed_limit",
  "Road_Type",
  "Urban_or_Rural_Area",
  "1st_Road_Class",
  "Junction_Detail",
];

export default function StatisticalAnalysisTab({ data }) {
  const [selectedDim, setSelectedDim] = useState("Speed_limit");
  const [metricMode, setMetricMode] = useState("rate"); // "rate" | "count"

  if (!data) return null;
  const { dimensions, chi_square_tests } = data;
  const rows = dimensions[selectedDim] || [];

  const chartData = rows.map((r) => ({
    ...r,
    label: translateValue(r.category),
  }));

  return (
    <div className="space-y-6">
      {/* Methodological reminder */}
      <div className="bg-blue-50 border border-blue-200 rounded-xl p-4 flex items-start gap-3 text-sm text-blue-900">
        <Info className="w-5 h-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold">Metodolojik Not:</span> Bu bölümdeki grafikler ve
          Ki-Kare testleri nedensellik değil, gerçekleşmiş kaza kayıtları üzerindeki{" "}
          <strong>istatistiksel birlikteliği</strong> ve şiddet oranlarındaki farklılaşmayı gösterir.
        </div>
      </div>

      {/* Interactive Factor Explorer */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-800">
              Yol ve Çevre Koşullarına Göre Kaza Sayısı ve Şiddet Oranları
            </h3>
            <p className="text-xs text-slate-500">
              Boyut seçerek hem mutlak kaza sayılarını hem de Ciddi / Ölümlü şiddet oranlarını (%) inceleyin
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 p-1 bg-slate-50 self-start">
            <button
              onClick={() => setMetricMode("rate")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition ${
                metricMode === "rate"
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Şiddet Oranı (%)
            </button>
            <button
              onClick={() => setMetricMode("count")}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition ${
                metricMode === "count"
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Kaza Sayısı (Adet)
            </button>
          </div>
        </div>

        {/* Dimension Pills */}
        <div className="flex flex-wrap gap-2">
          {DIMENSION_ORDER.filter((d) => dimensions[d]).map((dim) => (
            <button
              key={dim}
              onClick={() => setSelectedDim(dim)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                selectedDim === dim
                  ? "bg-sky-600 text-white border-sky-600"
                  : "bg-white text-slate-700 border-slate-200 hover:bg-slate-50"
              }`}
            >
              {translateFeature(dim)}
            </button>
          ))}
        </div>

        {/* Chart */}
        <div className="h-80 pt-2">
          <ResponsiveContainer width="100%" height="100%">
            {metricMode === "rate" ? (
              <BarChart data={chartData} layout="vertical" margin={{ left: 30, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={185}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip formatter={(v, name) => [`%${v}`, name]} />
                <Legend />
                <Bar
                  dataKey="serious_rate"
                  name="Ciddi Oranı (%)"
                  stackId="a"
                  fill="#d97706"
                />
                <Bar
                  dataKey="fatal_rate"
                  name="Ölümlü Oranı (%)"
                  stackId="a"
                  fill="#dc2626"
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            ) : (
              <BarChart data={chartData} layout="vertical" margin={{ left: 30, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  tickFormatter={(v) => (v >= 1000 ? `${Math.round(v / 1000)}k` : v)}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={185}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip formatter={(v, name) => [formatNumber(v), name]} />
                <Legend />
                <Bar dataKey="Slight" name="Hafif (Slight)" stackId="b" fill="#0284c7" />
                <Bar dataKey="Serious" name="Ciddi (Serious)" stackId="b" fill="#d97706" />
                <Bar dataKey="Fatal" name="Ölümlü (Fatal)" stackId="b" fill="#dc2626" />
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>

        {/* Detail Table */}
        <div className="overflow-x-auto border border-slate-200 rounded-lg">
          <table className="min-w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase">
              <tr>
                <th className="px-3 py-2.5">Kategori</th>
                <th className="px-3 py-2.5 text-right">Toplam</th>
                <th className="px-3 py-2.5 text-right">Pay (%)</th>
                <th className="px-3 py-2.5 text-right">Hafif (%)</th>
                <th className="px-3 py-2.5 text-right">Ciddi (%)</th>
                <th className="px-3 py-2.5 text-right">Ölümlü (%)</th>
                <th className="px-3 py-2.5 text-right">Ciddi+Ölümlü (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {chartData.map((r) => (
                <tr key={r.category} className="hover:bg-slate-50">
                  <td className="px-3 py-2 font-medium text-slate-800">{r.label}</td>
                  <td className="px-3 py-2 text-right">{formatNumber(r.total)}</td>
                  <td className="px-3 py-2 text-right">%{r.share_pct}</td>
                  <td className="px-3 py-2 text-right text-sky-700">%{r.slight_rate}</td>
                  <td className="px-3 py-2 text-right text-amber-700">%{r.serious_rate}</td>
                  <td className="px-3 py-2 text-right text-red-700 font-semibold">
                    %{r.fatal_rate}
                  </td>
                  <td className="px-3 py-2 text-right font-semibold">
                    %{r.serious_fatal_rate}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Chi-Square & Cramér's V Table */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-3">
        <div>
          <h3 className="text-base font-semibold text-slate-800">
            Ki-Kare Bağımsızlık Testi ve Cramér&apos;s V Etki Büyüklüğü
          </h3>
          <p className="text-xs text-slate-500">
            Büyük örneklemde (n &gt; 2M) p-değerleri neredeyse daima anlamlı çıkabileceğinden,
            ilişkinin pratik gücünü değerlendirmek için <strong>Cramér&apos;s V</strong> etki
            büyüklüğüne odaklanılmalıdır.
          </p>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-lg">
          <table className="min-w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase">
              <tr>
                <th className="px-3 py-2.5">Değişken</th>
                <th className="px-3 py-2.5 text-right">Gözlem (n)</th>
                <th className="px-3 py-2.5 text-right">Ki-Kare (χ²)</th>
                <th className="px-3 py-2.5 text-right">df</th>
                <th className="px-3 py-2.5 text-right">p-değeri</th>
                <th className="px-3 py-2.5 text-right">Cramér&apos;s V</th>
                <th className="px-3 py-2.5">Etki Büyüklüğü &amp; Yorum</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(chi_square_tests || []).map((t) => (
                <tr key={t.variable} className="hover:bg-slate-50">
                  <td className="px-3 py-2 font-medium text-slate-800">
                    {translateFeature(t.variable)}
                    <span className="block text-[10px] text-slate-400 font-mono">
                      {t.variable}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right">{formatNumber(t.n_observations)}</td>
                  <td className="px-3 py-2 text-right font-mono">{formatNumber(t.chi2)}</td>
                  <td className="px-3 py-2 text-right">{t.dof}</td>
                  <td className="px-3 py-2 text-right font-mono">{t.p_value_display}</td>
                  <td className="px-3 py-2 text-right font-semibold text-slate-900">
                    {t.cramers_v.toFixed(4)}
                  </td>
                  <td className="px-3 py-2">
                    <span
                      className={`inline-block px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        t.cramers_v >= 0.07
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {t.effect_size}
                    </span>
                    <span className="ml-2 text-slate-500">
                      {t.significant ? "H₀ reddedildi (istatistiksel birliktelik var)" : "Anlamlı fark yok"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
