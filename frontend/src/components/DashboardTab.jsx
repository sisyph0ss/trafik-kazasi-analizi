import React from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
  ComposedChart,
  Line,
} from "recharts";
import { AlertTriangle, Calendar, Activity, ShieldAlert } from "lucide-react";
import {
  SEVERITY_COLORS,
  SEVERITY_TR,
  formatNumber,
  translateValue,
} from "../labels";

export default function DashboardTab({ data }) {
  if (!data) return null;
  const { overview, yearly_trends, hourly_distribution, daily_distribution } = data;
  const sevList = overview.severity_distribution || [];

  const slight = sevList.find((s) => s.severity === "Slight") || { count: 0, percentage: 0 };
  const serious = sevList.find((s) => s.severity === "Serious") || { count: 0, percentage: 0 };
  const fatal = sevList.find((s) => s.severity === "Fatal") || { count: 0, percentage: 0 };

  const pieData = sevList.map((s) => ({
    name: SEVERITY_TR[s.severity] || s.severity,
    severity: s.severity,
    value: s.count,
    percentage: s.percentage,
  }));

  const hourlyData = (hourly_distribution || []).map((h) => ({
    ...h,
    label: `${String(h.hour).padStart(2, "0")}:00`,
  }));

  const dailyData = (daily_distribution || []).map((d) => ({
    ...d,
    label: translateValue(d.category),
  }));

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 text-sm mb-2">
            <span>Toplam Kaza Kaydı</span>
            <Activity className="w-4 h-4 text-slate-400" />
          </div>
          <div className="text-2xl font-bold text-slate-900">
            {formatNumber(overview.total_accidents)}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            UK STATS19 ({overview.year_min}–{overview.year_max}, {overview.years_count} yıl)
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 text-sm mb-2">
            <span>Hafif Şiddetli (Slight)</span>
            <Calendar className="w-4 h-4 text-sky-500" />
          </div>
          <div className="text-2xl font-bold text-sky-700">%{slight.percentage}</div>
          <div className="text-xs text-slate-500 mt-1">
            {formatNumber(slight.count)} kaza kaydı
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 text-sm mb-2">
            <span>Ciddi Şiddetli (Serious)</span>
            <AlertTriangle className="w-4 h-4 text-amber-500" />
          </div>
          <div className="text-2xl font-bold text-amber-600">%{serious.percentage}</div>
          <div className="text-xs text-slate-500 mt-1">
            {formatNumber(serious.count)} kaza kaydı
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 text-sm mb-2">
            <span>Ölümlü (Fatal)</span>
            <ShieldAlert className="w-4 h-4 text-red-500" />
          </div>
          <div className="text-2xl font-bold text-red-600">%{fatal.percentage}</div>
          <div className="text-xs text-slate-500 mt-1">
            {formatNumber(fatal.count)} kaza kaydı (belirgin sınıf dengesizliği)
          </div>
        </div>
      </div>

      {/* Row 1: Severity Distribution + Yearly Trend */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-800 mb-1">
            Kaza Şiddeti Genel Dağılımı
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Hedef değişken (Accident_Severity) sınıf oranları
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={82}
                  paddingAngle={2}
                >
                  {pieData.map((entry) => (
                    <Cell
                      key={entry.severity}
                      fill={SEVERITY_COLORS[entry.severity]}
                    />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(val, name, props) => [
                    `${formatNumber(val)} (%${props.payload.percentage})`,
                    name,
                  ]}
                />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-800 mb-1">
            Yıllara Göre Kaza Sayısı ve Ciddi+Ölümlü Oranı ({overview.year_min}–{overview.year_max})
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Çubuklar yıllık toplam kaza kaydını, çizgi ise Ciddi+Ölümlü (Serious+Fatal) oranını (%) gösterir
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={yearly_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="year" tick={{ fontSize: 12 }} />
                <YAxis
                  yAxisId="left"
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 12 }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  unit="%"
                  domain={[0, "auto"]}
                  tick={{ fontSize: 12 }}
                />
                <Tooltip
                  formatter={(value, name) =>
                    name.includes("Oran")
                      ? [`%${value}`, name]
                      : [formatNumber(value), name]
                  }
                />
                <Legend />
                <Bar
                  yAxisId="left"
                  dataKey="total"
                  name="Toplam Kaza"
                  fill="#3b82f6"
                  radius={[4, 4, 0, 0]}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="serious_fatal_rate"
                  name="Ciddi+Ölümlü Oranı (%)"
                  stroke="#dc2626"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2: Hourly & Daily */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-800 mb-1">
            Saatlere Göre Kaza Yoğunluğu ve Şiddet Oranı
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Zirve saatler (08:00, 17:00) ile gece saatlerindeki Ciddi+Ölümlü oranı karşılaştırması
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={hourlyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} interval={2} />
                <YAxis
                  yAxisId="left"
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  unit="%"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value, name) =>
                    name.includes("Oran")
                      ? [`%${value}`, name]
                      : [formatNumber(value), name]
                  }
                />
                <Legend />
                <Bar
                  yAxisId="left"
                  dataKey="total"
                  name="Kaza Sayısı"
                  fill="#0ea5e9"
                  radius={[3, 3, 0, 0]}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="serious_fatal_rate"
                  name="Ciddi+Ölümlü Oranı (%)"
                  stroke="#b91c1c"
                  strokeWidth={2}
                  dot={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-800 mb-1">
            Haftanın Günlerine Göre Kaza Dağılımı
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Hafta içi ve hafta sonu kaza sayıları ile şiddet oranları
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={dailyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis
                  yAxisId="left"
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  unit="%"
                  domain={[0, "auto"]}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value, name) =>
                    name.includes("Oran")
                      ? [`%${value}`, name]
                      : [formatNumber(value), name]
                  }
                />
                <Legend />
                <Bar
                  yAxisId="left"
                  dataKey="total"
                  name="Toplam Kaza"
                  fill="#6366f1"
                  radius={[4, 4, 0, 0]}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="serious_fatal_rate"
                  name="Ciddi+Ölümlü Oranı (%)"
                  stroke="#d97706"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
