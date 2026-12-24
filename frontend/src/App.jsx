import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Cpu,
  LayoutDashboard,
  Map as MapIcon,
  SlidersHorizontal,
  Loader2,
  AlertTriangle,
} from "lucide-react";
import { api } from "./api";
import DashboardTab from "./components/DashboardTab";
import StatisticalAnalysisTab from "./components/StatisticalAnalysisTab";
import MapTab from "./components/MapTab";
import ModelsTab from "./components/ModelsTab";
import PredictionTab from "./components/PredictionTab";

const TABS = [
  { id: "dashboard", label: "Genel Bakış", icon: LayoutDashboard },
  { id: "analysis", label: "İstatistiksel Analiz ve Risk Faktörleri", icon: BarChart3 },
  { id: "map", label: "Kaza Haritası", icon: MapIcon },
  { id: "models", label: "Model Karşılaştırma ve Özellik Seçimi", icon: Cpu },
  { id: "predict", label: "Kaza Şiddeti Tahmini", icon: SlidersHorizontal },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [overviewData, setOverviewData] = useState(null);
  const [analysisData, setAnalysisData] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;
    async function loadInitial() {
      setLoading(true);
      setError("");
      try {
        const [ov, an, md] = await Promise.all([
          api.getOverview(),
          api.getAnalysis(),
          api.getModels(),
        ]);
        if (!mounted) return;
        setOverviewData(ov);
        setAnalysisData(an);
        setModelsData(md);
      } catch (err) {
        if (!mounted) return;
        setError(
          err.message ||
            "Backend API bağlantısı kurulamadı. FastAPI sunucusunun çalıştığından emin olun."
        );
      } finally {
        if (mounted) setLoading(false);
      }
    }
    loadInitial();
    return () => {
      mounted = false;
    };
  }, []);

  const filterOptions = overviewData?.filter_options || analysisData?.filter_options;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Header */}
      <header className="bg-slate-900 text-white border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-col md:flex-row md:items-center md:justify-between gap-2">
          <div>
            <h1 className="text-lg sm:text-xl font-bold tracking-tight">
              Trafik Kazası Şiddetinin Sınıflandırılması ve Risk Faktörleri Analizi
            </h1>
            <p className="text-xs text-slate-300 mt-0.5">
              UK STATS19 Veri Seti (2005–2017) • Çok Sınıflı Denetimli Sınıflandırma (Slight / Serious / Fatal)
            </p>
          </div>
          <div className="text-[11px] bg-slate-800 border border-slate-700 text-slate-200 px-3 py-1.5 rounded-lg self-start md:self-auto">
            Kapsam: Gerçekleşmiş kaza şiddeti tahmini (nedensellik içermez)
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <nav className="flex overflow-x-auto gap-1 pb-0">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 px-4 py-2.5 text-xs sm:text-sm font-medium whitespace-nowrap border-b-2 transition ${
                    isActive
                      ? "border-sky-400 text-white bg-slate-800/60 rounded-t-lg"
                      : "border-transparent text-slate-300 hover:text-white hover:bg-slate-800/30 rounded-t-lg"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-24 text-slate-500 gap-3">
            <Loader2 className="w-8 h-8 animate-spin text-sky-600" />
            <span className="text-sm">Veriler ve model sonuçları yükleniyor...</span>
          </div>
        ) : error ? (
          <div className="bg-red-50 border border-red-200 rounded-xl p-5 flex items-start gap-3 text-red-900">
            <AlertTriangle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
            <div className="text-sm space-y-1">
              <div className="font-semibold">API Bağlantı Hatası</div>
              <div>{error}</div>
            </div>
          </div>
        ) : (
          <>
            {activeTab === "dashboard" && <DashboardTab data={overviewData} />}
            {activeTab === "analysis" && <StatisticalAnalysisTab data={analysisData} />}
            {activeTab === "map" && <MapTab filterOptions={filterOptions} />}
            {activeTab === "models" && <ModelsTab data={modelsData} />}
            {activeTab === "predict" && (
              <PredictionTab
                filterOptions={filterOptions}
                bestModelKey={modelsData?.metrics?.best_model_by_macro_f1}
                valYear={modelsData?.metrics?.split_info?.val_year}
                vehicleDefaults={modelsData?.metrics?.split_info?.vehicle_defaults}
              />
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-3 text-center text-xs text-slate-500">
        İstatistik ve Bilgisayar Bilimleri • Seminer 2 Projesi • Tüm metrikler ve analizler gerçek UK STATS19 verisinden hesaplanmıştır.
      </footer>
    </div>
  );
}
