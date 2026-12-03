import React, { useEffect, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup } from "react-leaflet";
import { Loader2, MapPin, Filter } from "lucide-react";
import { api } from "../api";
import {
  SEVERITY_COLORS,
  SEVERITY_TR,
  formatNumber,
  translateValue,
} from "../labels";

export default function MapTab({ filterOptions }) {
  const [severity, setSeverity] = useState("ALL");
  const [weather, setWeather] = useState("ALL");
  const [speedLimit, setSpeedLimit] = useState("ALL");
  const [year, setYear] = useState("2017");
  const [limit, setLimit] = useState(1000);

  const [mapData, setMapData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fetchPoints = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getMapPoints({
        severity,
        weather,
        speed_limit: speedLimit === "ALL" ? undefined : speedLimit,
        year: year === "ALL" ? undefined : year,
        limit,
      });
      setMapData(res);
    } catch (err) {
      setError(err.message || "Harita verisi yüklenemedi.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchPoints();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [severity, weather, speedLimit, year, limit]);

  const weatherOpts = filterOptions?.weather_conditions || [];
  const speedOpts = filterOptions?.speed_limits || [];
  const yearOpts = [...(filterOptions?.years || [])].reverse();

  return (
    <div className="space-y-4">
      {/* Filter Bar */}
      <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-800">
            <Filter className="w-4 h-4 text-sky-600" />
            <span>Kaza Haritası Filtreleri (SQLite Sorgusu)</span>
          </div>
          {mapData && (
            <div className="text-xs text-slate-600 bg-slate-100 px-3 py-1 rounded-full">
              Eşleşen toplam kayıt:{" "}
              <strong>{formatNumber(mapData.total_matching)}</strong> | Haritada
              gösterilen:{" "}
              <strong>{formatNumber(mapData.returned_count)}</strong>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Şiddet Sınıfı
            </label>
            <select
              value={severity}
              onChange={(e) => setSeverity(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs bg-white"
            >
              <option value="ALL">Tümü</option>
              <option value="Slight">Hafif (Slight)</option>
              <option value="Serious">Ciddi (Serious)</option>
              <option value="Fatal">Ölümlü (Fatal)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Hava Durumu
            </label>
            <select
              value={weather}
              onChange={(e) => setWeather(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs bg-white"
            >
              <option value="ALL">Tümü</option>
              {weatherOpts.map((w) => (
                <option key={w} value={w}>
                  {translateValue(w)}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Hız Limiti
            </label>
            <select
              value={speedLimit}
              onChange={(e) => setSpeedLimit(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs bg-white"
            >
              <option value="ALL">Tümü</option>
              {speedOpts.map((s) => (
                <option key={s} value={s}>
                  {s} mph
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Yıl
            </label>
            <select
              value={year}
              onChange={(e) => setYear(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs bg-white"
            >
              <option value="ALL">Tüm Yıllar (En Güncel)</option>
              {yearOpts.map((y) => (
                <option key={y} value={y}>
                  {y}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Nokta Limiti
            </label>
            <select
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs bg-white"
            >
              <option value={500}>500 nokta</option>
              <option value={1000}>1.000 nokta</option>
              <option value={2000}>2.000 nokta</option>
            </select>
          </div>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 pt-1">
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-sky-600 inline-block" />
            Hafif (Slight)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-amber-600 inline-block" />
            Ciddi (Serious)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-red-600 inline-block" />
            Ölümlü (Fatal)
          </span>
          <span className="text-slate-400">
            • Performans için sonuçlar backend tarafından limitli olarak çekilir.
          </span>
        </div>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl p-3 text-sm">
          {error}
        </div>
      )}

      {/* Map Container */}
      <div className="relative bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm h-[540px]">
        {loading && (
          <div className="absolute top-3 right-3 z-[1000] bg-white/95 border border-slate-200 rounded-lg px-3 py-1.5 text-xs font-medium text-slate-700 flex items-center gap-2 shadow">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-600" />
            Yükleniyor...
          </div>
        )}
        <MapContainer
          center={[53.4, -1.8]}
          zoom={6}
          preferCanvas={true}
          scrollWheelZoom={true}
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          {(mapData?.points || []).map((pt) => {
            const color = SEVERITY_COLORS[pt.severity] || "#0284c7";
            const radius = pt.severity === "Fatal" ? 6 : pt.severity === "Serious" ? 4.5 : 3.5;
            return (
              <CircleMarker
                key={pt.id}
                center={[pt.lat, pt.lng]}
                radius={radius}
                pathOptions={{
                  color,
                  fillColor: color,
                  fillOpacity: pt.severity === "Fatal" ? 0.85 : 0.65,
                  weight: 1,
                }}
              >
                <Popup>
                  <div className="text-xs space-y-1 min-w-[190px]">
                    <div className="font-bold text-slate-900 flex items-center gap-1">
                      <MapPin className="w-3.5 h-3.5" style={{ color }} />
                      {SEVERITY_TR[pt.severity] || pt.severity}
                    </div>
                    <div><strong>Kayıt ID:</strong> {pt.id}</div>
                    <div><strong>Yıl / Saat:</strong> {pt.year} • {String(pt.hour).padStart(2, "0")}:00</div>
                    <div><strong>Hız Limiti:</strong> {pt.speed_limit} mph</div>
                    <div><strong>Hava:</strong> {translateValue(pt.weather)}</div>
                    <div><strong>Yüzey:</strong> {translateValue(pt.road_surface)}</div>
                    <div><strong>Yol / Alan:</strong> {translateValue(pt.road_type)} ({translateValue(pt.urban_rural)})</div>
                    <div><strong>Araç Sayısı:</strong> {pt.vehicles}</div>
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}
        </MapContainer>
      </div>
    </div>
  );
}
