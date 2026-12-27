import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  ShieldAlert,
  Database,
  BarChart3,
  WifiOff,
  Wifi,
  Volume2,
  X,
} from 'lucide-react';
import { TranslatorView } from './components/TranslatorView';
import { EmergencyBridgeView } from './components/EmergencyBridgeView';
import { DatasetStudioView } from './components/DatasetStudioView';
import { ScienceDashboardView } from './components/ScienceDashboardView';
import { OfflineTidEngine } from './engine/offlineInference';
import {
  loadCustomSamples,
  saveCustomSamples,
  type CustomSample,
} from './engine/dtwMatcher';
import { speakTurkish } from './engine/speechEngine';

type TabId = 'translate' | 'emergency' | 'studio' | 'science';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('translate');
  const [isOnline, setIsOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const [onnxReady, setOnnxReady] = useState(false);
  const [customSamples, setCustomSamples] = useState<CustomSample[]>(() => loadCustomSamples());
  const [fullscreenCard, setFullscreenCard] = useState<{
    text: string;
    urgent: boolean;
    subtitle?: string;
  } | null>(null);

  const engineRef = useRef<OfflineTidEngine>(new OfflineTidEngine());

  useEffect(() => {
    engineRef.current.init().then((ok) => setOnnxReady(ok));

    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);

    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    }

    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  const handleAddSample = (sample: CustomSample) => {
    setCustomSamples((prev) => {
      const next = [sample, ...prev];
      saveCustomSamples(next);
      return next;
    });
  };

  const handleDeleteSample = (id: string) => {
    setCustomSamples((prev) => {
      const next = prev.filter((s) => s.id !== id);
      saveCustomSamples(next);
      return next;
    });
  };

  const handleClearSamples = () => {
    setCustomSamples([]);
    saveCustomSamples([]);
  };

  const navItems: Array<{ id: TabId; label: string; icon: React.ReactNode }> = [
    { id: 'translate', label: 'Canlı Çeviri', icon: <Camera className="w-4 h-4" /> },
    { id: 'emergency', label: 'Acil & Kamu', icon: <ShieldAlert className="w-4 h-4" /> },
    { id: 'studio', label: 'Veri Stüdyosu', icon: <Database className="w-4 h-4" /> },
    { id: 'science', label: '2204-A Bulgular', icon: <BarChart3 className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F5F1] text-slate-900 pb-20 md:pb-8">
      {/* Top Civic Header */}
      <header className="sticky top-0 z-30 bg-slate-950 text-white border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <img src="/icon.svg" alt="" className="w-9 h-9 rounded-xl shrink-0" />
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-base font-extrabold tracking-tight truncate">TİD-Köprü</h1>
                <span className="hidden sm:inline-block px-2 py-0.5 rounded bg-slate-800 text-teal-300 text-[10px] font-bold tracking-wide">
                  TÜBİTAK 2204-A
                </span>
              </div>
              <p className="text-[11px] text-slate-400 truncate">
                Çevrimdışı Türk İşaret Dili & Yüz Mimik Çeviri Asistanı
              </p>
            </div>
          </div>

          {/* Desktop Navigation */}
          <nav aria-label="Ana Menü" className="hidden md:flex items-center gap-1">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold transition-colors cursor-pointer ${
                  activeTab === item.id
                    ? 'bg-teal-600 text-white'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            ))}
          </nav>

          {/* Offline-Ready Status Pill */}
          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-bold ${
                !isOnline
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'bg-slate-800 text-teal-300 border border-slate-700'
              }`}
              title="Uygulama tüm yapay zeka modellerini cihaz içinde yerel olarak çalıştırır"
            >
              {!isOnline ? <WifiOff className="w-3.5 h-3.5" /> : <Wifi className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">
                {!isOnline ? 'Çevrimdışı Aktif' : 'Çevrimdışı Hazır'}
              </span>
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-5">
        {activeTab === 'translate' && (
          <TranslatorView
            onnxEngine={engineRef.current}
            onnxReady={onnxReady}
            customSamples={customSamples}
            onOpenFullscreenCard={(text, urgent, subtitle) =>
              setFullscreenCard({ text, urgent, subtitle })
            }
          />
        )}
        {activeTab === 'emergency' && (
          <EmergencyBridgeView
            onOpenFullscreenCard={(text, urgent, subtitle) =>
              setFullscreenCard({ text, urgent, subtitle })
            }
          />
        )}
        {activeTab === 'studio' && (
          <DatasetStudioView
            samples={customSamples}
            onAddSample={handleAddSample}
            onDeleteSample={handleDeleteSample}
            onClearAll={handleClearSamples}
          />
        )}
        {activeTab === 'science' && <ScienceDashboardView onnxReady={onnxReady} />}
      </main>

      {/* Mobile Bottom Tab Bar */}
      <nav
        aria-label="Mobil Menü"
        className="md:hidden fixed bottom-0 inset-x-0 z-30 bg-white border-t border-slate-200 px-2 py-1.5 grid grid-cols-4 gap-1 shadow-lg"
      >
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`flex flex-col items-center justify-center gap-1 py-2 rounded-xl text-[11px] font-semibold cursor-pointer ${
                active ? 'bg-teal-50 text-teal-800' : 'text-slate-600'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* High-Contrast Fullscreen Officer/Paramedic Display Modal */}
      {fullscreenCard && (
        <div
          role="dialog"
          aria-modal="true"
          className={`fixed inset-0 z-50 flex flex-col justify-between p-6 sm:p-10 ${
            fullscreenCard.urgent ? 'bg-red-700 text-white' : 'bg-slate-950 text-white'
          }`}
        >
          <div className="flex items-center justify-between gap-4">
            <span className="text-xs sm:text-sm font-bold uppercase tracking-wider opacity-90">
              {fullscreenCard.subtitle ?? 'TİD-Köprü Tam Ekran İletişim Kartı'}
            </span>
            <button
              type="button"
              onClick={() => setFullscreenCard(null)}
              className="p-3 rounded-xl bg-white/15 hover:bg-white/25 text-white cursor-pointer"
              aria-label="Tam ekranı kapat"
            >
              <X className="w-6 h-6" />
            </button>
          </div>

          <div className="my-auto text-center px-2">
            <p className="text-4xl sm:text-6xl font-black leading-tight tracking-tight">
              {fullscreenCard.text}
            </p>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => speakTurkish(fullscreenCard.text, { urgent: fullscreenCard.urgent })}
              className="inline-flex items-center gap-2 px-6 py-3.5 rounded-2xl bg-white text-slate-950 font-bold text-base shadow cursor-pointer"
            >
              <Volume2 className="w-5 h-5" />
              Tekrar Seslendir
            </button>
            <button
              type="button"
              onClick={() => setFullscreenCard(null)}
              className="px-6 py-3.5 rounded-2xl bg-white/15 hover:bg-white/25 text-white font-bold text-base cursor-pointer"
            >
              Kapat
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
