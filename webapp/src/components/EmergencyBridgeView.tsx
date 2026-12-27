import React, { useState } from 'react';
import { Volume2, Maximize2, ShieldAlert, Building2, Stethoscope, Pill, Send } from 'lucide-react';
import { PUBLIC_SCENARIOS, type PublicScenario } from '../data/tidSchema';
import { playUrgentTone, speakTurkish } from '../engine/speechEngine';

interface EmergencyBridgeViewProps {
  onOpenFullscreenCard: (text: string, urgent: boolean, subtitle?: string) => void;
}

const SCENARIO_ICONS: Record<PublicScenario['id'], React.ReactNode> = {
  acil112: <Stethoscope className="w-4 h-4" />,
  polis: <ShieldAlert className="w-4 h-4" />,
  kamu: <Building2 className="w-4 h-4" />,
  eczane: <Pill className="w-4 h-4" />,
};

export const EmergencyBridgeView: React.FC<EmergencyBridgeViewProps> = ({
  onOpenFullscreenCard,
}) => {
  const [selectedId, setSelectedId] = useState<PublicScenario['id']>('acil112');
  const [officerText, setOfficerText] = useState('');

  const scenario = PUBLIC_SCENARIOS.find((s) => s.id === selectedId) ?? PUBLIC_SCENARIOS[0];
  const isEmergencyContext = scenario.id === 'acil112' || scenario.id === 'polis';

  const handleDeafPhrase = (phrase: string) => {
    if (isEmergencyContext) playUrgentTone();
    speakTurkish(phrase, { urgent: isEmergencyContext });
    onOpenFullscreenCard(phrase, isEmergencyContext, `${scenario.title} · İşitme Engelli Birey Mesajı`);
  };

  const handleOfficerSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!officerText.trim()) return;
    onOpenFullscreenCard(officerText.trim(), false, `${scenario.title} · Görevli Yanıtı`);
    setOfficerText('');
  };

  return (
    <div className="space-y-5">
      {/* Scenario Selector Tabs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {PUBLIC_SCENARIOS.map((sc) => {
          const active = sc.id === selectedId;
          const urgent = sc.id === 'acil112' || sc.id === 'polis';
          return (
            <button
              key={sc.id}
              type="button"
              onClick={() => setSelectedId(sc.id)}
              className={`flex items-center gap-2.5 p-3.5 rounded-xl border text-left transition-all cursor-pointer ${
                active
                  ? urgent
                    ? 'bg-red-700 text-white border-red-800 shadow-sm'
                    : 'bg-teal-800 text-white border-teal-900 shadow-sm'
                  : 'bg-white text-slate-800 border-slate-200 hover:border-slate-300'
              }`}
            >
              <span
                className={`p-2 rounded-lg ${
                  active ? 'bg-white/15 text-white' : 'bg-slate-100 text-slate-700'
                }`}
              >
                {SCENARIO_ICONS[sc.id]}
              </span>
              <div className="min-w-0">
                <div className="text-xs font-bold truncate">{sc.title}</div>
                <div className={`text-[11px] truncate ${active ? 'text-white/80' : 'text-slate-500'}`}>
                  {sc.badge}
                </div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Two-way Communication Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Column 1: Deaf Individual -> Officer (Quick Backup + TTS) */}
        <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-1">
            <h2 className="text-base font-bold text-slate-900">
              1. İşitme Engelli Birey → Görevli
            </h2>
            <span
              className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                isEmergencyContext ? 'bg-red-100 text-red-800' : 'bg-teal-100 text-teal-900'
              }`}
            >
              Tek Dokunuş Sesli + Büyük Ekran
            </span>
          </div>
          <p className="text-xs text-slate-500 mb-4">
            Karanlık ortamda veya acil panik anında kameraya gerek kalmadan tek dokunuşla çevrimdışı
            sesli bildirim ve büyük ekran kartı açar.
          </p>

          <div className="space-y-2.5">
            {scenario.deafQuickPhrases.map((phrase) => (
              <button
                key={phrase}
                type="button"
                onClick={() => handleDeafPhrase(phrase)}
                className={`w-full text-left p-4 rounded-xl border transition-colors flex items-center justify-between gap-3 cursor-pointer ${
                  isEmergencyContext
                    ? 'bg-red-50/70 border-red-200 hover:bg-red-100 text-red-950'
                    : 'bg-slate-50 border-slate-200 hover:bg-teal-50 hover:border-teal-300 text-slate-900'
                }`}
              >
                <span className="text-sm font-semibold leading-snug">{phrase}</span>
                <span className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-xs font-semibold">
                  <Volume2 className="w-3.5 h-3.5" />
                  Seslendir
                </span>
              </button>
            ))}
          </div>
        </section>

        {/* Column 2: Hearing Officer -> Deaf Individual (Visual Response Cards) */}
        <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-1">
              <h2 className="text-base font-bold text-slate-900">
                2. Görevli / Sağlık Personeli → Birey
              </h2>
              <span className="px-2 py-0.5 rounded text-[11px] font-bold bg-slate-100 text-slate-700">
                Yüksek Kontrast Okuma Kartı
              </span>
            </div>
            <p className="text-xs text-slate-500 mb-4">
              Görevlinin hazır yanıtlardan birine dokunması veya kısa mesaj yazmasıyla mesaj tam ekran,
              yüksek kontrastlı olarak işitme engelli bireye gösterilir.
            </p>

            <div className="space-y-2.5 mb-5">
              {scenario.officerReplies.map((reply) => (
                <button
                  key={reply.label}
                  type="button"
                  onClick={() =>
                    onOpenFullscreenCard(reply.label, false, `${scenario.title} · ${reply.detail}`)
                  }
                  className="w-full text-left p-3.5 rounded-xl bg-slate-50 hover:bg-slate-100 border border-slate-200 flex items-center justify-between gap-3 transition-colors cursor-pointer"
                >
                  <div>
                    <div className="text-sm font-semibold text-slate-900">{reply.label}</div>
                    <div className="text-xs text-slate-500 mt-0.5">{reply.detail}</div>
                  </div>
                  <Maximize2 className="w-4 h-4 text-slate-500 shrink-0" />
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={handleOfficerSubmit} className="pt-3 border-t border-slate-200">
            <label htmlFor="officer-custom-msg" className="block text-xs font-semibold text-slate-700 mb-1.5">
              Görevli Özel Mesajı (Tam Ekran Göster)
            </label>
            <div className="flex gap-2">
              <input
                id="officer-custom-msg"
                type="text"
                value={officerText}
                onChange={(e) => setOfficerText(e.target.value)}
                placeholder="Örn: 3 numaralı gişeye geçebilirsiniz..."
                className="flex-1 rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm bg-white text-slate-900"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                Göster
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
};
