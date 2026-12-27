import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Maximize2,
  RefreshCw,
  Trash2,
  Volume2,
  Activity,
  Sparkles,
  Plus,
  AlertTriangle,
} from 'lucide-react';
import { SEQUENCE_LENGTH, TID_CLASSES, type TidClassItem } from '../data/tidSchema';
import type { ExtractedFrame, NmmMood, NmmTelemetry } from '../engine/featureExtractor';
import { OfflineMediaPipeRunner } from '../engine/mediapipeRunner';
import { OfflineTidEngine, type OnnxPrediction } from '../engine/offlineInference';
import { predictWithDtw, type CustomSample } from '../engine/dtwMatcher';
import { translateGlossSequence } from '../engine/tidGrammar';
import { playUrgentTone, speakTurkish } from '../engine/speechEngine';

interface TranslatorViewProps {
  onnxEngine: OfflineTidEngine;
  onnxReady: boolean;
  customSamples: CustomSample[];
  onOpenFullscreenCard: (text: string, urgent: boolean, subtitle?: string) => void;
}

type EngineMode = 'hybrid' | 'onnx' | 'dtw';

const DEFAULT_NMM: NmmTelemetry = {
  browRaise: 0,
  browFurrow: 0,
  mouthOpen: 0,
  mouthStretch: 0,
  eyeSquint: 0,
  headPitch: 0,
  headYaw: 0,
  headRoll: 0,
  mood: 'neutral',
  moodLabel: 'Nötr Mimik',
};

export const TranslatorView: React.FC<TranslatorViewProps> = ({
  onnxEngine,
  onnxReady,
  customSamples,
  onOpenFullscreenCard,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mpRef = useRef<OfflineMediaPipeRunner | null>(null);
  const rafRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const bufferRef = useRef<Float32Array[]>([]);
  const lastInferTsRef = useRef<number>(0);
  const lastFpsTsRef = useRef<number>(performance.now());
  const frameCountRef = useRef<number>(0);
  const lastCommittedRef = useRef<{ gloss: string; ts: number }>({ gloss: '', ts: 0 });

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [mpStatus, setMpStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('user');
  const [engineMode, setEngineMode] = useState<EngineMode>('hybrid');
  const [autoSpeak, setAutoSpeak] = useState(true);

  const [fps, setFps] = useState(0);
  const [latencyMs, setLatencyMs] = useState(0);
  const [hasHands, setHasHands] = useState(false);
  const [hasFace, setHasFace] = useState(false);
  const [bufferFill, setBufferFill] = useState(0);
  const [nmm, setNmm] = useState<NmmTelemetry>(DEFAULT_NMM);
  const [top3, setTop3] = useState<OnnxPrediction[]>([]);
  const [glossQueue, setGlossQueue] = useState<string[]>([]);
  const [overrideNmm, setOverrideNmm] = useState<NmmMood | null>(null);

  const activeMood: NmmMood = overrideNmm ?? nmm.mood;
  const translated = translateGlossSequence(glossQueue, activeMood);

  const commitGloss = useCallback(
    (gloss: string, urgentHint = false) => {
      const now = Date.now();
      if (lastCommittedRef.current.gloss === gloss && now - lastCommittedRef.current.ts < 1800) {
        return;
      }
      lastCommittedRef.current = { gloss, ts: now };
      setGlossQueue((prev) => {
        const next = [...prev.slice(-5), gloss];
        if (autoSpeak) {
          const t = translateGlossSequence(next, overrideNmm ?? nmm.mood);
          if (t.isUrgent || urgentHint) playUrgentTone();
          speakTurkish(t.sentence, { urgent: t.isUrgent });
        }
        return next;
      });
    },
    [autoSpeak, nmm.mood, overrideNmm]
  );

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setHasHands(false);
    setHasFace(false);
    setBufferFill(0);
    bufferRef.current = [];
  }, []);

  const startCamera = useCallback(
    async (mode: 'user' | 'environment' = facingMode) => {
      setCameraError(null);
      try {
        if (!mpRef.current) {
          setMpStatus('loading');
          const runner = new OfflineMediaPipeRunner();
          const ok = await runner.init();
          if (!ok) {
            setMpStatus('error');
            setCameraError(runner.initError ?? 'MediaPipe modeli başlatılamadı.');
            return;
          }
          mpRef.current = runner;
          setMpStatus('ready');
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: mode,
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 24, max: 30 },
          },
          audio: false,
        });

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        bufferRef.current = [];
        setCameraActive(true);
      } catch (err) {
        setCameraError(
          err instanceof Error
            ? `Kamera erişimi alınamadı: ${err.message}`
            : 'Kamera izni verilmedi veya cihazda kamera bulunamadı.'
        );
      }
    },
    [facingMode]
  );

  useEffect(() => {
    if (!cameraActive) return;
    let active = true;

    const loop = async () => {
      if (!active) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const mp = mpRef.current;

      if (video && mp && mp.ready && video.readyState >= 2) {
        const now = performance.now();
        const extracted: ExtractedFrame | null = mp.processVideoFrame(
          video,
          now,
          canvas,
          facingMode === 'user'
        );

        if (extracted) {
          setHasHands(extracted.hasHands);
          setHasFace(extracted.hasFace);
          setNmm(extracted.nmm);

          if (extracted.hasHands) {
            bufferRef.current.push(extracted.features);
            if (bufferRef.current.length > SEQUENCE_LENGTH) {
              bufferRef.current.shift();
            }
            setBufferFill(bufferRef.current.length);
          }

          // Run offline sequence inference every 220ms once buffer has enough frames
          if (bufferRef.current.length >= SEQUENCE_LENGTH && now - lastInferTsRef.current > 220) {
            lastInferTsRef.current = now;

            let preds: OnnxPrediction[] = [];
            let inferMs = 0;

            const useDtw =
              (engineMode === 'dtw' || (engineMode === 'hybrid' && customSamples.length > 0)) &&
              customSamples.length > 0;

            if (useDtw && engineMode === 'dtw') {
              const t0 = performance.now();
              const dtwRes = predictWithDtw(bufferRef.current, customSamples);
              inferMs = performance.now() - t0;
              preds = dtwRes.map((r) => ({ classId: r.classId, confidence: r.confidence }));
            } else if (onnxReady) {
              const res = await onnxEngine.predict(bufferRef.current);
              preds = res.top3;
              inferMs = res.latencyMs;

              if (engineMode === 'hybrid' && customSamples.length > 0) {
                const dtwRes = predictWithDtw(bufferRef.current, customSamples);
                if (dtwRes.length > 0 && dtwRes[0].distance < 0.36) {
                  preds = dtwRes.map((r) => ({ classId: r.classId, confidence: r.confidence }));
                }
              }
            }

            if (preds.length > 0) {
              setTop3(preds);
              setLatencyMs(inferMs);
              const best = preds[0];
              if (best.confidence >= 0.72) {
                const cls = TID_CLASSES[best.classId];
                if (cls) commitGloss(cls.gloss, cls.category === 'acil');
              }
            }
          }
        }

        frameCountRef.current += 1;
        if (now - lastFpsTsRef.current >= 1000) {
          setFps(frameCountRef.current);
          frameCountRef.current = 0;
          lastFpsTsRef.current = now;
        }
      }

      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => {
      active = false;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [cameraActive, commitGloss, customSamples, engineMode, facingMode, onnxEngine, onnxReady]);

  useEffect(() => {
    return () => {
      stopCamera();
      mpRef.current?.close();
    };
  }, [stopCamera]);

  const toggleFacing = async () => {
    const next = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(next);
    if (cameraActive) {
      stopCamera();
      await startCamera(next);
    }
  };

  const quickDemoSigns: TidClassItem[] = [
    TID_CLASSES[0],  // YARDIM
    TID_CLASSES[7],  // KAZA
    TID_CLASSES[4],  // HASTA
    TID_CLASSES[2],  // DOKTOR
    TID_CLASSES[3],  // HASTANE
    TID_CLASSES[24], // NEREDE
    TID_CLASSES[12], // KIMLIK
    TID_CLASSES[29], // YOK
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* LEFT / TOP: Camera & Live MediaPipe Skeleton + NMM Overlay */}
      <section className="lg:col-span-7 bg-slate-950 text-white rounded-2xl overflow-hidden border border-slate-800 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 bg-slate-900 border-b border-slate-800">
          <div className="flex items-center gap-2 text-xs font-medium">
            <span
              className={`inline-block w-2.5 h-2.5 rounded-full ${
                cameraActive ? 'bg-emerald-400 animate-pulse' : 'bg-slate-500'
              }`}
            />
            <span>{cameraActive ? 'Canlı Çevrimdışı Analiz' : 'Kamera Hazır'}</span>
            {cameraActive && (
              <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200 tabular-nums">
                {fps} FPS · {latencyMs.toFixed(1)} ms
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <select
              aria-label="Çıkarım Motoru Seçimi"
              value={engineMode}
              onChange={(e) => setEngineMode(e.target.value as EngineMode)}
              className="text-xs bg-slate-800 text-slate-100 border border-slate-700 rounded-lg px-2.5 py-1.5"
            >
              <option value="hybrid">Hibrit (ONNX + Kişisel DTW)</option>
              <option value="onnx">Sadece ONNX Model</option>
              <option value="dtw">Sadece Kişisel DTW ({customSamples.length} kayıt)</option>
            </select>

            <button
              type="button"
              onClick={toggleFacing}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors"
              title="Ön / Arka Kamera Değiştir"
              aria-label="Kamera Yönünü Değiştir"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Camera Stage */}
        <div className="relative aspect-[4/3] bg-slate-950 flex items-center justify-center overflow-hidden">
          <video
            ref={videoRef}
            playsInline
            muted
            className={`w-full h-full object-cover ${facingMode === 'user' ? '-scale-x-100' : ''} ${
              cameraActive ? 'opacity-100' : 'opacity-0'
            }`}
          />
          <canvas
            ref={canvasRef}
            className="absolute inset-0 w-full h-full object-cover pointer-events-none"
          />

          {!cameraActive && (
            <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-6 bg-slate-950/90">
              <div className="w-16 h-16 rounded-2xl bg-slate-900 border border-slate-700 flex items-center justify-center mb-4">
                <Camera className="w-8 h-8 text-teal-400" />
              </div>
              <h2 className="text-lg font-semibold text-white mb-1">
                Çevrimdışı TİD Kamerasını Başlatın
              </h2>
              <p className="text-sm text-slate-300 max-w-md mb-5">
                MediaPipe el (2×21 nokta) ve yüz mimik (NMM) analizini cihazınızda yapar. Görüntünüz
                hiçbir sunucuya gönderilmez.
              </p>
              <button
                type="button"
                onClick={() => startCamera()}
                disabled={mpStatus === 'loading'}
                className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-teal-600 hover:bg-teal-500 disabled:opacity-60 text-white font-semibold text-sm transition-colors cursor-pointer"
              >
                <Camera className="w-4 h-4" />
                {mpStatus === 'loading' ? 'Çevrimdışı Modeller Yükleniyor...' : 'Kamerayı Aç ve Çevir'}
              </button>
              {cameraError && (
                <p className="mt-4 text-xs text-red-300 bg-red-950/70 border border-red-800 px-3 py-2 rounded-lg max-w-md">
                  {cameraError}
                </p>
              )}
            </div>
          )}

          {/* Top-left live sensor pills */}
          {cameraActive && (
            <div className="absolute top-3 left-3 flex flex-wrap gap-1.5">
              <span
                className={`px-2.5 py-1 rounded-full text-xs font-semibold backdrop-blur ${
                  hasHands ? 'bg-teal-600/90 text-white' : 'bg-slate-900/80 text-slate-300'
                }`}
              >
                El: {hasHands ? 'Algılandı' : 'Bekleniyor'}
              </span>
              <span
                className={`px-2.5 py-1 rounded-full text-xs font-semibold backdrop-blur ${
                  hasFace ? 'bg-sky-600/90 text-white' : 'bg-slate-900/80 text-slate-300'
                }`}
              >
                Yüz / Mimik: {hasFace ? nmm.moodLabel : 'Yok'}
              </span>
              <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-slate-900/80 text-slate-200 tabular-nums backdrop-blur">
                Pencere: {bufferFill}/{SEQUENCE_LENGTH}
              </span>
            </div>
          )}

          {/* Bottom-right Stop Button */}
          {cameraActive && (
            <button
              type="button"
              onClick={stopCamera}
              className="absolute bottom-3 right-3 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-red-600/95 hover:bg-red-500 text-white text-xs font-semibold shadow cursor-pointer"
            >
              <CameraOff className="w-3.5 h-3.5" />
              Kamerayı Durdur
            </button>
          )}
        </div>

        {/* NMM (Facial Expression) Live Telemetry Strip */}
        <div className="p-4 bg-slate-900 border-t border-slate-800">
          <div className="flex items-center justify-between mb-2.5">
            <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-amber-400" />
              El-Dışı İşaretler (Yüz Mimikleri / NMM Telemetrisi)
            </span>
            <span className="text-xs font-semibold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300">
              {nmm.moodLabel}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {[
              { label: 'Kaş Kalkması (Soru)', value: nmm.browRaise, color: 'bg-amber-400' },
              { label: 'Kaş Çatılması (Acil)', value: nmm.browFurrow, color: 'bg-red-400' },
              { label: 'Ağız Açıklığı', value: nmm.mouthOpen, color: 'bg-sky-400' },
              { label: 'Baş Hareketi', value: Math.min(1, Math.abs(nmm.headPitch) + Math.abs(nmm.headYaw)), color: 'bg-teal-400' },
            ].map((m) => (
              <div key={m.label}>
                <div className="flex justify-between text-slate-300 mb-1">
                  <span className="truncate">{m.label}</span>
                  <span className="tabular-nums font-medium">{Math.round(m.value * 100)}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full ${m.color} transition-all duration-100`}
                    style={{ width: `${Math.round(m.value * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* RIGHT / BOTTOM: Translation Output, Top-3 Predictions & Sentence Builder */}
      <section className="lg:col-span-5 flex flex-col gap-4">
        {/* Main Translated Output Card */}
        <div
          className={`rounded-2xl p-5 border-2 shadow-sm transition-colors ${
            translated.isUrgent
              ? 'bg-red-50 border-red-500'
              : 'bg-white border-slate-200'
          }`}
        >
          <div className="flex items-center justify-between gap-2 mb-3">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
              {translated.isUrgent && <AlertTriangle className="w-4 h-4 text-red-600" />}
              Anlık Türkçe Çeviri
            </span>
            <label className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => setAutoSpeak(e.target.checked)}
                className="rounded border-slate-300 text-teal-700"
              />
              Otomatik Seslendir
            </label>
          </div>

          <div className="min-h-[88px] flex items-center">
            {translated.sentence ? (
              <p
                className={`text-2xl font-bold leading-snug ${
                  translated.isUrgent ? 'text-red-900' : 'text-slate-900'
                }`}
              >
                {translated.sentence}
              </p>
            ) : (
              <p className="text-sm text-slate-500">
                Kameraya işaret yapın veya aşağıdaki hızlı TİD gloss düğmelerini kullanarak çevrimdışı
                TİD→Türkçe cümle motorunu test edin.
              </p>
            )}
          </div>

          {/* Gloss Chain + NMM Modifier */}
          <div className="mt-4 pt-3 border-t border-slate-200/80">
            <div className="flex flex-wrap items-center gap-1.5 mb-3">
              <span className="text-xs text-slate-500 mr-1">Algılanan Gloss:</span>
              {glossQueue.length === 0 ? (
                <span className="text-xs text-slate-400 italic">Henüz işaret yok</span>
              ) : (
                glossQueue.map((g, idx) => (
                  <span
                    key={`${g}-${idx}`}
                    className="px-2 py-0.5 rounded-md bg-slate-900 text-white text-xs font-mono font-semibold"
                  >
                    {g}
                  </span>
                ))
              )}
              {activeMood !== 'neutral' && (
                <span className="px-2 py-0.5 rounded-md bg-amber-100 text-amber-900 border border-amber-300 text-xs font-semibold">
                  + NMM:{activeMood.toUpperCase()}
                </span>
              )}
            </div>

            {/* Action Buttons */}
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                disabled={!translated.sentence}
                onClick={() => speakTurkish(translated.sentence, { urgent: translated.isUrgent })}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl bg-teal-700 hover:bg-teal-800 disabled:bg-slate-200 disabled:text-slate-400 text-white text-xs font-semibold cursor-pointer"
              >
                <Volume2 className="w-4 h-4" />
                Sesli Oku
              </button>
              <button
                type="button"
                disabled={!translated.sentence}
                onClick={() =>
                  onOpenFullscreenCard(
                    translated.sentence,
                    translated.isUrgent,
                    `TİD Gloss: ${glossQueue.join(' + ')}`
                  )
                }
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:bg-slate-200 disabled:text-slate-400 text-white text-xs font-semibold cursor-pointer"
              >
                <Maximize2 className="w-4 h-4" />
                Görevliye Göster
              </button>
              <button
                type="button"
                disabled={glossQueue.length === 0}
                onClick={() => {
                  setGlossQueue([]);
                  setOverrideNmm(null);
                }}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl bg-white hover:bg-slate-100 disabled:opacity-40 text-slate-700 border border-slate-300 text-xs font-semibold cursor-pointer"
              >
                <Trash2 className="w-4 h-4" />
                Temizle
              </button>
            </div>
          </div>
        </div>

        {/* Live Top-3 Confidence Card */}
        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-teal-700" />
              Gerçek Zamanlı Top-3 Model Tahmini
            </h3>
            <span className="text-[11px] font-medium text-slate-500">
              {onnxReady
                ? `${onnxEngine.meta?.model_name ?? 'ONNX'} Hazır`
                : 'Kişisel DTW Modu'}
            </span>
          </div>

          {top3.length === 0 ? (
            <p className="text-xs text-slate-500 py-2">
              Kamera açıldığında ve elleriniz kadraja girdiğinde model olasılık dağılımı burada canlı
              güncellenir.
            </p>
          ) : (
            <div className="space-y-2.5">
              {top3.map((p, idx) => {
                const cls = TID_CLASSES[p.classId];
                const pct = Math.round(p.confidence * 100);
                return (
                  <div key={p.classId}>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-slate-800">
                        {idx + 1}. {cls ? `${cls.tr} (${cls.gloss})` : `Sınıf #${p.classId}`}
                      </span>
                      <span className="tabular-nums font-bold text-teal-800">%{pct}</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all ${
                          idx === 0 ? 'bg-teal-600' : 'bg-slate-400'
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Interactive TİD Grammar & NMM Simulator Strip (works even without webcam) */}
        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600">
              Hızlı Gloss & NMM Test Paneli
            </h3>
            <div className="flex gap-1">
              {(['neutral', 'question', 'urgent', 'negative'] as NmmMood[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setOverrideNmm(overrideNmm === m ? null : m)}
                  className={`px-2 py-0.5 rounded text-[11px] font-semibold cursor-pointer ${
                    activeMood === m
                      ? 'bg-amber-600 text-white'
                      : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  {m === 'neutral' ? 'Nötr' : m === 'question' ? 'Soru?' : m === 'urgent' ? 'Acil!' : 'Olumsuz'}
                </button>
              ))}
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {quickDemoSigns.map((sign) => (
              <button
                key={sign.id}
                type="button"
                onClick={() => commitGloss(sign.gloss, sign.category === 'acil')}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition-colors cursor-pointer ${
                  sign.category === 'acil'
                    ? 'bg-red-50 border-red-200 text-red-900 hover:bg-red-100'
                    : 'bg-slate-50 border-slate-200 text-slate-800 hover:bg-slate-100'
                }`}
              >
                <Plus className="w-3 h-3" />
                {sign.tr}
              </button>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
