import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CircleDot, Download, Trash2, CheckCircle2, Database } from 'lucide-react';
import { FEATURE_DIM, SEQUENCE_LENGTH, TID_CLASSES } from '../data/tidSchema';
import { OfflineMediaPipeRunner } from '../engine/mediapipeRunner';
import { resampleFrames, type CustomSample } from '../engine/dtwMatcher';

interface DatasetStudioViewProps {
  samples: CustomSample[];
  onAddSample: (sample: CustomSample) => void;
  onDeleteSample: (id: string) => void;
  onClearAll: () => void;
}

export const DatasetStudioView: React.FC<DatasetStudioViewProps> = ({
  samples,
  onAddSample,
  onDeleteSample,
  onClearAll,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mpRef = useRef<OfflineMediaPipeRunner | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const recordingFramesRef = useRef<Float32Array[]>([]);
  const isRecordingRef = useRef<boolean>(false);

  const [selectedClassId, setSelectedClassId] = useState<number>(0);
  const [signerTag, setSignerTag] = useState<string>('katilimci_01');
  const [cameraActive, setCameraActive] = useState(false);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const selectedClass = TID_CLASSES[selectedClassId] ?? TID_CLASSES[0];

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraActive(false);
  }, []);

  const startCamera = async () => {
    setStatusMsg(null);
    try {
      if (!mpRef.current) {
        const runner = new OfflineMediaPipeRunner();
        const ok = await runner.init();
        if (!ok) {
          setStatusMsg(runner.initError ?? 'MediaPipe başlatılamadı.');
          return;
        }
        mpRef.current = runner;
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch {
      setStatusMsg('Kamera açılamadı. Tarayıcı kamera iznini kontrol edin.');
    }
  };

  useEffect(() => {
    if (!cameraActive) return;
    let mounted = true;
    const loop = () => {
      if (!mounted) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const mp = mpRef.current;
      if (video && mp && mp.ready && video.readyState >= 2) {
        const extracted = mp.processVideoFrame(video, performance.now(), canvas, true);
        if (extracted && isRecordingRef.current) {
          recordingFramesRef.current.push(extracted.features);
          setCapturedCount(recordingFramesRef.current.length);
          if (recordingFramesRef.current.length >= SEQUENCE_LENGTH) {
            isRecordingRef.current = false;
            setIsRecording(false);
            const resampled = resampleFrames(recordingFramesRef.current, SEQUENCE_LENGTH);
            const cls = TID_CLASSES[selectedClassId] ?? TID_CLASSES[0];
            onAddSample({
              id: `${cls.gloss}_${Date.now()}`,
              classId: cls.id,
              gloss: cls.gloss,
              recordedAt: new Date().toISOString(),
              signerTag: signerTag.trim() || 'katilimci_01',
              frames: resampled,
            });
            setStatusMsg(`"${cls.tr}" (${SEQUENCE_LENGTH} kare × ${FEATURE_DIM} öznitelik) kaydedildi ve Kişisel DTW motoruna eklendi.`);
          }
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
    return () => {
      mounted = false;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [cameraActive, onAddSample, selectedClassId, signerTag]);

  useEffect(() => {
    return () => {
      stopCamera();
      mpRef.current?.close();
    };
  }, [stopCamera]);

  const triggerRecording = () => {
    if (!cameraActive || isRecording || countdown !== null) return;
    setStatusMsg(null);
    setCountdown(3);
    let step = 3;
    const timer = window.setInterval(() => {
      step -= 1;
      if (step <= 0) {
        window.clearInterval(timer);
        setCountdown(null);
        recordingFramesRef.current = [];
        setCapturedCount(0);
        isRecordingRef.current = true;
        setIsRecording(true);
      } else {
        setCountdown(step);
      }
    }, 650);
  };

  const exportForColab = () => {
    const payload = {
      schema_version: '1.0.0',
      sequence_length: SEQUENCE_LENGTH,
      feature_dim: FEATURE_DIM,
      exported_at: new Date().toISOString(),
      sample_count: samples.length,
      samples,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tid_custom_dataset_${samples.length}_samples.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const countByClass = samples.reduce<Record<number, number>>((acc, s) => {
    acc[s.classId] = (acc[s.classId] ?? 0) + 1;
    return acc;
  }, {});

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <section className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 overflow-hidden shadow-sm">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              TÜBİTAK 2204-A Veri Toplama & Kişiselleştirme Stüdyosu
            </h2>
            <p className="text-xs text-slate-500">
              Yalnızca 158 boyutlu anonim iskelet + mimik koordinatlarını kaydeder (video/yüz görüntüsü
              saklanmaz — KVKK uyumlu).
            </p>
          </div>
          {!cameraActive ? (
            <button
              type="button"
              onClick={startCamera}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold cursor-pointer"
            >
              <Camera className="w-4 h-4" />
              Stüdyo Kamerasını Aç
            </button>
          ) : (
            <button
              type="button"
              onClick={stopCamera}
              className="px-3.5 py-2 rounded-xl bg-slate-200 hover:bg-slate-300 text-slate-800 text-xs font-semibold cursor-pointer"
            >
              Kapat
            </button>
          )}
        </div>

        <div className="relative aspect-[4/3] bg-slate-950 flex items-center justify-center">
          <video
            ref={videoRef}
            playsInline
            muted
            className={`w-full h-full object-cover -scale-x-100 ${cameraActive ? 'opacity-100' : 'opacity-0'}`}
          />
          <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-cover pointer-events-none" />

          {!cameraActive && (
            <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-300 p-6 text-center">
              <Database className="w-10 h-10 text-teal-400 mb-3" />
              <p className="text-sm font-medium max-w-sm">
                Gönüllü katılımcılardan gerçek TİD işaretleri toplayıp doğrudan Google Colab eğitim
                notebookuna aktarabilir veya anlık DTW ile canlı test edebilirsiniz.
              </p>
            </div>
          )}

          {countdown !== null && (
            <div className="absolute inset-0 bg-slate-950/65 flex items-center justify-center">
              <span className="text-7xl font-black text-amber-400 tabular-nums">{countdown}</span>
            </div>
          )}

          {isRecording && (
            <div className="absolute top-3 left-3 right-3 bg-red-600/95 text-white px-4 py-2.5 rounded-xl flex items-center justify-between text-xs font-bold">
              <span className="flex items-center gap-2">
                <CircleDot className="w-4 h-4 animate-ping" />
                KAYIT ALINIYOR: {selectedClass.tr} ({selectedClass.gloss})
              </span>
              <span className="tabular-nums">
                {capturedCount} / {SEQUENCE_LENGTH} kare
              </span>
            </div>
          )}
        </div>

        <div className="p-4 bg-slate-50 border-t border-slate-200 space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="class-select" className="block text-xs font-semibold text-slate-700 mb-1">
                Kaydedilecek TİD İşareti (AUTSL Uyumlu)
              </label>
              <select
                id="class-select"
                value={selectedClassId}
                onChange={(e) => setSelectedClassId(Number(e.target.value))}
                className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                {TID_CLASSES.map((c) => (
                  <option key={c.id} value={c.id}>
                    [{c.category.toUpperCase()}] {c.tr} ({c.gloss}) — {countByClass[c.id] ?? 0} kayıt
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="signer-tag" className="block text-xs font-semibold text-slate-700 mb-1">
                Anonim Katılımcı Kodu (Signer-Independent Split için)
              </label>
              <input
                id="signer-tag"
                type="text"
                value={signerTag}
                onChange={(e) => setSignerTag(e.target.value)}
                className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              />
            </div>
          </div>

          <div className="p-3 rounded-xl bg-white border border-slate-200 text-xs text-slate-700">
            <strong className="text-slate-900">İşaret & Mimik İpucu:</strong> {selectedClass.tip} (AUTSL ID #{selectedClass.autslId})
          </div>

          <button
            type="button"
            disabled={!cameraActive || isRecording || countdown !== null}
            onClick={triggerRecording}
            className="w-full py-3 rounded-xl bg-red-600 hover:bg-red-700 disabled:bg-slate-300 text-white font-bold text-sm flex items-center justify-center gap-2 cursor-pointer"
          >
            <CircleDot className="w-4 h-4" />
            {isRecording ? 'İşaret Kaydediliyor...' : `30 Kare İşaret Kaydet (${selectedClass.tr})`}
          </button>

          {statusMsg && (
            <div className="flex items-center gap-2 text-xs font-medium text-teal-900 bg-teal-50 border border-teal-200 rounded-xl px-3 py-2.5">
              <CheckCircle2 className="w-4 h-4 text-teal-700 shrink-0" />
              <span>{statusMsg}</span>
            </div>
          )}
        </div>
      </section>

      <section className="lg:col-span-5 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Kayıtlı İskelet Örnekleri ({samples.length})
            </h3>
            <p className="text-xs text-slate-500">
              Google Colab eğitim notebookuna tek tıkla JSON olarak aktarabilirsiniz.
            </p>
          </div>
          <button
            type="button"
            disabled={samples.length === 0}
            onClick={exportForColab}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:bg-slate-200 disabled:text-slate-400 text-white text-xs font-semibold cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Colab JSON İndir
          </button>
        </div>

        <div className="flex-1 max-h-[420px] overflow-y-auto space-y-2 pr-1">
          {samples.length === 0 ? (
            <div className="text-center py-10 px-4 rounded-xl bg-slate-50 border border-dashed border-slate-300 text-xs text-slate-500">
              Henüz kişisel işaret kaydı yok. Jüri sunumunda canlı özelleştirme göstermek için 2-3
              işaret kaydedip <strong>Canlı Çeviri</strong> sekmesinde Hibrit/DTW modunda hemen
              deneyebilirsiniz.
            </div>
          ) : (
            samples.map((s) => {
              const cls = TID_CLASSES[s.classId];
              return (
                <div
                  key={s.id}
                  className="flex items-center justify-between gap-2 p-3 rounded-xl bg-slate-50 border border-slate-200"
                >
                  <div>
                    <div className="text-xs font-bold text-slate-900">
                      {cls ? cls.tr : s.gloss} <span className="font-mono text-slate-500">({s.gloss})</span>
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Katılımcı: {s.signerTag} · {s.frames.length}×{FEATURE_DIM} tensör
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onDeleteSample(s.id)}
                    aria-label="Kaydı sil"
                    className="p-1.5 rounded-lg text-slate-500 hover:text-red-700 hover:bg-red-50 cursor-pointer"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              );
            })
          )}
        </div>

        {samples.length > 0 && (
          <button
            type="button"
            onClick={onClearAll}
            className="mt-4 w-full py-2 rounded-xl border border-red-200 text-red-700 hover:bg-red-50 text-xs font-semibold cursor-pointer"
          >
            Tüm Yerel Kayıtları Temizle
          </button>
        )}
      </section>
    </div>
  );
};
