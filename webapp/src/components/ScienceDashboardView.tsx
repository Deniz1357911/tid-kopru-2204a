import React, { useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, Cpu, HardDrive, ShieldCheck, Layers } from 'lucide-react';

interface ModelEntry {
  model_name: string;
  uses_nmm: boolean;
  input_dim_effective: number;
  params: number;
  test_acc: number;
  macro_f1: number;
  top3_acc: number;
  nmm_subset_acc: number;
  neutral_subset_acc: number;
  category_acc: {
    acil: number;
    kamu: number;
    iletisim: number;
  };
  onnx_fp32_test_acc: number;
  onnx_int8_test_acc: number;
  onnx: {
    fp32_size_kb: number;
    int8_size_kb: number;
    latency_fp32_mean_ms: number;
    latency_fp32_p95_ms: number;
    latency_int8_mean_ms: number;
    latency_int8_p95_ms: number;
  };
}

interface ExperimentResults {
  project: string;
  dataset: {
    source: string;
    label_tr: string;
    num_classes: number;
    seq_len: number;
    feature_dim: number;
    total_samples: number;
    train_samples: number;
    val_samples: number;
    test_samples: number;
  };
  hardware: {
    gpu_name: string;
    gpu_vram_gb: number;
    cpu_count: number;
    ram_total_gb: number;
    torch_version: string;
    onnxruntime_version: string;
  };
  winning_model: string;
  ablation_summary: {
    same_arch_bilstm_overall_gain_pp: number;
    same_arch_bilstm_macro_f1_gain_pp: number;
    same_arch_bilstm_nmm_subset_gain_pp: number;
    best_vs_handonly_overall_gain_pp: number;
    best_vs_handonly_macro_f1_gain_pp: number;
    best_vs_handonly_nmm_subset_gain_pp: number;
  };
  models: Record<string, ModelEntry>;
}

export const ScienceDashboardView: React.FC<{ onnxReady: boolean }> = ({ onnxReady }) => {
  const [results, setResults] = useState<ExperimentResults | null>(null);
  const [offlineChecks, setOfflineChecks] = useState<Array<{ label: string; ok: boolean }>>([]);

  useEffect(() => {
    fetch('/models/experiment_results.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setResults(data as ExperimentResults);
      })
      .catch(() => {});

    const urls = [
      { label: 'MediaPipe Hand Landmarker (.task)', url: '/models/hand_landmarker.task' },
      { label: 'MediaPipe Face Landmarker (.task)', url: '/models/face_landmarker.task' },
      { label: 'MediaPipe Vision WASM Yerel Motoru', url: '/wasm/vision_wasm_internal.wasm' },
      { label: 'ONNX Runtime Web WASM Motoru', url: '/ort/ort-wasm-simd-threaded.wasm' },
      { label: 'Eğitilmiş TID-TinyFormer FP32 (.onnx)', url: '/models/tid_model.onnx' },
      { label: 'Nicemlenmiş TID-TinyFormer INT8 (.onnx)', url: '/models/tid_model_int8.onnx' },
    ];

    Promise.all(
      urls.map(async (item) => {
        try {
          const resp = await fetch(item.url, { method: 'HEAD' });
          return { label: item.label, ok: resp.ok };
        } catch {
          return { label: item.label, ok: false };
        }
      })
    ).then(setOfflineChecks);
  }, []);

  const modelRows: ModelEntry[] = results ? Object.values(results.models) : [];
  const winner = results ? results.models[results.winning_model] : null;

  return (
    <div className="space-y-6">
      {/* Executive Scientific Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-500 mb-1">
            <Cpu className="w-4 h-4 text-teal-700" />
            Kazanan Model Mimarisi
          </div>
          <div className="text-lg font-bold text-slate-900">
            {results?.winning_model ?? 'Yükleniyor...'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5 tabular-nums">
            {winner
              ? `%${(winner.test_acc * 100).toFixed(2)} Acc · ${winner.params.toLocaleString('tr-TR')} param · ${winner.onnx.latency_fp32_mean_ms.toFixed(2)} ms`
              : 'T=30, D=158'}
          </div>
        </div>

        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-500 mb-1">
            <Layers className="w-4 h-4 text-amber-600" />
            Yüz Mimiği (NMM) Ablasyon Katkısı
          </div>
          <div className="text-lg font-bold text-amber-700 tabular-nums">
            {results
              ? `+${results.ablation_summary.best_vs_handonly_nmm_subset_gain_pp.toFixed(2)} puan`
              : 'Yükleniyor...'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5 tabular-nums">
            {results
              ? `NMM sınıflarında (aynı mimari BiLSTM: +${results.ablation_summary.same_arch_bilstm_nmm_subset_gain_pp.toFixed(2)} puan)`
              : '—'}
          </div>
        </div>

        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-500 mb-1">
            <HardDrive className="w-4 h-4 text-sky-700" />
            Çevrimdışı Paket Boyutu
          </div>
          <div className="text-lg font-bold text-teal-800 tabular-nums">
            {winner
              ? `${winner.onnx.fp32_size_kb.toFixed(0)} KB / ${winner.onnx.int8_size_kb.toFixed(0)} KB INT8`
              : onnxReady
                ? 'Hazır'
                : 'Yükleniyor'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5">
            %100 Cihaz içi çıkarım · Sıfır bulut API (KVKK)
          </div>
        </div>

        <div className="bg-white rounded-2xl p-4 border border-slate-200 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-500 mb-1">
            <ShieldCheck className="w-4 h-4 text-emerald-700" />
            Google Colab Eğitim Donanımı
          </div>
          <div className="text-lg font-bold text-slate-900 truncate">
            {results ? `${results.hardware.gpu_name} (${results.hardware.gpu_vram_gb} GB)` : 'Google Colab'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5">
            {results ? `PyTorch ${results.hardware.torch_version} · ORT ${results.hardware.onnxruntime_version}` : 'Tekrarlanabilir Deney'}
          </div>
        </div>
      </div>

      {/* Model Comparison Table */}
      <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm overflow-x-auto">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-teal-700" />
              Google Colab Deney Sonuçları — 4 Model Karşılaştırması & NMM Ablasyonu
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {results
                ? `${results.dataset.label_tr} · Toplam ${results.dataset.total_samples.toLocaleString('tr-TR')} sekans (${results.dataset.train_samples}/${results.dataset.val_samples}/${results.dataset.test_samples}, 12 ayrı işaretçi).`
                : 'Deney metrikleri yükleniyor...'}
            </p>
          </div>
        </div>

        {modelRows.length > 0 ? (
          <table className="w-full text-left border-collapse text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600 bg-slate-50">
                <th className="py-2.5 px-3 font-semibold">Model Mimarisi</th>
                <th className="py-2.5 px-3 font-semibold">Modalite</th>
                <th className="py-2.5 px-3 font-semibold text-right">Test Doğruluğu</th>
                <th className="py-2.5 px-3 font-semibold text-right">Macro-F1</th>
                <th className="py-2.5 px-3 font-semibold text-right">Top-3</th>
                <th className="py-2.5 px-3 font-semibold text-right">NMM (15 Sınıf)</th>
                <th className="py-2.5 px-3 font-semibold text-right">Parametre</th>
                <th className="py-2.5 px-3 font-semibold text-right">FP32 / INT8 Boyut</th>
                <th className="py-2.5 px-3 font-semibold text-right">CPU Gecikme</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {modelRows.map((row) => {
                const isWinner = row.model_name === results?.winning_model;
                return (
                  <tr key={row.model_name} className={isWinner ? 'bg-teal-50/70 font-semibold' : ''}>
                    <td className="py-2.5 px-3 text-slate-900">
                      {row.model_name}
                      {isWinner && (
                        <span className="ml-2 px-1.5 py-0.5 rounded bg-teal-700 text-white text-[10px]">
                          SEÇİLEN
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3">
                      {row.uses_nmm ? (
                        <span className="text-teal-800 font-semibold">El + NMM ({row.input_dim_effective}B)</span>
                      ) : (
                        <span className="text-slate-500">Sadece El ({row.input_dim_effective}B)</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-right">%{(row.test_acc * 100).toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right">%{(row.macro_f1 * 100).toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right">%{(row.top3_acc * 100).toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right">%{(row.nmm_subset_acc * 100).toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right">{row.params.toLocaleString('tr-TR')}</td>
                    <td className="py-2.5 px-3 text-right">
                      {row.onnx.fp32_size_kb.toFixed(0)} / {row.onnx.int8_size_kb.toFixed(0)} KB
                    </td>
                    <td className="py-2.5 px-3 text-right">{row.onnx.latency_fp32_mean_ms.toFixed(3)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <p className="text-xs text-slate-500 py-4">Deney metrikleri yükleniyor...</p>
        )}
      </section>

      {/* Colab Generated Publication Figures */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {[
          { file: '/figures/fig1_model_comparison.png', title: 'Şekil 1: Model Mimarileri Doğruluk & Boyut/Gecikme Pareto Analizi' },
          { file: '/figures/fig2_nmm_ablation.png', title: 'Şekil 2: Sadece El vs El + Yüz Mimikleri (NMM) Ablasyonu' },
          { file: '/figures/fig3_training_curves.png', title: 'Şekil 3: Eğitim ve Doğrulama Öğrenme Eğrileri' },
          { file: '/figures/fig4_confusion_matrix.png', title: 'Şekil 4: TID-TinyFormer 30 Sınıflı Normalize Karmaşıklık Matrisi' },
        ].map((fig) => (
          <figure key={fig.file} className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
            <figcaption className="text-xs font-bold text-slate-800 mb-2">{fig.title}</figcaption>
            <img
              src={fig.file}
              alt={fig.title}
              className="w-full rounded-lg border border-slate-100 bg-slate-50"
            />
          </figure>
        ))}
      </section>

      {/* Offline Verification Checklist */}
      <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <h3 className="text-sm font-bold text-slate-900 mb-3">
          Çevrimdışı Paket Bütünlüğü Denetimi (Sıfır CDN Doğrulaması)
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
          {offlineChecks.map((chk) => (
            <div
              key={chk.label}
              className={`flex items-center gap-2 px-3 py-2.5 rounded-xl border text-xs font-medium ${
                chk.ok
                  ? 'bg-emerald-50 border-emerald-200 text-emerald-950'
                  : 'bg-amber-50 border-amber-200 text-amber-950'
              }`}
            >
              <CheckCircle2 className={`w-4 h-4 shrink-0 ${chk.ok ? 'text-emerald-600' : 'text-amber-600'}`} />
              <span>{chk.label}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
