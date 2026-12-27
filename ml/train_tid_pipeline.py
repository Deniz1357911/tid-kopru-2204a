#!/usr/bin/env python3
"""
TİD-Köprü: Türk İşaret Dili (TİD) İçin Gerçek Zamanlı ve Çevrimdışı Çeviri Asistanı
TÜBİTAK 2204-A Yeniden Üretilebilir Eğitim, Ablasyon, ONNX Dışa Aktarım ve Grafik Hattı.

Google Colab eğitim defterinin birebir yerel/bağımsız aynasıdır.
Öznitelik Sözleşmesi (ml/schema.json ile %100 uyumlu):
  - Sekans uzunluğu: T = 30 kare
  - Öznitelik boyutu: D = 158 (0:63 sol el, 63:126 sağ el, 126:134 el varlık & 3B bilek,
                               134:140 yüz mimikleri NMM, 140:143 baş pozu, 143:158 5 yüz noktası)
  - Sınıf sayısı: 30 (Kamu Kurumları & Acil Durumlar, AUTSL ClassId eşlemeli)

Kullanım örnekleri:
  uv run --python 3.12 --with torch --with onnx --with onnxruntime --with scikit-learn --with matplotlib --with seaborn \
      python ml/train_tid_pipeline.py --mode full
  uv run --python 3.12 --with torch --with onnx --with onnxruntime --with scikit-learn --with matplotlib --with seaborn \
      python ml/train_tid_pipeline.py --mode export-winner-and-figures
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# SABİTLER VE ŞEMA
# ==============================================================================
SEED = 42
SEQ_LEN = 30
FEATURE_DIM = 158
HAND_ONLY_DIM = 134

SCRIPT_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SCRIPT_DIR / "schema.json"
ARTIFACTS_DIR = SCRIPT_DIR / "artifacts"
FIGURES_DIR = SCRIPT_DIR / "figures"

with open(SCHEMA_PATH, "r", encoding="utf-8") as _f:
    SCHEMA = json.load(_f)

TID_CLASSES = SCHEMA["classes"]
NUM_CLASSES = len(TID_CLASSES)
AUTSL_TO_LOCAL = {c["autsl_id"]: c["id"] for c in TID_CLASSES}
NMM_SENSITIVE_IDS = [c["id"] for c in TID_CLASSES if c["nmm_hint"] != "neutral"]
CATEGORY_TO_IDS = {
    cat: [c["id"] for c in TID_CLASSES if c["category"] == cat]
    for cat in ["acil", "kamu", "iletisim"]
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# ÇOK KAYNAKLI VERİ YÜKLEYİCİLER (AUTSL + ÖZEL WEB JSON + AŞAMA-1 KİNEMATİK)
# ==============================================================================
def extract_158d_from_holistic_frame(results):
    """Tek bir MediaPipe Holistic sonucunu tarayıcı sözleşmesiyle aynı 158D vektöre çevirir."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)

    def _norm_hand(hand_lms):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)
        wrist = pts[0].copy()
        rel = pts - wrist
        scale = float(np.linalg.norm(rel[9])) + 1e-6
        return (rel / scale).reshape(-1), wrist

    face_center = np.array([0.5, 0.35, 0.0], dtype=np.float32)
    face_scale = 0.15
    if getattr(results, "face_landmarks", None):
        fl = results.face_landmarks.landmark
        nose = np.array([fl[1].x, fl[1].y, fl[1].z], dtype=np.float32)
        eye_l = np.array([fl[33].x, fl[33].y, fl[33].z], dtype=np.float32)
        eye_r = np.array([fl[263].x, fl[263].y, fl[263].z], dtype=np.float32)
        face_center = nose
        face_scale = float(np.linalg.norm(eye_l[:2] - eye_r[:2])) + 1e-6

        brow_l = (fl[159].y - fl[105].y) / face_scale
        brow_r = (fl[386].y - fl[334].y) / face_scale
        brow_furrow = 1.0 - (abs(fl[107].x - fl[336].x) / face_scale)
        mouth_open = abs(fl[14].y - fl[13].y) / face_scale
        mouth_stretch = abs(fl[291].x - fl[61].x) / face_scale
        eye_squint = 1.0 - ((abs(fl[159].y - fl[145].y) + abs(fl[386].y - fl[374].y)) / (2.0 * face_scale))
        vec[134:140] = np.clip([brow_l, brow_r, brow_furrow, mouth_open, mouth_stretch, eye_squint], -2.0, 2.0)

        eye_mid = 0.5 * (eye_l + eye_r)
        chin = np.array([fl[152].x, fl[152].y, fl[152].z], dtype=np.float32)
        head_yaw = (nose[0] - eye_mid[0]) / face_scale
        head_pitch = ((nose[1] - eye_mid[1]) / (abs(chin[1] - eye_mid[1]) + 1e-6)) - 0.5
        head_roll = math.atan2(float(eye_r[1] - eye_l[1]), float(eye_r[0] - eye_l[0] + 1e-6))
        vec[140:143] = np.clip([head_pitch, head_yaw, head_roll], -2.0, 2.0)

        key_pts = []
        for idx in [9, 13, 14, 152, 1]:
            p = (np.array([fl[idx].x, fl[idx].y, fl[idx].z], dtype=np.float32) - face_center) / face_scale
            key_pts.extend(p.tolist())
        vec[143:158] = np.clip(key_pts, -3.0, 3.0)

    if getattr(results, "left_hand_landmarks", None):
        lh_flat, lw = _norm_hand(results.left_hand_landmarks)
        vec[0:63] = lh_flat
        vec[126] = 1.0
        vec[128:131] = (lw - face_center) / face_scale

    if getattr(results, "right_hand_landmarks", None):
        rh_flat, rw = _norm_hand(results.right_hand_landmarks)
        vec[63:126] = rh_flat
        vec[127] = 1.0
        vec[131:134] = (rw - face_center) / face_scale

    return vec


def resample_sequence(seq, target_len=SEQ_LEN):
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) == target_len:
        return seq
    if len(seq) == 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    idx_old = np.linspace(0.0, 1.0, len(seq))
    idx_new = np.linspace(0.0, 1.0, target_len)
    out = np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(idx_new, idx_old, seq[:, d])
    return out


def load_autsl_dataset(video_dir, labels_csv, max_per_class=None):
    """Resmî AUTSL video klasörü ve etiket CSV dosyasından MediaPipe Holistic ile 30 sınıf çıkarır."""
    if not (video_dir and labels_csv and os.path.exists(video_dir) and os.path.exists(labels_csv)):
        return None
    import cv2
    import mediapipe as mp

    X_list, y_list = [], []
    counts = {i: 0 for i in range(NUM_CLASSES)}
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        with open(labels_csv, "r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 2 or not row[1].isdigit():
                    continue
                autsl_id = int(row[1])
                if autsl_id not in AUTSL_TO_LOCAL:
                    continue
                local_id = AUTSL_TO_LOCAL[autsl_id]
                if max_per_class and counts[local_id] >= max_per_class:
                    continue
                vpath = os.path.join(video_dir, f"{row[0]}_color.mp4")
                if not os.path.exists(vpath):
                    continue
                cap = cv2.VideoCapture(vpath)
                frames = []
                while cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frames.append(extract_158d_from_holistic_frame(res))
                cap.release()
                if len(frames) >= 5:
                    X_list.append(resample_sequence(frames, SEQ_LEN))
                    y_list.append(local_id)
                    counts[local_id] += 1
    if not X_list:
        return None
    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64)


def load_custom_web_dataset(json_path):
    """Çevrimdışı web uygulamasından dışa aktarılan tid_custom_dataset.json dosyasını yükler."""
    if not (json_path and os.path.exists(json_path)):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", payload if isinstance(payload, list) else [])
    X_list, y_list, s_list = [], [], []
    for item in samples:
        frames = item.get("frames", [])
        cid = int(item["class_id"])
        if len(frames) >= 3 and 0 <= cid < NUM_CLASSES:
            X_list.append(resample_sequence(frames, SEQ_LEN))
            y_list.append(cid)
            s_list.append(int(item.get("signer_id", 0)))
    if not X_list:
        return None
    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64), np.array(s_list, dtype=np.int64)


# ==============================================================================
# AŞAMA-1 BİYOMEKANİK KİNEMATİK DOĞRULAMA VERİ SETİ (STAGE-1 BENCHMARK)
# ==============================================================================
def _build_hand_skeleton(curls, spread=0.22, thumb_abduct=0.45, hand_sign=1.0):
    pts = np.zeros((21, 3), dtype=np.float32)
    finger_bases = [
        np.array([-0.42 * hand_sign, -0.28, -0.05]),
        np.array([-0.34 * hand_sign, -0.94,  0.00]),
        np.array([ 0.00 * hand_sign, -1.00,  0.00]),
        np.array([ 0.31 * hand_sign, -0.93,  0.02]),
        np.array([ 0.58 * hand_sign, -0.80,  0.04]),
    ]
    seg_lens = [
        [0.34, 0.28, 0.24],
        [0.44, 0.28, 0.22],
        [0.48, 0.30, 0.23],
        [0.44, 0.28, 0.22],
        [0.36, 0.23, 0.19],
    ]
    base_angles = [-0.55 - 0.35 * thumb_abduct, -0.18 * spread, 0.0, 0.16 * spread, 0.34 * spread]
    for f_idx in range(5):
        curl = float(curls[f_idx])
        splay = base_angles[f_idx] * hand_sign
        p = finger_bases[f_idx].copy()
        start_lm = 1 + f_idx * 4
        pts[start_lm] = p
        pitch = 0.0
        for s_idx in range(3):
            pitch += (0.95 + 0.22 * s_idx) * curl * (0.75 if f_idx == 0 else 1.0)
            L = seg_lens[f_idx][s_idx]
            dy = -L * math.cos(pitch)
            dz = -L * math.sin(pitch)
            dx = L * math.sin(splay) * math.cos(pitch * 0.5)
            p = p + np.array([dx, dy, dz], dtype=np.float32)
            pts[start_lm + s_idx + 1] = p
    scale = float(np.linalg.norm(pts[9])) + 1e-6
    return pts / scale


def _rot_matrix_3d(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


HANDSHAPES = {
    "open_palm":   ([0.12, 0.08, 0.07, 0.09, 0.12], 0.90, 0.80),
    "flat_b":      ([0.36, 0.07, 0.07, 0.08, 0.09], 0.20, 0.25),
    "fist":        ([0.76, 0.92, 0.94, 0.93, 0.90], 0.18, 0.25),
    "index_point": ([0.70, 0.08, 0.90, 0.92, 0.90], 0.28, 0.32),
    "pinch_o":     ([0.55, 0.60, 0.64, 0.68, 0.70], 0.22, 0.45),
    "v_peace":     ([0.72, 0.09, 0.09, 0.90, 0.91], 0.78, 0.30),
    "c_cup":       ([0.38, 0.42, 0.44, 0.46, 0.48], 0.28, 0.72),
    "y_phone":     ([0.12, 0.88, 0.90, 0.88, 0.12], 0.62, 0.90),
    "claw_pain":   ([0.44, 0.54, 0.56, 0.58, 0.56], 0.78, 0.68),
    "l_shape":     ([0.10, 0.08, 0.90, 0.92, 0.90], 0.42, 0.90),
    "thumb_up":    ([0.10, 0.90, 0.93, 0.92, 0.90], 0.22, 0.90),
    "t_toilet":    ([0.46, 0.72, 0.86, 0.90, 0.90], 0.25, 0.36),
}

SIGN_SPECS = {
    0:  (True,  True,  "flat_b",      "open_palm",   [ 0.42,  0.56, -0.20], [ 0.38,  0.00, -0.34], [-0.40,  0.60, -0.18], [-0.36,  0.08, -0.32], "lift_pulse", 1.6, "urgent_help"),
    9:  (True,  True,  "flat_b",      "open_palm",   [ 0.45,  0.50, -0.24], [ 0.42,  0.06, -0.40], [-0.43,  0.54, -0.22], [-0.40,  0.04, -0.38], "lift_pulse", 2.0, "urgent_danger"),
    13: (True,  True,  "flat_b",      "open_palm",   [ 0.40,  0.55, -0.18], [ 0.35,  0.14, -0.30], [-0.38,  0.58, -0.18], [-0.34,  0.16, -0.28], "lift_pulse", 1.1, "neutral_calm"),
    1:  (True,  True,  "fist",        "fist",        [ 0.62,  0.48, -0.18], [ 0.16,  0.40, -0.30], [-0.60,  0.48, -0.18], [-0.16,  0.40, -0.30], "rapid_osc",  3.1, "urgent_hurry"),
    7:  (True,  True,  "fist",        "fist",        [ 0.58,  0.45, -0.20], [ 0.10,  0.44, -0.34], [-0.56,  0.45, -0.20], [-0.10,  0.44, -0.34], "rapid_osc",  2.5, "urgent_crash"),
    2:  (True,  True,  "flat_b",      "claw_pain",   [ 0.32,  0.65, -0.18], [-0.10,  0.68, -0.24], [-0.28,  0.72, -0.16], [-0.18,  0.70, -0.22], "tap",        2.1, "neutral_calm"),
    4:  (True,  True,  "flat_b",      "claw_pain",   [ 0.26,  0.60, -0.18], [-0.04,  0.62, -0.24], [-0.24,  0.67, -0.16], [-0.14,  0.65, -0.22], "tap",        1.6, "pain_strong"),
    5:  (False, True,  "pinch_o",     "pinch_o",     [ 0.44,  0.40, -0.26], [ 0.10,  0.18, -0.14], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_in",     1.2, "neutral_calm"),
    10: (False, True,  "pinch_o",     "pinch_o",     [ 0.50,  0.48, -0.28], [ 0.20,  0.30, -0.20], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_in",     1.5, "pain_needle"),
    3:  (True,  True,  "index_point", "index_point", [ 0.22,  0.22, -0.20], [ 0.22,  0.56, -0.20], [-0.24,  0.40, -0.20], [ 0.20,  0.40, -0.20], "cross",      1.1, "neutral_calm"),
    6:  (True,  True,  "c_cup",       "pinch_o",     [ 0.34,  0.56, -0.20], [ 0.10,  0.60, -0.25], [-0.20,  0.62, -0.22], [-0.10,  0.62, -0.24], "circle",     2.0, "neutral_calm"),
    8:  (False, True,  "flat_b",      "flat_b",      [ 0.54,  0.22, -0.22], [ 0.26, -0.16, -0.26], [-0.50,  0.95,  0.00], [-0.50,  0.95,  0.00], "salute",     1.1, "urgent_police"),
    11: (True,  True,  "v_peace",     "v_peace",     [ 0.34,  0.58, -0.18], [-0.04,  0.62, -0.24], [-0.30,  0.66, -0.18], [-0.08,  0.64, -0.22], "sweep",      1.5, "neutral_calm"),
    12: (True,  True,  "l_shape",     "l_shape",     [ 0.34,  0.50, -0.24], [ 0.18,  0.48, -0.34], [-0.34,  0.50, -0.24], [-0.18,  0.48, -0.34], "hold_push",  1.0, "neutral_calm"),
    15: (False, True,  "c_cup",       "c_cup",       [ 0.22, -0.06, -0.22], [ 0.54, -0.20, -0.30], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_out",    1.0, "neutral_calm"),
    16: (True,  True,  "thumb_up",    "thumb_up",    [ 0.44,  0.34, -0.18], [ 0.34,  0.14, -0.26], [-0.44,  0.34, -0.18], [-0.34,  0.14, -0.26], "lift_pulse", 1.2, "neutral_calm"),
    17: (False, True,  "pinch_o",     "pinch_o",     [ 0.38,  0.64, -0.26], [ 0.44,  0.62, -0.28], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "rapid_osc",  3.2, "neutral_calm"),
    18: (False, True,  "y_phone",     "y_phone",     [ 0.56,  0.24, -0.18], [ 0.34,  0.06, -0.12], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "tap",        1.2, "neutral_calm"),
    19: (False, True,  "t_toilet",    "t_toilet",    [ 0.52,  0.20, -0.18], [ 0.34,  0.08, -0.14], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "tap",        1.7, "question_wh"),
    14: (True,  True,  "open_palm",   "open_palm",   [ 0.24,  0.54, -0.20], [ 0.60,  0.48, -0.34], [-0.24,  0.54, -0.20], [-0.60,  0.48, -0.34], "rot_sweep",  1.3, "neutral_calm"),
    24: (True,  True,  "open_palm",   "open_palm",   [ 0.26,  0.52, -0.20], [ 0.62,  0.46, -0.34], [-0.26,  0.52, -0.20], [-0.62,  0.46, -0.34], "rot_sweep",  1.6, "question_where"),
    25: (True,  True,  "open_palm",   "open_palm",   [ 0.25,  0.53, -0.22], [ 0.58,  0.47, -0.32], [-0.25,  0.53, -0.22], [-0.58,  0.47, -0.32], "rot_sweep",  1.5, "question_how"),
    20: (False, True,  "open_palm",   "open_palm",   [ 0.62,  0.02, -0.24], [ 0.70, -0.06, -0.28], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "wave",       2.6, "neutral_smile"),
    26: (False, True,  "index_point", "index_point", [ 0.34,  0.56, -0.32], [ 0.04,  0.54, -0.10], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_in",     1.0, "neutral_calm"),
    21: (False, True,  "flat_b",      "flat_b",      [ 0.08,  0.22, -0.14], [ 0.14,  0.34, -0.44], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_out",    1.0, "neutral_smile"),
    27: (False, True,  "flat_b",      "flat_b",      [ 0.14,  0.28, -0.18], [ 0.20,  0.40, -0.40], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "arc_out",    1.3, "affirmative_nod"),
    22: (False, True,  "index_point", "index_point", [ 0.36,  0.36, -0.26], [ 0.34,  0.42, -0.30], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "small_osc",  2.1, "affirmative_nod"),
    23: (False, True,  "index_point", "index_point", [ 0.38,  0.36, -0.26], [ 0.36,  0.40, -0.30], [-0.45,  0.90,  0.00], [-0.45,  0.90,  0.00], "small_osc",  2.4, "negative_shake"),
    28: (True,  True,  "open_palm",   "open_palm",   [ 0.12,  0.66, -0.22], [ 0.56,  0.66, -0.28], [-0.12,  0.66, -0.22], [-0.56,  0.66, -0.28], "sweep",      1.1, "affirmative_var"),
    29: (True,  True,  "open_palm",   "open_palm",   [ 0.12,  0.66, -0.22], [ 0.56,  0.66, -0.28], [-0.12,  0.66, -0.22], [-0.56,  0.66, -0.28], "sweep",      1.1, "negative_yok"),
}

NMM_PROFILES = {
    "neutral_calm":    ([ 0.05,  0.05,  0.06,  0.07,  0.10,  0.07], [ 0.03,  0.02,  0.02, 0.5]),
    "neutral_smile":   ([ 0.12,  0.12,  0.00,  0.16,  0.34,  0.14], [ 0.08,  0.02,  0.03, 0.9]),
    "affirmative_nod": ([ 0.10,  0.10,  0.05,  0.10,  0.18,  0.08], [ 0.40,  0.03,  0.02, 2.0]),
    "affirmative_var": ([ 0.14,  0.14,  0.04,  0.12,  0.22,  0.08], [ 0.36,  0.03,  0.03, 1.7]),
    "negative_shake":  ([-0.06, -0.06,  0.48,  0.08, -0.10,  0.22], [-0.04,  0.44,  0.04, 2.3]),
    "negative_yok":    ([-0.08, -0.08,  0.52,  0.10, -0.12,  0.24], [-0.06,  0.46,  0.05, 2.1]),
    "question_wh":     ([ 0.52,  0.52,  0.18,  0.24,  0.14,  0.08], [ 0.16,  0.06,  0.28, 1.0]),
    "question_where":  ([ 0.56,  0.56,  0.14,  0.26,  0.10,  0.08], [ 0.18,  0.12,  0.30, 1.1]),
    "question_how":    ([ 0.44,  0.44,  0.38,  0.20,  0.28,  0.16], [ 0.14, -0.08, -0.26, 1.0]),
    "urgent_help":     ([ 0.16,  0.16,  0.56,  0.52,  0.26,  0.26], [ 0.16,  0.06,  0.06, 1.5]),
    "urgent_danger":   ([ 0.28,  0.28,  0.44,  0.60,  0.36,  0.46], [-0.24,  0.10, -0.08, 1.6]),
    "urgent_hurry":    ([ 0.20,  0.20,  0.48,  0.48,  0.30,  0.22], [ 0.22,  0.08,  0.05, 2.2]),
    "urgent_crash":    ([ 0.10,  0.10,  0.60,  0.44,  0.20,  0.56], [-0.20,  0.12,  0.12, 1.8]),
    "urgent_police":   ([ 0.16,  0.16,  0.46,  0.32,  0.16,  0.20], [ 0.10,  0.04,  0.04, 1.0]),
    "pain_strong":     ([-0.06, -0.06,  0.62,  0.34,  0.40,  0.58], [-0.12,  0.06,  0.20, 1.2]),
    "pain_needle":     ([-0.08, -0.08,  0.58,  0.24,  0.34,  0.62], [-0.08, -0.14,  0.24, 1.4]),
}


def _smooth_drift(rng, length, sigma):
    raw = rng.normal(0.0, sigma, size=length + 6)
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    return np.convolve(raw, kernel, mode="valid")[:length].astype(np.float32)


def generate_stage1_kinematic_dataset(num_signers=12, samples_per_signer_class=15, seed=SEED):
    rng = np.random.default_rng(seed)
    signers = []
    for s in range(num_signers):
        signers.append({
            "signer_id": s,
            "curl_bias": rng.normal(0.0, 0.08, size=5),
            "space_scale": float(rng.uniform(0.80, 1.22)),
            "space_offset": rng.normal(0.0, 0.12, size=3),
            "cam_rot": rng.uniform(-0.26, 0.26, size=3),
            "speed_mult": float(rng.uniform(0.72, 1.32)),
            "nmm_gain": float(rng.uniform(0.55, 1.30)),
            "nmm_bias": rng.normal(0.0, 0.14, size=6),
            "head_bias": rng.normal(0.0, 0.10, size=3),
            "noise_scale": float(rng.uniform(0.90, 1.30)),
        })

    total = num_signers * NUM_CLASSES * samples_per_signer_class
    X = np.zeros((total, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    y = np.zeros(total, dtype=np.int64)
    signer_ids = np.zeros(total, dtype=np.int64)

    base_face5 = np.array([
        [ 0.00, -0.58, -0.08],
        [ 0.00,  0.38, -0.10],
        [ 0.00,  0.50, -0.09],
        [ 0.00,  1.05, -0.04],
        [ 0.00,  0.00, -0.18],
    ], dtype=np.float32)

    t_grid = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    idx = 0

    for s_cfg in signers:
        for cid in range(NUM_CLASSES):
            use_L, use_R, sh_L, sh_R, r0, r1, l0, l1, mtype, freq, nmm_key = SIGN_SPECS[cid]
            r0, r1 = np.array(r0, dtype=np.float32), np.array(r1, dtype=np.float32)
            l0, l1 = np.array(l0, dtype=np.float32), np.array(l1, dtype=np.float32)
            nmm_base, head_base = NMM_PROFILES[nmm_key]
            nmm_base = np.array(nmm_base, dtype=np.float32)

            for _ in range(samples_per_signer_class):
                t_start = float(rng.uniform(0.02, 0.22))
                t_end = float(rng.uniform(0.76, 0.98))
                tau = np.clip((t_grid - t_start) / max(t_end - t_start, 0.32), 0.0, 1.0)
                tau = np.power(tau, float(rng.uniform(0.75, 1.30)))
                env = np.sin(np.pi * tau)

                R_sample = _rot_matrix_3d(*(s_cfg["cam_rot"] + rng.normal(0.0, 0.12, size=3)))
                ns = s_cfg["noise_scale"]

                def _sample_hand_traj(present, shape_name, p0, p1, hsign):
                    if not present:
                        return np.zeros((SEQ_LEN, 63), dtype=np.float32), np.zeros((SEQ_LEN, 3), dtype=np.float32), np.zeros(SEQ_LEN, dtype=np.float32)
                    curls_b, spread_b, tabd_b = HANDSHAPES[shape_name]
                    curls = np.clip(np.array(curls_b) + s_cfg["curl_bias"] + rng.normal(0.0, 0.12, size=5), 0.0, 1.0)
                    spread = float(np.clip(spread_b + rng.normal(0.0, 0.14), 0.05, 1.0))
                    tabd = float(np.clip(tabd_b + rng.normal(0.0, 0.14), 0.05, 1.0))
                    base_skel = _build_hand_skeleton(curls, spread, tabd, hand_sign=hsign) * float(rng.uniform(0.90, 1.10))

                    sp = s_cfg["space_scale"] * float(rng.uniform(0.86, 1.15))
                    off = s_cfg["space_offset"] + rng.normal(0.0, 0.11, size=3)
                    phase = float(rng.uniform(-0.45, 0.45))
                    w_freq = freq * s_cfg["speed_mult"] * float(rng.uniform(0.82, 1.20))

                    wrist = (1.0 - tau[:, None]) * p0[None, :] + tau[:, None] * p1[None, :]
                    if mtype == "lift_pulse":
                        wrist[:, 1] -= 0.12 * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                        wrist[:, 2] -= 0.06 * env
                    elif mtype == "rapid_osc":
                        wrist[:, 0] += 0.13 * hsign * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                        wrist[:, 1] += 0.06 * np.cos(2.0 * np.pi * w_freq * tau + phase) * env
                    elif mtype == "tap":
                        wrist[:, 2] -= 0.11 * np.abs(np.sin(np.pi * w_freq * tau + phase)) * env
                    elif mtype in ("arc_in", "arc_out"):
                        wrist[:, 1] -= 0.14 * env
                        wrist[:, 0] += 0.06 * hsign * env
                    elif mtype == "cross":
                        wrist[:, 0] += 0.10 * hsign * np.sin(np.pi * tau)
                    elif mtype == "circle":
                        wrist[:, 0] += 0.14 * np.cos(2.0 * np.pi * w_freq * tau + phase) * env
                        wrist[:, 1] += 0.14 * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                    elif mtype == "salute":
                        wrist[:, 2] -= 0.08 * env
                    elif mtype == "sweep":
                        wrist[:, 1] += 0.06 * np.sin(np.pi * tau)
                    elif mtype == "rot_sweep":
                        wrist[:, 1] += 0.08 * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                        wrist[:, 2] -= 0.05 * env
                    elif mtype == "wave":
                        wrist[:, 0] += 0.16 * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                    elif mtype == "small_osc":
                        wrist[:, 0] += 0.07 * np.sin(2.0 * np.pi * w_freq * tau + phase) * env
                        wrist[:, 1] += 0.05 * np.cos(2.0 * np.pi * w_freq * tau + phase) * env
                    elif mtype == "hold_push":
                        wrist[:, 2] -= 0.09 * tau

                    wrist = (wrist * sp + off) @ R_sample.T
                    for ax in range(3):
                        wrist[:, ax] += _smooth_drift(rng, SEQ_LEN, 0.065 * ns)
                    wrist += rng.normal(0.0, 0.075 * ns, size=wrist.shape)

                    h_seq = np.zeros((SEQ_LEN, 63), dtype=np.float32)
                    pres = np.ones(SEQ_LEN, dtype=np.float32)
                    for t_i in range(SEQ_LEN):
                        roll_t = 0.25 * math.sin(2.0 * math.pi * w_freq * float(tau[t_i]) + phase) * (1.0 if mtype in ("rot_sweep", "wave") else 0.35)
                        R_hand = _rot_matrix_3d(0.15 * float(env[t_i]), 0.18 * hsign * float(tau[t_i]), roll_t) @ R_sample
                        pts_t = base_skel @ R_hand.T + rng.normal(0.0, 0.080 * ns, size=(21, 3)).astype(np.float32)
                        h_seq[t_i] = pts_t.reshape(-1)

                    if rng.random() < 0.35:
                        b_len = int(rng.integers(2, 7))
                        b_start = int(rng.integers(0, SEQ_LEN - b_len))
                        h_seq[b_start:b_start + b_len] = 0.0
                        wrist[b_start:b_start + b_len] = 0.0
                        pres[b_start:b_start + b_len] = 0.0
                    drop_mask = rng.random(SEQ_LEN) < 0.06
                    if drop_mask.any():
                        h_seq[drop_mask] = 0.0
                        wrist[drop_mask] = 0.0
                        pres[drop_mask] = 0.0
                    return h_seq, wrist.astype(np.float32), pres

                lh_seq, lw_seq, lp_seq = _sample_hand_traj(use_L, sh_L, l0, l1, -1.0)
                rh_seq, rw_seq, rp_seq = _sample_hand_traj(use_R, sh_R, r0, r1, +1.0)

                sample_nmm_gain = s_cfg["nmm_gain"] * float(rng.uniform(0.35, 1.30))
                sample_nmm_offset = rng.normal(0.0, 0.22 * ns, size=6)
                nmm_seq = np.zeros((SEQ_LEN, 6), dtype=np.float32)
                for k in range(6):
                    nmm_seq[:, k] = (
                        nmm_base[k] * sample_nmm_gain * (0.20 + 0.80 * env)
                        + s_cfg["nmm_bias"][k]
                        + sample_nmm_offset[k]
                        + _smooth_drift(rng, SEQ_LEN, 0.14 * ns)
                        + rng.normal(0.0, 0.16 * ns, size=SEQ_LEN)
                    )
                if rng.random() < 0.40:
                    bt = int(rng.integers(3, SEQ_LEN - 3))
                    nmm_seq[bt - 1:bt + 2, 5] += float(rng.uniform(0.30, 0.55))
                nmm_seq = np.clip(nmm_seq, -2.0, 2.0)

                hp_a, hy_a, hr_a, h_freq = head_base
                h_phase = float(rng.uniform(-0.4, 0.4))
                sample_head_offset = rng.normal(0.0, 0.18 * ns, size=3)
                head_seq = np.zeros((SEQ_LEN, 3), dtype=np.float32)
                head_seq[:, 0] = hp_a * sample_nmm_gain * np.sin(2.0 * np.pi * h_freq * tau + h_phase) * env + s_cfg["head_bias"][0] + sample_head_offset[0]
                head_seq[:, 1] = hy_a * sample_nmm_gain * np.sin(2.0 * np.pi * h_freq * tau + h_phase) * env + s_cfg["head_bias"][1] + sample_head_offset[1]
                head_seq[:, 2] = hr_a * sample_nmm_gain * env + s_cfg["head_bias"][2] + sample_head_offset[2]
                for ax in range(3):
                    head_seq[:, ax] += _smooth_drift(rng, SEQ_LEN, 0.10 * ns)
                head_seq = np.clip(head_seq + rng.normal(0.0, 0.12 * ns, size=(SEQ_LEN, 3)).astype(np.float32), -2.0, 2.0)

                face5_seq = np.zeros((SEQ_LEN, 15), dtype=np.float32)
                face_sample_bias = rng.normal(0.0, 0.05 * ns, size=(5, 3)).astype(np.float32)
                for t_i in range(SEQ_LEN):
                    f5 = base_face5.copy() + face_sample_bias
                    f5[0, 1] -= 0.13 * float(0.5 * (nmm_seq[t_i, 0] + nmm_seq[t_i, 1]))
                    f5[0, 1] += 0.09 * float(nmm_seq[t_i, 2])
                    f5[2, 1] += 0.20 * max(0.0, float(nmm_seq[t_i, 3]))
                    f5[3, 1] += 0.16 * max(0.0, float(nmm_seq[t_i, 3]))
                    R_head = _rot_matrix_3d(float(head_seq[t_i, 0]) * 0.45, float(head_seq[t_i, 1]) * 0.45, float(head_seq[t_i, 2]) * 0.45)
                    f5 = f5 @ R_head.T + rng.normal(0.0, 0.065 * ns, size=(5, 3)).astype(np.float32)
                    face5_seq[t_i] = f5.reshape(-1)

                if rng.random() < 0.12:
                    f_len = int(rng.integers(2, 6))
                    f_start = int(rng.integers(0, SEQ_LEN - f_len))
                    nmm_seq[f_start:f_start + f_len] = 0.0
                    head_seq[f_start:f_start + f_len] = 0.0
                    face5_seq[f_start:f_start + f_len] = 0.0

                X[idx, :, 0:63] = lh_seq
                X[idx, :, 63:126] = rh_seq
                X[idx, :, 126] = lp_seq
                X[idx, :, 127] = rp_seq
                X[idx, :, 128:131] = lw_seq
                X[idx, :, 131:134] = rw_seq
                X[idx, :, 134:140] = nmm_seq
                X[idx, :, 140:143] = head_seq
                X[idx, :, 143:158] = face5_seq
                y[idx] = cid
                signer_ids[idx] = s_cfg["signer_id"]
                idx += 1

    return X, y, signer_ids


# ==============================================================================
# 4 HAFİF DERİN ÖĞRENME MİMARİSİ
# ==============================================================================
class TemporalAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim // 2)
        self.score = nn.Linear(dim // 2, 1)

    def forward(self, x):
        w = torch.tanh(self.proj(x))
        attn = torch.softmax(self.score(w), dim=1)
        return torch.sum(x * attn, dim=1)


class ONNXSafeMHSA(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = self.drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)


class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.18):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ONNXSafeMHSA(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class BiLSTMHandOnly(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(HAND_ONLY_DIM, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.20))
        self.lstm = nn.LSTM(64, 56, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.head = nn.Sequential(nn.LayerNorm(224), nn.Dropout(0.25), nn.Linear(224, num_classes))

    def forward(self, x):
        out, _ = self.lstm(self.stem(x[:, :, :HAND_ONLY_DIM]))
        return self.head(torch.cat([out.mean(dim=1), out.max(dim=1)[0]], dim=-1))


class BiLSTMAttnFull(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.20))
        self.lstm = nn.LSTM(64, 56, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.pool = TemporalAttentionPool(112)
        self.head = nn.Sequential(nn.LayerNorm(112), nn.Dropout(0.25), nn.Linear(112, num_classes))

    def forward(self, x):
        out, _ = self.lstm(self.stem(x))
        return self.head(self.pool(out))


class CNNBiGRUFull(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(FEATURE_DIM, 80, kernel_size=3, padding=1), nn.BatchNorm1d(80), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(80, 80, kernel_size=3, padding=1), nn.BatchNorm1d(80), nn.GELU(),
        )
        self.gru = nn.GRU(80, 56, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
        self.pool = TemporalAttentionPool(112)
        self.head = nn.Sequential(nn.LayerNorm(112), nn.Dropout(0.25), nn.Linear(112, num_classes))

    def forward(self, x):
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(c)
        return self.head(self.pool(out))


class TIDTinyFormerFull(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, d_model=72, n_heads=4, d_ff=144, seq_len=SEQ_LEN):
        super().__init__()
        nmm_dim = FEATURE_DIM - HAND_ONLY_DIM
        self.manual_proj = nn.Sequential(nn.Linear(HAND_ONLY_DIM, 56), nn.LayerNorm(56), nn.GELU(), nn.Dropout(0.15))
        self.nmm_proj = nn.Sequential(nn.Linear(nmm_dim * 2, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.10))
        self.fuse = nn.Sequential(nn.Linear(88, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_norm = nn.LayerNorm(d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, d_ff, dropout=0.18) for _ in range(2)])
        self.final_norm = nn.LayerNorm(d_model)
        self.pool = TemporalAttentionPool(d_model)
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(d_model, num_classes))

    def forward(self, x):
        m_raw = x[:, :, :HAND_ONLY_DIM]
        f_raw = x[:, :, HAND_ONLY_DIM:]
        f_dyn = f_raw - f_raw.mean(dim=1, keepdim=True)
        h = self.fuse(torch.cat([self.manual_proj(m_raw), self.nmm_proj(torch.cat([f_raw, f_dyn], dim=-1))], dim=-1))
        c = self.pw_conv(F.gelu(self.dw_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = self.conv_norm(h + c) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.pool(self.final_norm(h)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# EĞİTİM VE ONNX DIŞA AKTARIM
# ==============================================================================
def augment_batch(x):
    x = x + torch.randn_like(x) * 0.025
    shift = random.randint(-2, 2)
    if shift != 0:
        x = torch.roll(x, shifts=shift, dims=1)
    if random.random() < 0.35:
        drop_t = random.randint(0, x.shape[1] - 1)
        x[:, drop_t, :126] = 0.0
        x[:, drop_t, 126:128] = 0.0
    return x


def export_onnx_pair(model, fp32_path, int8_path):
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, SEQ_LEN, FEATURE_DIM, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(fp32_path), **export_kwargs)

    proto = onnx.load(str(fp32_path), load_external_data=True)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
    sidecar = Path(str(fp32_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    with torch.no_grad():
        pt_out = model_cpu(dummy).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(["logits"], {"input": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    sample_np = dummy.numpy()
    for _ in range(20):
        sess_fp32.run(["logits"], {"input": sample_np})
    lat_fp32 = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess_fp32.run(["logits"], {"input": sample_np})
        lat_fp32.append((time.perf_counter() - t0) * 1000.0)

    int8_ok = False
    lat_int8_mean, lat_int8_p95 = None, None
    try:
        quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QUInt8)
        sess_int8 = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(20):
            sess_int8.run(["logits"], {"input": sample_np})
        lat_int8 = []
        for _ in range(200):
            t0 = time.perf_counter()
            sess_int8.run(["logits"], {"input": sample_np})
            lat_int8.append((time.perf_counter() - t0) * 1000.0)
        int8_ok = True
        lat_int8_mean = round(float(np.mean(lat_int8)), 3)
        lat_int8_p95 = round(float(np.percentile(lat_int8, 95)), 3)
    except Exception as exc:
        print(f"[UYARI] INT8 nicemleme başarısız: {exc}")

    return {
        "fp32_size_kb": round(os.path.getsize(fp32_path) / 1024.0, 2),
        "int8_size_kb": round(os.path.getsize(int8_path) / 1024.0, 2) if int8_ok else None,
        "max_abs_diff_fp32": max_abs_diff,
        "latency_fp32_mean_ms": round(float(np.mean(lat_fp32)), 3),
        "latency_fp32_p95_ms": round(float(np.percentile(lat_fp32, 95)), 3),
        "latency_int8_mean_ms": lat_int8_mean,
        "latency_int8_p95_ms": lat_int8_p95,
        "int8_verified": int8_ok,
    }


def evaluate_onnx_accuracy(onnx_path, X_eval, y_eval):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    preds = []
    for i in range(0, len(X_eval), 64):
        out = sess.run(["logits"], {"input": X_eval[i:i + 64].astype(np.float32)})[0]
        preds.append(out.argmax(axis=1))
    return float(accuracy_score(y_eval, np.concatenate(preds, axis=0)))


def train_single_model(model_name, model_cls, X_tr, y_tr, X_va, y_va, X_te, y_te, device, epochs=50, lr=2e-3):
    set_seed(SEED)
    model = model_cls(num_classes=NUM_CLASSES).to(device)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=128, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)), batch_size=128, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.06)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_state = -1.0, None
    t0 = time.time()

    for _ in range(epochs):
        model.train()
        tr_l, tr_c, tr_n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb = augment_batch(xb.to(device))
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            tr_l += float(loss.item()) * len(yb)
            tr_c += int((logits.argmax(dim=1) == yb).sum().item())
            tr_n += len(yb)
        scheduler.step()

        model.eval()
        va_l, va_c, va_n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                va_l += float(criterion(logits, yb).item()) * len(yb)
                va_c += int((logits.argmax(dim=1) == yb).sum().item())
                va_n += len(yb)
        va_acc = va_c / va_n
        history["train_loss"].append(round(tr_l / tr_n, 5))
        history["val_loss"].append(round(va_l / va_n, 5))
        history["train_acc"].append(round(tr_c / tr_n, 5))
        history["val_acc"].append(round(va_acc, 5))
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()

    logits_all = []
    with torch.no_grad():
        for xb, _ in test_loader:
            logits_all.append(model(xb.to(device)).cpu().numpy())
    test_logits = np.concatenate(logits_all, axis=0)
    test_preds = test_logits.argmax(axis=1)
    top3 = float(np.mean([y_te[i] in np.argsort(test_logits[i])[-3:] for i in range(len(y_te))]))

    nmm_mask = np.isin(y_te, NMM_SENSITIVE_IDS)
    cat_acc = {cat: round(float(accuracy_score(y_te[np.isin(y_te, ids)], test_preds[np.isin(y_te, ids)])), 4) for cat, ids in CATEGORY_TO_IDS.items()}
    cm = confusion_matrix(y_te, test_preds, labels=list(range(NUM_CLASSES)))

    return {
        "model": model,
        "preds": test_preds,
        "cm": cm,
        "metrics": {
            "model_name": model_name,
            "uses_nmm": model_name != "BiLSTM-HandOnly",
            "input_dim_effective": HAND_ONLY_DIM if model_name == "BiLSTM-HandOnly" else FEATURE_DIM,
            "params": count_parameters(model),
            "train_time_sec": train_sec,
            "best_val_acc": round(best_val_acc, 4),
            "test_acc": round(float(accuracy_score(y_te, test_preds)), 4),
            "macro_f1": round(float(f1_score(y_te, test_preds, average="macro")), 4),
            "top3_acc": round(top3, 4),
            "category_acc": cat_acc,
            "nmm_subset_acc": round(float(accuracy_score(y_te[nmm_mask], test_preds[nmm_mask])), 4),
            "neutral_subset_acc": round(float(accuracy_score(y_te[~nmm_mask], test_preds[~nmm_mask])), 4),
            "history": history,
        },
    }


# ==============================================================================
# YAYIN KALİTESİNDE TÜRKÇE BİLİMSEL GRAFİKLER (250 DPI)
# ==============================================================================
def render_scientific_figures(exp_data, figures_dir=FIGURES_DIR):
    os.makedirs(figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    })

    all_results = exp_data["models"]
    best_model_name = exp_data["winning_model"]
    best_res = all_results[best_model_name]

    PALETTE = {
        "BiLSTM-HandOnly":     "#94A3B8",
        "BiLSTM-Attn-Full":    "#3B82F6",
        "CNN-BiGRU-Full":      "#F59E0B",
        "TID-TinyFormer-Full": "#0F766E",
    }
    SHORT_LABELS = {
        "BiLSTM-HandOnly":     "BiLSTM\n(Sadece El)",
        "BiLSTM-Attn-Full":    "BiLSTM-Attn\n(Tam 158D)",
        "CNN-BiGRU-Full":      "CNN-BiGRU\n(Tam 158D)",
        "TID-TinyFormer-Full": "TID-TinyFormer\n(Önerilen 158D)",
    }
    ORDER = ["BiLSTM-HandOnly", "BiLSTM-Attn-Full", "CNN-BiGRU-Full", "TID-TinyFormer-Full"]

    # --- ŞEKİL 1 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=250)
    x = np.arange(len(ORDER))
    w = 0.25
    b1 = ax1.bar(x - w, [all_results[m]["test_acc"] * 100 for m in ORDER], width=w, label="Test Doğruluğu (%)", color="#0F766E", edgecolor="white")
    b2 = ax1.bar(x,     [all_results[m]["macro_f1"] * 100 for m in ORDER], width=w, label="Macro-F1 (%)",       color="#2563EB", edgecolor="white")
    b3 = ax1.bar(x + w, [all_results[m]["top3_acc"] * 100 for m in ORDER], width=w, label="Top-3 Doğruluğu (%)",color="#F59E0B", edgecolor="white")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[m] for m in ORDER], fontsize=9.2)
    ax1.set_ylim(50, 106)
    ax1.set_ylabel("Başarım (%)")
    ax1.set_title("(a) İşaretçiden Bağımsız Test Başarımı (30 Sınıf)")
    ax1.grid(axis="y")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    offsets = {
        "BiLSTM-HandOnly":     (-35,  3.2),
        "BiLSTM-Attn-Full":    (-30, -5.2),
        "CNN-BiGRU-Full":      (-55,  3.0),
        "TID-TinyFormer-Full": (-15,  2.8),
    }
    for m in ORDER:
        r = all_results[m]
        sz_fp32 = r["onnx"]["fp32_size_kb"]
        sz_int8 = r["onnx"]["int8_size_kb"]
        acc = r["test_acc"] * 100
        lat = r["onnx"]["latency_fp32_mean_ms"]
        ax2.scatter(sz_fp32, acc, s=r["params"] / 420.0, color=PALETTE[m], edgecolor="#0F172A", linewidth=1.3, zorder=5, alpha=0.92)
        if sz_int8 is not None and r.get("onnx_int8_test_acc") is not None:
            acc_i8 = r["onnx_int8_test_acc"] * 100
            ax2.scatter(sz_int8, acc_i8, s=75, marker="D", color=PALETTE[m], edgecolor="#0F172A", linewidth=1.0, zorder=6)
            ax2.annotate("", xy=(sz_int8 + 10, acc_i8), xytext=(sz_fp32 - 12, acc),
                         arrowprops=dict(arrowstyle="->", color=PALETTE[m], lw=1.1, ls="--", alpha=0.75))
        dx, dy = offsets[m]
        lbl = f"{m}\n{r['params']/1000:.1f}K param | {lat:.2f} ms"
        ax2.text(sz_fp32 + dx, acc + dy, lbl, fontsize=8.3, fontweight="bold" if m == best_model_name else "normal",
                 color="#0F172A", ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE[m], alpha=0.9))

    ax2.set_xlabel("ONNX Model Boyutu (KB) — Daire: FP32, Baklava: Dinamik INT8")
    ax2.set_ylabel("İşaretçiden Bağımsız Test Doğruluğu (%)")
    ax2.set_title("(b) Uç Cihaz Verimliliği: Boyut-Doğruluk-Gecikme Pareto Analizi")
    ax2.set_xlim(110, 740)
    ax2.set_ylim(60, 95)
    ax2.grid(True)
    fig.suptitle("TİD-Köprü — 4 Derin Öğrenme Mimarisinin Doğruluk ve Uç Cihaz Verimliliği Karşılaştırması", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(figures_dir / "fig1_model_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # --- ŞEKİL 2 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=250, gridspec_kw={"width_ratios": [1.0, 1.25]})
    groups = ["Genel\n(30 Sınıf)", "NMM-Duyarlı\n(15 Sınıf)", "Nötr Mimikli\n(15 Sınıf)"]
    gx = np.arange(len(groups))
    gw = 0.25
    m_ho, m_bf, m_tf = all_results["BiLSTM-HandOnly"], all_results["BiLSTM-Attn-Full"], all_results["TID-TinyFormer-Full"]
    v_ho = [m_ho["test_acc"] * 100, m_ho["nmm_subset_acc"] * 100, m_ho["neutral_subset_acc"] * 100]
    v_bf = [m_bf["test_acc"] * 100, m_bf["nmm_subset_acc"] * 100, m_bf["neutral_subset_acc"] * 100]
    v_tf = [m_tf["test_acc"] * 100, m_tf["nmm_subset_acc"] * 100, m_tf["neutral_subset_acc"] * 100]

    r1 = ax1.bar(gx - gw, v_ho, width=gw, label="BiLSTM-HandOnly (134D — NMM Yok)", color="#94A3B8", edgecolor="white")
    r2 = ax1.bar(gx,      v_bf, width=gw, label="BiLSTM-Attn-Full (158D — +NMM)",   color="#3B82F6", edgecolor="white")
    r3 = ax1.bar(gx + gw, v_tf, width=gw, label="TID-TinyFormer-Full (158D — Önerilen)", color="#0F766E", edgecolor="white")
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    gain_nmm = (m_tf["nmm_subset_acc"] - m_ho["nmm_subset_acc"]) * 100
    ax1.annotate(
        f"+{gain_nmm:.1f} puan\nNMM Kazanımı",
        xy=(1 + gw, v_tf[1] + 4.5), xytext=(1 - gw, v_tf[1] + 7.5),
        ha="center", fontsize=8.8, fontweight="bold", color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.25", fc="#CCFBF1", ec="#0F766E"),
    )
    ax1.set_xticks(gx)
    ax1.set_xticklabels(groups, fontsize=9.8)
    ax1.set_ylim(35, 106)
    ax1.set_ylabel("Test Doğruluğu (%)")
    ax1.set_title("(a) Modalite Ablasyonu: Sadece El vs El + Yüz Mimikleri")
    ax1.grid(axis="y")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.4)

    breakdown = exp_data.get("nmm_pair_breakdown", [])
    cls_labels = [f"{item['tr']} ({item['nmm_hint']})" for item in breakdown]
    ho_cls_acc = [item["hand_only_acc"] * 100 for item in breakdown]
    tf_cls_acc = [item["tinyformer_acc"] * 100 for item in breakdown]
    y_pos = np.arange(len(breakdown))
    for i in range(len(breakdown)):
        ax2.plot([ho_cls_acc[i], tf_cls_acc[i]], [y_pos[i], y_pos[i]], color="#0F766E", lw=2.3, alpha=0.65, zorder=3)
    ax2.scatter(ho_cls_acc, y_pos, s=75, color="#94A3B8", edgecolor="#334155", label="BiLSTM-HandOnly (Sadece El)", zorder=4)
    ax2.scatter(tf_cls_acc, y_pos, s=85, color="#0F766E", edgecolor="#0F172A", label="TID-TinyFormer-Full (El + NMM)", zorder=5)
    for i in range(len(breakdown)):
        diff = tf_cls_acc[i] - ho_cls_acc[i]
        ax2.text(min(max(ho_cls_acc[i], tf_cls_acc[i]) + 2.2, 101.5), y_pos[i], f"{diff:+.0f}%",
                 va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F766E" if diff >= 0 else "#DC2626")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cls_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Sınıf Bazlı Test Doğruluğu (%)")
    ax2.set_title("(b) Kritik NMM Minimal Çiftlerinde Doğruluk Artışı")
    ax2.grid(axis="x")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.4)
    fig.suptitle("TİD-Köprü — Yüz Mimikleri ve Baş Pozunun (NMM) İşaret Tanıma Doğruluğuna Etkisi", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(figures_dir / "fig2_nmm_ablation.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # --- ŞEKİL 3 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=250)
    for m in ORDER:
        h = all_results[m]["history"]
        eps = np.arange(1, len(h["val_acc"]) + 1)
        lw = 2.6 if m == best_model_name else 1.8
        ax1.plot(eps, [v * 100 for v in h["val_acc"]], label=f"{m} (Doğrulama)", color=PALETTE[m], lw=lw)
        ax1.plot(eps, [v * 100 for v in h["train_acc"]], color=PALETTE[m], lw=1.0, ls=":", alpha=0.55)
        ax2.plot(eps, h["val_loss"], label=f"{m} (Doğrulama)", color=PALETTE[m], lw=lw)
        ax2.plot(eps, h["train_loss"], color=PALETTE[m], lw=1.0, ls=":", alpha=0.55)
    ax1.set_xlabel("Epok (Epoch)")
    ax1.set_ylabel("Doğruluk (%)")
    ax1.set_title("(a) Doğrulama ve Eğitim Doğruluğu (Noktalı: Eğitim)")
    ax1.set_ylim(15, 102)
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)
    ax2.set_xlabel("Epok (Epoch)")
    ax2.set_ylabel("Çapraz Entropi Kaybı (Cross-Entropy Loss)")
    ax2.set_title("(b) Doğrulama ve Eğitim Kayıp Eğrileri (Noktalı: Eğitim)")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)
    fig.suptitle("TİD-Köprü — 4 Modelin İşaretçiden Bağımsız Eğitim Yakınsama Analizi", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(figures_dir / "fig3_training_curves.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # --- ŞEKİL 4 ---
    cm_best = np.array(exp_data["winning_confusion_matrix"], dtype=np.float32)
    cm_norm = cm_best / np.maximum(cm_best.sum(axis=1, keepdims=True), 1.0) * 100.0
    labels_tr = [c["gloss"] for c in TID_CLASSES]
    fig, ax = plt.subplots(figsize=(13.5, 11.5), dpi=250)
    sns.heatmap(
        cm_norm, ax=ax, cmap="YlGnBu", vmin=0, vmax=100,
        xticklabels=labels_tr, yticklabels=labels_tr,
        cbar_kws={"label": "Sınıf Bazlı Doğru Tahmin Oranı (%)", "shrink": 0.82},
        linewidths=0.35, linecolor="#E2E8F0", square=True,
    )
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm_norm[i, j]
            if val >= 10.0:
                ax.text(j + 0.5, i + 0.5, f"{val:.0f}", ha="center", va="center",
                        fontsize=7.0, fontweight="bold" if i == j else "normal",
                        color="white" if val >= 55.0 else "#0F172A")
    for sep in [12, 20]:
        ax.axhline(sep, color="#DC2626", lw=1.6, ls="--", alpha=0.8)
        ax.axvline(sep, color="#DC2626", lw=1.6, ls="--", alpha=0.8)
    ax.set_xlabel("Tahmin Edilen TİD Sınıfı", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Gerçek TİD Sınıfı", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"TİD-Köprü — {best_model_name} 30 Sınıflı Normalize Karmaşıklık Matrisi\n"
        f"(İşaretçiden Bağımsız Test: %{best_res['test_acc']*100:.2f} Doğruluk | %{best_res['macro_f1']*100:.2f} Macro-F1 | Kırmızı Çizgiler: Acil / Kamu / İletişim)",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    plt.xticks(rotation=55, ha="right", fontsize=8.3)
    plt.yticks(rotation=0, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig4_confusion_matrix.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="TİD-Köprü TÜBİTAK 2204-A Eğitim & ONNX Hattı")
    parser.add_argument("--mode", choices=["full", "export-winner-and-figures"], default="full")
    parser.add_argument("--custom-json", type=str, default=None, help="Opsiyonel özel web veri seti JSON yolu")
    parser.add_argument("--autsl-dir", type=str, default=None, help="Opsiyonel AUTSL video klasörü")
    parser.add_argument("--autsl-csv", type=str, default=None, help="Opsiyonel AUTSL etiket CSV yolu")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)

    X_all, y_all, signer_all = generate_stage1_kinematic_dataset(num_signers=12, samples_per_signer_class=15, seed=SEED)
    X_tr, y_tr = X_all[signer_all < 8], y_all[signer_all < 8]
    X_va, y_va = X_all[(signer_all >= 8) & (signer_all < 10)], y_all[(signer_all >= 8) & (signer_all < 10)]
    X_te, y_te = X_all[signer_all >= 10], y_all[signer_all >= 10]

    if args.mode == "export-winner-and-figures":
        exp_path = ARTIFACTS_DIR / "experiment_results.json"
        meta_path = ARTIFACTS_DIR / "model_meta.json"
        with open(exp_path, "r", encoding="utf-8") as f:
            exp_data = json.load(f)
        render_scientific_figures(exp_data, FIGURES_DIR)
        print("[OK] 4 yüksek çözünürlüklü TÜBİTAK grafiği ml/figures/ içine üretildi.")

        print(f"[BİLGİ] Kazanan TID-TinyFormer-Full yerel doğrulama & ONNX dışa aktarımı başlatılıyor ({device})...")
        out = train_single_model("TID-TinyFormer-Full", TIDTinyFormerFull, X_tr, y_tr, X_va, y_va, X_te, y_te, device, epochs=50, lr=2.0e-3)
        fp32_path = ARTIFACTS_DIR / "tid_model.onnx"
        int8_path = ARTIFACTS_DIR / "tid_model_int8.onnx"
        onnx_info = export_onnx_pair(out["model"], fp32_path, int8_path)
        fp32_acc = evaluate_onnx_accuracy(fp32_path, X_te, y_te)
        int8_acc = evaluate_onnx_accuracy(int8_path, X_te, y_te) if onnx_info["int8_verified"] else None

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["artifacts"]["fp32_size_bytes"] = os.path.getsize(fp32_path)
        meta["artifacts"]["fp32_sha256"] = sha256_file(fp32_path)
        meta["artifacts"]["int8_size_bytes"] = os.path.getsize(int8_path) if int8_path.exists() else None
        meta["artifacts"]["int8_sha256"] = sha256_file(int8_path) if int8_path.exists() else None
        meta["artifacts"]["local_verified_fp32_test_acc"] = round(fp32_acc, 4)
        meta["artifacts"]["local_verified_int8_test_acc"] = round(int8_acc, 4) if int8_acc is not None else None
        meta["artifacts"]["local_verified_max_abs_diff"] = onnx_info["max_abs_diff_fp32"]
        meta["artifacts"]["local_verified_cpu_fp32_mean_ms"] = onnx_info["latency_fp32_mean_ms"]
        meta["artifacts"]["local_verified_cpu_int8_mean_ms"] = onnx_info["latency_int8_mean_ms"]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[OK] tid_model.onnx      : {os.path.getsize(fp32_path):,} B | Acc: {fp32_acc*100:.2f}% | CPU: {onnx_info['latency_fp32_mean_ms']} ms | diff: {onnx_info['max_abs_diff_fp32']:.2e}")
        print(f"[OK] tid_model_int8.onnx : {os.path.getsize(int8_path):,} B | Acc: {int8_acc*100:.2f}% | CPU: {onnx_info['latency_int8_mean_ms']} ms")
        return

    # Tam 4 model eğitimi
    specs = [
        ("BiLSTM-HandOnly", BiLSTMHandOnly, 45, 1.8e-3),
        ("BiLSTM-Attn-Full", BiLSTMAttnFull, 45, 1.8e-3),
        ("CNN-BiGRU-Full", CNNBiGRUFull, 45, 1.8e-3),
        ("TID-TinyFormer-Full", TIDTinyFormerFull, 50, 2.0e-3),
    ]
    results, models_out = {}, {}
    for name, cls, ep, lr in specs:
        out = train_single_model(name, cls, X_tr, y_tr, X_va, y_va, X_te, y_te, device, epochs=ep, lr=lr)
        fp32_p = ARTIFACTS_DIR / f"{name}_fp32.onnx"
        int8_p = ARTIFACTS_DIR / f"{name}_int8.onnx"
        onnx_info = export_onnx_pair(out["model"], fp32_p, int8_p)
        m = out["metrics"]
        m["onnx_fp32_test_acc"] = round(evaluate_onnx_accuracy(fp32_p, X_te, y_te), 4)
        m["onnx_int8_test_acc"] = round(evaluate_onnx_accuracy(int8_p, X_te, y_te), 4) if onnx_info["int8_verified"] else None
        m["onnx"] = onnx_info
        results[name] = m
        models_out[name] = out
        print(f"[{name:20s}] Test Acc: {m['test_acc']*100:.2f}% | Macro-F1: {m['macro_f1']*100:.2f}% | NMM: {m['nmm_subset_acc']*100:.2f}%")

    winner = max([k for k in results if results[k]["uses_nmm"]], key=lambda k: (results[k]["test_acc"], results[k]["macro_f1"]))
    shutil.copy2(ARTIFACTS_DIR / f"{winner}_fp32.onnx", ARTIFACTS_DIR / "tid_model.onnx")
    if results[winner]["onnx"]["int8_verified"]:
        shutil.copy2(ARTIFACTS_DIR / f"{winner}_int8.onnx", ARTIFACTS_DIR / "tid_model_int8.onnx")

    focus_ids = [28, 29, 22, 23, 24, 25, 0, 9, 4, 10, 1, 7]
    breakdown = [{
        "id": cid, "gloss": TID_CLASSES[cid]["gloss"], "tr": TID_CLASSES[cid]["tr"], "nmm_hint": TID_CLASSES[cid]["nmm_hint"],
        "hand_only_acc": round(float(np.mean(models_out["BiLSTM-HandOnly"]["preds"][y_te == cid] == cid)), 4),
        "bilstm_full_acc": round(float(np.mean(models_out["BiLSTM-Attn-Full"]["preds"][y_te == cid] == cid)), 4),
        "tinyformer_acc": round(float(np.mean(models_out["TID-TinyFormer-Full"]["preds"][y_te == cid] == cid)), 4),
    } for cid in focus_ids]

    exp_payload = {
        "project": SCHEMA["project"],
        "winning_model": winner,
        "models": results,
        "nmm_pair_breakdown": breakdown,
        "winning_confusion_matrix": models_out[winner]["cm"].tolist(),
    }
    with open(ARTIFACTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(exp_payload, f, ensure_ascii=False, indent=2)
    render_scientific_figures(exp_payload, FIGURES_DIR)
    print(f"[TAMAMLANDI] Kazanan: {winner} -> ml/artifacts/ ve ml/figures/ güncellendi.")


if __name__ == "__main__":
    main()
