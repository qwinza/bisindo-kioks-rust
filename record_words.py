import os
import csv
import math
import time
import platform
from collections import defaultdict
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import bisindo_engine

ALL_WORDS = [
    "HALO", "APA_KABAR", "NAMA", "SAYA", "KAMU",
    "TERIMA_KASIH", "MAAF", "TOLONG", "MAKAN", "MINUM",
    "YA", "TIDAK", "DIAM",
]

# Panduan singkat di layar (sesuaikan jika referensi BISINDO tim berbeda)
WORD_GUIDES = {
    "HALO": "Lambaikan telapak tangan terbuka ke kiri-kanan di samping bahu.",
    "APA_KABAR": "Kepal/tekuk tangan lalu buka telapak di depan dada (sesuai acuan).",
    "NAMA": "Ketuk atau geser jari telunjuk & tengah kedua tangan di depan dada.",
    "SAYA": "Telapak tangan atau telunjuk menunjuk/menempel ke tengah dada sendiri.",
    "KAMU": "Arahkan telunjuk atau telapak tangan lurus ke depan (ke arah kamera).",
    "TERIMA_KASIH": "Sentuh dagu dengan ujung jari, lalu gerakan telapak terbuka ke depan.",
    "MAAF": "Tempelkan telapak tangan di dada/pipi atau gerakan memutar (sesuai acuan).",
    "TOLONG": "Satukan atau kepal tangan di telapak satunya lalu angkat ke depan.",
    "MAKAN": "Kuncupkan jari lalu gerakan menuju mulut 1-2 kali.",
    "MINUM": "Bentuk tangan seperti memegang gelas lalu miringkan ke arah mulut.",
    "YA": "Kepalan tangan di depan dada lalu anggukkan pergelangan ke bawah.",
    "TIDAK": "Arahkan jari ke depan/samping lalu kibaskan menolak.",
    "DIAM": "Tangan santai, turun, atau gerak biasa (bukan isyarat kata aktif).",
}

CLIPS_PER_WORD = 25          # 25 klip per kata
PREP_DURATION_SEC = 2.0      # Hitung mundur 2 -> 1 sebelum mulai rekam
CLIP_DURATION_SEC = 2.0      # Durasi 1 gerakan kata (harus sama dgn WORD_WINDOW_MS di app_kiosk.py)
SEQ_LEN = 20
WORD_FRAME_DIM = 35
LANDMARKER_PATH = "models/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype=np.uint8)


def resample_clip(frames_ts):
    """Resampling urutan (t_rel, feat_35) ke tepat 20 frame berbasis waktu."""
    t_end = max(frames_ts[-1][0], 1e-6)
    flat = []
    for k in range(SEQ_LEN):
        target_t = (k / (SEQ_LEN - 1)) * t_end
        best_feat = min(frames_ts, key=lambda x: abs(x[0] - target_t))[1]
        flat.extend(best_feat)
    return flat


def parse_hands(result):
    left_pts, right_pts = None, None
    if result.hand_landmarks and result.handedness:
        for lm_list, hd_list in zip(result.hand_landmarks, result.handedness):
            pts = [(float(lm.x), float(lm.y)) for lm in lm_list]
            side = hd_list[0].category_name
            if side == "Left" and left_pts is None:
                left_pts = pts
            elif side == "Right" and right_pts is None:
                right_pts = pts
            elif left_pts is None:
                left_pts = pts
            elif right_pts is None:
                right_pts = pts
    return left_pts, right_pts


def draw_hands(frame, hand_landmarks_list):
    h, w, _ = frame.shape
    for hand in hand_landmarks_list:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], (0, 255, 180), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (255, 80, 0), -1)


def draw_framing_guide(canvas):
    """Kotak panduan agar wajah & dada masuk ke frame kamera."""
    cv2.rectangle(canvas, (260, 142), (700, 526), (90, 175, 110), 1)
    cv2.ellipse(canvas, (480, 245), (58, 72), 0, 0, 360, (90, 175, 110), 1)
    cv2.putText(
        canvas,
        "Posisikan wajah & dada di dalam kotak ini",
        (305, 514), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 220, 140), 1
    )


recorder_name = input("Masukkan nama perekam (contoh: faris / el): ").strip().lower().replace(" ", "_") or "user"
cam_input = input("Index kamera (Enter untuk 0, MacBook dgn OBS coba 1): ").strip()
CAMERA_INDEX = int(cam_input) if cam_input.isdigit() else 0
OUTPUT_CSV = f"data_words/words_{recorder_name}.csv"

existing_data = defaultdict(list)
if os.path.exists(OUTPUT_CSV):
    with open(OUTPUT_CSV, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                existing_data[row[0]].append(row)

already_done = sorted(existing_data.keys())
missing_words = [w for w in ALL_WORDS if w not in existing_data]

if already_done:
    print(f"\nFile {OUTPUT_CSV} ditemukan!")
    print(f"Sudah terekam ({len(already_done)}): {', '.join(already_done)}")
    print(f"Belum terekam ({len(missing_words)}): {', '.join(missing_words) if missing_words else 'Lengkap'}")

print("\nPilih mode rekaman:")
print("1. Lanjutkan kata yang belum terekam")
print("2. Rekam kata tertentu saja (contoh: HALO,MAAF,DIAM)")
print("3. Rekam ulang semua kata")
mode = input("Pilihan [1/2/3] (Enter = 1): ").strip() or "1"

if mode == "1":
    target_words = missing_words if missing_words else ALL_WORDS
elif mode == "2":
    raw = input("Masukkan kata dipisah koma (pakai _ untuk spasi): ").upper()
    target_words = [w.strip().replace(" ", "_") for w in raw.split(",") if w.strip()]
    if not target_words:
        raise ValueError("Tidak ada kata yang dimasukkan.")
else:
    existing_data.clear()
    target_words = ALL_WORDS

base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
detector = vision.HandLandmarker.create_from_options(options)

if platform.system() == "Darwin":
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
elif platform.system() == "Windows":
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(f"Webcam index {CAMERA_INDEX} gagal dibuka.")

os.makedirs("data_words", exist_ok=True)
completed_new = {}
current_clips = []
word_idx = 0

state = "IDLE"  # IDLE -> PREP -> REC
state_start = 0.0
burst_mode = False
clip_frames = []
status_msg = "Atur kamera agar wajah & dada terlihat, lalu tekan SPASI"
status_col = (220, 220, 220)
last_ts = 0

try:
    while cap.isOpened() and word_idx < len(target_words):
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        frame = cv2.flip(frame, 1)

        # Deteksi ringan di 640x360, tampilan lega di 960x540
        small = cv2.resize(frame, (640, 360))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        detect_rgb = cv2.LUT(rgb, GAMMA_LUT) if rgb.mean() < 100 else rgb

        ts = int(now * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=detect_rgb), ts
        )
        left_pts, right_pts = parse_hands(result)

        target_word = target_words[word_idx]

        # State machine perekaman klip
        if state == "PREP":
            elapsed_prep = now - state_start
            if elapsed_prep >= PREP_DURATION_SEC:
                state = "REC"
                state_start = now
                clip_frames = []
                status_msg = "Lakukan gerakan dari awal sampai bar penuh!"
                status_col = (120, 200, 255)
        elif state == "REC":
            elapsed = now - state_start
            if left_pts is not None or right_pts is not None:
                feat = bisindo_engine.extract_word_frame(left_pts, right_pts)
                clip_frames.append((elapsed, feat))

            if elapsed >= CLIP_DURATION_SEC:
                if len(clip_frames) >= 8:
                    flat = resample_clip(clip_frames)
                    current_clips.append([target_word] + flat)
                    status_msg = f"Klip #{len(current_clips)} tersimpan ({len(clip_frames)} frame)"
                    status_col = (100, 255, 140)
                else:
                    status_msg = "Gagal: tangan tidak terlihat (<8 frame). Pastikan tangan di depan dada."
                    status_col = (90, 120, 255)

                if len(current_clips) >= CLIPS_PER_WORD:
                    completed_new[target_word] = current_clips
                    current_clips = []
                    word_idx += 1
                    state = "IDLE"
                    burst_mode = False
                    status_msg = "Kata selesai! Siap lanjut ke kata berikutnya."
                    status_col = (100, 255, 140)
                elif burst_mode:
                    state = "PREP"
                    state_start = now
                    status_msg = "Bersiap klip berikutnya..."
                    status_col = (0, 220, 255)
                else:
                    state = "IDLE"

        # Render UI 960x540
        canvas = cv2.resize(frame, (960, 540))
        if state != "REC":
            draw_framing_guide(canvas)
        if result.hand_landmarks:
            draw_hands(canvas, result.hand_landmarks)

        # Panel Header (tinggi 128 px)
        cv2.rectangle(canvas, (0, 0), (960, 128), (20, 20, 24), -1)
        if word_idx < len(target_words):
            guide_text = WORD_GUIDES.get(target_word, "Lakukan gerakan sesuai kesepakatan tim.")

            if state == "REC":
                elapsed = now - state_start
                rem = max(0.0, CLIP_DURATION_SEC - elapsed)
                ratio = min(1.0, elapsed / CLIP_DURATION_SEC)
                cv2.rectangle(canvas, (0, 122), (int(960 * ratio), 128), (0, 80, 255), -1)
                cv2.rectangle(canvas, (2, 2), (957, 537), (0, 80, 255), 5)
                badge, col = f"MEREKAM! Sisa {rem:.1f} dtk", (0, 110, 255)
            elif state == "PREP":
                rem_prep = max(0.0, PREP_DURATION_SEC - (now - state_start))
                count_str = str(max(1, int(math.ceil(rem_prep))))
                badge, col = f"BERSIAP... {count_str}", (0, 220, 255)
                # Angka hitung mundur besar di tengah layar
                cv2.putText(canvas, count_str, (448, 355), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 0, 0), 14)
                cv2.putText(canvas, count_str, (448, 355), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 220, 255), 7)
            else:
                badge, col = "SIAP (SPASI / B)", (0, 255, 130)

            burst_tag = " [BURST]" if burst_mode else ""
            cv2.putText(
                canvas,
                f"Kata: {target_word.replace('_', ' ')} ({word_idx+1}/{len(target_words)}) [{len(current_clips)}/{CLIPS_PER_WORD}]{burst_tag}",
                (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2
            )
            cv2.putText(
                canvas,
                f"Panduan: {guide_text}",
                (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 235, 255), 1
            )
            cv2.putText(
                canvas,
                f"{badge}  |  {status_msg}",
                (18, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_col, 1
            )
            cv2.putText(
                canvas,
                "SPASI: 1 Klip  |  B: Burst ON/OFF  |  R: Ulang Kata  |  S: Lewati  |  Q: Simpan & Keluar",
                (18, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (175, 175, 175), 1
            )

        cv2.imshow("BISINDO Word Clip Recorder (Rust Engine)", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and state == "IDLE":
            state = "PREP"
            state_start = now
            status_msg = "Bersiap melakukan gerakan..."
            status_col = (0, 220, 255)
        elif key == ord('b'):
            burst_mode = not burst_mode
            if burst_mode and state == "IDLE":
                state = "PREP"
                state_start = now
                status_msg = "Burst ON - bersiap klip berikutnya..."
                status_col = (0, 220, 255)
        elif key == ord('r'):
            current_clips = []
            state = "IDLE"
            burst_mode = False
            status_msg = "Kata diulang dari 0."
            status_col = (220, 220, 220)
        elif key == ord('s'):
            current_clips = []
            state = "IDLE"
            burst_mode = False
            status_msg = "Kata dilewati."
            status_col = (220, 220, 220)
            word_idx += 1
        elif key == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

if completed_new:
    for lbl, rows in completed_new.items():
        existing_data[lbl] = rows

    header = ["label"] + [f"f{i}" for i in range(SEQ_LEN * WORD_FRAME_DIM)]
    total_saved = 0
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for lbl in sorted(existing_data.keys()):
            writer.writerows(existing_data[lbl])
            total_saved += len(existing_data[lbl])

    print(f"Tersimpan {total_saved} klip ({len(existing_data)} kata) ke {OUTPUT_CSV}")
    print(f"Kata baru selesai: {', '.join(sorted(completed_new.keys()))}")
else:
    print("Tidak ada kata baru yang selesai direkam penuh. File tidak diubah.")
