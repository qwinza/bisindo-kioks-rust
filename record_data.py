import os
import csv
import time
import math
import string
import platform
from collections import defaultdict
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import bisindo_engine

ALL_CLASSES = list(string.ascii_uppercase)  # A - Z (26 huruf)
SAMPLES_PER_CLASS = 120                     # ~6-8 detik per huruf (cukup dengan augmentasi)
COUNTDOWN_SECONDS = 3                       # Timer sebelum mulai merekam (persiapan 2 tangan)
LANDMARKER_PATH = "models/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype=np.uint8)

# 1. Setup perekam & cek progres CSV lama
recorder_name = input("Masukkan nama perekam (contoh: faris / el): ").strip().lower().replace(" ", "_") or "user"
cam_input = input("Index kamera (Enter untuk 0, MacBook dgn OBS coba 1): ").strip()
CAMERA_INDEX = int(cam_input) if cam_input.isdigit() else 0
OUTPUT_CSV = f"data/dataset_{recorder_name}.csv"

existing_data = defaultdict(list)
if os.path.exists(OUTPUT_CSV):
    with open(OUTPUT_CSV, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                existing_data[row[0]].append(row)

already_done = sorted(existing_data.keys())
missing_classes = [c for c in ALL_CLASSES if c not in existing_data]

if already_done:
    print(f"\nFile {OUTPUT_CSV} ditemukan!")
    print(f"Sudah terekam ({len(already_done)}): {', '.join(already_done)}")
    print(f"Belum terekam ({len(missing_classes)}): {', '.join(missing_classes) if missing_classes else 'Lengkap A-Z'}")

print("\nPilih mode rekaman:")
print("1. Lanjutkan huruf yang belum terekam (A-Z)")
print("2. Rekam huruf tertentu saja (contoh: J,M,N,Z)")
print("3. Rekam ulang semua A-Z dari awal")
mode = input("Pilihan [1/2/3] (Enter = 1): ").strip() or "1"

if mode == "1":
    target_classes = missing_classes if missing_classes else ALL_CLASSES
elif mode == "2":
    raw = input("Masukkan huruf dipisah koma (contoh: B,D,E,F): ").upper()
    target_classes = [c.strip() for c in raw.split(",") if c.strip() in ALL_CLASSES]
    if not target_classes:
        raise ValueError("Tidak ada huruf valid A-Z yang dimasukkan.")
else:
    existing_data.clear()
    target_classes = ALL_CLASSES

print(f"\nTarget sesi ini ({len(target_classes)} huruf): {', '.join(target_classes)}")

# 2. Setup MediaPipe Mode VIDEO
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

if platform.system() == "Darwin":
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
elif platform.system() == "Windows":
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(f"Webcam index {CAMERA_INDEX} gagal dibuka.")

os.makedirs("data", exist_ok=True)
current_rows = []
completed_new = {}
class_idx = 0
recording = False
countdown_end = None
last_ts = 0

print("Kontrol: [SPASI] Mulai timer 3 dtk / Pause | [R] Ulang huruf ini | [S] Lewati | [Q] Simpan progres & keluar")

try:
    while cap.isOpened() and class_idx < len(target_classes):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 360))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detect_rgb = cv2.LUT(rgb, GAMMA_LUT) if rgb.mean() < 100 else rgb

        now = time.perf_counter()
        ts = int(now * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=detect_rgb), ts
        )
        left_pts, right_pts = parse_hands(result)
        if result.hand_landmarks:
            draw_hands(frame, result.hand_landmarks)

        countdown_sec = 0
        if countdown_end is not None:
            remaining = countdown_end - now
            if remaining <= 0:
                countdown_end = None
                recording = True
            else:
                countdown_sec = max(1, math.ceil(remaining))

        target_label = target_classes[class_idx]
        if recording and (left_pts is not None or right_pts is not None):
            feats = bisindo_engine.extract_features(left_pts, right_pts)
            current_rows.append([target_label] + feats)
            if len(current_rows) >= SAMPLES_PER_CLASS:
                completed_new[target_label] = current_rows
                current_rows = []
                recording = False
                countdown_end = None
                class_idx += 1

        # UI Header
        cv2.rectangle(frame, (0, 0), (640, 74), (20, 20, 20), -1)
        if class_idx < len(target_classes):
            if countdown_sec > 0:
                status = f"TIMER {countdown_sec}..."
                color = (0, 220, 255)
            elif recording:
                status = "MEREKAM..."
                color = (0, 120, 255)
            else:
                status = "SIAP (SPASI)"
                color = (0, 255, 120)
            cv2.putText(
                frame,
                f"Huruf {target_classes[class_idx]} ({class_idx+1}/{len(target_classes)}) | [{len(current_rows)}/{SAMPLES_PER_CLASS}] {status}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
            )
            cv2.putText(
                frame,
                "SPASI: Timer 3s/Pause | R: Ulang | S: Lewati | Q: Simpan & Keluar",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1
            )

            if countdown_sec > 0:
                cd_text = str(countdown_sec)
                cd_font = cv2.FONT_HERSHEY_SIMPLEX
                (tw, th), _ = cv2.getTextSize(cd_text, cd_font, 4.0, 10)
                tx = (frame.shape[1] - tw) // 2
                ty = (frame.shape[0] + th) // 2 + 20
                cv2.putText(frame, cd_text, (tx, ty), cd_font, 4.0, (0, 0, 0), 16, cv2.LINE_AA)
                cv2.putText(frame, cd_text, (tx, ty), cd_font, 4.0, (0, 220, 255), 8, cv2.LINE_AA)

                hint = "Siapkan tangan..."
                (hw, _), _ = cv2.getTextSize(hint, cd_font, 0.8, 2)
                hx = (frame.shape[1] - hw) // 2
                hy = ty + 40
                cv2.putText(frame, hint, (hx, hy), cd_font, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, hint, (hx, hy), cd_font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("BISINDO A-Z Recorder (Rust Engine)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if recording:
                recording = False
            elif countdown_end is not None:
                countdown_end = None
            else:
                countdown_end = time.perf_counter() + COUNTDOWN_SECONDS
        elif key == ord('r'):
            current_rows = []
            recording = False
            countdown_end = None
        elif key == ord('s'):
            current_rows = []
            recording = False
            countdown_end = None
            class_idx += 1
        elif key == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

# Gabungkan data lama + huruf baru yang sudah selesai direkam penuh
if completed_new:
    for lbl, rows in completed_new.items():
        existing_data[lbl] = rows

    header = ["label"] + [f"f{i}" for i in range(122)]
    total_saved = 0
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for lbl in sorted(existing_data.keys()):
            writer.writerows(existing_data[lbl])
            total_saved += len(existing_data[lbl])

    print(f"Tersimpan {total_saved} sampel ({len(existing_data)} huruf) ke {OUTPUT_CSV}")
    print(f"Huruf baru selesai di sesi ini: {', '.join(sorted(completed_new.keys()))}")
else:
    print("Tidak ada huruf baru yang selesai direkam penuh. File tidak diubah.")
