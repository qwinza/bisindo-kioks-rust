import os
import csv
import math
import time
import platform
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import bisindo_engine

CLASSES = ['A', 'C', 'L', 'U', 'V', 'M', 'N', 'T']
SAMPLES_PER_CLASS = 150
COUNTDOWN_SECONDS = 3
LANDMARKER_PATH = "models/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype=np.uint8)

recorder_name = input("Masukkan nama perekam (contoh: budi): ").strip().lower().replace(" ", "_") or "user"
cam_input = input("Index kamera (Enter untuk 0, MacBook dengan OBS coba 1): ").strip()
CAMERA_INDEX = int(cam_input) if cam_input.isdigit() else 0
OUTPUT_CSV = f"data/dataset_{recorder_name}.csv"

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
    raise RuntimeError(f"Webcam index {CAMERA_INDEX} gagal dibuka. Coba index lain (0 atau 1).")

os.makedirs("data", exist_ok=True)
rows = []
class_idx = 0
collected = 0
recording = False
countdown_end = None
last_ts = 0

print(f"Rust Engine aktif | Output: {OUTPUT_CSV}")
print(f"Bentuk huruf di depan dada, lalu tekan SPASI untuk merekam (countdown {COUNTDOWN_SECONDS} detik).")

try:
    while cap.isOpened() and class_idx < len(CLASSES):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 360))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detect_rgb = cv2.LUT(rgb, GAMMA_LUT) if rgb.mean() < 100 else rgb

        ts = int(time.perf_counter() * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=detect_rgb), ts
        )
        left_pts, right_pts = parse_hands(result)
        if result.hand_landmarks:
            draw_hands(frame, result.hand_landmarks)

        countdown_remaining = None
        if countdown_end is not None:
            remaining = countdown_end - time.perf_counter()
            if remaining <= 0:
                countdown_end = None
                recording = True
            else:
                countdown_remaining = math.ceil(remaining)

        target_label = CLASSES[class_idx]
        if recording and (left_pts is not None or right_pts is not None):
            feats = bisindo_engine.extract_features(left_pts, right_pts)
            rows.append([target_label] + feats)
            collected += 1
            if collected >= SAMPLES_PER_CLASS:
                recording = False
                countdown_end = None
                collected = 0
                class_idx += 1

        cv2.rectangle(frame, (0, 0), (640, 72), (20, 20, 20), -1)
        if class_idx < len(CLASSES):
            if countdown_remaining is not None:
                status = f"MULAI DALAM {countdown_remaining}..."
                color = (0, 255, 255)
                cd_text = str(countdown_remaining)
                (tw, th), _ = cv2.getTextSize(cd_text, cv2.FONT_HERSHEY_SIMPLEX, 4.0, 8)
                cx = (640 - tw) // 2
                cy = 72 + (360 - 72 + th) // 2
                cv2.putText(frame, cd_text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 0, 0), 14)
                cv2.putText(frame, cd_text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 255, 255), 8)
            elif recording:
                status = "MEREKAM..."
                color = (0, 120, 255)
            else:
                status = "SIAP (Tekan SPASI)"
                color = (0, 255, 120)
            cv2.putText(frame, f"Target: {CLASSES[class_idx]} [{collected}/{SAMPLES_PER_CLASS}] - {status}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
            cv2.putText(frame, "SPASI: Rekam/Pause | R: Ulang huruf ini | Q: Keluar",
                        (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1)

        cv2.imshow("BISINDO Data Recorder (Rust Engine)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if recording:
                recording = False
            elif countdown_end is not None:
                countdown_end = None
            else:
                countdown_end = time.perf_counter() + COUNTDOWN_SECONDS
        elif key == ord('r') and class_idx < len(CLASSES):
            rows = [r for r in rows if r[0] != CLASSES[class_idx]]
            collected = 0
            recording = False
            countdown_end = None
        elif key == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

if rows:
    header = ["label"] + [f"f{i}" for i in range(122)]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Tersimpan {len(rows)} sampel ke {OUTPUT_CSV}")
