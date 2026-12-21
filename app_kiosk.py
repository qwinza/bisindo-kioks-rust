import json
import time
import queue
import platform
import threading
import subprocess
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import bisindo_engine

ONNX_PATH = "models/bisindo_mlp.onnx"
LABELS_PATH = "models/labels.json"
LANDMARKER_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 1
USE_VIRTUAL_CAM = False  # Ubah ke True saat demo di Zoom / Google Meet

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype=np.uint8)

# 1. Load Rust Inference Engine
with open(LABELS_PATH, "r") as f:
    CLASSES = json.load(f)

engine = bisindo_engine.BisindoEngine(
    ONNX_PATH,
    CLASSES,
    window_size=6,
    conf_threshold=0.75,
    stable_frames=4,
    cooldown_sec=2.0,
)
print(f"Rust Engine siap ({len(CLASSES)} kelas): {CLASSES}")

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

# 3. Worker TTS Async (macOS native `say`)
tts_queue = queue.Queue(maxsize=1)

def tts_worker():
    is_mac = platform.system() == "Darwin"
    while True:
        text = tts_queue.get()
        if text is None:
            break
        if is_mac:
            subprocess.run(["say", text], check=False)
        tts_queue.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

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

# 4. Loop Kamera Real-Time
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    raise RuntimeError("Webcam tidak dapat dibuka.")

vcam = None
if USE_VIRTUAL_CAM:
    import pyvirtualcam
    vcam = pyvirtualcam.Camera(width=1280, height=720, fps=24)
    print(f"Virtual Camera aktif di: {vcam.device}")

prev_time = time.perf_counter()
last_ts = 0

print("Kiosk berjalan! Tekan 'q' untuk berhenti.")

try:
    while cap.isOpened():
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

        # Ekstraksi fitur + Inferensi ONNX + Smoothing dijalankan di Rust
        label, conf, infer_ms, should_speak = engine.predict_step(left_pts, right_pts)

        if should_speak and not tts_queue.full():
            tts_queue.put(label)

        now = time.perf_counter()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Overlay Header
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 72), (20, 20, 20), -1)
        cv2.putText(frame, f"Isyarat: {label} ({conf * 100:.1f}%)",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
        cv2.putText(frame, f"FPS: {fps:.1f} | Rust ONNX: {infer_ms:.2f} ms | Mode: Python+Rust",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        if vcam is not None:
            vcam_frame = cv2.resize(frame, (vcam.width, vcam.height))
            vcam.send(cv2.cvtColor(vcam_frame, cv2.COLOR_BGR2RGB))
            vcam.sleep_until_next_frame()

        cv2.imshow("BISINDO Kiosk (Python + Rust ONNX)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    if vcam is not None:
        vcam.close()
    cv2.destroyAllWindows()
    tts_queue.put(None)
