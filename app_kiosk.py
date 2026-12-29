import os
import json
import time
import queue
import argparse
import platform
import threading
import subprocess
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import bisindo_engine

# ================= KONFIGURASI =================
USE_VIRTUAL_CAM_DEFAULT = False  # Bisa juga diaktifkan lewat: python app_kiosk.py --vcam

LANDMARKER_PATH = "models/hand_landmarker.task"
CHAR_ONNX_PATH = "models/bisindo_mlp.onnx"
CHAR_LABELS_PATH = "models/labels.json"
WORD_ONNX_PATH = "models/bisindo_words.onnx"
WORD_LABELS_PATH = "models/word_labels.json"

# Parameter Mode Eja (A-Z)
CHAR_CONF_THRESHOLD = 0.60
CHAR_STABLE_FRAMES = 6
CHAR_COOLDOWN_SEC = 1.6

# Parameter Mode Kata Dinamis
WORD_WINDOW_MS = 2000
WORD_CONF_THRESHOLD = 0.72
WORD_STABLE_FRAMES = 3
WORD_COOLDOWN_SEC = 1.8

# Parameter Perangkai Kalimat
AUTO_SPACE_SEC = 1.5        # Jeda tangan turun untuk spasi otomatis (Mode Eja)
AUTO_SPEAK_SEC = 3.5        # Jeda tangan turun untuk baca kalimat otomatis
# ===============================================

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype=np.uint8)


class AsyncTTS:
    """TTS asinkron lintas OS agar tidak memblokir FPS kamera."""
    def __init__(self):
        self.q = queue.Queue()
        self.os_name = platform.system()
        self.mac_voice = self._detect_mac_voice() if self.os_name == "Darwin" else None
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _detect_mac_voice(self):
        try:
            out = subprocess.check_output(["say", "-v", "?"], text=True, stderr=subprocess.DEVNULL)
            if "Damayanti" in out:
                return "Damayanti"
        except Exception:
            pass
        return None

    def speak(self, text: str):
        clean = " ".join(text.strip().split())
        if clean:
            self.q.put(clean)

    def _loop(self):
        while True:
            text = self.q.get()
            if text is None:
                break
            try:
                if self.os_name == "Darwin":
                    cmd = ["say", "-r", "175"]
                    if self.mac_voice:
                        cmd += ["-v", self.mac_voice]
                    cmd.append(text)
                    subprocess.run(cmd, check=False)
                elif self.os_name == "Windows":
                    safe = text.replace("'", "''")
                    ps = (
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.Speak('{safe}')"
                    )
                    subprocess.run(["powershell", "-Command", ps], check=False)
                else:
                    subprocess.run(["espeak-ng", "-v", "id", text], check=False)
            except Exception as e:
                print(f"[TTS Error] {e}")
            finally:
                self.q.task_done()

    def stop(self):
        self.q.put(None)



def open_camera(cam_index=None):
    os_name = platform.system()

    # Prioritaskan kamera eksternal (index 1)
    candidates = [cam_index] if cam_index is not None else [1, 2, 0]

    for idx in candidates:
        if os_name == "Windows":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        elif os_name == "Darwin":
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            # Atur resolusi kamera
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            ret, frame = cap.read()

            if ret and frame is not None:
                print(f"[INFO] Kamera berhasil dibuka!")
                print(f"[INFO] Camera Index: {idx}")
                print(f"[INFO] Resolusi: {frame.shape[1]}x{frame.shape[0]}")

                return cap

        cap.release()

    raise RuntimeError(
        f"Kamera gagal dibuka. Index yang dicoba: {candidates}"
    )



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


def main():
    parser = argparse.ArgumentParser(description="BISINDO Dual-Mode Kiosk (Python + Rust)")
    parser.add_argument("--cam", type=int, default=None, help="Index kamera manual (contoh: 0 atau 1)")
    parser.add_argument("--vcam", action="store_true", help="Aktifkan output OBS Virtual Camera")
    args = parser.parse_args()

    use_vcam = args.vcam or USE_VIRTUAL_CAM_DEFAULT

    # 1. Muat mesin Mode Eja (A-Z) jika tersedia
    char_engine = None
    if os.path.exists(CHAR_ONNX_PATH) and os.path.exists(CHAR_LABELS_PATH):
        with open(CHAR_LABELS_PATH, "r") as f:
            char_classes = json.load(f)
        char_engine = bisindo_engine.BisindoEngine(
            CHAR_ONNX_PATH,
            char_classes,
            window_size=6,
            conf_threshold=CHAR_CONF_THRESHOLD,
            stable_frames=CHAR_STABLE_FRAMES,
            cooldown_sec=CHAR_COOLDOWN_SEC,
        )
        print(f"Engine Eja A-Z siap ({len(char_classes)} kelas statis + J, Z dinamis)")

    # 2. Muat mesin Mode Kata Dinamis jika tersedia
    word_engine = None
    if os.path.exists(WORD_ONNX_PATH) and os.path.exists(WORD_LABELS_PATH):
        with open(WORD_LABELS_PATH, "r") as f:
            word_classes = json.load(f)
        word_engine = bisindo_engine.BisindoWordEngine(
            WORD_ONNX_PATH,
            word_classes,
            window_ms=WORD_WINDOW_MS,
            conf_threshold=WORD_CONF_THRESHOLD,
            stable_frames=WORD_STABLE_FRAMES,
            cooldown_sec=WORD_COOLDOWN_SEC,
        )
        print(f"Engine Kata Dinamis siap ({len(word_classes)} kelas)")

    if char_engine is None and word_engine is None:
        raise FileNotFoundError("Belum ada model ONNX di folder models/. Jalankan train_onnx.py atau train_words_onnx.py dulu.")

    # Default masuk ke Mode Kata jika sudah tersedia, selain itu Mode Eja
    mode = "KATA" if word_engine is not None else "EJA"

    tts = AsyncTTS()
    if platform.system() == "Darwin":
        if tts.mac_voice:
            print(f"TTS macOS aktif: {tts.mac_voice}")
        else:
            print("Suara 'Damayanti' belum terunduh, memakai suara default macOS.")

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
    cap = open_camera(args.cam)

    vcam = None
    if use_vcam:
        import pyvirtualcam
        vcam = pyvirtualcam.Camera(width=960, height=540, fps=30)
        print(f"Virtual Camera aktif: {vcam.device}")

    # State kalimat & UI
    sentence = ""
    last_spoken = "-"
    auto_speak_enabled = True
    neutral_since = None
    space_inserted = False
    flash_until = 0.0
    notice_text = ""
    notice_until = 0.0

    last_ts = 0
    prev_t = time.perf_counter()
    fps = 0.0

    print("Kontrol: [M] Ganti Mode | [ENTER] Baca | [BACKSPACE] Hapus | [TAB] Spasi | [C] Reset | [A] Auto-Speak | [Q] Keluar")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            fps = 0.85 * fps + 0.15 * (1.0 / max(dt, 1e-6)) if fps > 0 else (1.0 / max(dt, 1e-6))

            frame = cv2.flip(frame, 1)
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

            # Inferensi sesuai mode aktif
            if mode == "KATA":
                label, conf, infer_ms, committed = word_engine.predict_step(left_pts, right_pts)
                display_label = label.replace("_", " ")
            else:
                label, conf, infer_ms, committed = char_engine.predict_step(left_pts, right_pts)
                display_label = label

            # Masukkan hasil ke buffer kalimat
            if committed and label not in ("Netral", "...", "DIAM"):
                if mode == "KATA":
                    word_clean = label.replace("_", " ")
                    if sentence and not sentence.endswith(" "):
                        sentence += " "
                    sentence += word_clean + " "
                else:
                    sentence += label
                neutral_since = None
                space_inserted = sentence.endswith(" ")
                flash_until = now + 0.25

            # Logika spasi & baca otomatis saat tangan diturunkan (Netral)
            if label == "Netral":
                if sentence.strip():
                    if neutral_since is None:
                        neutral_since = now
                        space_inserted = sentence.endswith(" ")

                    elapsed_neutral = now - neutral_since

                    if mode == "EJA" and not space_inserted and elapsed_neutral >= AUTO_SPACE_SEC:
                        sentence += " "
                        space_inserted = True

                    if auto_speak_enabled and elapsed_neutral >= AUTO_SPEAK_SEC:
                        spoken = sentence.strip()
                        if spoken:
                            tts.speak(spoken)
                            last_spoken = spoken
                        sentence = ""
                        neutral_since = None
                        space_inserted = False
            else:
                neutral_since = None

            # Render UI Kiosk (960x540)
            canvas = cv2.resize(frame, (960, 540))
            if result.hand_landmarks:
                draw_hands(canvas, result.hand_landmarks)

            # --- Panel Atas ---
            cv2.rectangle(canvas, (0, 0), (960, 84), (20, 20, 24), -1)
            label_color = (0, 255, 255) if now < flash_until else (0, 255, 140)
            if label in ("...", "DIAM"):
                label_color = (180, 180, 180)
            elif label == "Netral":
                label_color = (140, 200, 255)

            cv2.putText(
                canvas,
                f"Isyarat: {display_label} ({conf * 100:.1f}%)",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, label_color, 2
            )
            auto_str = "ON" if auto_speak_enabled else "OFF"
            cv2.putText(
                canvas,
                f"FPS: {fps:.1f} | Rust ONNX: {infer_ms:.2f} ms | Auto-Speak [A]: {auto_str}",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (210, 210, 210), 1
            )

            # Badge Mode di kanan atas
            badge_bg = (190, 95, 20) if mode == "KATA" else (35, 130, 65)
            badge_txt = "MODE: KATA" if mode == "KATA" else "MODE: EJA A-Z"
            cv2.rectangle(canvas, (725, 16), (942, 58), badge_bg, -1)
            cv2.putText(canvas, badge_txt, (740, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

            # Notifikasi sementara (misal saat ganti mode / model kata belum ada)
            if now < notice_until and notice_text:
                cv2.rectangle(canvas, (20, 96), (620, 130), (35, 35, 45), -1)
                cv2.putText(canvas, notice_text, (32, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)

            # --- Panel Bawah: Buffer Kalimat ---
            cv2.rectangle(canvas, (0, 412), (960, 540), (20, 20, 24), -1)

            if neutral_since is not None and sentence.strip():
                elapsed = now - neutral_since
                target_t = AUTO_SPEAK_SEC if auto_speak_enabled else AUTO_SPACE_SEC
                ratio = min(1.0, elapsed / target_t)
                bar_color = (0, 180, 255) if (mode == "EJA" and elapsed < AUTO_SPACE_SEC) else (0, 220, 120)
                cv2.rectangle(canvas, (0, 412), (int(960 * ratio), 418), bar_color, -1)

            display_text = sentence[-38:]
            cursor = "_" if int(now * 2) % 2 == 0 else " "
            cv2.putText(
                canvas,
                f"Kalimat: {display_text}{cursor}",
                (20, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.98, (255, 255, 255), 2
            )
            cv2.putText(
                canvas,
                f"Terakhir diucapkan: {last_spoken[-55:]}",
                (20, 496), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 230, 180), 1
            )
            cv2.putText(
                canvas,
                "[M] Mode Kata/Eja | [ENTER] Baca | [BKSP] Hapus | [TAB] Spasi | [C] Reset | [A] Auto | [Q] Keluar",
                (20, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1
            )

            if vcam is not None:
                vcam.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                vcam.sleep_until_next_frame()

            cv2.imshow("BISINDO Dual-Mode Kiosk (Python + Rust)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                if mode == "EJA":
                    if word_engine is not None:
                        mode = "KATA"
                        word_engine.reset()
                        if sentence and not sentence.endswith(" "):
                            sentence += " "
                        notice_text = "Pindah ke MODE KATA (Dinamis)"
                        notice_until = now + 2.0
                    else:
                        notice_text = "Model Kata belum ada. Jalankan record_words.py & train_words_onnx.py dulu."
                        notice_until = now + 3.0
                else:
                    if char_engine is not None:
                        mode = "EJA"
                        word_engine.reset()
                        notice_text = "Pindah ke MODE EJA (A-Z)"
                        notice_until = now + 2.0
                    else:
                        notice_text = "Model Eja A-Z belum ada. Jalankan train_onnx.py dulu."
                        notice_until = now + 3.0
                neutral_since = None
            elif key in (13, 10):  # ENTER
                spoken = sentence.strip()
                if spoken:
                    tts.speak(spoken)
                    last_spoken = spoken
                    sentence = ""
                    neutral_since = None
            elif key in (8, 127):  # BACKSPACE
                if mode == "KATA":
                    parts = sentence.rstrip().split(" ")
                    sentence = (" ".join(parts[:-1]) + " ") if len(parts) > 1 else ""
                else:
                    sentence = sentence[:-1]
                neutral_since = None
            elif key == 9:  # TAB
                if sentence and not sentence.endswith(" "):
                    sentence += " "
                neutral_since = None
            elif key == ord('c'):
                sentence = ""
                neutral_since = None
                if word_engine is not None:
                    word_engine.reset()
            elif key == ord('a'):
                auto_speak_enabled = not auto_speak_enabled
                neutral_since = None
    finally:
        tts.stop()
        cap.release()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
