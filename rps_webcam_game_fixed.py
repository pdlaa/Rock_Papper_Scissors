from __future__ import annotations

from collections import Counter, deque
from math import ceil
from pathlib import Path
import random
import sys
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "weights" / "best.pt"
TASK_DIR = BASE_DIR / "models"
HAND_TASK_PATH = TASK_DIR / "hand_landmarker.task"
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.50
INFERENCE_EVERY_N_FRAMES = 2
SMOOTHING_WINDOW = 5
ROUND_COUNTDOWN_SECONDS = 3.0

CHOICES = {"rock", "paper", "scissors"}
BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
CHOICE_LABELS = {"rock": "BATU", "paper": "KERTAS", "scissors": "GUNTING"}

# MediaPipe Hands landmark connections, 21 points indexed 0..20.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_hand_model() -> None:
    """Download the official MediaPipe hand-landmarker model if needed."""
    if HAND_TASK_PATH.exists() and HAND_TASK_PATH.stat().st_size > 1_000_000:
        return

    TASK_DIR.mkdir(parents=True, exist_ok=True)
    print("Mengunduh model deteksi tangan MediaPipe (sekali saja)...")
    temp_path = HAND_TASK_PATH.with_suffix(".download")
    try:
        urlretrieve(HAND_TASK_URL, temp_path)
        if not temp_path.exists() or temp_path.stat().st_size < 1_000_000:
            raise RuntimeError("File model unduhan terlalu kecil atau kosong.")
        temp_path.replace(HAND_TASK_PATH)
        print(f"Model deteksi tangan disimpan di: {HAND_TASK_PATH}")
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Gagal mengunduh model MediaPipe. Periksa koneksi internet, lalu coba lagi.\n"
            f"URL model resmi: {HAND_TASK_URL}\nDetail: {exc}"
        ) from exc


def open_camera() -> cv2.VideoCapture:
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Webcam tidak dapat dibuka. Tutup aplikasi lain yang memakai kamera, "
            "periksa izin kamera Windows, atau coba indeks kamera lain."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


def make_hand_crop(frame, landmarks):
    """Crop a padded square around MediaPipe normalized hand landmarks."""
    height, width = frame.shape[:2]
    xs = [float(point.x) * width for point in landmarks]
    ys = [float(point.y) * height for point in landmarks]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max_x - min_x
    span_y = max_y - min_y

    # Add generous margin so YOLO sees the full fingers and palm.
    side = int(max(span_x, span_y) * 1.9)
    side = max(side, 120)
    side = min(side, max(width, height))

    center_x = int((min_x + max_x) / 2)
    center_y = int((min_y + max_y) / 2)
    left = center_x - side // 2
    top = center_y - side // 2
    right = left + side
    bottom = top + side

    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(width, right)
    src_bottom = min(height, bottom)
    crop = frame[src_top:src_bottom, src_left:src_right]
    if crop.size == 0:
        return None, None

    pad_left = src_left - left
    pad_top = src_top - top
    pad_right = right - src_right
    pad_bottom = bottom - src_bottom
    if any(v > 0 for v in (pad_left, pad_top, pad_right, pad_bottom)):
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_REFLECT_101,
        )

    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    box = (
        max(0, int(min_x)), max(0, int(min_y)),
        min(width - 1, int(max_x)), min(height - 1, int(max_y)),
    )
    return crop, box


def draw_hand(frame, landmarks) -> None:
    """Draw the detected hand skeleton without relying on removed legacy APIs."""
    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 220, 255), 2, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1, cv2.LINE_AA)


def play_round(player_choice: str) -> tuple[str, str, str]:
    ai_choice = random.choice(sorted(CHOICES))
    return resolve_round(player_choice, ai_choice)


def resolve_round(player_choice: str, ai_choice: str) -> tuple[str, str, str]:
    if player_choice == ai_choice:
        outcome = "DRAW"
    elif BEATS[player_choice] == ai_choice:
        outcome = "PLAYER WINS"
    else:
        outcome = "AI WINS"
    return ai_choice, outcome, f"You: {player_choice.upper()} | AI: {ai_choice.upper()} | {outcome}"


def choose_ai_move(player_history: list[str]) -> str:
    """Counter the player's most common previous move, with some unpredictability."""
    if len(player_history) < 2 or random.random() < 0.30:
        return random.choice(sorted(CHOICES))

    counts = Counter(player_history)
    most_common_count = max(counts.values())
    frequent_moves = [move for move, count in counts.items() if count == most_common_count]
    predicted_move = random.choice(frequent_moves)
    return next(move for move, beaten_move in BEATS.items() if beaten_move == predicted_move)


def draw_choice_hand(frame, center: tuple[int, int], choice: str, size: int = 1) -> None:
    """Draw a simple colored glove silhouette for the AI's revealed move."""
    cx, cy = center
    color = (225, 190, 125)
    outline = (255, 239, 215)

    if choice == "rock":
        cv2.rectangle(frame, (cx - 25 * size, cy - 9 * size),
                      (cx + 25 * size, cy + 23 * size), color, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy - 8 * size), (25 * size, 18 * size),
                    0, 180, 360, color, -1, cv2.LINE_AA)
        for offset in (-18, -6, 6, 18):
            cv2.circle(frame, (cx + offset * size, cy - 10 * size),
                       7 * size, outline, 1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx - 20 * size, cy + 8 * size),
                    (8 * size, 13 * size), 45, 0, 300, outline, 3 * size, cv2.LINE_AA)
        cv2.line(frame, (cx - 17 * size, cy + 22 * size),
                 (cx + 17 * size, cy + 22 * size), outline, 2 * size, cv2.LINE_AA)
    elif choice == "paper":
        points = [
            (-21, 28), (-23, 2), (-22, -26), (-14, -29), (-9, 2),
            (-6, -42), (3, -43), (8, 0), (12, -39), (21, -39),
            (24, 1), (29, -26), (38, -23), (37, 9), (29, 30),
        ]
        polygon = [(cx + x * size, cy + y * size) for x, y in points]
        polygon = np.array(polygon, dtype="int32")
        cv2.fillPoly(frame, [polygon], color, cv2.LINE_AA)
        cv2.polylines(frame, [polygon], True, outline, 2 * size, cv2.LINE_AA)
        for offset in (-14, -2, 14, 30):
            cv2.line(frame, (cx + offset * size, cy - 19 * size),
                     (cx + offset * size, cy - 2 * size), outline, size, cv2.LINE_AA)
    elif choice == "scissors":
        cv2.ellipse(frame, (cx, cy + 15 * size), (22 * size, 18 * size),
                    0, 180, 360, color, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - 8 * size, cy + 8 * size),
                 (cx - 28 * size, cy - 34 * size), color, 12 * size, cv2.LINE_AA)
        cv2.line(frame, (cx + 8 * size, cy + 8 * size),
                 (cx + 28 * size, cy - 34 * size), color, 12 * size, cv2.LINE_AA)
        cv2.line(frame, (cx - 8 * size, cy + 8 * size),
                 (cx - 28 * size, cy - 34 * size), outline, 2 * size, cv2.LINE_AA)
        cv2.line(frame, (cx + 8 * size, cy + 8 * size),
                 (cx + 28 * size, cy - 34 * size), outline, 2 * size, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy + 15 * size), (22 * size, 18 * size),
                    0, 180, 360, outline, 2 * size, cv2.LINE_AA)


def draw_comic_panel(frame, box, fill, alpha=0.94) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1 + 5, y1 + 5), (x2 + 5, y2 + 5), (18, 20, 28), -1)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), fill, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 22, 30), 4, cv2.LINE_AA)
    cv2.line(frame, (x1 + 9, y1 + 8), (x2 - 9, y1 + 8),
             (255, 255, 255), 2, cv2.LINE_AA)


def draw_comic_text(frame, text, origin, scale, color, thickness=2) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_TRIPLEX,
                scale, (18, 20, 28), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_TRIPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_comic_burst(frame, center, width, height, fill) -> None:
    cx, cy = center
    points = []
    for index in range(24):
        angle = 2 * np.pi * index / 24
        radius_scale = 1.0 if index % 2 == 0 else 0.82
        points.append((
            int(cx + np.cos(angle) * width * 0.5 * radius_scale),
            int(cy + np.sin(angle) * height * 0.5 * radius_scale),
        ))
    polygon = np.array(points, dtype="int32")
    shadow = polygon + np.array([4, 5], dtype="int32")
    cv2.fillPoly(frame, [shadow], (18, 20, 28), cv2.LINE_AA)
    cv2.fillPoly(frame, [polygon], fill, cv2.LINE_AA)
    cv2.polylines(frame, [polygon], True, (18, 20, 28), 4, cv2.LINE_AA)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model YOLO tidak ditemukan: {MODEL_PATH}\n"
            "Letakkan best.pt di folder weights yang berada di sebelah script ini."
        )

    ensure_hand_model()

    print("Memuat model klasifikasi YOLO11...")
    classifier = YOLO(str(MODEL_PATH))
    model_classes = {str(name).lower() for name in classifier.names.values()}
    if model_classes != CHOICES:
        raise ValueError(
            f"Kelas model tidak sesuai. Seharusnya {sorted(CHOICES)}, "
            f"tetapi model berisi {sorted(model_classes)}"
        )

    # New MediaPipe Tasks API; works with current MediaPipe releases.
    vision = mp.tasks.vision
    BaseOptions = mp.tasks.BaseOptions
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_TASK_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    camera = open_camera()

    player_score = 0
    ai_score = 0
    round_count = 0
    frame_count = 0
    timestamp_ms = 0
    current_prediction = None
    current_confidence = 0.0
    last_round = "Tunjukkan satu tangan di depan kamera"
    opponent_choice = "SIAP"
    last_player_choice = None
    last_result_label = None
    pending_ai_choice = None
    player_history = []
    recent_predictions = deque(maxlen=SMOOTHING_WINDOW)
    countdown_deadline = None

    print("Deteksi tangan aktif.")
    print("SPACE = mulai hitung mundur | R = reset skor | Q = keluar")
    print("Arahkan telapak tangan ke kamera dan pastikan seluruh gestur terlihat.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Kamera tidak memberikan frame. Program dihentikan.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_count += 1
            timestamp_ms = max(timestamp_ms + 1, int(time.monotonic() * 1000))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_result = landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_detected = bool(hand_result.hand_landmarks)
            hand_crop = None
            hand_box = None

            if hand_detected:
                landmarks = hand_result.hand_landmarks[0]
                hand_crop, hand_box = make_hand_crop(frame, landmarks)
                draw_hand(frame, landmarks)

            if hand_detected and hand_crop is not None:
                if frame_count % INFERENCE_EVERY_N_FRAMES == 0 or current_prediction is None:
                    result = classifier.predict(
                        source=hand_crop,
                        imgsz=IMAGE_SIZE,
                        verbose=False,
                    )[0]
                    if result.probs is not None:
                        class_id = int(result.probs.top1)
                        predicted = str(result.names[class_id]).lower()
                        confidence = float(result.probs.top1conf)
                        recent_predictions.append((predicted, confidence))

                if recent_predictions:
                    counts = Counter(label for label, _ in recent_predictions)
                    current_prediction = counts.most_common(1)[0][0]
                    matching = [c for label, c in recent_predictions if label == current_prediction]
                    current_confidence = sum(matching) / len(matching)

                if hand_box:
                    x1, y1, x2, y2 = hand_box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            else:
                current_prediction = None
                current_confidence = 0.0
                recent_predictions.clear()

            now = time.monotonic()
            if countdown_deadline is not None and now >= countdown_deadline:
                countdown_deadline = None
                if pending_ai_choice is None:
                    raise RuntimeError("Pilihan AI tidak tersedia saat ronde berakhir.")
                ai_choice = pending_ai_choice
                opponent_choice = CHOICE_LABELS[ai_choice]
                if not hand_detected or current_prediction not in CHOICES:
                    last_round = f"AI: {opponent_choice} | Gesturmu tidak terbaca - ronde batal"
                    last_result_label = "RONDE BATAL"
                    last_player_choice = None
                elif current_confidence < CONFIDENCE_THRESHOLD:
                    last_round = f"AI: {opponent_choice} | Confidence rendah - ronde batal"
                    last_result_label = "RONDE BATAL"
                    last_player_choice = None
                else:
                    _, outcome, detail = resolve_round(current_prediction, ai_choice)
                    if outcome == "PLAYER WINS":
                        player_score += 1
                        result_label = "KAMU MENANG"
                    elif outcome == "AI WINS":
                        ai_score += 1
                        result_label = "AI MENANG"
                    else:
                        result_label = "SERI"
                    round_count += 1
                    player_history.append(current_prediction)
                    last_player_choice = current_prediction
                    last_result_label = result_label
                    last_round = (
                        f"Kamu: {CHOICE_LABELS[current_prediction]} | "
                        f"AI: {opponent_choice} | {result_label}"
                    )
                    print(detail)
                pending_ai_choice = None

            if not hand_detected:
                gesture_text, gesture_color = "TANGAN BELUM ADA", (0, 0, 255)
            elif current_prediction:
                gesture_text = CHOICE_LABELS[current_prediction]
                gesture_color = (90, 235, 130)
            else:
                gesture_text, gesture_color = "MENGANALISIS...", (0, 200, 255)

            draw_comic_panel(frame, (12, 12, 278, 174), (220, 248, 255))
            draw_comic_panel(frame, (width - 224, 12, width - 12, 174), (220, 226, 255))
            draw_comic_panel(frame, (12, height - 58, width - 12, height - 10),
                             (255, 245, 205))
            draw_comic_text(frame, "KAMU", (28, 41), 0.52, (45, 105, 180), 1)
            draw_comic_text(frame, gesture_text, (28, 76), 0.82, gesture_color, 2)
            draw_comic_text(frame, f"AKURASI  {current_confidence:.0%}", (28, 105),
                            0.43, (35, 40, 50), 1)
            draw_comic_text(frame, f"KAMU  {player_score}  -  {ai_score}  AI",
                            (28, 142), 0.58, (20, 115, 205), 2)
            draw_comic_text(frame, f"RONDE {round_count}", (28, 162),
                            0.38, (35, 40, 50), 1)

            opponent_x = width - 118
            draw_comic_text(frame, "LAWAN AI", (width - 205, 41),
                            0.52, (140, 65, 150), 1)
            cv2.circle(frame, (opponent_x, 91), 34, (80, 115, 155), -1, cv2.LINE_AA)
            cv2.circle(frame, (opponent_x, 91), 34, (130, 170, 210), 2, cv2.LINE_AA)
            opponent_display = "MEMILIH..." if countdown_deadline is not None else opponent_choice
            if countdown_deadline is not None:
                draw_choice_hand(frame, (opponent_x, 91), "rock")
            elif opponent_display in CHOICE_LABELS.values():
                draw_choice_hand(
                    frame, (opponent_x, 91),
                    next(choice for choice, label in CHOICE_LABELS.items()
                         if label == opponent_display),
                )
            else:
                cv2.circle(frame, (opponent_x - 11, 85), 4, (235, 245, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (opponent_x + 11, 85), 4, (235, 245, 255), -1, cv2.LINE_AA)
                cv2.ellipse(frame, (opponent_x, 101), (11, 5), 0, 0, 180,
                            (235, 245, 255), 2, cv2.LINE_AA)
            draw_comic_text(frame, opponent_display, (width - 205, 151),
                            0.48, (155, 75, 35), 2)

            round_status = last_round
            if countdown_deadline is None and last_result_label is None and not hand_detected:
                round_status = "Tangan tidak terdeteksi - geser ke tengah kamera"
            draw_comic_text(frame, round_status[:72], (26, height - 34),
                            0.36, (35, 40, 50), 1)
            draw_comic_text(frame, "SPACE: SUIT  |  R: RESET  |  Q: KELUAR",
                            (26, height - 16), 0.31, (55, 60, 75), 1)

            if last_result_label is not None:
                badge_width = min(350, width - 30)
                badge_left = (width - badge_width) // 2
                badge_top = max(190, height // 2 + 75)
                badge_bottom = min(height - 68, badge_top + 58)
                burst_color = (
                    (120, 245, 255) if last_result_label == "KAMU MENANG"
                    else (175, 175, 255) if last_result_label == "AI MENANG"
                    else (120, 220, 255) if last_result_label == "SERI"
                    else (190, 205, 220)
                )
                draw_comic_burst(
                    frame, (width // 2, (badge_top + badge_bottom) // 2),
                    badge_width, badge_bottom - badge_top, burst_color,
                )
                banner = last_result_label if last_player_choice is None else (
                    f"{last_result_label}!  {CHOICE_LABELS[last_player_choice]} vs {opponent_choice}"
                )
                font_scale = 0.7
                text_width = cv2.getTextSize(
                    banner, cv2.FONT_HERSHEY_TRIPLEX, font_scale, 2
                )[0][0]
                if text_width > badge_width - 24:
                    font_scale *= (badge_width - 24) / text_width
                text_size = cv2.getTextSize(
                    banner, cv2.FONT_HERSHEY_TRIPLEX, font_scale, 2
                )[0][0]
                text_x = (width - text_size) // 2
                draw_comic_text(frame, banner, (text_x, badge_top + 38),
                                font_scale,
                                (255, 255, 255) if last_result_label == "AI MENANG"
                                else (25, 30, 45), 2)

            if countdown_deadline is not None:
                seconds_left = max(1, ceil(countdown_deadline - now))
                cv2.circle(frame, (width // 2, height // 2), 66, (26, 34, 46), -1, cv2.LINE_AA)
                cv2.circle(frame, (width // 2, height // 2), 66, (80, 220, 255), 3, cv2.LINE_AA)
                cv2.putText(frame, str(seconds_left), (width // 2 - 22, height // 2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.putText(frame, "SIAP!", (width // 2 - 36, height // 2 - 82),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 220, 255), 2, cv2.LINE_AA)

            cv2.imshow("YOLO11 - Rock Paper Scissors AI", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 32:
                if countdown_deadline is None:
                    countdown_deadline = time.monotonic() + ROUND_COUNTDOWN_SECONDS
                    pending_ai_choice = choose_ai_move(player_history)
                    opponent_choice = "SIAP"
                    last_round = "Tunjukkan gestur sebelum hitung mundur selesai!"
            elif key == ord("r"):
                player_score = ai_score = round_count = 0
                countdown_deadline = None
                opponent_choice = "SIAP"
                last_player_choice = None
                last_result_label = None
                pending_ai_choice = None
                player_history.clear()
                last_round = "Skor di-reset"
            elif key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nProgram dihentikan dengan Ctrl+C.")
    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print(f"Skor akhir: Pemain {player_score} - {ai_score} AI")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
