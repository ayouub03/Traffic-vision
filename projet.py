# -- projet.py -- VERSION CORRIGÉE --
import cv2
import numpy as np
import pandas as pd
import easyocr
import time
from collections import deque
from ultralytics import YOLO

# ================================
# CONFIGURATION
# ================================
VIDEO_PATH = "video.mp4"
MODEL_PATH = "yolov8n.pt"

CONF_THRESHOLD = 0.4
RESIZE_WIDTH = 960          # ↑ augmenté (était 480) pour meilleure qualité
RESIZE_HEIGHT = 540         # ↑ augmenté aussi

# ─── CALIBRATION VITESSE (CORRIGÉE) ──────────────────────────
# Tu DOIS calibrer selon ta vidéo. Méthode :
# Mesure en pixels la largeur d'une voiture dans la vidéo (ex: 80 pixels)
# Une voiture fait ~1.8 m de large en vrai
# Donc PIXEL_TO_METER = 1.8 / 80 = 0.0225
#
# Si tu ne sais pas, démarre avec 0.02 et ajuste :
#  - Si les vitesses sont trop HAUTES → diminue (ex: 0.015)
#  - Si les vitesses sont trop BASSES → augmente (ex: 0.03)
PIXEL_TO_METER = 0.02       # ← AVANT c'était 0.05 (2.5x trop grand)

JITTER_THRESHOLD = 5        # ↑ augmenté pour éviter le bruit
SPEED_SMOOTH_N   = 12       # ↑ lissage plus fort

# Plafonds réalistes par type d'objet (km/h)
MAX_SPEED = {
    "person":     8,        # ↓ un humain marche à 5, court max à 25
    "car":        180,
    "truck":      110,
    "bus":        110,
    "motorcycle": 200,
}

# Vitesse minimale détectable (en dessous = considéré immobile)
MIN_SPEED_THRESHOLD = 3     # km/h

# ─────────────────────────────────────────────────────────────

COLORS = {
    "person":     (255, 200, 0),
    "car":        (0, 255, 0),
    "truck":      (0, 165, 255),
    "bus":        (0, 0, 255),
    "motorcycle": (255, 0, 255)
}

STABILITY_FRAMES = 8

# ================================
# AMÉLIORATION QUALITÉ IMAGE
# ================================
def enhance_frame(frame):
    """
    Améliore une frame de mauvaise qualité :
    - Débruitage
    - Netteté
    - Contraste (CLAHE)
    """
    # 1) Débruitage léger (préserve les contours)
    denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

    # 2) Contraste adaptatif CLAHE (sur canal Y en YUV)
    yuv = cv2.cvtColor(denoised, cv2.COLOR_BGR2YUV)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
    enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    # 3) Légère netteté (unsharp masking)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

    return sharpened


# ================================
# DÉTECTION DE PLAQUES (NOUVEAU)
# ================================
def detect_plate_region(vehicle_crop):
    """
    Détecte la zone de la plaque dans un véhicule cropé.
    Retourne (x1, y1, x2, y2) relatif au crop, ou None.

    Méthode : recherche de contours rectangulaires dans la partie
    basse du véhicule (là où se trouvent généralement les plaques).
    """
    h, w = vehicle_crop.shape[:2]
    if h < 60 or w < 60:
        return None

    # On cherche dans la moitié basse du véhicule
    roi = vehicle_crop[h // 2:, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # Détection de contours
    edges = cv2.Canny(gray, 30, 200)

    # Fermeture morphologique pour lier les contours proches
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = 0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)

        if cw < 30 or ch < 10:
            continue

        aspect_ratio = cw / float(ch)
        # Plaque européenne/marocaine : ratio ~2 à 5
        if 2.0 <= aspect_ratio <= 5.5:
            area = cw * ch
            # On préfère les plaques plus grandes et bien proportionnées
            score = area * (1 if 2.5 <= aspect_ratio <= 4.5 else 0.5)
            if score > best_score:
                best_score = score
                # Coordonnées relatives au crop complet (pas au ROI)
                best = (x, y + h // 2, x + cw, y + h // 2 + ch)

    return best


# ================================
# INITIALISATION
# ================================
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=False)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Erreur : impossible d'ouvrir la vidéo")
    exit()

FPS = cap.get(cv2.CAP_PROP_FPS)
if FPS == 0:
    FPS = 25

print("✅ FPS :", FPS)
print("✅ PIXEL_TO_METER :", PIXEL_TO_METER, "(calibrer si vitesses incorrectes)")

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('traffic_result.avi', fourcc, FPS, (RESIZE_WIDTH, RESIZE_HEIGHT))

previous_positions = {}
speed_history = {}
counted_ids = set()
persistence_tracker = {}

counts = {k: 0 for k in COLORS}
data_log = []

start_time = time.time()
frame_count = 0

# ================================
# BOUCLE VIDEO
# ================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Fin de la vidéo")
        break

    # Redimensionnement + AMÉLIORATION QUALITÉ
    frame = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))
    frame = enhance_frame(frame)          # ← NOUVEAU : améliore la qualité
    canvas = frame.copy()

    results = model.track(
        frame,
        persist=True,
        conf=CONF_THRESHOLD,
        tracker="bytetrack.yaml",
        verbose=False
    )

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        clss = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls_idx in zip(boxes, ids, clss):
            label = model.names[cls_idx]
            if label == "motorbike":
                label = "motorcycle"
            if label not in counts:
                continue

            x1, y1, x2, y2 = map(int, box)

            # =========================
            # COMPTAGE
            # =========================
            if track_id not in counted_ids:
                persistence_tracker[track_id] = persistence_tracker.get(track_id, 0) + 1
                if persistence_tracker[track_id] > STABILITY_FRAMES:
                    counts[label] += 1
                    counted_ids.add(track_id)

            # =========================
            # VITESSE (CORRIGÉE)
            # =========================
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            speed = 0.0

            if track_id in previous_positions:
                px, py = previous_positions[track_id]
                distance_pixels = np.hypot(cx - px, cy - py)

                # Filtre anti-jitter
                if distance_pixels < JITTER_THRESHOLD:
                    distance_pixels = 0.0

                distance_meters = distance_pixels * PIXEL_TO_METER
                raw_speed = distance_meters * FPS * 3.6

                # Lissage
                if track_id not in speed_history:
                    speed_history[track_id] = deque(maxlen=SPEED_SMOOTH_N)
                speed_history[track_id].append(raw_speed)
                speed = float(np.mean(speed_history[track_id]))

                # Plafond réaliste
                speed = min(speed, MAX_SPEED.get(label, 150))

                # Seuil minimal (évite "2 km/h" sur objet immobile)
                if speed < MIN_SPEED_THRESHOLD:
                    speed = 0.0

            previous_positions[track_id] = (cx, cy)

            # =========================
            # OCR PLAQUE + ENCADREMENT (NOUVEAU)
            # =========================
            plate_text = ""
            plate_box = None  # coordonnées absolues de la plaque dans l'image

            # Seulement pour les véhicules (pas les personnes)
            if label in ("car", "truck", "bus", "motorcycle"):
                if (y2 - y1) > 60 and (x2 - x1) > 60:
                    vehicle_crop = frame[y1:y2, x1:x2]

                    # 1) Détecte la zone de la plaque
                    plate_region = detect_plate_region(vehicle_crop)

                    if plate_region is not None:
                        px1, py1, px2, py2 = plate_region
                        # Coordonnées absolues dans l'image
                        plate_box = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)

                        # 2) OCR uniquement sur la plaque (plus précis)
                        plate_crop = vehicle_crop[py1:py2, px1:px2]
                        if plate_crop.size > 0:
                            gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                            # Upscale pour aider l'OCR
                            gray_plate = cv2.resize(gray_plate, None, fx=2, fy=2,
                                                     interpolation=cv2.INTER_CUBIC)
                            try:
                                plate_results = reader.readtext(gray_plate)
                                for (_, text, prob) in plate_results:
                                    if prob > 0.5:
                                        plate_text = text.strip()
                                        break
                            except:
                                pass

                    # Fallback : OCR sur tout le véhicule si pas de plaque détectée
                    if plate_text == "":
                        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
                        gray = cv2.bilateralFilter(gray, 11, 17, 17)
                        try:
                            plate_results = reader.readtext(gray)
                            for (_, text, prob) in plate_results:
                                if prob > 0.6 and len(text) >= 4:
                                    plate_text = text.strip()
                                    break
                        except:
                            pass

            # =========================
            # LOG DATA
            # =========================
            data_log.append({
                "time": time.time(),
                "id": int(track_id),
                "type": label,
                "speed_kmh": round(speed, 2),
                "plate": plate_text
            })

            # =========================
            # DESSIN
            # =========================
            color = COLORS.get(label, (0, 255, 0))

            # Cadre du véhicule
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            cv2.putText(canvas, f"{label.upper()} {track_id}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            cv2.putText(canvas, f"{int(speed)} km/h",
                        (x1, y2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # Cadre de la plaque (NOUVEAU)
            if plate_box is not None:
                bx1, by1, bx2, by2 = plate_box
                # Rectangle jaune autour de la plaque
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

                # Texte OCR au-dessus de la plaque
                if plate_text:
                    # Fond noir pour le texte
                    (tw, th), _ = cv2.getTextSize(plate_text,
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(canvas,
                                  (bx1, by1 - th - 6),
                                  (bx1 + tw + 4, by1),
                                  (0, 0, 0), -1)
                    cv2.putText(canvas, plate_text,
                                (bx1 + 2, by1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255), 2)

    # =========================
    # FPS TEMPS RÉEL
    # =========================
    frame_count += 1
    elapsed_time = time.time() - start_time
    real_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

    # =========================
    # DASHBOARD
    # =========================
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (220, 200), (30, 30, 30), -1)
    canvas = cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0)

    cv2.putText(canvas, "TRAFIC LIVE", (50, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, f"FPS: {int(real_fps)}", (60, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    y_pos = 80
    for obj, total in counts.items():
        cv2.circle(canvas, (30, y_pos - 5), 5, COLORS[obj], -1)
        cv2.putText(canvas, f"{obj.upper()}:",
                    (45, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(canvas, str(total),
                    (180, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        y_pos += 22

    # =========================
    # AFFICHAGE + SAVE
    # =========================
    out.write(canvas)
    cv2.imshow("Traffic Detection", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================================
# EXPORT DATA
# ================================
df = pd.DataFrame(data_log)
df.to_csv("traffic_data.csv", index=False)
df.to_excel("traffic_data.xlsx", index=False)

print("✅ Video saved : traffic_result.avi")
print("✅ CSV saved  : traffic_data.csv")
print("✅ Excel saved: traffic_data.xlsx")

cap.release()
out.release()
cv2.destroyAllWindows()