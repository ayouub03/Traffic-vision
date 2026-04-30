# ============================================================
#  interface.py — Traffic Detection 
# ============================================================

import sys, time, cv2, numpy as np, pandas as pd, os, subprocess
from collections import deque
from ultralytics import YOLO
import easyocr

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QFrame, QSizePolicy, QSpinBox,
    QScrollArea
)
from PyQt5.QtCore  import Qt, QThread, pyqtSignal
from PyQt5.QtGui   import (
    QImage, QPixmap, QFont, QColor, QPalette,
    QPainter, QLinearGradient, QBrush, QPen
)

MODEL_PATH       = "yolov8n.pt"
CONF_THRESHOLD   = 0.4
WORK_WIDTH       = 960
STABILITY_FRAMES    = 8
SPEED_SMOOTH_N      = 12
JITTER_THRESHOLD    = 3
MIN_SPEED_THRESHOLD = 0

MAX_SPEED = {
    "person":     30,
    "car":        180,
    "truck":      110,
    "bus":        110,
    "motorcycle": 200,
}

# Tailles réelles pour calibration dynamique de la vitesse
REAL_SIZES = {
    "person":     0.5,
    "car":        1.8,
    "truck":      2.5,
    "bus":        2.8,
    "motorcycle": 0.8,
}

COLORS = {
    "person":     (255, 255, 255),
    "car":        (  0, 255,   0),
    "truck":      (  0, 165, 255),
    "bus":        (  0,   0, 255),
    "motorcycle": (255,   0, 255),
}
COLORS_HEX = {
    "person": "#FFFFFF", "car": "#00FF7F",
    "truck":  "#00A5FF", "bus": "#FF3333",
    "motorcycle": "#FF00FF",
}


def find_plate_with_ocr(vehicle_crop, reader):
    h, w = vehicle_crop.shape[:2]
    if h < 50 or w < 50:
        return None, ""
    y0 = int(h * 0.45)
    roi = vehicle_crop[y0:, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        results = reader.readtext(gray_up)
    except:
        return None, ""
    best_text = ""; best_box = None; best_prob = 0
    for (bbox, text, prob) in results:
        text_clean = text.strip().upper()
        if prob < 0.45 or len(text_clean) < 4 or len(text_clean) > 12:
            continue
        xs = [p[0] for p in bbox]; ys = [p[1] for p in bbox]
        rx1 = int(min(xs)/2); ry1 = int(min(ys)/2) + y0
        rx2 = int(max(xs)/2); ry2 = int(max(ys)/2) + y0
        cw = rx2-rx1; ch = ry2-ry1
        if cw < 18 or ch < 7: continue
        aspect = cw / float(ch)
        if not (1.8 <= aspect <= 6.0): continue
        if prob > best_prob:
            best_prob = prob; best_text = text_clean
            best_box = (rx1, ry1, rx2, ry2)
    return best_box, best_text


class Worker(QThread):
    frame_ready  = pyqtSignal(np.ndarray)
    stats_ready  = pyqtSignal(dict)
    alert_signal = pyqtSignal(str, int, float)
    plate_found  = pyqtSignal(int, str, str)
    done         = pyqtSignal(list)

    def __init__(self, path, speed_limit):
        super().__init__()
        self.path = path; self.speed_limit = speed_limit
        self._run = True; self._paused = False

    def pause(self):  self._paused = True
    def resume(self): self._paused = False
    def stop(self):   self._run = False; self._paused = False

    def run(self):
        model  = YOLO(MODEL_PATH)
        reader = easyocr.Reader(['en'], gpu=False)
        cap    = cv2.VideoCapture(self.path)
        if not cap.isOpened(): return

        FPS    = cap.get(cv2.CAP_PROP_FPS) or 25
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if orig_w > WORK_WIDTH:
            work_w = WORK_WIDTH
            work_h = int(orig_h * WORK_WIDTH / orig_w)
        else:
            work_w = orig_w; work_h = orig_h

        print(f"[INFO] {orig_w}x{orig_h} @ {FPS:.1f}fps → {work_w}x{work_h}")

        previous_positions = {}; speed_history = {}
        counted_ids = set(); persistence_tracker = {}
        counts = {k: 0 for k in COLORS}
        data_log = []; plate_memory = {}; plate_reported = set()
        frame_count = 0; processed_count = 0
        start_time = time.time()
        FRAME_SKIP = 3; OCR_EVERY = 15

        while self._run and cap.isOpened():
            if self._paused:
                time.sleep(0.04); continue
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            if frame_count % FRAME_SKIP != 0: continue
            processed_count += 1

            if orig_w > WORK_WIDTH:
                frame = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)

            canvas = frame

            results = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                   tracker="bytetrack.yaml", verbose=False, imgsz=work_w)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids   = results[0].boxes.id.cpu().numpy().astype(int)
                clss  = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, track_id, cls_idx in zip(boxes, ids, clss):
                    label = model.names[cls_idx]
                    if label == "motorbike": label = "motorcycle"
                    if label not in counts:  continue

                    x1, y1, x2, y2 = map(int, box)
                    cx = (x1+x2)//2; cy = (y1+y2)//2
                    bw = x2-x1;      bh = y2-y1

                    # COMPTAGE
                    if track_id not in counted_ids:
                        persistence_tracker[track_id] = persistence_tracker.get(track_id, 0) + 1
                        if persistence_tracker[track_id] > STABILITY_FRAMES:
                            counts[label] += 1
                            counted_ids.add(track_id)

                    # ── VITESSE CALIBRATION DYNAMIQUE ─────────────────────
                    speed = 0.0
                    if track_id in previous_positions:
                        px, py, pbw = previous_positions[track_id]
                        d_px = np.hypot(cx-px, cy-py)
                        if d_px < JITTER_THRESHOLD:
                            d_px = 0.0
                        real_w       = REAL_SIZES.get(label, 1.8)
                        ref_bw       = max(bw, pbw, 10)
                        px_per_meter = ref_bw / real_w
                        d_m          = d_px / px_per_meter
                        raw          = d_m * (FPS / FRAME_SKIP) * 3.6
                        speed_history.setdefault(track_id, deque(maxlen=SPEED_SMOOTH_N)).append(raw)
                        speed = float(np.mean(speed_history[track_id]))
                        speed = min(speed, MAX_SPEED.get(label, 180))
                    previous_positions[track_id] = (cx, cy, bw)
                    # ──────────────────────────────────────────────────────

                    if speed > self.speed_limit:
                        self.alert_signal.emit(label, int(track_id), round(speed, 1))

                    # PLAQUE
                    plate_box = None; plate_text = ""
                    if track_id in plate_memory:
                        plate_text, plate_box = plate_memory[track_id]
                    if label in ("car", "truck", "bus", "motorcycle"):
                        if processed_count % OCR_EVERY == 0 and bh > 60 and bw > 60:
                            vx1=max(0,x1); vy1=max(0,y1)
                            vx2=min(work_w,x2); vy2=min(work_h,y2)
                            vehicle_crop = frame[vy1:vy2, vx1:vx2]
                            box_rel, text = find_plate_with_ocr(vehicle_crop, reader)
                            if text:
                                rx1,ry1,rx2,ry2 = box_rel
                                plate_box  = (vx1+rx1, vy1+ry1, vx1+rx2, vy1+ry2)
                                plate_text = text
                                plate_memory[track_id] = (plate_text, plate_box)
                                if track_id not in plate_reported:
                                    plate_reported.add(track_id)
                                    self.plate_found.emit(int(track_id), label, plate_text)

                    data_log.append({"time": time.time(), "id": int(track_id),
                                     "type": label, "speed_kmh": round(speed, 2),
                                     "plate": plate_text})

                    # DESSIN — identique à l'ancien
                    color = COLORS.get(label, (0, 255, 0))
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
                    lbl_text = f"{label.upper()} {track_id}"
                    (lw, lh), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(canvas, (x1, y1-lh-10), (x1+lw+8, y1), color, -1)
                    cv2.putText(canvas, lbl_text, (x1+4, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
                    cv2.putText(canvas, f"{int(speed)} km/h",
                                (x1, y2+22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                    if plate_box is not None and plate_text:
                        bx1,by1,bx2,by2 = plate_box
                        cv2.rectangle(canvas, (bx1,by1), (bx2,by2), (0,255,255), 3)
                        (tw,th),_ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                        cv2.rectangle(canvas, (bx1,by1-th-12), (bx1+tw+8,by1-2), (0,0,0), -1)
                        cv2.putText(canvas, plate_text, (bx1+4,by1-7),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,255), 2)

            elapsed  = time.time() - start_time
            real_fps = processed_count / elapsed if elapsed > 0 else 0
            progress = int(frame_count / total * 100)
            self.frame_ready.emit(canvas)
            self.stats_ready.emit({"counts": dict(counts), "fps": round(real_fps,1), "prog": progress})

        cap.release()
        self.done.emit(data_log)


class BarChart(QWidget):
    def __init__(self):
        super().__init__()
        self.data = {k: 0 for k in COLORS}
        self.setMinimumHeight(90)

    def update_data(self, d):
        self.data = d; self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#080B12"))
        n, total = len(self.data), max(sum(self.data.values()), 1)
        m=5; bw=(self.width()-m*(n+1))//n; mh=self.height()-26
        for i, (k, v) in enumerate(self.data.items()):
            x=m+i*(bw+m); bh=max(int(v/total*mh),2); y=self.height()-18-bh
            c=QColor(COLORS_HEX[k]); g=QLinearGradient(x,y,x,y+bh)
            g.setColorAt(0,c); g.setColorAt(1,QColor(c.red()//4,c.green()//4,c.blue()//4))
            p.setBrush(QBrush(g)); p.setPen(Qt.NoPen); p.drawRoundedRect(x,y,bw,bh,3,3)
            p.setPen(QPen(QColor("#FFFFFF"))); p.setFont(QFont("Consolas",8,QFont.Bold))
            p.drawText(x,y-1,bw,12,Qt.AlignCenter,str(v))
            p.setPen(QPen(c)); p.setFont(QFont("Consolas",7))
            p.drawText(x,self.height()-16,bw,14,Qt.AlignCenter,k[:3].upper())


STYLE = """
* { font-family: 'Consolas', monospace; }
QMainWindow, QWidget#root { background: #080B12; }
QWidget#sidebar { background: #0C1018; border-left: 1px solid #151D2E; }
QLabel#header { color: #4FC3F7; font-size: 13px; letter-spacing: 3px; font-weight: bold; padding: 0 0 0 4px; }
QLabel#sub { color: #2A3A50; font-size: 9px; letter-spacing: 2px; }
QLabel#vid { background: #04060C; border: 1px solid #131C2C; }
QFrame#sep { background: #131C2C; max-height: 1px; }
QLabel#section { color: #1E3050; font-size: 8px; letter-spacing: 2px; }
QLabel#val { color: #FFFFFF; font-size: 22px; font-weight: bold; }
QLabel#valtitle { color: #2E4060; font-size: 8px; letter-spacing: 2px; }
QLabel#alert { color: #FF4444; font-size: 9px; background: #1A0505;
               border: 1px solid #3A0A0A; border-radius: 3px; padding: 3px 6px; }
QScrollArea#plateArea { border: 1px solid #131C2C; background: #04060C; }
QWidget#plateContainer { background: #04060C; }
QLabel#plateItem {
    color: #FFD740; background: #0E1520;
    border: 1px solid #1F2E45; border-left: 3px solid #FFD740;
    border-radius: 3px; padding: 6px 10px;
    font-size: 11px; font-weight: bold; letter-spacing: 1px;
}
QPushButton { background: #0E1520; color: #5A8AB0; border: 1px solid #1A2740;
    border-radius: 4px; padding: 8px 14px; font-size: 10px; letter-spacing: 1px; }
QPushButton:hover  { background: #152030; border-color: #4FC3F7; color: #C8E6FF; }
QPushButton:pressed{ background: #080E18; }
QPushButton:disabled { color: #1E2A3A; border-color: #0E1520; }
QPushButton#open  { color: #64B5F6; border-color: #1A3050; }
QPushButton#start { background:#081A10; color:#3DFFAA; border-color:#185535; }
QPushButton#start:hover { background:#0D2818; border-color:#3DFFAA; }
QPushButton#pause { background:#1A1400; color:#FFD740; border-color:#504010; }
QPushButton#pause:hover { background:#241C00; border-color:#FFD740; }
QPushButton#stop  { background:#18080A; color:#FF5555; border-color:#501010; }
QPushButton#stop:hover  { background:#220C0C; border-color:#FF5555; }
QPushButton#export{ background:#08121E; color:#64B5F6; border-color:#0E2035; }
QPushButton#clear { background: #0E1520; color: #666; font-size: 9px; padding: 4px 8px; }
QSpinBox { background:#0A0F18; color:#5A8AB0;
    border:1px solid #1A2740; border-radius:3px; padding:4px 8px; }
"""


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TRAFFIC VISION")
        self.setMinimumSize(1150, 780)
        self.setStyleSheet(STYLE)
        self.worker = None; self.vpath = None
        self.plates_seen = set()
        self._build()

    def _build(self):
        root = QWidget(); root.setObjectName("root")
        self.setCentralWidget(root)
        main = QHBoxLayout(root)
        main.setContentsMargins(0,0,0,0); main.setSpacing(0)

        left = QVBoxLayout()
        left.setContentsMargins(14,14,14,14); left.setSpacing(10)

        hdr = QHBoxLayout()
        t1=QLabel("TRAFFIC VISION"); t1.setObjectName("header")
        t2=QLabel("REAL-TIME OBJECT DETECTION"); t2.setObjectName("sub")
        hdr.addWidget(t1); hdr.addStretch(); hdr.addWidget(t2)
        left.addLayout(hdr); self._sep(left)

        self.vid = QLabel("[ SELECT A VIDEO TO BEGIN ]")
        self.vid.setObjectName("vid"); self.vid.setAlignment(Qt.AlignCenter)
        self.vid.setFont(QFont("Consolas",10)); self.vid.setStyleSheet("color:#1E3050;")
        self.vid.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.vid.setMinimumSize(720, 380)
        left.addWidget(self.vid, 3)

        row = QHBoxLayout(); row.setSpacing(6)
        self.b_open  = QPushButton("📂  OPEN");  self.b_open.setObjectName("open")
        self.b_start = QPushButton("▶  START");  self.b_start.setObjectName("start")
        self.b_pause = QPushButton("⏸  PAUSE");  self.b_pause.setObjectName("pause")
        self.b_stop  = QPushButton("■  STOP");   self.b_stop.setObjectName("stop")
        for b in (self.b_open,self.b_start,self.b_pause,self.b_stop): row.addWidget(b)
        self.b_start.setEnabled(False); self.b_pause.setEnabled(False); self.b_stop.setEnabled(False)
        left.addLayout(row)

        sl = QHBoxLayout()
        sl.addWidget(self._label("SPEED ALERT THRESHOLD","valtitle"))
        self.spin = QSpinBox(); self.spin.setRange(10,250)
        self.spin.setValue(80); self.spin.setSuffix(" km/h")
        sl.addWidget(self.spin); sl.addStretch()
        left.addLayout(sl)

        ph = QHBoxLayout()
        ph.addWidget(self._label("DETECTED PLATES","section")); ph.addStretch()
        self.plate_count_lbl = QLabel("0 detected")
        self.plate_count_lbl.setStyleSheet("color:#FFD740; font-size:9px; font-weight:bold;")
        ph.addWidget(self.plate_count_lbl)
        self.b_clear = QPushButton("CLEAR"); self.b_clear.setObjectName("clear")
        self.b_clear.clicked.connect(self._clear_plates)
        ph.addWidget(self.b_clear); left.addLayout(ph)

        self.plate_area = QScrollArea(); self.plate_area.setObjectName("plateArea")
        self.plate_area.setWidgetResizable(True)
        self.plate_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.plate_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.plate_area.setFixedHeight(70)
        self.plate_container = QWidget(); self.plate_container.setObjectName("plateContainer")
        self.plate_layout = QHBoxLayout(self.plate_container)
        self.plate_layout.setContentsMargins(8,8,8,8); self.plate_layout.setSpacing(6)
        self.plate_layout.addStretch()
        self.plate_area.setWidget(self.plate_container)
        left.addWidget(self.plate_area)

        self.alert_box = QVBoxLayout(); self.alert_box.setSpacing(3)
        left.addLayout(self.alert_box)
        main.addLayout(left, 4)

        sidebar = QWidget(); sidebar.setObjectName("sidebar"); sidebar.setFixedWidth(230)
        sv = QVBoxLayout(sidebar); sv.setContentsMargins(14,16,14,14); sv.setSpacing(12)
        sv.addWidget(self._label("LIVE STATS","section")); self._sep(sv)

        stats_row = QHBoxLayout(); stats_row.setSpacing(0)
        self.l_fps   = self._big_stat("FPS","0.0",stats_row)
        self._vsep(stats_row)
        self.l_total = self._big_stat("VEHICLES","0",stats_row)
        sv.addLayout(stats_row); self._sep(sv)

        sv.addWidget(self._label("BY CLASS","section"))
        self.cnt_labels = {}
        for k, hex_c in COLORS_HEX.items():
            r2=QHBoxLayout()
            dot=QLabel("●"); dot.setStyleSheet(f"color:{hex_c}; font-size:14px;"); dot.setFixedWidth(20)
            nm=QLabel(k.upper()); nm.setStyleSheet("color:#FFFFFF; font-size:9px; letter-spacing:1px; font-weight:bold;")
            val=QLabel("0"); val.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
            val.setStyleSheet(f"color:{hex_c}; font-size:17px; font-weight:bold;")
            r2.addWidget(dot); r2.addWidget(nm); r2.addStretch(); r2.addWidget(val)
            sv.addLayout(r2); self.cnt_labels[k]=val

        self._sep(sv); sv.addWidget(self._label("DISTRIBUTION","section"))
        self.chart=BarChart(); sv.addWidget(self.chart); self._sep(sv)

        ex=QHBoxLayout(); ex.setSpacing(6)
        self.b_csv=QPushButton("⬇ CSV"); self.b_csv.setObjectName("export")
        self.b_xlsx=QPushButton("⬇ EXCEL"); self.b_xlsx.setObjectName("export")
        self.b_csv.setEnabled(False); self.b_xlsx.setEnabled(False)
        ex.addWidget(self.b_csv); ex.addWidget(self.b_xlsx)
        sv.addLayout(ex); sv.addStretch()
        main.addWidget(sidebar)

        self.b_open.clicked.connect(self._open)
        self.b_start.clicked.connect(self._start)
        self.b_pause.clicked.connect(self._pause)
        self.b_stop.clicked.connect(self._stop)
        self.b_csv.clicked.connect(lambda: self._export("csv"))
        self.b_xlsx.clicked.connect(lambda: self._export("xlsx"))

    def _label(self,txt,obj):
        l=QLabel(txt); l.setObjectName(obj); return l

    def _sep(self,layout):
        f=QFrame(); f.setObjectName("sep"); f.setFrameShape(QFrame.HLine); layout.addWidget(f)

    def _vsep(self,layout):
        f=QFrame(); f.setObjectName("sep"); f.setFrameShape(QFrame.VLine)
        f.setStyleSheet("max-width:1px; min-width:1px; background:#131C2C;"); layout.addWidget(f)

    def _big_stat(self,title,val,layout):
        col=QVBoxLayout(); col.setSpacing(0)
        t=QLabel(title); t.setObjectName("valtitle"); t.setAlignment(Qt.AlignCenter)
        v=QLabel(val);   v.setObjectName("val");      v.setAlignment(Qt.AlignCenter)
        col.addWidget(t); col.addWidget(v); layout.addLayout(col); return v

    def _open(self):
        p,_=QFileDialog.getOpenFileName(self,"Open Video","","Video Files (*.mp4 *.avi *.mov *.mkv *.webm)")
        if p:
            self.vpath=p; self.vid.setText(f"[ {os.path.basename(p)} ]")
            self.b_start.setEnabled(True)

    def _start(self):
        if not self.vpath: return
        for i in reversed(range(self.alert_box.count())):
            w=self.alert_box.itemAt(i).widget()
            if w: w.deleteLater()
        self._clear_plates(); self._data=[]
        self.worker=Worker(self.vpath,self.spin.value())
        self.worker.frame_ready.connect(self._show_frame)
        self.worker.stats_ready.connect(self._show_stats)
        self.worker.alert_signal.connect(self._show_alert)
        self.worker.plate_found.connect(self._add_plate)
        self.worker.done.connect(self._on_done)
        self.worker.start()
        self.b_start.setEnabled(False); self.b_pause.setEnabled(True)
        self.b_stop.setEnabled(True); self.b_csv.setEnabled(True); self.b_xlsx.setEnabled(True)

    def _pause(self):
        if not self.worker: return
        if self.b_pause.text().startswith("⏸"):
            self.worker.pause(); self.b_pause.setText("▶  RESUME")
        else:
            self.worker.resume(); self.b_pause.setText("⏸  PAUSE")

    def _stop(self):
        if self.worker: self.worker.stop(); self.worker.wait()
        self.b_start.setEnabled(bool(self.vpath))
        self.b_pause.setEnabled(False); self.b_stop.setEnabled(False)
        self.b_pause.setText("⏸  PAUSE")

    def _on_done(self,data_log):
        self._data=data_log; self._stop()

    def _show_frame(self,frame):
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        h,w,ch=rgb.shape
        img=QImage(rgb.data,w,h,ch*w,QImage.Format_RGB888).copy()
        pix=QPixmap.fromImage(img).scaled(self.vid.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)
        self.vid.setPixmap(pix)

    def _show_stats(self,s):
        self.l_fps.setText(str(s["fps"]))
        self.l_total.setText(str(sum(s["counts"].values())))
        for k,lbl in self.cnt_labels.items(): lbl.setText(str(s["counts"].get(k,0)))
        self.chart.update_data(s["counts"])

    def _show_alert(self,label,tid,speed):
        txt=f"⚠  {label.upper()} #{tid}  —  {speed} km/h"
        lbl=QLabel(txt); lbl.setObjectName("alert"); self.alert_box.addWidget(lbl)
        while self.alert_box.count()>3:
            w=self.alert_box.itemAt(0).widget()
            if w: w.deleteLater()
            self.alert_box.removeItem(self.alert_box.itemAt(0))

    def _add_plate(self,track_id,vtype,plate):
        if track_id in self.plates_seen: return
        self.plates_seen.add(track_id)
        lbl=QLabel(f"{vtype.upper()} #{track_id}  │  {plate}")
        lbl.setObjectName("plateItem")
        self.plate_layout.insertWidget(self.plate_layout.count()-1,lbl)
        self.plate_count_lbl.setText(f"{len(self.plates_seen)} detected")
        sb=self.plate_area.horizontalScrollBar(); sb.setValue(sb.maximum())

    def _clear_plates(self):
        self.plates_seen.clear()
        while self.plate_layout.count()>1:
            item=self.plate_layout.takeAt(0)
            w=item.widget()
            if w: w.deleteLater()
        self.plate_count_lbl.setText("0 detected")

    def _export(self,fmt):
        if not hasattr(self,"_data") or not self._data:
            lbl=QLabel("⚠  No data yet — run detection first")
            lbl.setObjectName("alert"); self.alert_box.addWidget(lbl); return
        df=pd.DataFrame(self._data)
        ext="csv" if fmt=="csv" else "xlsx"
        name=f"traffic_data.{ext}"
        path=os.path.join(os.path.dirname(os.path.abspath(__file__)),name)
        if fmt=="csv": df.to_csv(path,index=False)
        else:          df.to_excel(path,index=False)
        try:
            if sys.platform=="win32":    os.startfile(path)
            elif sys.platform=="darwin": subprocess.Popen(["open",path])
            else:                        subprocess.Popen(["xdg-open",path])
        except: pass
        lbl=QLabel(f"✅  Saved & opened : {name}")
        lbl.setStyleSheet("color:#3DFFAA; font-size:9px; background:#081A10;border:1px solid #185535; border-radius:3px; padding:3px 6px;")
        self.alert_box.addWidget(lbl)

    def closeEvent(self,e):
        self._stop(); e.accept()


if __name__ == "__main__":
    app=QApplication(sys.argv); app.setStyle("Fusion")
    pal=QPalette()
    pal.setColor(QPalette.Window,          QColor("#080B12"))
    pal.setColor(QPalette.WindowText,      QColor("#C0CCD8"))
    pal.setColor(QPalette.Base,            QColor("#080B12"))
    pal.setColor(QPalette.Button,          QColor("#0E1520"))
    pal.setColor(QPalette.ButtonText,      QColor("#5A8AB0"))
    pal.setColor(QPalette.Highlight,       QColor("#1E3A5C"))
    pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(pal)
    win=App(); win.show(); sys.exit(app.exec_())