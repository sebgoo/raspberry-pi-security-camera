import time
import subprocess
import tempfile
import os
import json
import threading
import queue

import cv2
import RPi.GPIO as GPIO
import smbus2
import numpy as np
import mediapipe as mp

from collections import defaultdict
from datetime import datetime
from statistics import median
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# CESTY K SUBOROM A KONFIGURACIA
# =========================================================

HEARTBEAT_PATH = "/home/raspberrypi/security_cam/logs/heartbeat.txt"
CONFIG_PATH = "/home/raspberrypi/security_cam/config.json"

images_dir = "/home/raspberrypi/security_cam/captures/images"
annotated_dir = "/home/raspberrypi/security_cam/captures/annotated"
auth_hits_dir = "/home/raspberrypi/security_cam/captures/faces/authorized_hits"
unauth_dir = "/home/raspberrypi/security_cam/captures/faces/unauthorized"
spoof_dir = "/home/raspberrypi/security_cam/captures/faces/spoof"
to_sort_dir = "/home/raspberrypi/security_cam/captures/faces/to_sort"
log_path = "/home/raspberrypi/motion_log.txt"

cascade_path = "/home/raspberrypi/security_cam/models/haarcascade_frontalface_default.xml"
dnn_prototxt = "/home/raspberrypi/security_cam/models/deploy.prototxt"
dnn_model = "/home/raspberrypi/security_cam/models/res10_300x300_ssd_iter_140000.caffemodel"
face_landmarker_model = "/home/raspberrypi/security_cam/models/face_landmarker.task"

day_model_path = "/home/raspberrypi/security_cam/models/lbph_day_model.yml"
day_labels_path = "/home/raspberrypi/security_cam/models/lbph_day_labels.json"
night_model_path = "/home/raspberrypi/security_cam/models/lbph_night_model.yml"
night_labels_path = "/home/raspberrypi/security_cam/models/lbph_night_labels.json"


# =========================================================
# FUNKCIA NA NACITANIE TELEGRAM KONFIGURACIE
# =========================================================

def load_config():
    try:
        with open(CONFIG_PATH, "r") as fh:
            cfg = json.load(fh)
        token = cfg["telegram_token"]
        chat_id = cfg["telegram_chat_id"]
        return token, chat_id
    except FileNotFoundError:
        raise RuntimeError(f"Chyba: config subor neexistuje: {CONFIG_PATH}")
    except json.JSONDecodeError:
        raise RuntimeError(f"Chyba: config subor nema validny JSON format: {CONFIG_PATH}")
    except KeyError as e:
        raise RuntimeError(f"Chyba: v config subore chyba kluc: {e}")


TELEGRAM_TOKEN, TELEGRAM_CHAT_ID = load_config()


# =========================================================
# GPIO A HARDVEROVE NASTAVENIA
# =========================================================

PIR_PIN = 17
IR_PIN = 22

BH1750_ADDR = 0x23
bus = smbus2.SMBus(1)

camera_cmd = "/usr/bin/rpicam-still"
video_cmd = "/usr/bin/rpicam-vid"
FIFO_PATH = "/tmp/security_cam_stream.mjpeg"


# =========================================================
# CASOVANIA A INTERVALY
# =========================================================

DAY_MOTION_START_DELAY = 1.0
TG_MIN_INTERVAL = 10.0
min_interval_s = 1.2

DELETE_AFTER_DAYS = 3
CLEANUP_INTERVAL_S = 3600

tg_next_send = 0.0
next_allowed = 0.0


# =========================================================
# CESTY PRE AUTOMATICKE CISTENIE STARYCH SUBOROV
# POZN.: priecinok /captures/faces/authorized tu NIE JE,
# takze sa z neho nic nemaze
# =========================================================

TRASH_FILES_DIR = "/home/raspberrypi/.local/share/Trash/files"
TRASH_INFO_DIR = "/home/raspberrypi/.local/share/Trash/info"

# Z tychto priecinkov sa mazu subory starsie ako DELETE_AFTER_DAYS
# Pozor: priecinok /captures/faces/authorized tu zamerne nie je
cleanup_dirs = [
    images_dir,
    annotated_dir,
    auth_hits_dir,
    unauth_dir,
    spoof_dir,
    to_sort_dir,
]


# =========================================================
# DEN / NOC A PRAHOVE HODNOTY OSVETLENIA
# =========================================================

NIGHT_LUX = 2.6
DAY_LUX = 5.2
NIGHT_AUTH_MAX_CONF = 56.0


# =========================================================
# SNIMANIE A BURST PARAMETRE
# =========================================================

warmup_shots = 1
burst_count = 10
burst_delay_s = 0.15

MOTION_ANALYZE_SECONDS_DAY = 4.2
PROCESS_EVERY_NTH_FRAME = 1
MIN_COLLECTED_FACES = 6
MAX_COLLECTED_FACES = 12


# =========================================================
# DNN / DETEKCIA TVARE
# =========================================================

DNN_THR_DAY = 0.60
DNN_THR_NIGHT = 0.78

MIN_FACE_SIZE_DAY = 100
MIN_FACE_SIZE_NIGHT = 180

SHARPNESS_T_DAY = 16.0
SHARPNESS_T_NIGHT = 18.0

DETECT_W = 800
DNN_EVERY_N = 3


# =========================================================
# LBPH / AUTORIZACIA OSOB
# =========================================================

AUTHORIZED_NAMES = ("Sebastian", "Iveta")

AUTH_T_DAY_DEFAULT = 72.0
AUTH_T_NIGHT_DEFAULT = 77.0
AUTH_T_IVETA_DAY = 64.0
AUTH_T_IVETA_NIGHT = 56.0

SEBASTIAN_DIRECT_AUTH_DAY = 58.0
SEBASTIAN_DIRECT_AUTH_NIGHT = 54.0
SEBASTIAN_SPOOF_SUSPECT_DAY = 63.0
SEBASTIAN_SPOOF_SUSPECT_NIGHT = 60.0

IVETA_DIRECT_AUTH_DAY = 54.0
IVETA_DIRECT_AUTH_NIGHT = 54.0
IVETA_SPOOF_SUSPECT_DAY = 58.0
IVETA_SPOOF_SUSPECT_NIGHT = 59.0

SPREAD_T_DAY = 18.0
SPREAD_T_NIGHT = 70.0
MIN_HITS_SAME_NAME_DAY = 3
MIN_HITS_SAME_NAME_NIGHT = 2


# =========================================================
# KVALITA TVARE / FILTRE PRE UKLADANIE
# =========================================================

FACE_SAVE_MIN_STD_DAY = 30.0
FACE_SAVE_MIN_STD_NIGHT = 26.0
FACE_SAVE_MIN_LAPL_DAY = 45.0
FACE_SAVE_MIN_LAPL_NIGHT = 22.0
FACE_NOISE_MAX_DAY = 20.0
FACE_NOISE_MAX_NIGHT = 17.0
LOWER_HALF_DIFF_MIN = 6.0

BBOX_PAD = 15
BBOX_MIN = 155
BBOX_R_MIN = 0.80
BBOX_R_MAX = 1.25
CROP_SCALE = 1.12
CROP_YSHIFT_DAY = -0.10
CROP_YSHIFT_NIGHT = -0.06


# =========================================================
# MEDIAPIPE / LIVENESS DETEKCIA
# =========================================================

MP_MIN_FACE_DET = 0.5
MP_MIN_FACE_PRES = 0.5
MP_MIN_TRACK = 0.5

LIVENESS_VIDEO_DURATION_MS = 3200
LIVENESS_VIDEO_FPS = 15
LIVENESS_MIN_FRAMES = 4

LIVENESS_BLINK_PEAK_LIVE = 0.12
LIVENESS_EAR_DELTA_LIVE = 0.075
LIVENESS_MOUTH_DELTA_LIVE = 0.020
LIVENESS_HEAD_DELTA_LIVE = 0.05
LIVENESS_SCORE_LIVE = 3

LIVENESS_BLINK_SPOOF_MAX = 0.085
LIVENESS_EAR_SPOOF_MAX = 0.050
LIVENESS_MOUTH_SPOOF_MAX = 0.008


# =========================================================
# VYTVORENIE PRIECINKOV
# =========================================================

os.makedirs(images_dir, exist_ok=True)
os.makedirs(annotated_dir, exist_ok=True)
os.makedirs(auth_hits_dir, exist_ok=True)
os.makedirs(unauth_dir, exist_ok=True)
os.makedirs(spoof_dir, exist_ok=True)
os.makedirs(to_sort_dir, exist_ok=True)
os.makedirs(os.path.dirname(HEARTBEAT_PATH), exist_ok=True)


# =========================================================
# NACITANIE MODELOV
# =========================================================

face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None


def load_lbph(model_path, labels_path):
    rec = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    rec.read(model_path)
    with open(labels_path, "r") as fh:
        label_to_name = json.load(fh)
    return rec, {int(k): v for k, v in label_to_name.items()}


# Nacitanie LBPH modelov pre denny a nocny rezim
recognizer_day, labels_day = load_lbph(day_model_path, day_labels_path)
recognizer_night, labels_night = load_lbph(night_model_path, night_labels_path)

net = None
# Nacitanie OpenCV DNN modelu pre detekciu tvare
if os.path.exists(dnn_prototxt) and os.path.exists(dnn_model):
    try:
        net = cv2.dnn.readNetFromCaffe(dnn_prototxt, dnn_model)
    except Exception:
        net = None


# =========================================================
# MEDIAPIPE NASTAVENIE
# =========================================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

landmarker = None
# Nacitanie MediaPipe modelu pre liveness detekciu
if os.path.exists(face_landmarker_model):
    try:
        mp_options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_landmarker_model),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=MP_MIN_FACE_DET,
            min_face_presence_confidence=MP_MIN_FACE_PRES,
            min_tracking_confidence=MP_MIN_TRACK,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True
        )
        landmarker = FaceLandmarker.create_from_options(mp_options)
    except Exception:
        landmarker = None


# =========================================================
# GLOBALNE PREMENNE BEHU PROGRAMU
# =========================================================

current_mode = "DAY"
cam_process = None
frame_queue = queue.Queue(maxsize=4)
stop_event = threading.Event()


# =========================================================
# POMOCNE FUNKCIE: heartbeat, logovanie, mazanie starych suborov
# =========================================================

def update_heartbeat():
    try:
        with open(HEARTBEAT_PATH, "w") as hb:
            hb.write(str(int(time.time())))
    except Exception:
        pass


def log_line(fh, msg):
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def delete_old_files_from_dir(dir_path, older_than_seconds, fh=None):
    if not os.path.exists(dir_path):
        return 0

    deleted = 0
    now = time.time()

    try:
        for name in os.listdir(dir_path):
            path = os.path.join(dir_path, name)

            try:
                if not os.path.isfile(path):
                    continue

                age = now - os.path.getmtime(path)
                if age >= older_than_seconds:
                    os.remove(path)
                    deleted += 1

            except Exception as e:
                if fh:
                    log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CLEANUP ERROR file={path} err={e}")
    except Exception as e:
        if fh:
            log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CLEANUP ERROR dir={dir_path} err={e}")

    return deleted


def delete_old_files_recursive(dir_path, older_than_seconds, fh=None):
    if not os.path.exists(dir_path):
        return 0

    deleted = 0
    now = time.time()

    for root, dirs, files in os.walk(dir_path, topdown=False):
        for name in files:
            path = os.path.join(root, name)
            try:
                age = now - os.path.getmtime(path)
                if age >= older_than_seconds:
                    os.remove(path)
                    deleted += 1
            except Exception as e:
                if fh:
                    log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CLEANUP ERROR file={path} err={e}")

        for name in dirs:
            path = os.path.join(root, name)
            try:
                if not os.listdir(path):
                    os.rmdir(path)
            except Exception:
                pass

    return deleted


def cleanup_old_images_and_trash(fh=None):
    older_than_seconds = DELETE_AFTER_DAYS * 24 * 60 * 60
    total_deleted = 0

    # Mazanie starych suborov z hlavnych priecinkov aplikacie
    for d in cleanup_dirs:
        total_deleted += delete_old_files_from_dir(d, older_than_seconds, fh)

    # Mazanie starych suborov aj z kosa
    total_deleted += delete_old_files_recursive(TRASH_FILES_DIR, older_than_seconds, fh)
    total_deleted += delete_old_files_from_dir(TRASH_INFO_DIR, older_than_seconds, fh)

    if fh:
        log_line(
            fh,
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CLEANUP DONE deleted={total_deleted} older_than_days={DELETE_AFTER_DAYS}"
        )


# =========================================================
# SENZOR OSVETLENIA A PREPINANIE DEN / NOC
# =========================================================

def read_lux():
    try:
        bus.write_byte(BH1750_ADDR, 0x10)
        time.sleep(0.18)
        data = bus.read_i2c_block_data(BH1750_ADDR, 0x00, 2)
        return ((data[0] << 8) | data[1]) / 1.2
    except Exception:
        return 10.0


def update_mode_by_lux(lux, cur):
    if cur != "NIGHT" and lux <= NIGHT_LUX:
        return "NIGHT"
    if cur != "DAY" and lux >= DAY_LUX:
        return "DAY"
    return cur


def set_hw_mode(mode):
    GPIO.output(IR_PIN, GPIO.HIGH if mode == "DAY" else GPIO.LOW)


# =========================================================
# POMOCNE FUNKCIE PRE SPRACOVANIE TVARE A KONTROLU KVALITY
# =========================================================

def preprocess_face(face_gray):
    return cv2.equalizeHist(cv2.resize(face_gray, (200, 200), interpolation=cv2.INTER_AREA))


def sharp_enough(gray_roi, thr):
    return cv2.Laplacian(gray_roi, cv2.CV_64F).var() >= thr


def contrast_ok(gray_roi):
    return gray_roi.std() > 24.0


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def bbox_ok(x, y, w, h, img_w, img_h):
    if h <= 0 or w <= 0:
        return False
    r = w / float(h)
    if r < BBOX_R_MIN or r > BBOX_R_MAX:
        return False
    if w < BBOX_MIN or h < BBOX_MIN:
        return False
    pad = BBOX_PAD
    if x < pad or y < pad or (x + w) > (img_w - pad) or (y + h) > (img_h - pad):
        return False
    return True


def adjust_box(x, y, w, h, img_w, img_h, mode):
    cx = x + w / 2.0
    cy = y + h / 2.0
    w2 = int(w * CROP_SCALE)
    h2 = int(h * CROP_SCALE)
    y_shift = CROP_YSHIFT_DAY if mode == "DAY" else CROP_YSHIFT_NIGHT
    x2 = max(0, int(cx - w2 / 2.0))
    y2 = max(0, int(cy - h2 / 2.0 + h2 * y_shift))
    if x2 + w2 > img_w:
        x2 = max(0, img_w - w2)
    if y2 + h2 > img_h:
        y2 = max(0, img_h - h2)
    return x2, y2, clamp(w2, 1, img_w - x2), clamp(h2, 1, img_h - y2)


def auth_t_for(name, mode):
    if name == "Iveta":
        return AUTH_T_IVETA_DAY if mode == "DAY" else AUTH_T_IVETA_NIGHT
    return AUTH_T_DAY_DEFAULT if mode == "DAY" else AUTH_T_NIGHT_DEFAULT


def direct_auth_t_for(name, mode):
    if name == "Iveta":
        return IVETA_DIRECT_AUTH_DAY if mode == "DAY" else IVETA_DIRECT_AUTH_NIGHT
    return SEBASTIAN_DIRECT_AUTH_DAY if mode == "DAY" else SEBASTIAN_DIRECT_AUTH_NIGHT


def spoof_suspect_t_for(name, mode):
    if name == "Iveta":
        return IVETA_SPOOF_SUSPECT_DAY if mode == "DAY" else IVETA_SPOOF_SUSPECT_NIGHT
    return SEBASTIAN_SPOOF_SUSPECT_DAY if mode == "DAY" else SEBASTIAN_SPOOF_SUSPECT_NIGHT


def face_noise_score(gray_roi):
    small = cv2.resize(gray_roi, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(small, cv2.GaussianBlur(small, (3, 3), 0)).mean())


def face_dynamic_range_ok(gray_roi):
    return (float(np.percentile(gray_roi, 90)) - float(np.percentile(gray_roi, 10))) >= 28.0


def face_structure_ok(gray_roi, mode):
    return face_noise_score(gray_roi) <= (18.0 if mode == "NIGHT" else 22.0) and face_dynamic_range_ok(gray_roi)


def face_save_std_ok(fg, mode):
    return float(fg.std()) >= (FACE_SAVE_MIN_STD_DAY if mode == "DAY" else FACE_SAVE_MIN_STD_NIGHT)


def face_save_lapl_ok(fg, mode):
    return cv2.Laplacian(fg, cv2.CV_64F).var() >= (FACE_SAVE_MIN_LAPL_DAY if mode == "DAY" else FACE_SAVE_MIN_LAPL_NIGHT)


def face_noise_ok(fg, mode):
    return face_noise_score(fg) <= (FACE_NOISE_MAX_DAY if mode == "DAY" else FACE_NOISE_MAX_NIGHT)


def lower_half_not_dominant(fg):
    h, w = fg.shape[:2]
    if h < 20 or w < 20:
        return False
    up_std = float(fg[:h // 2, :].std())
    low_std = float(fg[h // 2:, :].std())
    return abs(low_std - up_std) <= LOWER_HALF_DIFF_MIN or up_std >= low_std * 0.65


def left_right_balance_ok(fg):
    h, w = fg.shape[:2]
    if h < 20 or w < 20:
        return False
    ls = float(fg[:, :w // 2].std())
    rs = float(fg[:, w // 2:].std())
    if ls < 1.0 or rs < 1.0:
        return False
    ratio = ls / rs if rs > 0 else 999.0
    return 0.30 <= ratio <= 3.20


def final_face_save_ok(fg, mode):
    if fg is None or fg.size == 0:
        return False
    return (
        face_structure_ok(fg, mode)
        and face_save_std_ok(fg, mode)
        and face_save_lapl_ok(fg, mode)
        and face_noise_ok(fg, mode)
        and lower_half_not_dominant(fg)
        and left_right_balance_ok(fg)
    )


# =========================================================
# DETEKCIA TVARE: DNN / HAAR / NMS
# =========================================================

def dnn_best_face_box(img_bgr, thr, min_size):
    if net is None:
        return None, None
    h, w = img_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(img_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
    net.setInput(blob)
    det = net.forward()
    best = None
    best_conf = 0.0
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf < thr:
            continue
        x1 = clamp(int(det[0, 0, i, 3] * w), -w, 2 * w)
        y1 = clamp(int(det[0, 0, i, 4] * h), -h, 2 * h)
        x2 = clamp(int(det[0, 0, i, 5] * w), -w, 2 * w)
        y2 = clamp(int(det[0, 0, i, 6] * h), -h, 2 * h)
        bw = x2 - x1
        bh = y2 - y1
        if bw < min_size or bh < min_size:
            continue
        if conf > best_conf:
            best_conf = conf
            best = (x1, y1, bw, bh)
    return best, best_conf


def dnn_best_face_box_fast(img_bgr, thr, min_size, det_w=800):
    if net is None:
        return None, None
    h0, w0 = img_bgr.shape[:2]
    if w0 <= det_w:
        return dnn_best_face_box(img_bgr, thr, min_size)
    scale = det_w / float(w0)
    small = cv2.resize(img_bgr, (det_w, int(h0 * scale)), interpolation=cv2.INTER_LINEAR)
    bb, conf = dnn_best_face_box(small, thr, int(min_size * scale))
    if bb is None:
        return None, None
    x, y, w, h = bb
    return (int(x / scale), int(y / scale), int(w / scale), int(h / scale)), conf


def detect_faces_dnn_multi(img, mode):
    if net is None:
        return []
    thr = DNN_THR_DAY if mode == "DAY" else DNN_THR_NIGHT
    min_size = MIN_FACE_SIZE_DAY if mode == "DAY" else MIN_FACE_SIZE_NIGHT
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
    net.setInput(blob)
    det = net.forward()
    out = []
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf < thr:
            continue
        x1 = max(0, int(det[0, 0, i, 3] * w))
        y1 = max(0, int(det[0, 0, i, 4] * h))
        x2 = min(w, int(det[0, 0, i, 5] * w))
        y2 = min(h, int(det[0, 0, i, 6] * h))
        bw, bh = x2 - x1, y2 - y1
        if bw < min_size or bh < min_size:
            continue
        x1, y1, bw, bh = adjust_box(x1, y1, bw, bh, w, h, mode)
        if bbox_ok(x1, y1, bw, bh, w, h):
            out.append((x1, y1, bw, bh, conf))
    return nms_boxes(out, iou_threshold=0.45)


def haar_best_face_box_ok(gray, img_w, img_h):
    if face_cascade is None or face_cascade.empty():
        return None
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=8, minSize=(120, 120))
    if len(faces) == 0:
        return None
    faces_ok = [f for f in faces if bbox_ok(int(f[0]), int(f[1]), int(f[2]), int(f[3]), img_w, img_h)]
    if not faces_ok:
        return None
    faces_ok = sorted(faces_ok, key=lambda t: t[2] * t[3], reverse=True)
    return tuple(int(v) for v in faces_ok[0])


def detect_faces_haar_multi(gray, img_w, img_h):
    if face_cascade is None or face_cascade.empty():
        return []
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.06, minNeighbors=10, minSize=(80, 80))
    out = []
    for f in faces:
        x, y, w, h = [int(v) for v in f]
        if bbox_ok(x, y, w, h, img_w, img_h):
            out.append((x, y, w, h, 0.0))
    return out


def nms_boxes(detections, iou_threshold=0.45):
    if len(detections) == 0:
        return []
    boxes = np.array([(x, y, w, h) for x, y, w, h, c in detections], dtype=np.float32)
    scores = np.array([c for x, y, w, h, c in detections], dtype=np.float32)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou < iou_threshold]
    return [detections[i] for i in keep]


# =========================================================
# ROZPOZNAVANIE TVARE A MEDIAPIPE LIVENESS VYPOCTY
# =========================================================

def recognize(face_gray, mode):
    rec = recognizer_day if mode == "DAY" else recognizer_night
    lmap = labels_day if mode == "DAY" else labels_night
    if rec is None:
        return "no_model", 999.0, preprocess_face(face_gray)
    proc = preprocess_face(face_gray)
    label, confidence = rec.predict(proc)
    return lmap.get(label, "unknown"), float(confidence), proc


def lm_xy(landmarks, idx):
    return np.array([landmarks[idx].x, landmarks[idx].y], dtype=np.float32)


def dist2(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio_mp(landmarks, left=True):
    if left:
        p1, p2, p3, p4, p5, p6 = (lm_xy(landmarks, i) for i in [33, 160, 158, 133, 153, 144])
    else:
        p1, p2, p3, p4, p5, p6 = (lm_xy(landmarks, i) for i in [362, 385, 387, 263, 373, 380])
    horiz = dist2(p1, p4)
    if horiz <= 1e-6:
        return 0.0
    return (dist2(p2, p6) + dist2(p3, p5)) / 2.0 / horiz


def mouth_open_ratio_mp(landmarks):
    horiz = dist2(lm_xy(landmarks, 78), lm_xy(landmarks, 308))
    if horiz <= 1e-6:
        return 0.0
    return dist2(lm_xy(landmarks, 13), lm_xy(landmarks, 14)) / horiz


def head_pose_proxy_mp(landmarks):
    nose = lm_xy(landmarks, 1)
    left_cheek = lm_xy(landmarks, 234)
    right_cheek = lm_xy(landmarks, 454)
    chin = lm_xy(landmarks, 152)
    face_w = dist2(left_cheek, right_cheek)
    face_h = dist2(nose, chin)
    if face_w <= 1e-6 or face_h <= 1e-6:
        return 0.0, 0.0
    cx = (left_cheek[0] + right_cheek[0]) / 2.0
    return float((nose[0] - cx) / face_w), float((chin[1] - nose[1]) / face_h)


# =========================================================
# NAHRANIE KRATKEHO VIDEA A VYHODNOTENIE LIVENESS
# =========================================================

def capture_liveness_video(mode):
    if not os.path.exists(video_cmd):
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".h264", delete=False)
    tmp_path = tmp.name
    tmp.close()
    cmd = [
        video_cmd, "-o", tmp_path,
        "--timeout", str(LIVENESS_VIDEO_DURATION_MS),
        "--width", "640", "--height", "480",
        "--framerate", str(LIVENESS_VIDEO_FPS),
        "--nopreview", "--codec", "h264", "--inline"
    ]
    if mode == "NIGHT":
        cmd += ["--shutter", "12000", "--gain", "8.0", "--awb", "auto"]
    else:
        cmd += ["--awb", "auto"]
    try:
        subprocess.run(cmd, check=False, timeout=LIVENESS_VIDEO_DURATION_MS / 1000 + 3)
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        return None
    if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1024:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        return None
    return tmp_path


def liveness_from_video(video_path, log_file=None):
    if landmarker is None or not video_path or not os.path.exists(video_path):
        return "unknown"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "unknown"
    fps_real = cap.get(cv2.CAP_PROP_FPS)
    if fps_real <= 0:
        fps_real = float(LIVENESS_VIDEO_FPS)
    frame_ms = 1000.0 / fps_real
    ears = []
    mouths = []
    yaws = []
    pitches = []
    eye_blends = []
    frame_idx = 0
    base_ts = int(time.time() * 1000)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame is None or frame.size == 0:
            frame_idx += 1
            continue
        ts_ms = base_ts + int(frame_idx * frame_ms)
        frame_idx += 1
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        try:
            result = landmarker.detect_for_video(mp_image, ts_ms)
        except Exception:
            continue
        if not result or not result.face_landmarks:
            continue
        lm = result.face_landmarks[0]
        bs = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                bs[cat.category_name] = float(cat.score)
        ear = (eye_aspect_ratio_mp(lm, True) + eye_aspect_ratio_mp(lm, False)) / 2.0
        mouth = mouth_open_ratio_mp(lm)
        yaw, pitch = head_pose_proxy_mp(lm)
        blink = max(bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0))
        ears.append(ear)
        mouths.append(mouth)
        yaws.append(yaw)
        pitches.append(pitch)
        eye_blends.append(blink)

    cap.release()

    if len(ears) < LIVENESS_MIN_FRAMES:
        if log_file:
            log_file.write(f"  VIDEO LIVENESS: nedostatok snimok ({len(ears)}) -> unknown\n")
            log_file.flush()
        return "unknown"

    ear_delta = max(ears) - min(ears)
    mouth_delta = max(mouths) - min(mouths)
    yaw_delta = max(yaws) - min(yaws)
    pitch_delta = max(pitches) - min(pitches)
    blink_peak = max(eye_blends)

    if log_file:
        log_file.write(
            f"  VIDEO LIVENESS: frames={len(ears)} "
            f"blink_peak={blink_peak:.4f} "
            f"ear_delta={ear_delta:.4f} "
            f"mouth_delta={mouth_delta:.4f} "
            f"yaw_delta={yaw_delta:.4f} "
            f"pitch_delta={pitch_delta:.4f}\n"
        )
        log_file.flush()

    score = 0
    if blink_peak >= LIVENESS_BLINK_PEAK_LIVE:
        score += 2
    if ear_delta >= LIVENESS_EAR_DELTA_LIVE:
        score += 2
    if mouth_delta >= LIVENESS_MOUTH_DELTA_LIVE:
        score += 2
    if yaw_delta >= LIVENESS_HEAD_DELTA_LIVE or pitch_delta >= LIVENESS_HEAD_DELTA_LIVE:
        score += 1

    non_rigid_live = (
        blink_peak >= LIVENESS_BLINK_PEAK_LIVE
        or ear_delta >= LIVENESS_EAR_DELTA_LIVE
        or mouth_delta >= LIVENESS_MOUTH_DELTA_LIVE
    )

    if score >= LIVENESS_SCORE_LIVE and non_rigid_live:
        if log_file:
            log_file.write(
                f"  VIDEO LIVENESS -> live (score={score} blink={blink_peak:.4f} ear={ear_delta:.4f} mouth={mouth_delta:.4f} yaw={yaw_delta:.4f} pitch={pitch_delta:.4f})\n"
            )
            log_file.flush()
        return "live"

    if (
        blink_peak < LIVENESS_BLINK_SPOOF_MAX
        and ear_delta < LIVENESS_EAR_SPOOF_MAX
        and mouth_delta < LIVENESS_MOUTH_SPOOF_MAX
        and yaw_delta < 0.020
        and pitch_delta < 0.020
    ):
        if log_file:
            log_file.write("  VIDEO LIVENESS -> spoof\n")
            log_file.flush()
        return "spoof"

    if log_file:
        log_file.write("  VIDEO LIVENESS -> unknown\n")
        log_file.flush()
    return "unknown"


# =========================================================
# TELEGRAM A KAMERA
# =========================================================

def send_telegram_photo(photo_path, caption):
    global tg_next_send
    if time.time() < tg_next_send:
        return
    subprocess.run([
        "curl", "-s",
        "-F", f"chat_id={TELEGRAM_CHAT_ID}",
        "-F", f"caption={caption}",
        "-F", f"photo=@{photo_path}",
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    ])
    tg_next_send = time.time() + TG_MIN_INTERVAL


def capture_image(path, timeout_ms, mode):
    cmd = [
        "nice", "-n", "10",
        camera_cmd,
        "-o", path,
        "--timeout", str(timeout_ms),
        "--width", "1640",
        "--height", "1232",
        "--quality", "95",
        "--nopreview",
        "--metering", "centre"
    ]
    if mode == "NIGHT":
        cmd += ["--shutter", "12000", "--gain", "8.0", "--awb", "auto"]
    else:
        cmd += ["--awb", "auto"]
    subprocess.run(cmd, check=False)


def stop_camera_stream():
    global cam_process
    if cam_process is not None:
        try:
            cam_process.terminate()
            cam_process.wait(timeout=3)
        except Exception:
            try:
                cam_process.kill()
            except Exception:
                pass
        cam_process = None
    if os.path.exists(FIFO_PATH):
        try:
            os.unlink(FIFO_PATH)
        except Exception:
            pass


def start_camera_stream(mode):
    global cam_process
    stop_camera_stream()
    if os.path.exists(FIFO_PATH):
        os.unlink(FIFO_PATH)
    os.mkfifo(FIFO_PATH)
    cmd = [
        video_cmd,
        "-o", FIFO_PATH,
        "--timeout", "0",
        "--width", "640", "--height", "480",
        "--framerate", "15",
        "--codec", "mjpeg",
        "--quality", "70",
        "--nopreview",
        "--flush"
    ]
    if mode == "NIGHT":
        cmd += ["--shutter", "12000", "--gain", "8.0", "--awb", "auto"]
    else:
        cmd += ["--awb", "auto"]
    cam_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# =========================================================
# STREAM Z KAMERY A NACITAVANIE FRAMEOV
# =========================================================

def reader_thread_fn():
    while not stop_event.is_set():
        if not os.path.exists(FIFO_PATH):
            time.sleep(0.1)
            continue
        try:
            fifo_fd = open(FIFO_PATH, "rb")
        except Exception:
            time.sleep(0.1)
            continue
        buf = b""
        try:
            while not stop_event.is_set():
                chunk = fifo_fd.read(4096)
                if not chunk:
                    break
                buf += chunk
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        buf = b""
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        buf = buf[start:]
                        break
                    jpeg_data = buf[start:end + 2]
                    buf = buf[end + 2:]
                    arr = np.frombuffer(jpeg_data, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        while frame_queue.full():
                            try:
                                frame_queue.get_nowait()
                            except queue.Empty:
                                break
                        try:
                            frame_queue.put_nowait(img)
                        except Exception:
                            pass
        except Exception:
            pass
        finally:
            try:
                fifo_fd.close()
            except Exception:
                pass
        time.sleep(0.05)


def flush_frames():
    while True:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            break


# =========================================================
# ANALYZA FRAMEU CEZ DEN
# =========================================================

def analyze_day_frame(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    img_h, img_w = img.shape[:2]
    sharp_thr = SHARPNESS_T_DAY

    dnn_faces = detect_faces_dnn_multi(img, "DAY")
    haar_faces = detect_faces_haar_multi(gray_eq, img_w, img_h) if len(dnn_faces) == 0 else []
    all_faces = [(x, y, w, h, c, "dnn") for x, y, w, h, c in dnn_faces]
    all_faces += [(x, y, w, h, c, "haar") for x, y, w, h, c in haar_faces]

    detections = []

    for (x, y, bw, bh, det_conf, source) in all_faces:
        x = max(0, x)
        y = max(0, y)
        bw = min(bw, img_w - x)
        bh = min(bh, img_h - y)
        face_gray = gray[y:y + bh, x:x + bw]
        if face_gray.size == 0:
            continue

        sharpness = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
        std_val = float(face_gray.std())
        lapl_val = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
        noise_val = float(face_noise_score(face_gray))
        dyn_val = float(np.percentile(face_gray, 90) - np.percentile(face_gray, 10))

        basic_ok = sharp_enough(face_gray, sharp_thr)
        final_ok = basic_ok and final_face_save_ok(face_gray, "DAY")

        name, confidence, face_proc = recognize(face_gray, "DAY")

        detections.append({
            "name": name,
            "confidence": confidence,
            "face_proc": face_proc,
            "frame": img.copy(),
            "bbox": (x, y, bw, bh),
            "source": source,
            "det_conf": float(det_conf),
            "sharpness": sharpness,
            "std": std_val,
            "lapl": lapl_val,
            "noise": noise_val,
            "dyn": dyn_val,
            "basic_ok": basic_ok,
            "final_ok": final_ok
        })

    return detections


def save_frame_and_annotated(frame, bbox, mode, img_ts, idx, label_text, color):
    x, y, bw, bh = bbox
    frame_path = f"{images_dir}/motion_{mode}_{img_ts}_{idx}.jpg"
    ann_path = f"{annotated_dir}/annotated_{mode}_{img_ts}_{idx}.jpg"
    annotated = frame.copy()
    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
    cv2.putText(annotated, label_text, (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(annotated, f"MODE: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(frame_path, frame)
    cv2.imwrite(ann_path, annotated)
    return frame_path, ann_path


def choose_best_pool(preds):
    if not preds:
        return None
    finals = [p for p in preds if p["final_ok"]]
    basics = [p for p in preds if p["basic_ok"]]
    pool = finals if finals else basics if basics else preds
    return min(pool, key=lambda p: (p["confidence"], -p["sharpness"], -p["std"]))


def restart_stream_after_mode(mode):
    start_camera_stream(mode)
    time.sleep(2.0)
    flush_frames()


# =========================================================
# SPRACOVANIE POHYBU CEZ DEN
# =========================================================

def process_day_motion(fh, lux):
    global next_allowed

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line(fh, f"{ts} MOTION (mode=DAY, lux={lux:.2f})")
    time.sleep(DAY_MOTION_START_DELAY)
    flush_frames()

    start_t = time.time()
    frame_idx = 0
    burst_preds = []

    while time.time() - start_t < MOTION_ANALYZE_SECONDS_DAY:
        if len(burst_preds) >= MAX_COLLECTED_FACES:
            break

        try:
            img = frame_queue.get(timeout=0.8)
        except queue.Empty:
            continue

        if img is None or img.size == 0:
            continue

        if PROCESS_EVERY_NTH_FRAME > 1 and (frame_idx % PROCESS_EVERY_NTH_FRAME) != 0:
            frame_idx += 1
            continue

        detections = analyze_day_frame(img)
        img_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        if not detections:
            ts_det = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line(fh, f"{ts_det} FRAME {frame_idx}: no_face")
            frame_idx += 1
            continue

        for d in detections:
            name = d["name"]
            confidence = d["confidence"]
            face_proc = d["face_proc"]
            frame = d["frame"]
            bbox = d["bbox"]
            sharpness = d["sharpness"]
            std_val = d["std"]
            lapl_val = d["lapl"]
            noise_val = d["noise"]
            dyn_val = d["dyn"]
            basic_ok = d["basic_ok"]
            final_ok = d["final_ok"]
            source = d["source"]
            det_conf = d["det_conf"]

            if name in AUTHORIZED_NAMES and confidence < spoof_suspect_t_for(name, "DAY"):
                color = (0, 255, 0)
                label_text = f"{name} ({confidence:.1f})"
            else:
                color = (0, 0, 255)
                label_text = f"UNAUTH ({confidence:.1f})"

            frame_path, ann_path = save_frame_and_annotated(
                frame, bbox, "DAY", img_ts, frame_idx, label_text, color
            )

            burst_preds.append({
                "name": name,
                "confidence": float(confidence),
                "face_proc": face_proc.copy(),
                "img_ts": img_ts,
                "frame_idx": frame_idx,
                "frame_path": frame_path,
                "ann_path": ann_path,
                "bbox": bbox,
                "frame": frame.copy(),
                "basic_ok": basic_ok,
                "final_ok": final_ok,
                "sharpness": sharpness,
                "std": std_val,
                "lapl": lapl_val,
                "noise": noise_val,
                "dyn": dyn_val,
                "source": source,
                "det_conf": det_conf
            })

            ts_det = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line(
                fh,
                f"{ts_det} FRAME {frame_idx}: pred={name} conf={confidence:.1f} "
                f"basic_ok={basic_ok} final_ok={final_ok} sharp={sharpness:.1f} std={std_val:.1f} "
                f"lapl={lapl_val:.1f} noise={noise_val:.2f} dyn={dyn_val:.1f} src={source} dnn={det_conf:.2f}"
            )

        frame_idx += 1

    ts_end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line(fh, f"{ts_end} COLLECTED_FACES total={len(burst_preds)} mode=DAY")

    if not burst_preds:
        ts_none = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line(fh, f"{ts_none} RESULT no usable detections")
        next_allowed = time.time() + min_interval_s
        time.sleep(0.2)
        return

    auth_preds = [p for p in burst_preds if p["name"] in AUTHORIZED_NAMES]
    by_name = defaultdict(list)
    for p in auth_preds:
        by_name[p["name"]].append(p)

    authorized = False
    best = None

    for nm, preds in by_name.items():
        confs = [p["confidence"] for p in preds]
        final_hits = sum(1 for p in preds if p["final_ok"])
        basic_hits = sum(1 for p in preds if p["basic_ok"])
        med = float(median(confs))
        mn = float(min(confs))
        mx = float(max(confs))
        avg = float(sum(confs) / len(confs))
        spread = float(mx - mn)
        thr_nm = auth_t_for(nm, "DAY")

        ts_sum = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line(
            fh,
            f"{ts_sum} SUMMARY {nm}: count={len(confs)} median={med:.1f} avg={avg:.1f} "
            f"min={mn:.1f} max={mx:.1f} spread={spread:.1f} basic_hits={basic_hits} "
            f"final_hits={final_hits} thr={thr_nm:.1f} direct={direct_auth_t_for(nm, 'DAY'):.1f} "
            f"spoof={spoof_suspect_t_for(nm, 'DAY'):.1f}"
        )

        if nm == "Iveta":
            cond_auth = (
                len(confs) >= MIN_HITS_SAME_NAME_DAY
                and len(confs) >= min(MIN_COLLECTED_FACES, max(1, len(burst_preds)))
                and med < thr_nm
                and mn < (direct_auth_t_for(nm, "DAY") + 2.0)
                and spread < 35.0
            )
        else:
            cond_auth = (
                len(confs) >= MIN_HITS_SAME_NAME_DAY
                and len(confs) >= min(MIN_COLLECTED_FACES, max(1, len(burst_preds)))
                and med < thr_nm
                and spread < SPREAD_T_DAY
                and mn < (direct_auth_t_for(nm, "DAY") + 2.0)
                and basic_hits >= 2
            )

        if cond_auth:
            best = choose_best_pool(preds)
            authorized = True
            break

    if not authorized:
        best_any = choose_best_pool(burst_preds)
        if best_any is not None:
            thr_any = direct_auth_t_for(best_any["name"], "DAY")
            if (
                best_any["name"] in AUTHORIZED_NAMES
                and best_any["confidence"] < thr_any
                and (best_any["basic_ok"] or best_any["name"] == "Iveta")
            ):
                authorized = True
                best = best_any
                ts_fb = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_line(
                    fh,
                    f"{ts_fb} AUTH_FALLBACK name={best_any['name']} conf={best_any['confidence']:.1f} "
                    f"basic_ok={best_any['basic_ok']} final_ok={best_any['final_ok']}"
                )

    if authorized and best is not None:
        name = best["name"]
        confidence = best["confidence"]
        face_proc = best["face_proc"]
        img_ts = best["img_ts"]
        bi = best["frame_idx"]
        frame_path = best["frame_path"]
        bb = best["bbox"]

        ts_lv = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line(fh, f"{ts_lv} LIVENESS CHECK pre {name} (conf={confidence:.1f}, mode=DAY)")

        stop_camera_stream()
        time.sleep(0.4)
        video_path = capture_liveness_video("DAY")
        live_state = liveness_from_video(video_path, log_file=fh)
        if video_path:
            try:
                os.unlink(video_path)
            except Exception:
                pass
        restart_stream_after_mode("DAY")

        def send_spoof_alert(reason_label):
            out_face = f"{spoof_dir}/spoof_DAY_{name}_{reason_label}_{img_ts}_{bi}_{int(confidence)}.jpg"
            cv2.imwrite(out_face, face_proc)
            tg_path = f"{annotated_dir}/tg_spoof_DAY_{reason_label}_{img_ts}_{bi}.jpg"
            img_tg = cv2.imread(frame_path) if frame_path and os.path.exists(frame_path) else None
            if img_tg is not None:
                x, y, wbox, hbox = bb
                cv2.rectangle(img_tg, (x, y), (x + wbox, y + hbox), (0, 165, 255), 2)
                cv2.putText(img_tg, f"SPOOF/{reason_label}", (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                cv2.putText(img_tg, "MODE: DAY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imwrite(tg_path, img_tg)
                send_telegram_photo(tg_path, f"Bol zachyteny spoof ({reason_label})")
            else:
                send_telegram_photo(out_face, f"Bol zachyteny spoof ({reason_label})")

        if live_state == "live":
            out_face = f"{auth_hits_dir}/auth_DAY_{name}_{img_ts}_{bi}_{int(confidence)}.jpg"
            cv2.imwrite(out_face, face_proc)
            ts_ok = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line(fh, f"{ts_ok} AUTH OK: {name}")
        elif live_state == "spoof":
            send_spoof_alert("detected")
            ts_sp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line(fh, f"{ts_sp} SPOOF detected: {name}")
        else:
            out_face = f"{to_sort_dir}/day_unknown_{name}_{img_ts}_{bi}_{int(confidence)}.jpg"
            cv2.imwrite(out_face, face_proc)
            ts_un = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line(fh, f"{ts_un} LIVENESS unknown -> saved_to_sort: {name} conf={confidence:.1f}")
    else:
        best_det = choose_best_pool(burst_preds)
        if best_det is not None:
            name = best_det["name"]
            confidence = best_det["confidence"]
            face_proc = best_det["face_proc"]
            img_ts = best_det["img_ts"]
            bi = best_det["frame_idx"]
            frame_path = best_det["frame_path"]
            bb = best_det["bbox"]

            if name in AUTHORIZED_NAMES and confidence >= spoof_suspect_t_for(name, "DAY"):
                out_face = f"{spoof_dir}/spoof_DAY_{name}_highconf_{img_ts}_{bi}_{int(confidence)}.jpg"
                cv2.imwrite(out_face, face_proc)
                tg_path = f"{annotated_dir}/tg_spoof_DAY_{img_ts}_{bi}.jpg"
                img_tg = cv2.imread(frame_path) if frame_path and os.path.exists(frame_path) else None
                if img_tg is not None:
                    x, y, wbox, hbox = bb
                    cv2.rectangle(img_tg, (x, y), (x + wbox, y + hbox), (0, 165, 255), 2)
                    cv2.putText(img_tg, "SPOOF SUSPECT", (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    cv2.putText(img_tg, "MODE: DAY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.imwrite(tg_path, img_tg)
                    send_telegram_photo(tg_path, "Bol zachyteny pravdepodobny spoof")
                else:
                    send_telegram_photo(out_face, "Bol zachyteny pravdepodobny spoof")
                ts_sp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_line(fh, f"{ts_sp} SPOOF SUSPECT by confidence: {name} conf={confidence:.1f}")
            else:
                out_face = f"{unauth_dir}/unauth_DAY_{img_ts}_{bi}_pred-{name}_{int(confidence)}.jpg"
                cv2.imwrite(out_face, face_proc)
                tg_path = f"{annotated_dir}/tg_unauth_DAY_{img_ts}_{bi}.jpg"
                img_tg = cv2.imread(frame_path) if frame_path and os.path.exists(frame_path) else None
                if img_tg is not None:
                    x, y, wbox, hbox = bb
                    cv2.rectangle(img_tg, (x, y), (x + wbox, y + hbox), (0, 0, 255), 2)
                    cv2.putText(img_tg, "UNAUTHORIZED", (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(img_tg, "MODE: DAY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.imwrite(tg_path, img_tg)
                    send_telegram_photo(tg_path, "Neautorizovana osoba sa pokusa vniknut")
                else:
                    send_telegram_photo(out_face, "Neautorizovana osoba sa pokusa vniknut")
                ts_un = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_line(fh, f"{ts_un} UNAUTHORIZED final: pred={name} conf={confidence:.1f} mode=DAY")

    next_allowed = time.time() + min_interval_s
    time.sleep(0.2)


# =========================================================
# SPRACOVANIE POHYBU V NOCI
# =========================================================

def process_night_motion(fh, lux):
    global next_allowed

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line(fh, f"{ts} MOTION (mode=NIGHT, lux={lux:.2f})")

    for wshot in range(warmup_shots):
        img_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        warm_fn = f"{images_dir}/warmup_NIGHT_{img_ts}_{wshot+1}.jpg"
        capture_image(warm_fn, 250, "NIGHT")
        time.sleep(0.12)

    burst_preds = []
    last_bb = None

    for i in range(burst_count):
        img_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        filename = f"{images_dir}/motion_NIGHT_{img_ts}_{i+1}.jpg"
        annotated_path = f"{annotated_dir}/annotated_NIGHT_{img_ts}_{i+1}.jpg"

        capture_image(filename, 550, "NIGHT")
        img = cv2.imread(filename)
        if img is None:
            log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} FRAME {i}: no_image")
            time.sleep(burst_delay_s)
            continue

        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        img_h, img_w = gray.shape[:2]

        bb = None
        if last_bb is not None and (i % DNN_EVERY_N) != 0:
            x, y, wbox, hbox = last_bb
            if bbox_ok(x, y, wbox, hbox, img_w, img_h):
                roi = gray[y:y+hbox, x:x+wbox]
                if roi.size > 0 and sharp_enough(roi, SHARPNESS_T_NIGHT) and contrast_ok(roi):
                    bb = last_bb
                else:
                    last_bb = None
            else:
                last_bb = None

        if bb is None:
            bb_raw, bb_conf = dnn_best_face_box_fast(img, DNN_THR_NIGHT, MIN_FACE_SIZE_NIGHT, det_w=DETECT_W)
            if bb_raw is not None and bb_conf is not None and bb_conf >= DNN_THR_NIGHT:
                x, y, wbox, hbox = bb_raw
                x = clamp(x, 0, img_w - 1)
                y = clamp(y, 0, img_h - 1)
                wbox = clamp(wbox, 1, img_w - x)
                hbox = clamp(hbox, 1, img_h - y)
                x, y, wbox, hbox = adjust_box(x, y, wbox, hbox, img_w, img_h, "NIGHT")
                if bbox_ok(x, y, wbox, hbox, img_w, img_h):
                    bb = (x, y, wbox, hbox)
            if bb is None:
                hb = haar_best_face_box_ok(gray, img_w, img_h)
                if hb is not None:
                    bb = hb

        any_face = False

        if bb is not None:
            x, y, wbox, hbox = bb
            face_gray = gray[y:y+hbox, x:x+wbox]
            if (
                face_gray.size > 0
                and sharp_enough(face_gray, SHARPNESS_T_NIGHT)
                and contrast_ok(face_gray)
                and face_structure_ok(face_gray, "NIGHT")
            ):
                last_bb = bb
                any_face = True
                face_proc = preprocess_face(face_gray)
                pred_label, confidence = recognizer_night.predict(face_proc)
                name = labels_night.get(pred_label, "unknown")

                draw_thr = auth_t_for(name, "NIGHT") + 35.0 if name in AUTHORIZED_NAMES else (AUTH_T_NIGHT_DEFAULT + 35.0)
                is_auth_draw = (name in AUTHORIZED_NAMES) and (confidence < draw_thr)
                color = (0, 255, 0) if is_auth_draw else (0, 0, 255)
                text = f"{name} ({confidence:.1f})" if is_auth_draw else f"UNAUTH ({confidence:.1f})"
                cv2.rectangle(img, (x, y), (x + wbox, y + hbox), color, 2)
                cv2.putText(img, text, (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                burst_preds.append((name, float(confidence), face_proc, img_ts, i + 1, 1, annotated_path, filename, (x, y, wbox, hbox)))
                log_line(
                    fh,
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} FRAME {i}: pred={name} conf={confidence:.1f} "
                    f"sharp={float(cv2.Laplacian(face_gray, cv2.CV_64F).var()):.1f} std={float(face_gray.std()):.1f}"
                )

                good = []
                for p in burst_preds:
                    nm = p[0]
                    if nm in AUTHORIZED_NAMES and p[1] < min(auth_t_for(nm, "NIGHT"), NIGHT_AUTH_MAX_CONF):
                        good.append(p)

                by_name_tmp = defaultdict(list)
                for p in good:
                    by_name_tmp[p[0]].append(p[1])

                done = False
                for nm, confs in by_name_tmp.items():
                    if len(confs) >= MIN_HITS_SAME_NAME_NIGHT:
                        if (max(confs) - min(confs)) < SPREAD_T_NIGHT and median(confs) < min(auth_t_for(nm, "NIGHT"), NIGHT_AUTH_MAX_CONF):
                            done = True
                            break

                cv2.putText(img, "MODE: NIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imwrite(annotated_path, img)

                if done:
                    break
            else:
                log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} FRAME {i}: face_rejected")
                last_bb = None
        else:
            log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} FRAME {i}: no_face")

        if any_face:
            cv2.putText(img, "MODE: NIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imwrite(annotated_path, img)

        time.sleep(burst_delay_s)

    log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} COLLECTED_FACES total={len(burst_preds)} mode=NIGHT")

    auth_preds = [p for p in burst_preds if p[0] in AUTHORIZED_NAMES]
    by_name = defaultdict(list)
    for p in auth_preds:
        by_name[p[0]].append(p)

    authorized = False
    best = None

    for nm, preds in by_name.items():
        confs = [x[1] for x in preds]
        if len(confs) >= MIN_HITS_SAME_NAME_NIGHT:
            med = median(confs)
            spread = max(confs) - min(confs)
            thr_nm = min(auth_t_for(nm, "NIGHT"), NIGHT_AUTH_MAX_CONF)
            avg = sum(confs) / len(confs)
            log_line(
                fh,
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} SUMMARY {nm}: count={len(confs)} median={med:.1f} avg={avg:.1f} "
                f"min={min(confs):.1f} max={max(confs):.1f} spread={spread:.1f} thr={thr_nm:.1f} direct={direct_auth_t_for(nm, 'NIGHT'):.1f}"
            )
            if med < thr_nm and spread < SPREAD_T_NIGHT:
                best = min(preds, key=lambda t: t[1])
                authorized = True
                break

    if (not authorized) and len(burst_preds) > 0:
        best_any = min(burst_preds, key=lambda t: t[1])
        thr_any = min(auth_t_for(best_any[0], "NIGHT") - 3.0, NIGHT_AUTH_MAX_CONF)
        if best_any[0] in AUTHORIZED_NAMES and best_any[1] < thr_any:
            authorized = True
            best = best_any
            log_line(
                fh,
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} AUTH_FALLBACK name={best_any[0]} conf={best_any[1]:.1f}"
            )

    if authorized and best is not None:
        name, confidence, face_proc, img_ts, bi, bj, ann_path, frame_path, bb = best
        out_face = f"{auth_hits_dir}/auth_NIGHT_{name}_{img_ts}_{bi}_{bj}_{int(confidence)}.jpg"
        cv2.imwrite(out_face, face_proc)
        log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} AUTH OK NIGHT: {name} conf={confidence:.1f}")
    else:
        if len(burst_preds) > 0:
            name, confidence, face_proc, img_ts, bi, bj, ann_path, frame_path, bb = min(burst_preds, key=lambda t: t[1])
            out_face = f"{unauth_dir}/unauth_NIGHT_{img_ts}_{bi}_{bj}_pred-{name}_{int(confidence)}.jpg"
            cv2.imwrite(out_face, face_proc)

            caption = "Neautorizovana osoba sa pokusa vniknut"
            tg_path = f"{annotated_dir}/tg_unauth_NIGHT_{img_ts}_{bi}_{bj}.jpg"
            img_tg = cv2.imread(frame_path) if (frame_path is not None and os.path.exists(frame_path)) else None

            if img_tg is not None:
                x, y, wbox, hbox = bb
                cv2.rectangle(img_tg, (x, y), (x + wbox, y + hbox), (0, 0, 255), 2)
                cv2.putText(img_tg, "UNAUTHORIZED", (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(img_tg, "MODE: NIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imwrite(tg_path, img_tg)
                send_telegram_photo(tg_path, caption)
            else:
                send_telegram_photo(out_face, caption)

            log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UNAUTHORIZED final: pred={name} conf={confidence:.1f} mode=NIGHT")
        else:
            log_line(fh, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} RESULT no usable detections")

    next_allowed = time.time() + min_interval_s
    time.sleep(0.2)


# =========================================================
# HLAVNA INICIALIZACIA HARDVERU A SPUSTENIE PROGRAMU
# =========================================================

GPIO.setmode(GPIO.BCM)
GPIO.setup(PIR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
GPIO.setup(IR_PIN, GPIO.OUT)

set_hw_mode(current_mode)
time.sleep(0.3)
start_camera_stream("DAY")
time.sleep(1.5)
reader = threading.Thread(target=reader_thread_fn, daemon=True)
reader.start()


# =========================================================
# HLAVNA SMYCKA PROGRAMU
# - aktualizacia heartbeat
# - pravidelne cistenie starych suborov
# - kontrola luxu a prepinanie rezimu
# - reakcia na PIR senzor
# =========================================================

try:
    time.sleep(2)
    lux_timer = 0.0
    cleanup_timer = 0.0

    with open(log_path, "a") as f:
        while True:
            update_heartbeat()

            now = time.time()
            if now - cleanup_timer >= CLEANUP_INTERVAL_S:
                cleanup_old_images_and_trash(f)
                cleanup_timer = now

            if now - lux_timer >= 2.0:
                lux = read_lux()
                new_mode = update_mode_by_lux(lux, current_mode)
                if new_mode != current_mode:
                    current_mode = new_mode
                    set_hw_mode(current_mode)
                    if current_mode == "DAY":
                        restart_stream_after_mode("DAY")
                    else:
                        stop_camera_stream()
                        flush_frames()
                    ts_sw = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    log_line(f, f"{ts_sw} MODE_SWITCH -> {current_mode} (lux={lux:.2f})")
                lux_timer = now

            if GPIO.input(PIR_PIN) != 1:
                if current_mode == "DAY":
                    flush_frames()
                time.sleep(0.05)
                continue

            now = time.time()
            if now < next_allowed:
                time.sleep(0.05)
                continue

            lux = read_lux()
            new_mode = update_mode_by_lux(lux, current_mode)
            if new_mode != current_mode:
                current_mode = new_mode
                set_hw_mode(current_mode)
                if current_mode == "DAY":
                    restart_stream_after_mode("DAY")
                else:
                    stop_camera_stream()
                    flush_frames()
                ts_sw = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_line(f, f"{ts_sw} MODE_SWITCH -> {current_mode} (lux={lux:.2f})")

            if current_mode == "DAY":
                process_day_motion(f, lux)
            else:
                process_night_motion(f, lux)

except KeyboardInterrupt:
    pass
finally:
    stop_event.set()
    stop_camera_stream()
    if landmarker:
        try:
            landmarker.close()
        except Exception:
            pass
    GPIO.cleanup()

