

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = os.path.dirname(__file__)
IMG_SIZE = (224, 224)

def _detect_biggest_face(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2]*r[3])
    return (int(x), int(y), int(w), int(h))

def _square_crop_with_margin(bgr, x, y, w, h, margin=0.25):
    H, W = bgr.shape[:2]
    cx, cy = x + w/2, y + h/2
    side = int(max(w, h) * (1 + margin))
    x1 = max(0, int(cx - side/2))
    y1 = max(0, int(cy - side/2))
    x2 = min(W, x1 + side)
    y2 = min(H, y1 + side)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, IMG_SIZE)

# Carga modelo Keras (best.h5) y labels
MODEL_PATH = os.path.join(BASE_DIR, "best.h5")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No existe {MODEL_PATH}. Entrena y genera best.h5")

model = tf.keras.models.load_model(MODEL_PATH)

try:
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        LABELS = [ln.strip() for ln in f if ln.strip()]
except Exception:
    LABELS = []

def extract_id_from_label(label: str, fallback: int) -> int:
    base = label.split("_")[0]
    num = base.replace("persona", "")
    return int(num) if num.isdigit() else fallback


def predict_from_bgr(bgr):
    box = _detect_biggest_face(bgr)
    if not box:
        return None
    x, y, w, h = box
    crop = _square_crop_with_margin(bgr, x, y, w, h)
    if crop is None:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    xnp = rgb.astype("float32")
    xnp = preprocess_input(xnp)
    xnp = np.expand_dims(xnp, 0)
    preds = model.predict(xnp, verbose=0)
    idx = int(np.argmax(preds, axis=1)[0])
    label = LABELS[idx] if 0 <= idx < len(LABELS) else str(idx)
    score = float(np.max(preds))
    pid = extract_id_from_label(label, idx + 1)
    return (x, y, w, h, label, pid, score)


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = predict_from_bgr(frame)
            if res:
                x, y, w, h, label, pid, score = res
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                txt = f"ID:{pid}  {label}  ({score:.2f})"
                cv2.putText(frame, txt, (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3, cv2.LINE_AA)
            cv2.imshow("Camara - ID y etiqueta", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()