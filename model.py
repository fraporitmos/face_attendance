import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from PIL import Image
from pathlib import Path

# --- Config ---
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'dataset')        # fotos crudas por clase
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
SEED        = 123

# Códigos por persona (etiqueta)
TAGS = {
    "persona1": "abc123",
    "persona2": "abc456",
    "persona3": "abc789",
}

# === Preprocesado: rostros recortados (matching Android) ===
FACESET_DIR   = os.path.join(BASE_DIR, 'dataset_faces')
CASCADE_PATH  = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
FACE_MARGIN   = 0.20   # ~1.2x
MIN_FACE_SIDE = 80

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def _square_crop_with_margin(img, x, y, w, h, margin=FACE_MARGIN):
    H, W = img.shape[:2]
    size = int(max(w, h) * (1.0 + margin))
    cx = x + w // 2
    cy = y + h // 2
    left   = max(0, cx - size // 2)
    top    = max(0, cy - size // 2)
    right  = min(W, left + size)
    bottom = min(H, top + size)
    left   = max(0, right - size)
    top    = max(0, bottom - size)
    crop = img[top:bottom, left:right]
    if crop.size == 0: return None
    return cv2.resize(crop, IMG_SIZE)

def _detect_biggest_face(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0: return None
    x, y, w, h = max(faces, key=lambda r: r[2]*r[3])
    if max(w, h) < MIN_FACE_SIDE: return None
    return (x, y, w, h)

def build_faceset_from_raw():
    Path(FACESET_DIR).mkdir(parents=True, exist_ok=True)
    classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    for cls in sorted(classes):
        src_dir = os.path.join(DATA_DIR, cls)
        tag = TAGS.get(cls)
        dst_name = f"{cls}_{tag}" if tag else cls
        dst_dir = os.path.join(FACESET_DIR, dst_name)
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        for fname in os.listdir(src_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')): continue
            src_p = os.path.join(src_dir, fname)
            dst_p = os.path.join(dst_dir, fname)
            if os.path.exists(dst_p): continue
            img = cv2.imread(src_p)
            if img is None: continue
            box = _detect_biggest_face(img)
            if not box: continue
            x, y, w, h = box
            crop = _square_crop_with_margin(img, x, y, w, h)
            if crop is None: continue
            cv2.imwrite(dst_p, crop)

# 1) Construir dataset de rostros recortados
build_faceset_from_raw()

# 2) Augment offline desde rostros recortados
TARGET_PER_CLASS = 90
SRC_DIR = FACESET_DIR
DST_DIR = os.path.join(BASE_DIR, 'dataset_aug')

def _ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def _tf_augment(img_tensor):
    img = tf.image.random_flip_left_right(img_tensor)
    img = tf.image.random_brightness(img, 0.3)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    img = tf.image.random_hue(img, 0.05)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return tf.cast(img, tf.uint8)

def build_offline_augmented_dataset():
    _ensure_dir(DST_DIR)
    for cls in sorted(os.listdir(SRC_DIR)):
        src_cls = os.path.join(SRC_DIR, cls)
        if not os.path.isdir(src_cls): continue
        dst_cls = os.path.join(DST_DIR, cls)
        _ensure_dir(dst_cls)
        originals = [f for f in os.listdir(src_cls) if f.lower().endswith(('.jpg','.jpeg','.png','.webp'))]
        for fname in originals:
            src_p = os.path.join(src_cls, fname)
            dst_p = os.path.join(dst_cls, fname)
            if not os.path.exists(dst_p):
                try:
                    Image.open(src_p).convert('RGB').resize(IMG_SIZE).save(dst_p, quality=95)
                except Exception:
                    continue
        def _count_images(d):
            return len([f for f in os.listdir(d) if f.lower().endswith(('.jpg','.jpeg','.png','.webp'))])
        i = 0
        src_files = [os.path.join(src_cls, f) for f in originals]
        if not src_files: continue
        while _count_images(dst_cls) < TARGET_PER_CLASS:
            p = src_files[i % len(src_files)]; i += 1
            try:
                img = tf.io.decode_image(tf.io.read_file(p), channels=3)
                img = tf.image.convert_image_dtype(img, tf.float32) * 255.0
                aug = _tf_augment(img).numpy()
                out_name = f"aug_{i:05d}.jpg"
                Image.fromarray(aug).save(os.path.join(dst_cls, out_name), quality=95)
            except Exception:
                continue

build_offline_augmented_dataset()
DATA_DIR = DST_DIR

# 3) Dataset TF
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset='training', seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset='validation', seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

with open(os.path.join(BASE_DIR, "labels.txt"), "w", encoding="utf-8") as f:
    for n in class_names: f.write(n + "\n")

callbacks = [
    EarlyStopping(monitor='val_accuracy', mode='max', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1),
    ModelCheckpoint("best.h5", monitor='val_accuracy', mode='max', save_best_only=True, verbose=1),
]

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.3),
    layers.RandomBrightness(0.3),
])
train_ds = train_ds.map(lambda x,y: (preprocess_input(augmentation(x)), y)).prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.map(lambda x,y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet', pooling='avg'
)
xinputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = base_model(xinputs, training=False)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = tf.keras.Model(xinputs, outputs)

# head
base_model.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=50, callbacks=callbacks)

# fine-tune
for layer in base_model.layers[-60:]: layer.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=50, callbacks=callbacks)

# TFLite robusto
_ = model(tf.zeros([1, IMG_SIZE[0], IMG_SIZE[1], 3], dtype=tf.float32), training=False)

@tf.function(input_signature=[tf.TensorSpec(shape=[None, IMG_SIZE[0], IMG_SIZE[1], 3], dtype=tf.float32)])
def serving(x):
    y = model(x, training=False)
    return {'outputs': y}

concrete_func = serving.get_concrete_function()
tflite_model, err = None, None

try:
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    tflite_model = converter.convert()
except Exception as e:
    err = e
if tflite_model is None:
    try:
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_model = converter.convert()
    except Exception as e:
        err = e
if tflite_model is None:
    try:
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
        tflite_model = converter.convert()
    except Exception as e:
        err = e
if tflite_model is None:
    try:
        export_dir = os.path.join(BASE_DIR, "tmp_saved")
        tf.saved_model.save(model, export_dir, signatures={'serving_default': concrete_func})
        converter = tf.lite.TFLiteConverter.from_saved_model(export_dir)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_model = converter.convert()
    except Exception as e:
        err = e
if tflite_model is None:
    raise RuntimeError(f"Fallo al convertir a TFLite: {err}")

with open("model.tflite", "wb") as f:
    f.write(tflite_model)
print("Exportado: model.tflite")