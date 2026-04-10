import os
import json
import cv2
import numpy as np

base_dir = "/home/raspberrypi/security_cam/captures/faces/authorized"
models_dir = "/home/raspberrypi/security_cam/models"

people = ["Sebastian", "Iveta"]
size = (200, 200)

def load_images(person_dir, label):
    imgs = []
    labs = []
    if not os.path.isdir(person_dir):
        return imgs, labs
    files = [f for f in os.listdir(person_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    files.sort()
    for fn in files:
        path = os.path.join(person_dir, fn)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, size)
        img = cv2.equalizeHist(img)
        imgs.append(img)
        labs.append(label)
    return imgs, labs

def train_one(mode_suffix, dirs_map):
    images = []
    labels = []

    counts = {}

    for label, name in enumerate(people):
        person_dir = dirs_map.get(name, "")
        imgs, labs = load_images(person_dir, label)
        images.extend(imgs)
        labels.extend(labs)
        counts[name] = len(imgs)

    if counts.get("Sebastian", 0) < 10 or counts.get("Iveta", 0) < 10:
        raise RuntimeError(f"Malo fotiek pre {mode_suffix}. Sebastian aj Iveta musia mat aspon 10.")

    if len(images) < 2:
        raise RuntimeError(f"Malo dat na trening pre {mode_suffix}.")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )

    recognizer.train(images, np.array(labels, dtype=np.int32))

    model_path = os.path.join(models_dir, f"lbph_{mode_suffix}_model.yml")
    labels_path = os.path.join(models_dir, f"lbph_{mode_suffix}_labels.json")

    recognizer.save(model_path)

    label_to_name = {0: "Sebastian", 1: "Iveta"}
    with open(labels_path, "w") as f:
        json.dump(label_to_name, f)

    print("OK", mode_suffix)
    print("Sebastian:", counts.get("Sebastian", 0))
    print("Iveta:", counts.get("Iveta", 0))
    print("trained_images:", len(images))
    print("model:", model_path)
    print("labels:", labels_path)
    print("")

os.makedirs(models_dir, exist_ok=True)

day_dirs = {
    "Sebastian": os.path.join(base_dir, "Sebastian"),
    "Iveta": os.path.join(base_dir, "Iveta")
}

night_dirs = {
    "Sebastian": os.path.join(base_dir, "Sebastian_night"),
    "Iveta": os.path.join(base_dir, "Iveta_night")
}

train_one("day", day_dirs)
train_one("night", night_dirs)
