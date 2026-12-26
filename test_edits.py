import csv
import os
import random

import cv2
import numpy as np

import detector
import settings

DATASET_FOLDER = "dataset"
SAVE_FOLDER = "edited_images"
OUTPUT_FILE = "edit_results.csv"
IMAGES_PER_FOLDER = 20
EDIT_SIZE = 64      # side of the edited square
NOISE_STRENGTH = 10
BLUR_SIZE = 5


def find_folder(name):
    for root, dirs, files in os.walk(DATASET_FOLDER):
        if name in dirs:
            return os.path.join(root, name)
    return None


def choose_square(gray):
    # a random square that is not on the black background
    height, width = gray.shape
    if height < EDIT_SIZE or width < EDIT_SIZE:
        return None
    for attempt in range(200):
        x = random.randint(0, width - EDIT_SIZE)
        y = random.randint(0, height - EDIT_SIZE)
        if np.mean(gray[y:y + EDIT_SIZE, x:x + EDIT_SIZE]) >= 30:
            return x, y
    return None


def make_edit(gray, x, y, edit_type):
    edited = gray.copy()
    part = edited[y:y + EDIT_SIZE, x:x + EDIT_SIZE]
    if edit_type == "noise":
        noise = np.random.normal(0, NOISE_STRENGTH, part.shape)
        new_part = np.clip(part + noise, 0, 255).astype(np.uint8)
    else:
        new_part = cv2.GaussianBlur(part, (BLUR_SIZE, BLUR_SIZE), 0)
    edited[y:y + EDIT_SIZE, x:x + EDIT_SIZE] = new_part
    return edited


def suspicious_in_square(result, x, y):
    found = set()
    size = settings.BLOCK_SIZE
    for row, block_row in enumerate(result.get("blocks", [])):
        for col, info in enumerate(block_row):
            bx = col * size
            by = row * size
            overlaps = (bx < x + EDIT_SIZE and bx + size > x
                        and by < y + EDIT_SIZE and by + size > y)
            if overlaps and info["result"] == "suspicious":
                found.add((row, col))
    return found


random.seed(1)
np.random.seed(1)
os.makedirs(SAVE_FOLDER, exist_ok=True)
rows = []

for scan_type in ["CT Scan", "MRI", "X-ray"]:  # real images only
    folder = find_folder(scan_type)
    if folder is None:
        raise SystemExit("Folder not found: " + scan_type)

    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith((".png", ".jpg", ".jpeg")))

    for name in random.sample(names, min(IMAGES_PER_FOLDER, len(names))):
        path = os.path.join(folder, name)
        image = cv2.imread(path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        square = choose_square(gray)
        if square is None:
            continue
        x, y = square
        before = detector.analyze(path)

        for edit_type in ["noise", "blur"]:
            new_name = (scan_type + "_" + os.path.splitext(name)[0]
                        + "_" + edit_type + ".png")
            new_path = os.path.join(SAVE_FOLDER, new_name)
            cv2.imwrite(new_path, make_edit(gray, x, y, edit_type))
            after = detector.analyze(new_path)

            new_blocks = (suspicious_in_square(after, x, y)
                          - suspicious_in_square(before, x, y))

            rows.append({
                "scan_type": scan_type,
                "file": name,
                "edit": edit_type,
                "label_before": before["label"],
                "label_after": after["label"],
                "new_suspicious_blocks_in_edit": len(new_blocks),
                "edit_found": "Yes" if new_blocks else "No",
                "edited_file": new_name,
            })

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for scan_type in ["CT Scan", "MRI", "X-ray"]:
    for edit_type in ["noise", "blur"]:
        group = [r for r in rows
                 if r["scan_type"] == scan_type and r["edit"] == edit_type]
        found = sum(r["edit_found"] == "Yes" for r in group)
        changed = sum(r["label_after"] == "Possibly Fake"
                      and r["label_before"] != "Possibly Fake" for r in group)
        print(scan_type, "|", edit_type, "| edit found:", found, "of", len(group),
              "| label became Possibly Fake:", changed)

print("Saved:", OUTPUT_FILE)