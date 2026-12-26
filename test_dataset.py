import csv
import os
import random

import detector

DATASET_FOLDER = "dataset"
IMAGES_PER_FOLDER = 50
OUTPUT_FILE = "results_50.csv"

# (scan type, folder name, true class)
FOLDERS = [
    ("CT", "CT Scan", "Real"),
    ("CT", "AI_CT Scan", "AI-Generated"),
    ("MRI", "MRI", "Real"),
    ("MRI", "AI_MRI", "AI-Generated"),
    ("X-ray", "X-ray", "Real"),
    ("X-ray", "AI_X-ray", "AI-Generated"),
]


def find_folder(name):
    for root, dirs, files in os.walk(DATASET_FOLDER):
        if name in dirs:
            return os.path.join(root, name)
    return None


def list_images(folder):
    paths = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
                paths.append(os.path.join(root, file))
    return sorted(paths)


random.seed(1)  # same images every time we run
rows = []

for scan_type, folder_name, true_class in FOLDERS:
    folder = find_folder(folder_name)
    if folder is None:
        raise SystemExit("Folder not found: " + folder_name)

    paths = list_images(folder)
    print(folder_name, "->", len(paths), "images found")

    for path in random.sample(paths, min(IMAGES_PER_FOLDER, len(paths))):
        result = detector.analyze(path)
        label = result["label"]

        if label == "Cannot Analyze":
            match = "N/A"
        else:
            predicted = "AI-Generated" if label == "Possibly Fake" else "Real"
            match = "Yes" if predicted == true_class else "No"

        coverage = ""
        if "coverage" in result:
            coverage = round(result["coverage"] * 100, 1)

        rows.append({
            "scan_type": scan_type,
            "file": os.path.basename(path),
            "true_class": true_class,
            "prediction": label,
            "match": match,
            "area_checked_percent": coverage,
            "suspicious_blocks": result.get("flagged", ""),
            "reason": result["reason"],
        })

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def count(scan_type, true_class, label):
    return sum(1 for r in rows if r["scan_type"] == scan_type
               and r["true_class"] == true_class and r["prediction"] == label)


flag = "Possibly Fake"
clean = "No Suspicious Signs Found"
skip = "Cannot Analyze"

for scan_type in ["CT", "MRI", "X-ray"]:
    tp = count(scan_type, "AI-Generated", flag)
    fn = count(scan_type, "AI-Generated", clean)
    fp = count(scan_type, "Real", flag)
    tn = count(scan_type, "Real", clean)
    ca_real = count(scan_type, "Real", skip)
    ca_ai = count(scan_type, "AI-Generated", skip)

    print()
    print(scan_type)
    print("  Correct:", tp + tn, "| Incorrect:", fp + fn)
    print("  True positives:", tp, "| True negatives:", tn)
    print("  False positives:", fp, "| False negatives:", fn)
    print("  Cannot Analyze: Real", ca_real, "| AI", ca_ai)

print()
print("Saved:", OUTPUT_FILE)