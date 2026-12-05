#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Task 5: Extract 21 hand landmarks from each ASL image using MediaPipe
and save the 63 coordinates with the letter label.

@author: B11 (100391384, 100393258, 100500790)
@date: 05/12/2026
"""

from pathlib import Path
import argparse
import csv
import mediapipe as mp

model_path = Path(__file__).with_name("hand_landmarker.task")

def extract_features(photo_path, detector):
    image = mp.Image.create_from_file(str(photo_path))
    result = detector.detect(image)

    if not result.hand_landmarks:
        return [0.0] * 63

    features = []
    for point in result.hand_landmarks[0]:
        features.extend([point.x, point.y, point.z])

    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract the group's raw hand landmarks.")
    parser.add_argument("--root", type=Path, default=Path("D:/"))
    parser.add_argument("--output", type=Path, help="Destination CSV for this run")
    args = parser.parse_args()
    folders = sorted(args.root.glob("ASL_*_resized"))

    photos = []
    for folder in folders:
        photos.extend(sorted(folder.glob("*/*.jpg")))

    if len(photos) != 780:
        raise ValueError(f"Expected 780 photos, found {len(photos)}.")

    columns = ["filename", "label"]
    for i in range(21):
        columns.extend([f"x{i}", f"y{i}", f"z{i}"])

    rows = []
    missed = 0

    with mp.tasks.vision.HandLandmarker.create_from_model_path(str(model_path)) as detector:
        for photo_path in photos:
            label = photo_path.parent.name
            features = extract_features(photo_path, detector)

            if len(features) != 63:
                raise ValueError(f"Unexpected feature count for {photo_path.name}")

            if not any(features):
                missed += 1

            rows.append([photo_path.name, label] + features)

    output = args.output or args.root / "ASL_landmarks.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

    print("Photos processed:", len(rows))
    print("Hands detected:", len(rows) - missed)
    print("Hands missed:", missed)
    print("Saved to:", output)
