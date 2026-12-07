#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Use MediaPipe to extract 21 hand landmarks from each labelled ASL photo.
Write the filename, letter and 63 coordinates to the raw CSV. Record
a missed detection as 63 zeros so the photo can be traced during cleaning.

@author: B11 (100391384, 100393258, 100500790)
@date: 04/12/2026
"""

from pathlib import Path
import argparse
import csv
#use an alias for ease
import mediapipe as mp

#create new path out of current file named "hand_landmarker.task" stored in model_path
model_path = Path(__file__).with_name("hand_landmarker.task")

#function using photo path and detector 
def extract_features(photo_path, detector):
    #store desired image from photo path using mediapipe Image class
    image = mp.Image.create_from_file(str(photo_path))
    #store result of hand landmark detection using detector on image
    result = detector.detect(image)

    if not result.hand_landmarks:
        return [0.0] * 63

    #add coordinates of each landmark point to features list
    features = []
    for point in result.hand_landmarks[0]:
        features.extend([point.x, point.y, point.z])

    return features

#check if the script is being run directly
if __name__ == "__main__":
    #create an argument parser to handle command line arguments
    parser = argparse.ArgumentParser(description="Extract raw hand landmarks.")
    parser.add_argument("--root", type=Path, default=Path("D:/"))
    parser.add_argument("--output", type=Path, help="Destination CSV for this run")
    args = parser.parse_args()
    #get all folders in the root directory that match the pattern "ASL_*_resized"
    folders = sorted(args.root.glob("ASL_*_resized"))

    #create a list to hold all photo paths, extend it with jpg files from each folder
    photos = []
    for folder in folders:
        photos.extend(sorted(folder.glob("*/*.jpg")))

    #check if the number of photos is as expected (780), raise an error if not
    if len(photos) != 780:
        raise ValueError(f"Expected 780 photos, found {len(photos)}.")

    #create a list for the column names for the CSV file, starting with "filename" and "label"
    columns = ["filename", "label"]

    #extend the columns list with x, y, z coordinates for each of the 21 landmarks
    for i in range(21):
        columns.extend([f"x{i}", f"y{i}", f"z{i}"])
    
    #crate an empty list to hold the rows of data and a counter for missed detections
    rows = []
    missed = 0
    
    #find mediapipes hand landmarker class, create a detector object using the model path, and use it to process all photos
    with mp.tasks.vision.HandLandmarker.create_from_model_path(str(model_path)) as detector:

        #for each photo path in the list of phots, take the label from parent folder name (Our letters from A - Z) and extract the features using the detector
        for photo_path in photos:
            label = photo_path.parent.name
            features = extract_features(photo_path, detector)

            #check if the number of features is as expected (63), raise an error if not
            if len(features) != 63:
                raise ValueError(f"Unexpected feature count for {photo_path.name}")

            #if no hand is detected (all features are zero), increment the missed counter
            if not any(features):
                missed += 1

            #append the photo name, label, and features as one row of data
            rows.append([photo_path.name, label] + features)

    #choose where to save the output CSV file, either from command line argument or default to "ASL_landmarks.csv" in the root directory
    output = args.output or args.root / "ASL_landmarks.csv"

    #write the rows of data to the output CSV file with the specified columns
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

    print("Photos processed:", len(rows))
    print("Hands detected:", len(rows) - missed)
    print("Hands missed:", missed)
    print("Saved to:", output)
