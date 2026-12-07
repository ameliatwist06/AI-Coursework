#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Validate the raw landmark rows and record exclusions. Centre each pose
on the wrist, scale by palm length and add four thumb-to-fingertip
distances. Save the prepared dataset, review flags and summary plots.

@author: B11 (100391384, 100393258, 100500790)
@date: 05/12/2026 
"""

import argparse
import re
import shutil
from tempfile import TemporaryDirectory
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import quantiles
from string import ascii_uppercase

#create coordinates and label landmarks for the hand
COORDS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
LANDMARKS = ["Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip"]
for finger in ("Index", "Middle", "Ring", "Little"):
    LANDMARKS.extend(f"{finger} {joint}" for joint in ("MCP", "PIP", "DIP", "tip"))

#tuple of tip indices for fingers
TIPS = (8, 12, 16, 20)

#add straight line distance from thumb tip to each finger tip as a feature in the dataset
FEATURES = COORDS + [f"distance_4_{i}" for i in TIPS]

#define a function to calculate the palm size based on the distance between the wrist and middle knuckle
def palm_size(v):
    # :2 takes the first two elements of the vector v (x and y coordinates of the wrist)
    # 27:29 takes the x and y coordinates of the middle knuckle
    return math.dist(v[:2], v[27:29])

#define a function to transform the coordinates into a normalized feature vector
def transform(v):
    #check if the input vector v has the correct length and contains only finite numbers
    if len(v) != 63 or not all(math.isfinite(a) for a in v):
        raise ValueError("Invalid coordinates")
    #Task 5 uses 63 zeros for a missed hand. A single zero is a valid coordinate
    if not any(v):
        raise ValueError("No hand detected")

    #call palm_size to calculate the size of the palm based on v and store it in size
    size = palm_size(v)
    #avoid dividing by zero or a palm length smaller than 0.000001
    if not math.isfinite(size) or size < 1e-6:
        raise ValueError("Palm size too small")

    #list 'points' to store the normalized coordinates of each landmark
    points = []
    #loop through the indices of the coordinates in steps of 3 (x, y, z) to extract each landmark's coordinates
    for i in range(0, 63, 3):
        #subtract the wrist coordinates to centre the hand, then measure each offset in palm lengths
        points.append(((v[i] - v[0]) / size,
                       (v[i + 1] - v[1]) / size,
                       (v[i + 2] - v[2]) / size))
    #add final feautures to list 'features' 
    features = []
    #take one tuple from points at a time and extend the features list with its x, y, z values
    for point in points:
        features.extend(point)
    #for each tip index in TIPS, calculate the distance from the thumb tip (index 4) to the tip and append it to features
    for tip in TIPS:
        features.append(math.dist(points[4], points[tip]))
    #throw an error if any of the transformed coordinates are not finite numbers
    if not all(math.isfinite(value) for value in features):
        raise ValueError("Invalid transformed coordinates")
    #return 63 coordinates and 4 distances. Task 7 drops the 3 wrist values as they are now always 0
    return features

#define a reusable CSV writing function
def save_table(path, header, rows):

    #open the file for writing and close it when we leave the with block
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        #write one header row, then write each list in rows as a separate row
        writer.writerow(header)
        writer.writerows(rows)


#source is the raw Task 5 CSV. out is the folder where we build the Task 6 tables and plots
def prepare(source, out):
    import matplotlib.pyplot as plt

    #count photos by letter before and after cleaning. Each new letter starts at 0
    before, kept = Counter(), Counter()
    #store the prepared rows, reasons for exclusion and raw coordinates of the hands we keep
    prepared, excluded, raw = [], [], []
    #use a dictionary to match coordinate tuples to labels and a set to track unique filenames
    seen = {}
    names = set()
    #count photos before and after cleaning for each student too
    students = Counter()
    retained = Counter()

    #read the CSV using its headings as keys. utf-8-sig also handles a file with a UTF-8 marker
    with source.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        #check the headings and their order before reading the 63 values for each photo
        if reader.fieldnames != ["filename", "label"] + COORDS:
            raise ValueError("Expected the single-header Task 5 CSV in x0, y0, z0 order.")
        for row in reader:
            name, label = row["filename"], row["label"]
            #match the whole filename. The 3 groups capture the student ID, letter and example number
            match = re.fullmatch(r"(\d+)_([A-Z])_([1-9]\d*)\.jpg", name or "")
            #stop if the name is invalid or repeated, the letter differs from the label or there are extra columns
            if not match or match[2] != label or name in names or None in row:
                raise ValueError(f"Check filename, label or extra columns at row {reader.line_num}")
            #record the filename and count the photo before checking whether we can use the coordinates
            names.add(name)
            student = match[1]
            students[student] += 1
            before[label] += 1
            try:
                #for each column name c, convert this row's text to a number and store all 63 in order in v
                v = tuple(float(row[c]) for c in COORDS)
                #pass one photo's raw tuple to transform and get its 67 feature values back
                features = transform(v)
            #record why the row failed, then use continue to move to the next photo
            except (ValueError, TypeError) as error:
                excluded.append([name, label, str(error)])
                continue

            #check for an exact repeat of all 63 raw values, even if the filenames differ
            if v in seen:
                #stop if the same pose has two labels. If both labels agree, keep only the first copy
                if seen[v] != label:
                    raise ValueError(f"Identical coordinates have conflicting labels at {name}")
                excluded.append([name, label, "Duplicate coordinates"])
                continue
            #remember the label for this tuple and update both counts for the photos we keep
            seen[v] = label
            retained[student] += 1
            #add the raw and prepared versions in the same order so we can pair them later
            raw.append(v)
            prepared.append([name, label] + features)
            kept[label] += 1

    #check that we have enough hands to compare their sizes
    if len(raw) < 2:
        raise ValueError("Need at least two usable hands for the size analysis.")
    #measure the raw palm lengths, as the transformed palm lengths would all be 1
    sizes = [palm_size(v) for v in raw]
    #split the sizes into quarters. q1 and q3 mark 25% and 75%. We skip the median using _
    q1, _, q3 = quantiles(sizes, n=4, method="inclusive")
    #q3 - q1 is the interquartile range (IQR), the spread of the middle 50% of sizes
    margin = 1.5 * (q3 - q1)
    flagged = []
    #zip pairs each prepared row with its palm size. row[0] is the filename
    for row, size in zip(prepared, sizes):
        #flag sizes beyond the 1.5 x IQR limits for review. A large or small hand can still be valid
        if size < q1 - margin or size > q3 + margin:
            flagged.append([row[0], size])

    #check the original image positions of the retained hands. These flags do not remove rows
    outside = []
    for sample, pose in zip(prepared, raw):
        points = []
        #enumerate gives us each landmark's index i and its name
        for i, landmark in enumerate(LANDMARKS):
            #start at 3*i and take x and y. z measures depth so it has no image boundary
            x, y = pose[3*i:3*i+2]
            if not (0 <= x <= 1 and 0 <= y <= 1):
                points.append(f"{i} {landmark}")
        #if any estimates fall outside the frame, join their names in one entry for that photo
        if points:
            outside.append([sample[0], " / ".join(points)])
    save_table(out / "outside_frame.csv", ["filename", "landmarks"], outside)
    print("Outside-frame flags:", len(outside))

    #keep an unchanged copy of the raw CSV, including the rows excluded from training
    shutil.copyfile(source, out / "cw_data.csv")

    #create a top row for reading the table. Put each name above x and leave blanks above y and z
    groups = ["Sample", "Target"]
    for i, landmark in enumerate(LANDMARKS):
        groups.extend([f"{i} {landmark}", "", ""])
    groups.extend(["Thumb to index", "Thumb to middle", "Thumb to ring", "Thumb to little"])
    #put the normal column headings below the group names and above the data
    save_table(out / "prepared_named.csv", groups, [["filename", "label"] + FEATURES] + prepared)
    #save the same data with just one header for the Task 7 loader
    save_table(out / "prepared.csv", ["filename", "label"] + FEATURES, prepared)
    #keep the excluded photos separate from the palm-size flags we retained for review
    save_table(out / "excluded.csv", ["filename", "label", "reason"], excluded)
    save_table(out / "review.csv", ["filename", "palm_size"], flagged)

    ranges = []
    #zip(*raw) groups the same coordinate across all retained photos, e.g. all x0 values together
    for column, values in zip(COORDS, zip(*raw)):
        #record the lowest and highest raw value for each coordinate
        ranges.append([column, min(values), max(values)])
    save_table(out / "raw_ranges.csv", ["coordinate", "min", "max"], ranges)

    #run this loop twice, once to group by letter and once to group by student
    for field, total, final in [("letter", before, kept), ("student", students, retained)]:
        #subtract the kept count from the original count to see how many photos each group lost
        rows = [(key, total[key], final[key], total[key] - final[key]) for key in sorted(total)]
        save_table(out / f"counts_by_{field}.csv", [field, "before", "kept", "excluded"], rows)

    #show all 26 letters in order, even if a letter has no retained photos
    letters = list(ascii_uppercase)
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    #use a 2 by 2 grid. [0, :] gives the letter chart both columns of the taller top row
    grid = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])
    counts = fig.add_subplot(grid[0, :])
    bars = counts.bar(letters, [kept[l] for l in letters], color="#126477", label="Kept")
    #start each excluded bar at the kept count so the full height shows the original count
    counts.bar(letters, [before[l] - kept[l] for l in letters],
               bottom=[kept[l] for l in letters], color="#ecac64", label="Excluded")
    #label each kept count and put the colour key below the chart
    counts.bar_label(bars, label_type="center", color="white", fontsize=9)
    counts.set(title="Examples per ASL letter after cleaning", ylabel="Photos")
    counts.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)

    #show exclusions in the bottom left. Signer 1, 2 and 3 follow the sorted student IDs
    contributors = fig.add_subplot(grid[1, 0])
    bars = contributors.barh([f"Signer {i+1}" for i in range(len(students))],
                             [students[s] - retained[s] for s in sorted(students)],
                             color="#ba602a")
    contributors.bar_label(bars, padding=4)
    contributors.margins(x=0.17)
    #put Signer 1 at the top of the horizontal bar chart
    contributors.invert_yaxis()
    contributors.set(title="Exclusions by contributor", xlabel="Photos")

    #show the median, middle 50% and unusually small or large palm sizes in the bottom right
    palms = fig.add_subplot(grid[1, 1])
    palms.boxplot(sizes, orientation="horizontal", widths=0.4, patch_artist=True,
                  boxprops={"facecolor": "#afd8df"}, medianprops={"color": "#17344a"})
    palms.set(title=f"Palm size across {len(raw)} retained poses",
              xlabel="Wrist to middle knuckle (fraction of image width)", yticks=[])
    #remove the top and right borders of each plot, save the figure and close it
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "task6.png", dpi=180)
    plt.close(fig)

    #summarise the run. row[2] gives the reason for each exclusion so Counter can tally the reasons
    print("Kept:", len(prepared), "Excluded:", len(excluded))
    print("Reasons:", dict(Counter(row[2] for row in excluded)))
    print("Palm-size review limits:", q1 - margin, q3 + margin)
    print("Flagged for review:", len(flagged))
    print("Features per photo:", len(FEATURES))


#set up the input and output paths when we run the script
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    #nargs="?" makes the source path optional. By default we use the CSV from Task 5
    parser.add_argument("source", nargs="?", type=Path, default=Path("D:/ASL_landmarks.csv"))
    parser.add_argument("--out", type=Path, help="New folder for this run")
    args = parser.parse_args()
    #use --out if given, otherwise create a task6 folder beside the source CSV
    out = args.out or args.source.parent / "task6"
    #stop if the folder already contains files so we preserve the previous run
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a new --out folder to preserve the previous run.")
    #create any missing parent folders
    out.parent.mkdir(parents=True, exist_ok=True)

    #build the results in a temporary folder so a failed run does not leave partial output in out
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        #call prepare with staging as its output folder
        prepare(args.source, staging)
        #once prepare finishes, remove the empty destination if it exists and rename staging to out
        if out.exists():
            out.rmdir() 
        staging.rename(out)
    print("Saved to:", out)


#run main only when launched directly so other scripts can import transform without rerunning Task 6
if __name__ == "__main__":
    main()
