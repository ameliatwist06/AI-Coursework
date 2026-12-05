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

COORDS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
LANDMARKS = ["Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip"]
for finger in ("Index", "Middle", "Ring", "Little"):
    LANDMARKS.extend(f"{finger} {joint}" for joint in ("MCP", "PIP", "DIP", "tip"))

TIPS = (8, 12, 16, 20)
FEATURES = COORDS + [f"distance_4_{i}" for i in TIPS]


def palm_size(v):
    return math.dist(v[:2], v[27:29])


def transform(v):
    """Convert one raw hand into 67 features. Reuse this in Task 8."""
    if len(v) != 63 or not all(math.isfinite(a) for a in v):
        raise ValueError("Invalid coordinates")
    if not any(v):
        raise ValueError("No hand detected")

    size = palm_size(v)
    if not math.isfinite(size) or size < 1e-6:
        raise ValueError("Palm size too small")

    points = []
    for i in range(0, 63, 3):
        points.append(((v[i] - v[0]) / size,
                       (v[i + 1] - v[1]) / size,
                       (v[i + 2] - v[2]) / size))

    features = []
    for point in points:
        features.extend(point)
    for tip in TIPS:
        features.append(math.dist(points[4], points[tip]))
    if not all(math.isfinite(value) for value in features):
        raise ValueError("Invalid transformed coordinates")
    return features


def save_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def prepare(source, out):
    import matplotlib.pyplot as plt

    before, kept = Counter(), Counter()
    prepared, excluded, raw = [], [], []
    seen = {}
    names = set()
    students = Counter()
    retained = Counter()

    with source.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["filename", "label"] + COORDS:
            raise ValueError("Expected the single-header Task 5 CSV in x0, y0, z0 order.")
        for row in reader:
            name, label = row["filename"], row["label"]
            match = re.fullmatch(r"(\d+)_([A-Z])_([1-9]\d*)\.jpg", name or "")
            if not match or match[2] != label or name in names or None in row:
                raise ValueError(f"Check filename, label or extra columns at row {reader.line_num}")
            names.add(name)
            student = match[1]
            students[student] += 1
            before[label] += 1
            try:
                v = tuple(float(row[c]) for c in COORDS)
                features = transform(v)
            except (ValueError, TypeError) as error:
                excluded.append([name, label, str(error)])
                continue

            if v in seen:
                if seen[v] != label:
                    raise ValueError(f"Identical coordinates have conflicting labels at {name}")
                excluded.append([name, label, "Duplicate coordinates"])
                continue
            seen[v] = label
            retained[student] += 1
            raw.append(v)
            prepared.append([name, label] + features)
            kept[label] += 1

    if len(raw) < 2:
        raise ValueError("Need at least two usable hands for the size analysis.")
    sizes = [palm_size(v) for v in raw]
    q1, _, q3 = quantiles(sizes, n=4, method="inclusive")
    margin = 1.5 * (q3 - q1)
    flagged = []
    for row, size in zip(prepared, sizes):
        if size < q1 - margin or size > q3 + margin:
            flagged.append([row[0], size])

    outside = []
    for sample, pose in zip(prepared, raw):
        points = []
        for i, landmark in enumerate(LANDMARKS):
            x, y = pose[3*i:3*i+2]
            if not (0 <= x <= 1 and 0 <= y <= 1):
                points.append(f"{i} {landmark}")
        if points:
            outside.append([sample[0], " / ".join(points)])
    save_table(out / "outside_frame.csv", ["filename", "landmarks"], outside)
    print("Outside-frame flags:", len(outside))

    shutil.copyfile(source, out / "cw_data.csv")

    groups = ["Sample", "Target"]
    for i, landmark in enumerate(LANDMARKS):
        groups.extend([f"{i} {landmark}", "", ""])
    groups.extend(["Thumb to index", "Thumb to middle", "Thumb to ring", "Thumb to little"])
    save_table(out / "prepared_named.csv", groups, [["filename", "label"] + FEATURES] + prepared)
    save_table(out / "prepared.csv", ["filename", "label"] + FEATURES, prepared)
    save_table(out / "excluded.csv", ["filename", "label", "reason"], excluded)
    save_table(out / "review.csv", ["filename", "palm_size"], flagged)

    ranges = []
    for column, values in zip(COORDS, zip(*raw)):
        ranges.append([column, min(values), max(values)])
    save_table(out / "raw_ranges.csv", ["coordinate", "min", "max"], ranges)

    for field, total, final in [("letter", before, kept), ("student", students, retained)]:
        rows = [(key, total[key], final[key], total[key] - final[key]) for key in sorted(total)]
        save_table(out / f"counts_by_{field}.csv", [field, "before", "kept", "excluded"], rows)

    letters = list(ascii_uppercase)
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])
    counts = fig.add_subplot(grid[0, :])
    bars = counts.bar(letters, [kept[l] for l in letters], color="#126477", label="Kept")
    counts.bar(letters, [before[l] - kept[l] for l in letters],
               bottom=[kept[l] for l in letters], color="#ecac64", label="Excluded")
    counts.bar_label(bars, label_type="center", color="white", fontsize=9)
    counts.set(title="Examples per ASL letter after cleaning", ylabel="Photos")
    counts.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)

    contributors = fig.add_subplot(grid[1, 0])
    bars = contributors.barh([f"Signer {i+1}" for i in range(len(students))],
                             [students[s] - retained[s] for s in sorted(students)],
                             color="#ba602a")
    contributors.bar_label(bars, padding=4)
    contributors.margins(x=0.17)
    contributors.invert_yaxis()
    contributors.set(title="Exclusions by contributor", xlabel="Photos")

    palms = fig.add_subplot(grid[1, 1])
    palms.boxplot(sizes, orientation="horizontal", widths=0.4, patch_artist=True,
                  boxprops={"facecolor": "#afd8df"}, medianprops={"color": "#17344a"})
    palms.set(title=f"Palm size across {len(raw)} retained poses",
              xlabel="Wrist to middle knuckle (fraction of image width)", yticks=[])
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "task6.png", dpi=180)
    plt.close(fig)

    print("Kept:", len(prepared), "Excluded:", len(excluded))
    print("Reasons:", dict(Counter(row[2] for row in excluded)))
    print("Palm-size review limits:", q1 - margin, q3 + margin)
    print("Flagged for review:", len(flagged))
    print("Features per photo:", len(FEATURES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path("D:/ASL_landmarks.csv"))
    parser.add_argument("--out", type=Path, help="New folder for this run")
    args = parser.parse_args()
    out = args.out or args.source.parent / "task6"
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a new --out folder to preserve the previous run.")
    out.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        prepare(args.source, staging)
        if out.exists():
            out.rmdir() 
        staging.rename(out)
    print("Saved to:", out)


if __name__ == "__main__":
    main()
