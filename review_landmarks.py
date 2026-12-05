import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects

from prepare_data import COORDS, TIPS, palm_size, transform

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Little"]
COLORS = ["#ffcf45", "#67e1ec", "#ff8666", "#d69fff", "#9be55e"]


def skeleton(ax, x, y, numbered=False):
    """Connect wrist to each finger, then trace the knuckles through to the tip."""
    for finger, color in enumerate(COLORS):
        base = 1 + 4 * finger
        indices = [0, base, base + 1, base + 2, base + 3]
        ax.plot([x[i] for i in indices], [y[i] for i in indices], "o-",
                color=color, linewidth=2, markersize=4, markeredgecolor="#263849",
                label=FINGERS[finger])
    if numbered:
        for i in range(21):
            ax.annotate(str(i), (x[i], y[i]), xytext=(4, 4),
                        textcoords="offset points", fontsize=9, color="white",
                        path_effects=[patheffects.withStroke(linewidth=2, foreground="black")])


def overlay(ax, root, name, v, numbered=False):
    student, letter, number = Path(name).stem.split("_")
    photo = root / f"ASL_{student}_resized" / letter / name
    image = plt.imread(photo)
    ax.imshow(image, origin="upper")
    ax.set_axis_off()
    if not any(v):
        ax.set_title(f"{letter} {number}   |   No hand detected")
        return

    height, width = image.shape[:2]
    x = [a * width for a in v[0::3]]
    y = [a * height for a in v[1::3]]
    skeleton(ax, x, y, numbered)
    ax.set_title(f"{letter} {number}   |   Detected")
    ax.set_xlim(min(-0.5, min(x)-5), max(width - 0.5, max(x)+5))
    ax.set_ylim(max(height - 0.5, max(y)+5), min(-0.5, min(y)-5))


def comparison(root, names, poses, numbered=False):
    cols = min(3, len(names))
    rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(5*cols, 5*rows+0.4))
    handles = []
    for ax, name in zip(axes.flat, names):
        overlay(ax, root, name, poses[name], numbered)
        if ax.lines:
            handles = ax.lines
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    if handles:
        fig.legend(handles, FINGERS, loc="lower center", ncol=min(5, 3*cols), frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.89, hspace=0.20, wspace=0.08)
    return fig


def worked_example(v):
    """Compare raw and transformed points, then identify the four new features."""
    features = transform(v)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    for ax, values in zip(axes[:2], [v, features[:63]]):
        x, y = values[::3], values[1::3]
        ax.set_facecolor("#203447")
        skeleton(ax, x, y)
        ax.plot([x[0], x[9]], [y[0], y[9]], "--", color="white", linewidth=2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_ylabel("y")
    axes[0].set(xlim=(0, 1), ylim=(1, 0), title=f"Raw palm size {palm_size(v):.3f}",
                xlabel="x in image widths")
    axes[1].set(title="Wrist at origin, palm size 1", xlabel="x in palm units")

    ax = axes[2]
    ax.set_facecolor("#203447")
    ax.scatter(x, y, color="white", s=15)
    for tip, distance, color in zip(TIPS, features[63:], COLORS[1:]):
        ax.plot([x[4], x[tip]], [y[4], y[tip]], "o-", color=color,
                label=f"4 to {tip}   {distance:.2f}")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set(title="Thumb-to-tip distances", xlabel="x in palm units", ylabel="y")
    ax.legend(title="3D palm units", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Letter L    /    Dashed line joins wrist 0 and middle knuckle 9")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="One or more JPG filenames")
    parser.add_argument("--root", type=Path, default=Path("D:/"))
    parser.add_argument("--csv", type=Path, help="Single-header raw landmark CSV")
    parser.add_argument("--examples", type=Path, help="Save figures to a Task 6 output folder")
    args = parser.parse_args()
    source = args.csv or args.root / "ASL_landmarks.csv"
    with source.open(newline="", encoding="utf-8-sig") as file:
        poses = {row["filename"]: [float(row[c]) for c in COORDS]
                 for row in csv.DictReader(file)}

    pair = ["100500790_O_5.jpg", "100500790_O_2.jpg"]
    if not args.examples:
        comparison(args.root, args.names or pair, poses, numbered=True)
        plt.show()
        return

    out = args.examples
    with (out / "review.csv").open(newline="", encoding="utf-8") as file:
        flags = [row["filename"] for row in csv.DictReader(file)]
    clipped = [f"100393258_{key}.jpg" for key in ("F_1", "F_2", "L_2", "L_5")]
    for title, names in [("detection", pair), ("size_review", flags), ("framing_review", clipped)]:
        if names:
            fig = comparison(args.root, names, poses)
            fig.savefig(out / f"{title}.png", dpi=160)
            plt.close(fig)

    fig = worked_example(poses["100391384_L_1.jpg"])
    fig.savefig(out / "features.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
