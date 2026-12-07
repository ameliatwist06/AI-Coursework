#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Overlay saved landmarks on the original resized photos to inspect missed
detections, unusual palm sizes and framing. Plot a worked example of
wrist centring, palm scaling and the four fingertip distances.

@author: B11 (100391384, 100393258, 100500790)
@date: 29/11/2026 
"""
#read run options and CSV rows, and use Path to locate each photo
import argparse
import csv
from pathlib import Path

#use plt to draw the figures and patheffects to outline the landmark numbers
import matplotlib.pyplot as plt
from matplotlib import patheffects

#reuse the same coordinate order and calculations we used to prepare the training data
from prepare_data import COORDS, TIPS, palm_size, transform

#match each finger to the colour at the same list index so we can follow it across the plots
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Little"]
COLORS = ["#ffcf45", "#67e1ec", "#ff8666", "#d69fff", "#9be55e"]


#ax is one plot. x and y each contain 21 values in landmark order
def skeleton(ax, x, y, numbered=False):
    """Connect wrist to each finger, then trace the knuckles through to the tip."""
    #enumerate gives us the finger number from 0 to 4 and its colour
    for finger, color in enumerate(COLORS):
        #each finger has 4 landmarks. The thumb starts at 1, the index finger at 5 and so on
        base = 1 + 4 * finger
        #start each line at the wrist (0), then follow that finger through to its tip
        indices = [0, base, base + 1, base + 2, base + 3]
        #pick x and y in the same order. "o-" draws a dot at each point and joins them with lines
        ax.plot([x[i] for i in indices], [y[i] for i in indices], "o-",
                color=color, linewidth=2, markersize=4, markeredgecolor="#263849",
                label=FINGERS[finger])
    #optionally label the 21 points. Offset the text from each dot and outline it for contrast
    if numbered:
        for i in range(21):
            ax.annotate(str(i), (x[i], y[i]), xytext=(4, 4),
                        textcoords="offset points", fontsize=9, color="white",
                        path_effects=[patheffects.withStroke(linewidth=2, foreground="black")])


#draw the saved Task 5 estimates over one photo so we can inspect their placement
def overlay(ax, root, name, v, numbered=False):
    #stem removes .jpg. Split the rest at each underscore to recover the 3 parts of the filename
    student, letter, number = Path(name).stem.split("_")
    #use the student ID and letter to find the resized photo and read it into an image array
    photo = root / f"ASL_{student}_resized" / letter / name
    image = plt.imread(photo)
    #place the origin at the top left like the original photo and hide the axes
    ax.imshow(image, origin="upper")
    ax.set_axis_off()
    #for a missed hand, leave the photo visible and return before drawing any points
    if not any(v):
        ax.set_title(f"{letter} {number}   |   No hand detected")
        return

    #the first 2 image dimensions give us the height and width in pixels
    height, width = image.shape[:2]
    #take every third value starting at 0 for x and 1 for y. Skip z in this 2D view
    #multiply by the image dimensions to convert fractions to pixels, e.g. 0.5 x 256 = 128
    x = [a * width for a in v[0::3]]
    y = [a * height for a in v[1::3]]
    #draw the hand. A detection alone does not tell us how well each point matches the photo
    skeleton(ax, x, y, numbered)
    ax.set_title(f"{letter} {number}   |   Detected")
    #keep the full image and extend the axes if needed to show estimates outside the frame
    ax.set_xlim(min(-0.5, min(x)-5), max(width - 0.5, max(x)+5))
    #reverse the y limits so y increases down the photo
    ax.set_ylim(max(height - 0.5, max(y)+5), min(-0.5, min(y)-5))


#arrange several photos in one figure so we can compare the overlays side by side
def comparison(root, names, poses, numbered=False):
    #use at most 3 columns. Round the number of rows up so 4 photos fit in 2 rows
    cols = min(3, len(names))
    rows = (len(names) + cols - 1) // cols
    #squeeze=False keeps axes in a 2D grid even if there is only one photo
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(5*cols, 5*rows+0.4))
    handles = []
    #axes.flat goes across each row. zip pairs each plot with a filename from names
    for ax, name in zip(axes.flat, names):
        #look up the 63 raw values for this filename in the poses dictionary
        overlay(ax, root, name, poses[name], numbered)
        #keep the coloured lines from a detected hand for the shared legend
        if ax.lines:
            handles = ax.lines
    #hide unused plots in the last row
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    #show the finger colours once for the whole figure if at least one hand was detected
    if handles:
        fig.legend(handles, FINGERS, loc="lower center", ncol=min(5, 3*cols), frameon=False)
    #leave space for the titles and legend, then return the figure to display or save
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.89, hspace=0.20, wspace=0.08)
    return fig


def worked_example(v):
    """Compare raw and transformed points, then identify the four new features."""
    #calculate the same 67 features as prepare_data for one example of the letter L
    features = transform(v)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    #pair the first plot with the raw vector and the second with the 63 transformed coordinates
    for ax, values in zip(axes[:2], [v, features[:63]]):
        #separate x and y from the triples. The last 4 features are distances and stay out of this loop
        x, y = values[::3], values[1::3]
        ax.set_facecolor("#203447")
        skeleton(ax, x, y)
        #mark the palm length from wrist 0 to middle knuckle 9 with a dashed line
        ax.plot([x[0], x[9]], [y[0], y[9]], "--", color="white", linewidth=2)
        #use the same scale on both axes to preserve the hand shape, with y increasing downwards
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_ylabel("y")
    #show the raw coordinate axes from 0 to 1. :.3f displays the palm length to 3 decimal places
    axes[0].set(xlim=(0, 1), ylim=(1, 0), title=f"Raw palm size {palm_size(v):.3f}",
                xlabel="x in image widths")
    #after centring and scaling, the wrist is at (0, 0) and the dashed line is 1 palm length
    axes[1].set(title="Wrist at origin, palm size 1", xlabel="x in palm units")

    #x and y still hold the transformed points from the second pass of the loop
    ax = axes[2]
    ax.set_facecolor("#203447")
    #draw all 21 points as white dots in the third plot
    ax.scatter(x, y, color="white", s=15)
    #pair each fingertip with its distance and colour. Skip the thumb colour using COLORS[1:]
    for tip, distance, color in zip(TIPS, features[63:], COLORS[1:]):
        #draw a line from thumb tip 4 to each fingertip and display the distance to 2 decimal places
        ax.plot([x[4], x[tip]], [y[4], y[tip]], "o-", color=color,
                label=f"4 to {tip}   {distance:.2f}")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set(title="Thumb-to-tip distances", xlabel="x in palm units", ylabel="y")
    #the lines show x and y only. The legend values also include estimated depth z
    ax.legend(title="3D palm units", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Letter L    /    Dashed line joins wrist 0 and middle knuckle 9")
    return fig


#choose whether to view photos on screen or save the example figures
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    #nargs="*" lets us enter any number of filenames, including none
    parser.add_argument("names", nargs="*", help="One or more JPG filenames")
    #choose the photo folder, raw CSV and optional destination for the example figures
    parser.add_argument("--root", type=Path, default=Path("D:/"))
    parser.add_argument("--csv", type=Path, help="Single-header raw landmark CSV")
    parser.add_argument("--examples", type=Path, help="Save figures to a Task 6 output folder")
    args = parser.parse_args()
    #use the supplied CSV or look for ASL_landmarks.csv in the photo root folder
    source = args.csv or args.root / "ASL_landmarks.csv"
    with source.open(newline="", encoding="utf-8-sig") as file:
        #use each filename as a key and its 63 raw values as a list so we can look up any photo
        poses = {row["filename"]: [float(row[c]) for c in COORDS]
                 for row in csv.DictReader(file)}

    #compare two O poses from the same signer. O_5 was detected and O_2 was missed
    pair = ["100500790_O_5.jpg", "100500790_O_2.jpg"]
    #without --examples, show numbered overlays for the supplied names or the default O pair
    if not args.examples:
        comparison(args.root, args.names or pair, poses, numbered=True)
        plt.show()
        #end main here so viewing the photos does not write any files
        return

    #with --examples, use an existing Task 6 output folder and read the palm-size flags
    out = args.examples
    with (out / "review.csv").open(newline="", encoding="utf-8") as file:
        flags = [row["filename"] for row in csv.DictReader(file)]
    #select 4 photos with clipping for a closer look. This is a manual selection
    clipped = [f"100393258_{key}.jpg" for key in ("F_1", "F_2", "L_2", "L_5")]
    #make a separate comparison for detection, unusual palm sizes and framing
    for title, names in [("detection", pair), ("size_review", flags), ("framing_review", clipped)]:
        #skip an empty group, e.g. if no palm sizes were flagged
        if names:
            fig = comparison(args.root, names, poses)
            #use the group title as the PNG filename and close the figure after saving it
            fig.savefig(out / f"{title}.png", dpi=160)
            plt.close(fig)

    #show the same L pose before and after preprocessing, with the 4 added distances
    fig = worked_example(poses["100391384_L_1.jpg"])
    fig.savefig(out / "features.png", dpi=180)
    plt.close(fig)


#run main only when we launch this file directly
if __name__ == "__main__":
    main()
