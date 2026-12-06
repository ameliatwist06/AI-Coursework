##############################################################
#       Hinger Project Part 7                                #
#       Group Number: B11                                    #
#       Student ID's: 100500790, 100391384, 100393258        #
##############################################################
"""
Training and optimisation of three supervised classifiers:
k-NN (from scratch), Decision Tree and Random Forest.

For each classifier this script:
  1. runs 5-fold CV on the training set with the DEFAULT hyperparameters (baseline)
  2. runs 5-fold CV over a hyperparameter grid and picks the best configuration
  3. retrains on the whole training set with the best configuration
  4. saves the trained model
  5. evaluates on the training set and (once) on the test set
  6. saves tables and plots to the results folder

Usage:
    python training_and_optimisation.py            (all classifiers)
    python training_and_optimisation.py knn        (just one, or several names)
"""

import csv
import itertools
import os
import pickle
import sys
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from data_loader import load_data
from evaluation import evaluate, confusion, SELECTION_METRIC
from knn import KNN

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
SEED = 42
N_FOLDS = 5
METRICS = ["accuracy", "recall_macro", "f1_macro", "roc_auc_macro"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")
MODELS_DIR = os.path.join(BASE_DIR, "results", "models")

# Everything that differs between classifiers lives in this one dictionary.
#   build    : creates an UNTRAINED model from keyword hyperparameters
#   defaults : the library's default values (the baseline)
#   grid     : the values to try for each hyperparameter
#   plots    : (x_param, (group_params...)) pairs, one figure each
CLASSIFIERS = {
    "knn": {
        "label": "k-NN",
        "build": lambda **p: KNN(**p),
        "defaults": {"k": 5, "metric": "euclidean", "weights": "uniform"},
        "grid": {
            "k": [1, 2, 3, 4, 5, 7, 9, 11, 15, 21],
            "metric": ["euclidean", "manhattan"],
            "weights": ["uniform", "distance"],
        },
        "plots": [("k", ("metric", "weights"))],
    },
    "decision_tree": {
        "label": "Decision Tree",
        "build": lambda **p: DecisionTreeClassifier(random_state=SEED, **p),
        "defaults": {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1},
        "grid": {
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 5, 8, 12, 16, 20, None],
            "min_samples_leaf": [1, 2, 5, 10],
        },
        "plots": [("max_depth", ("criterion",)),
                  ("min_samples_leaf", ("criterion",))],
    },
    "random_forest": {
        "label": "Random Forest",
        "build": lambda **p: RandomForestClassifier(random_state=SEED, n_jobs=-1, **p),
        "defaults": {"n_estimators": 100, "max_depth": None, "max_features": "sqrt"},
        "grid": {
            "n_estimators": [50, 100, 200],
            "max_depth": [10, 20, None],
            "max_features": ["sqrt", "log2", 0.5],
        },
        "plots": [("n_estimators", ("max_features",)),
                  ("max_depth", ("max_features",))],
    },
}


# ----------------------------------------------------------------------
# Scoring and cross-validation (works for ANY model with fit / predict_proba)
# ----------------------------------------------------------------------
def score_model(model, X, y, classes):
    """Predict with a fitted model and return the metrics dict.

    Labels are taken from the probabilities (most probable class), so every
    classifier is scored in exactly the same way.
    """
    if list(model.classes_) != list(classes):
        raise ValueError("Model classes do not match the expected class list")
    probs = model.predict_proba(X)
    preds = [classes[int(np.argmax(p))] for p in probs]
    return evaluate(y, preds, probs, classes)


def cross_validate(build, params, X, y, classes):
    """Stratified 5-fold CV on (X, y). Returns mean and std of every metric."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    per_fold = []
    for train_i, val_i in skf.split(X, y):
        X_tr = [X[i] for i in train_i]
        y_tr = [y[i] for i in train_i]
        X_va = [X[i] for i in val_i]
        y_va = [y[i] for i in val_i]
        model = build(**params).fit(X_tr, y_tr)
        per_fold.append(score_model(model, X_va, y_va, classes))

    summary = {}
    for m in METRICS:
        values = [fold[m] for fold in per_fold]
        summary[m + "_mean"] = float(np.mean(values))
        summary[m + "_std"] = float(np.std(values))
    return summary


def expand_grid(grid):
    """{'a': [1, 2], 'b': [x, y]} -> every combination as a dict."""
    names = list(grid)
    for values in itertools.product(*grid.values()):
        yield dict(zip(names, values))


def run_grid(cfg, X, y, classes):
    """Cross-validate every configuration in the grid."""
    combos = list(expand_grid(cfg["grid"]))
    rows = []
    start = time.time()
    for n, params in enumerate(combos, 1):
        summary = cross_validate(cfg["build"], params, X, y, classes)
        rows.append({"params": params, "summary": summary})
        print(f"  [{n:3d}/{len(combos)}] {params}  "
              f"{SELECTION_METRIC}={summary[SELECTION_METRIC + '_mean']:.3f}")
    print(f"  grid search took {time.time() - start:.0f}s")
    return rows


def best_row(rows):
    """Row with the highest mean of the selection metric."""
    key = SELECTION_METRIC + "_mean"
    return max(rows, key=lambda r: r["summary"][key])


# ----------------------------------------------------------------------
# Saving tables and models
# ----------------------------------------------------------------------
def save_grid_csv(rows, path):
    param_names = list(rows[0]["params"])
    metric_cols = [m + s for m in METRICS for s in ("_mean", "_std")]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(param_names + metric_cols)
        for r in rows:
            writer.writerow([str(r["params"][p]) for p in param_names] +
                            [round(r["summary"][c], 4) for c in metric_cols])


def save_model(model, name):
    path = os.path.join(MODELS_DIR, name + ".pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_class_distribution(y_train, y_test, classes, path):
    train_counts, test_counts = Counter(y_train), Counter(y_test)
    pos = np.arange(len(classes))
    plt.figure(figsize=(11, 4))
    plt.bar(pos, [train_counts[c] for c in classes], label="Train")
    plt.bar(pos, [test_counts[c] for c in classes],
            bottom=[train_counts[c] for c in classes], label="Test")
    plt.xticks(pos, classes)
    plt.xlabel("Letter")
    plt.ylabel("Number of samples")
    plt.title("Class distribution in the training and test sets")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_param_effect(rows, x_param, group_params, label, path):
    """Mean CV score against one hyperparameter.

    One line per combination of group_params. For each point, any other
    hyperparameters are set to whichever value scored best.
    """
    key = SELECTION_METRIC + "_mean"
    x_values = []
    for r in rows:
        if r["params"][x_param] not in x_values:
            x_values.append(r["params"][x_param])
    groups = []
    for r in rows:
        g = tuple(r["params"][p] for p in group_params)
        if g not in groups:
            groups.append(g)

    plt.figure(figsize=(7, 4.5))
    for g in groups:
        ys = []
        for xv in x_values:
            scores = [r["summary"][key] for r in rows
                      if r["params"][x_param] == xv
                      and tuple(r["params"][p] for p in group_params) == g]
            ys.append(max(scores))
        name = ", ".join(f"{p}={v}" for p, v in zip(group_params, g))
        plt.plot(range(len(x_values)), ys, marker="o", label=name)
    plt.xticks(range(len(x_values)), [str(v) for v in x_values])
    plt.xlabel(x_param)
    plt.ylabel(f"CV {SELECTION_METRIC} (mean of 5 folds)")
    plt.title(f"{label}: effect of {x_param}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(cm, classes, title, path):
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(label="Number of samples")
    plt.xticks(range(len(classes)), classes, fontsize=7)
    plt.yticks(range(len(classes)), classes, fontsize=7)
    plt.xlabel("Predicted letter")
    plt.ylabel("True letter")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_default_vs_best(label, default_cv, best_cv, path):
    pos = np.arange(len(METRICS))
    width = 0.38
    plt.figure(figsize=(7, 4.5))
    plt.bar(pos - width / 2, [default_cv[m + "_mean"] for m in METRICS], width,
            yerr=[default_cv[m + "_std"] for m in METRICS], capsize=3,
            label="Default hyperparameters")
    plt.bar(pos + width / 2, [best_cv[m + "_mean"] for m in METRICS], width,
            yerr=[best_cv[m + "_std"] for m in METRICS], capsize=3,
            label="Best hyperparameters")
    plt.xticks(pos, METRICS)
    plt.ylim(0, 1.05)
    plt.ylabel("CV score (mean of 5 folds)")
    plt.title(f"{label}: default vs best (cross-validation)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_final_comparison(results, path):
    names = list(results)
    pos = np.arange(len(METRICS))
    width = 0.8 / len(names)
    plt.figure(figsize=(8, 4.5))
    for i, n in enumerate(names):
        plt.bar(pos + i * width - 0.4 + width / 2,
                [results[n]["test"][m] for m in METRICS], width,
                label=results[n]["label"])
    plt.xticks(pos, METRICS)
    plt.ylim(0, 1.05)
    plt.ylabel("Test-set score")
    plt.title("Classifier comparison on the test set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# One full run for one classifier
# ----------------------------------------------------------------------
def run_classifier(name, X_train, X_test, y_train, y_test, classes):
    cfg = CLASSIFIERS[name]
    label = cfg["label"]
    print(f"\n=== {label} ===")

    # (c) baseline: default hyperparameters, 5-fold CV on the training set
    default_cv = cross_validate(cfg["build"], cfg["defaults"], X_train, y_train, classes)
    print(f"Default {cfg['defaults']}: CV {SELECTION_METRIC} = "
          f"{default_cv[SELECTION_METRIC + '_mean']:.3f}")

    # (b) grid search with 5-fold CV on the training set
    rows = run_grid(cfg, X_train, y_train, classes)
    save_grid_csv(rows, os.path.join(METRICS_DIR, f"cv_grid_{name}.csv"))
    best = best_row(rows)
    best_params, best_cv = best["params"], best["summary"]
    print(f"Best {best_params}: CV {SELECTION_METRIC} = "
          f"{best_cv[SELECTION_METRIC + '_mean']:.3f}")

    # (d) retrain on the whole training set with the best configuration
    final = cfg["build"](**best_params).fit(X_train, y_train)
    train_scores = score_model(final, X_train, y_train, classes)

    # (e) save the trained model
    model_path = save_model(final, name)
    print("Saved model to", model_path)

    # (f) evaluate on the test set
    test_scores = score_model(final, X_test, y_test, classes)
    print("Train:", {m: round(v, 3) for m, v in train_scores.items()})
    print("Test: ", {m: round(v, 3) for m, v in test_scores.items()})

    # (g) plots
    for x_param, group_params in cfg["plots"]:
        plot_param_effect(rows, x_param, group_params, label,
                          os.path.join(PLOTS_DIR, f"{name}_{x_param}.png"))
    plot_default_vs_best(label, default_cv, best_cv,
                         os.path.join(PLOTS_DIR, f"{name}_default_vs_best.png"))
    test_preds = [classes[int(np.argmax(p))] for p in final.predict_proba(X_test)]
    plot_confusion(confusion(y_test, test_preds, classes), classes,
                   f"{label}: confusion matrix (test set)",
                   os.path.join(PLOTS_DIR, f"{name}_confusion_test.png"))

    return {"label": label, "default_params": cfg["defaults"],
            "best_params": best_params, "default_cv": default_cv,
            "best_cv": best_cv, "train": train_scores, "test": test_scores}


def save_summary_csv(results, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["classifier", "best_params"]
        header += [f"default_cv_{m}" for m in METRICS]
        header += [f"best_cv_{m}" for m in METRICS]
        header += [f"train_{m}" for m in METRICS]
        header += [f"test_{m}" for m in METRICS]
        writer.writerow(header)
        for r in results.values():
            row = [r["label"], str(r["best_params"])]
            row += [round(r["default_cv"][m + "_mean"], 4) for m in METRICS]
            row += [round(r["best_cv"][m + "_mean"], 4) for m in METRICS]
            row += [round(r["train"][m], 4) for m in METRICS]
            row += [round(r["test"][m], 4) for m in METRICS]
            writer.writerow(row)


def main():
    for folder in (METRICS_DIR, PLOTS_DIR, MODELS_DIR):
        os.makedirs(folder, exist_ok=True)

    names = sys.argv[1:] or list(CLASSIFIERS)
    for n in names:
        if n not in CLASSIFIERS:
            raise SystemExit(f"Unknown classifier {n!r}. Choose from {list(CLASSIFIERS)}")

    X_train, X_test, y_train, y_test = load_data()
    classes = sorted(set(y_train) | set(y_test))
    print(f"Train: {len(X_train)} samples, test: {len(X_test)} samples, "
          f"{len(X_train[0])} features, {len(classes)} classes")
    plot_class_distribution(y_train, y_test, classes,
                            os.path.join(PLOTS_DIR, "class_distribution.png"))

    results = {}
    for n in names:
        results[n] = run_classifier(n, X_train, X_test, y_train, y_test, classes)

    save_summary_csv(results, os.path.join(METRICS_DIR, "summary.csv"))
    plot_final_comparison(results, os.path.join(PLOTS_DIR, "final_comparison.png"))
    print("\nDone. Tables are in results/metrics, plots in results/plots.")


if __name__ == "__main__":
    main()