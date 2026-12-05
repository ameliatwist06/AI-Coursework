##############################################################
#       Hinger Project Part 7.1                              #
#       Group Number: B11                                    #
#       Student ID's: 100500790, 100391384, 100393258        #
##############################################################

import csv
from collections import Counter
from collections import defaultdict
import random

CSV_PATH = "data/prepared.csv"

def load_dataset(path=CSV_PATH):
    if not path:
        raise ValueError("CSV_PATH is not defined.")

    with open(path, "r", newline = '', encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)
        rows = [row for row in reader if row] # skip blank rows
    return header, rows

NON_FEATURE_COLS = {"filename", "label", "x0", "y0", "z0"}
       
def parse_rows(header, rows):
    label_idx = header.index("label")
    file_idx = header.index("filename")
    feature_idx = [i for i, name in enumerate(header)
                   if name not in NON_FEATURE_COLS]

    X, y, person_ids = [], [], []
    for row in rows:
        X.append([float(row[i]) for i in feature_idx])
        y.append(row[label_idx])
        person_ids.append(row[file_idx].split("_")[0])

    return X, y, person_ids

def split_data(X, y, test_size=0.2, seed=42):
    rng = random.Random(seed)

    rows_by_letter = defaultdict(list)
    for i, letter in enumerate(y):
        rows_by_letter[letter].append(i)

    train_idx, test_idx =[], []

    for letter, indices in rows_by_letter.items():
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * test_size))
        test_idx.extend(indices[:n_test])
        train_idx.extend(indices[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]

    return X_train, X_test, y_train, y_test


def load_data():
    header, rows = load_dataset()
    X, y, person_ids = parse_rows(header, rows)
    return split_data(X, y)


if __name__ == "__main__":
    header, rows = load_dataset(path=CSV_PATH)
    X, y, person_ids = parse_rows(header, rows)
    
    print("samples:", len(X))
    print("features:", len(X[0]))
    print("letters:", len(set(y)))
    print("people:", Counter(person_ids))
    print("O count:", Counter(y)["O"])

    X_train, X_test, y_train, y_test = split_data(X, y)
    print("train:", len(X_train), "test:", len(X_test))  
    print("sum matches total:", len(X_train) + len(X_test) == len(X))
    print("test letters:", len(set(y_test)))              
    print("O in test:", Counter(y_test)["O"])           

