##############################################################
#       Hinger Project Part 7                                #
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
    label_idx = header.index("label") #takes the index of the label column
    file_idx = header.index("filename") #takes the index of the filename column
    feature_idx = [i for i, name in enumerate(header) #adds all columns except non feature cols to the feature index
                   if name not in NON_FEATURE_COLS]

    X, y, person_ids = [], [], []
    for row in rows:
        X.append([float(row[i]) for i in feature_idx])#converts all feature data to floats and appends to X
        y.append(row[label_idx]) # adds labels so we can check if model prediction is correct
        person_ids.append(row[file_idx].split("_")[0])

    return X, y, person_ids

def split_data(X, y, test_size=0.2, seed=42): #using seed 42 so it is repeatable
    rng = random.Random(seed)

    rows_by_letter = defaultdict(list)#creates empty dictionary that will allow us to add to empty lists
    for i, letter in enumerate(y):
        rows_by_letter[letter].append(i)#add the index each letter is found at to the dictionary and assign it to each letter

    train_idx, test_idx =[], []

    for letter, indices in rows_by_letter.items(): #gets the row position of each letter and shuffles within each list 
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * test_size)) #calulates how how much of each letter data goes to testing
        test_idx.extend(indices[:n_test])#adds 20% of the elements to test index
        train_idx.extend(indices[n_test:])#adds the rest of the elements to the training index

    rng.shuffle(train_idx)#shuffles letter positions
    rng.shuffle(test_idx)

    X_train = [X[i] for i in train_idx]#iterates through train index and adds the corresponding X index to a new list
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]

    return X_train, X_test, y_train, y_test


def load_data():
    header, rows = load_dataset()#loads dataset and gets the header and the rows as variables
    X, y, person_ids = parse_rows(header, rows) #parses the rows and gives X, y and ids 
    return split_data(X, y) #calls split data and passes it X and y (data and labels)


# testing data set is being loaded properly and distributed correctly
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

