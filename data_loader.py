##############################################################
#       Hinger Project Part 7.1                              #
#       Group Number: B11                                    #
#       Student ID's: 100500790, 100391384, 100393258        #
##############################################################

import csv

CSV_PATH = ""

def load_dataset(path=CSV_PATH):
    if not path:
        raise ValueError("CSV_PATH is not defined.")

    with open(path, "r", newline = '', encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)
        rows = [row for row in reader if row] # skip blank rows
    return header, rows
       
