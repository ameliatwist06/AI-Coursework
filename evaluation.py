##############################################################
#       Hinger Project Part 7                                #
#       Group Number: B11                                    #
#       Student ID's: 100500790, 100391384, 100393258        #
##############################################################


from sklearn.metrics import (accuracy_score, recall_score, f1_score, 
                             roc_auc_score, confusion_matrix)

SELECTION_METRIC = "f1_macro"

def evaluate(y_true, y_pred, y_proba, classes):
    return {
        "accuracy": accuracy_score(y_true, y_pred), # percentage of correct predictions
        "recall_macro": recall_score(y_true, y_pred, average="macro",#how many examples of each class were found
                                     labels=classes, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro",#precision over recall
                             labels=classes, zero_division=0),
        "roc_auc_macro": roc_auc_score(y_true, y_proba, multi_class="ovr",#how well model seperates classes
                                       average="macro", labels=classes),
        }

def confusion(y_true, y_pred, classes):#shows which classes were predidited 
    return confusion_matrix(y_true, y_pred, labels=classes)