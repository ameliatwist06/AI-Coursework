from sklearn.metrics import (accuracy_score, recall_score, f1_score, 
                             roc_auc_score, confusion_matrix)

SELECTION_METRIC = "f1_macro"

def evaluate(y_true, y_pred, y_proba, classes):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_macro": recall_score(y_true, y_pred, average="macro",
                                     labels=classes, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro",
                             labels=classes, zero_division=0),
        "roc_auc_macro": roc_auc_score(y_true, y_proba, multi_class="ovr",
                                       average="macro", labels=classes),
        }

def confusion(y_true, y_pred, classes):
    return confusion_matrix(y_true, y_pred, labels=classes)