from sklearn.metrics import f1_score, precision_score, recall_score, classification_report, confusion_matrix
import numpy as np


def compute_metrics(y_true, y_pred):
    metrics = {
        'f1': f1_score(y_true, y_pred, average='weighted'),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
    }
    return metrics


def get_classification_report(y_true, y_pred, target_names=None):
    return classification_report(y_true, y_pred, target_names=target_names)


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
