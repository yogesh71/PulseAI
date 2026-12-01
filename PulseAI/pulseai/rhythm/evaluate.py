"""Recording-level metrics. Matrix rows are references and columns predictions."""

from sklearn.metrics import classification_report, confusion_matrix

from .model import LABELS


def evaluate(labels, predictions):
    scores = classification_report(labels, predictions, labels=range(len(LABELS)),
                                   target_names=LABELS, output_dict=True, zero_division=0)
    return {
        "macro_f1": scores["macro avg"]["f1-score"],
        "per_class": {label: scores[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(LABELS))).tolist(),
    }
