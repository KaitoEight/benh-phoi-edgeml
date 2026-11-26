"""Three-class metrics in fractions, with explicit zero-division behavior."""
from transfer_learning.training_data import CLASSES


def classification_metrics(truth, predictions):
    if not truth or len(truth) != len(predictions) or any(v not in range(3) for v in [*truth, *predictions]):
        raise ValueError('Expected equally sized nonempty sequences of class indices 0..2')
    cm = [[0] * 3 for _ in range(3)]
    for actual, predicted in zip(truth, predictions):
        cm[actual][predicted] += 1
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        precision = tp / predicted if predicted else 0
        recall = tp / support if support else 0
        per_class[name] = {'precision': precision, 'recall': recall,
                           'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
                           'support': support}
    return {'accuracy': sum(cm[i][i] for i in range(3)) / len(truth),
            'macro_f1': sum(v['f1'] for v in per_class.values()) / 3,
            'balanced_accuracy': sum(v['recall'] for v in per_class.values()) / 3,
            'confusion_matrix': cm, 'per_class': per_class, 'samples': len(truth)}
