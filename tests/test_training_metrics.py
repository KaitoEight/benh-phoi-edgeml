import unittest
from transfer_learning.training_metrics import classification_metrics


class MetricTests(unittest.TestCase):
    def test_collapsed_classifier_has_low_macro_f1(self):
        result = classification_metrics([0, 0, 1, 2], [0, 0, 0, 0])
        self.assertEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['macro_f1'], 2 / 9)
        self.assertEqual(result['confusion_matrix'], [[2, 0, 0], [1, 0, 0], [1, 0, 0]])

    def test_invalid_or_empty_labels_fail(self):
        for truth, pred in [([], []), ([0], []), ([0], [3])]:
            with self.assertRaises(ValueError):
                classification_metrics(truth, pred)
