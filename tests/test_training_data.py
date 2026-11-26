import tempfile
import unittest
from pathlib import Path
from PIL import Image

from transfer_learning.training_data import scan_dataset, assign_splits, audit_splits


class TrainingDataTests(unittest.TestCase):
    def test_appledouble_and_invalid_images_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'normal').mkdir()
            Image.new('RGB', (8, 8), 'red').save(root / 'normal/IM-0001-0001.png')
            (root / 'normal/._IM-0001-0001.png').write_bytes(b'metadata')
            (root / 'normal/broken.jpg').write_bytes(b'not an image')
            rows, excluded = scan_dataset(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(excluded), 2)

    def test_patient_ids_across_classes_and_duplicates_stay_together(self):
        rows = []
        for i in range(30):
            for label in ('bacteria', 'normal', 'virus'):
                rows.append(dict(path=f'{label}/{i}.png', label=label,
                                 patient_id=f'person{i}', sha256=f'{label}-{i}'))
        rows.append(dict(path='normal/duplicate.png', label='normal',
                         patient_id='different', sha256='normal-0'))
        assigned = assign_splits(rows, seed=42)
        self.assertEqual(assigned, assign_splits(rows, seed=42))
        self.assertTrue(audit_splits(assigned)['passed'])
        for i in range(30):
            self.assertEqual(len({r['split'] for r in assigned if r['patient_id'] == f'person{i}'}), 1)

    def test_audit_rejects_patient_or_hash_leakage(self):
        rows = [dict(split='train', patient_id='a', sha256='x', label='normal'),
                dict(split='test', patient_id='a', sha256='y', label='normal')]
        self.assertFalse(audit_splits(rows)['passed'])


if __name__ == '__main__':
    unittest.main()
