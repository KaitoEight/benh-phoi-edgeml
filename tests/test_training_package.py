import ast
import json
import tempfile
import unittest
from pathlib import Path
from transfer_learning.build_colab_package import notebook
from transfer_learning.compare_models import compare


class PackageTests(unittest.TestCase):
    def test_notebook_code_cells_are_valid_python(self):
        nb = notebook()
        self.assertEqual(nb['nbformat'], 4)
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))

    def test_comparison_rejects_different_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index in range(2):
                p = Path(tmp) / f'{index}.json'
                p.write_text(json.dumps({'manifest_sha256': str(index)}))
                paths.append(p)
            with self.assertRaises(ValueError):
                compare(paths, Path(tmp) / 'report.md')

    def test_comparison_rejects_different_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index in range(2):
                p = Path(tmp) / f'{index}.json'
                p.write_text(json.dumps({'manifest_sha256': 'same',
                                        'predictions': [{'path': str(index), 'true': 'normal'}]}))
                paths.append(p)
            with self.assertRaises(ValueError):
                compare(paths, Path(tmp) / 'report.md')
