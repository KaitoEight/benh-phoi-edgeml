"""Check uploaded pixels and split integrity before training."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from transfer_learning.training_data import CLASSES, audit_splits


def verify(path):
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    assert manifest['classes'] == CLASSES, 'Class order mismatch'
    audit = audit_splits(manifest['rows'])
    assert audit['passed'], audit
    assert all(set(audit['counts'][s]) == set(CLASSES) for s in ('train', 'val', 'test'))
    for row in manifest['rows']:
        with Image.open(row['path']) as image:
            rgb = image.convert('RGB')
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            assert digest == row['sha256'], f"Image changed: {row['path']}"
    print(f"Verified {len(manifest['rows'])} images; no patient-proxy or pixel-hash overlaps.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    verify(parser.parse_args().manifest)
