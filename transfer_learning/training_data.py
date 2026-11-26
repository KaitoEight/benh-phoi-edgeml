"""Reproducible manifests; filename-derived patient IDs are only proxies."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

CLASSES = ['bacteria', 'normal', 'virus']


def patient_id(name):
    stem = Path(name).stem.lower()
    for pattern in (r'^(person\d+)', r'^(normal\d*-im-\d+)', r'^(im-\d+)', r'^(\d{6,})'):
        match = re.match(pattern, stem)
        if match:
            return match.group(1)
    return stem


def scan_dataset(root):
    root = Path(root).resolve()
    rows, excluded = [], []
    for label in CLASSES:
        for path in sorted((root / label).glob('*')):
            if not path.is_file():
                continue
            reason = None
            if path.name.startswith('.') or path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                reason = 'metadata_or_unsupported'
            else:
                try:
                    with Image.open(path) as im:
                        im.load()
                        # Decoded pixel hash also detects identical images with different metadata.
                        rgb = im.convert('RGB')
                        digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                except (OSError, ValueError) as exc:
                    reason = f'invalid_image: {exc}'
            if reason:
                excluded.append({'path': str(path), 'reason': reason})
            else:
                rows.append({'path': str(path), 'label': label,
                             'patient_id': patient_id(path.name), 'sha256': digest})
    return rows, excluded


def assign_splits(rows, seed=42, val_ratio=0.15, test_ratio=0.15):
    if not rows or not 0 < val_ratio < 1 or not 0 < test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError('Nonempty data and positive train/val/test ratios required')
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for field in ('patient_id', 'sha256'):
        seen = {}
        for i, row in enumerate(rows):
            key = row[field]
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    groups = list(groups.values())
    if len(groups) < 3:
        raise ValueError('At least three independent groups required')
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    ratios = {'train': 1 - val_ratio - test_ratio, 'val': val_ratio, 'test': test_ratio}
    totals = Counter(r['label'] for r in rows)
    counts = {s: Counter() for s in ratios}
    assigned = []
    for group in groups:
        gc = Counter(r['label'] for r in group)
        # Incremental squared-error objective, normalized by per-class target.
        def cost(split):
            return sum(((counts[split][c] + gc[c] - totals[c] * ratios[split]) ** 2
                        - (counts[split][c] - totals[c] * ratios[split]) ** 2)
                       / max(totals[c] * ratios[split], 1) for c in CLASSES)
        split = min(ratios, key=cost)
        counts[split].update(gc)
        assigned.extend(dict(r, split=split) for r in group)
    return sorted(assigned, key=lambda r: r['path'])


def audit_splits(rows):
    overlaps = {}
    for field in ('patient_id', 'sha256'):
        sets = {s: {r[field] for r in rows if r['split'] == s} for s in ('train', 'val', 'test')}
        for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            overlaps[f'{field}:{a}-{b}'] = len(sets[a] & sets[b])
    return {'passed': not any(overlaps.values()), 'overlaps': overlaps,
            'counts': {s: dict(Counter(r['label'] for r in rows if r['split'] == s))
                       for s in ('train', 'val', 'test')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    rows, excluded = scan_dataset(args.source)
    # Exclude every conflicting-label duplicate, otherwise keep one copy.
    hashes = defaultdict(list)
    for row in rows:
        hashes[row['sha256']].append(row)
    clean = []
    for group in hashes.values():
        conflict = len({r['label'] for r in group}) > 1
        clean.extend([] if conflict else group[:1])
        excluded.extend(dict(r, reason='conflicting_label' if conflict else 'duplicate_pixels')
                        for r in (group if conflict else group[1:]))
    # Group before deduplication, so duplicate bridges cannot separate patients.
    assigned = assign_splits(rows, seed=args.seed)
    kept = {r['path'] for r in clean}
    assigned = [r for r in assigned if r['path'] in kept]
    audit = audit_splits(assigned)
    if not audit['passed'] or any(len(audit['counts'][s]) != 3 for s in ('train', 'val', 'test')):
        raise ValueError(f'Invalid split: {audit}')
    payload = {'seed': args.seed, 'classes': CLASSES, 'source': str(Path(args.source).resolve()),
               'patient_id_note': 'Inferred from filenames; identity across source namespaces unverified.',
               'hash_note': 'SHA256 of decoded RGB size and pixels; near duplicates not certified absent.',
               'audit': audit, 'excluded': excluded, 'rows': assigned}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({'audit': audit, 'excluded': dict(Counter(r['reason'] for r in excluded))}, indent=2))


if __name__ == '__main__':
    main()
