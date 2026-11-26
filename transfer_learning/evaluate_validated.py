"""Evaluate baseline/candidate on one immutable held-out manifest."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from transfer_learning.training_data import CLASSES, audit_splits
from transfer_learning.training_metrics import classification_metrics


def evaluate(manifest_path, output_path, model_path=None):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_bytes)
    if not audit_splits(manifest['rows'])['passed']:
        raise ValueError('Split leakage detected')
    rows = [r for r in manifest['rows'] if r['split'] == 'test']
    process = None
    if model_path:
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        import tensorflow as tf
        metadata = json.loads(Path(model_path).with_name('metadata.json').read_text())
        if metadata['classes'] != CLASSES or metadata['manifest_sha256'] != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError('Model metadata does not match evaluation manifest')
        keras_model = tf.keras.models.load_model(model_path) if str(model_path).endswith('.keras') else None
        if keras_model is None:
            interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
            interpreter.allocate_tensors()
            inp = interpreter.get_input_details()[0]
            out = interpreter.get_output_details()[0]
            if list(inp['shape']) != [1, 96, 96, 3] or list(out['shape']) != [1, 3]:
                raise ValueError('Unexpected model tensor shapes')
    else:
        process = subprocess.Popen(['node', str(Path(__file__).with_name('wasm_evaluate.js'))],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding='utf-8')
    predictions = []
    try:
        for i, row in enumerate(rows):
            with Image.open(row['path']) as image:
                if model_path:
                    data = np.asarray(image.convert('RGB').resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32)[None]
                    if keras_model is not None:
                        start = time.perf_counter()
                        scores = np.asarray(keras_model(data, training=False))[0].astype(float)
                        latency = (time.perf_counter() - start) * 1000
                    elif np.issubdtype(inp['dtype'], np.integer):
                        scale, zero = inp['quantization']
                        limits = np.iinfo(inp['dtype'])
                        data = np.clip(np.rint(data / scale + zero), limits.min, limits.max).astype(inp['dtype'])
                    if keras_model is None:
                        interpreter.set_tensor(inp['index'], data)
                        start = time.perf_counter()
                        interpreter.invoke()
                        latency = (time.perf_counter() - start) * 1000
                        scores = interpreter.get_tensor(out['index'])[0].astype(float)
                        if np.issubdtype(out['dtype'], np.integer):
                            scale, zero = out['quantization']
                            scores = (scores - zero) * scale
                else:
                    # Existing WASM path: grayscale intensity 0..255, 160x120; no heuristic.
                    data = np.asarray(image.convert('L').resize((160, 120), Image.Resampling.BOX), dtype=float).ravel()
                    start = time.perf_counter()
                    process.stdin.write(json.dumps(data.tolist()) + '\n')
                    process.stdin.flush()
                    result = json.loads(process.stdout.readline())
                    latency = (time.perf_counter() - start) * 1000
                    if 'error' in result:
                        raise RuntimeError(result['error'])
                    scores = np.array([result['scores'][c] for c in CLASSES])
            if not np.all(np.isfinite(scores)):
                raise ValueError('Non-finite model output')
            predictions.append({'path': row['path'], 'patient_id': row['patient_id'],
                                'true': row['label'], 'predicted': CLASSES[int(np.argmax(scores))],
                                'scores': dict(zip(CLASSES, scores.tolist())), 'latency_ms': latency})
            if (i + 1) % 100 == 0:
                print(f'Evaluated {i+1}/{len(rows)}', flush=True)
    finally:
        if process:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    metrics = classification_metrics([CLASSES.index(r['true']) for r in predictions],
                                     [CLASSES.index(r['predicted']) for r in predictions])
    artifact = Path(model_path) if model_path else Path(__file__).parent.parent / 'wasm_library/edge-impulse-standalone.wasm'
    payload = {'metrics': metrics, 'classes': CLASSES,
               'model': str(artifact), 'model_sha256': hashlib.sha256(artifact.read_bytes()).hexdigest(),
               'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
               'latency_note': 'TFLite invoke only; WASM includes JSON IPC. Not comparable hardware benchmarks.',
               'mean_latency_ms': float(np.mean([r['latency_ms'] for r in predictions])),
               'predictions': predictions}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', help='Candidate TFLite; omit to evaluate existing WASM baseline')
    args = parser.parse_args()
    evaluate(args.manifest, args.output, args.model)
