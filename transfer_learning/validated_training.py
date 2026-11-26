"""Train and export a candidate using an audited manifest, never the test split."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from transfer_learning.training_data import CLASSES, audit_splits


def load_images(rows, size=96):
    images = []
    for row in rows:
        with Image.open(row['path']) as im:
            images.append(np.asarray(im.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)))
    return np.stack(images).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--finetune', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    output.mkdir(parents=True)
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('KERAS_HOME', str(Path('.keras').resolve()))
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    manifest_bytes = Path(args.manifest).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['classes'] != CLASSES or not audit_splits(manifest['rows'])['passed']:
        raise ValueError('Manifest class order or split isolation invalid')
    rows = {s: [r for r in manifest['rows'] if r['split'] == s] for s in ('train', 'val')}
    x = {s: load_images(rows[s]) for s in rows}
    y = {s: tf.keras.utils.to_categorical([CLASSES.index(r['label']) for r in rows[s]], 3) for s in rows}
    counts = np.sum(y['train'], axis=0)
    weights = {i: float(len(y['train']) / (3 * n)) for i, n in enumerate(counts)}
    print(f'Train={len(x["train"])} val={len(x["val"])} class_weights={weights}', flush=True)
    base = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3), alpha=0.35,
                                             include_top=False, weights='imagenet', pooling='avg')
    base.trainable = False
    features = {s: base.predict(tf.keras.applications.mobilenet_v2.preprocess_input(x[s].copy()),
                               batch_size=64, verbose=2) for s in rows}
    head = tf.keras.Sequential([
        tf.keras.layers.Input((base.output_shape[-1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(3, activation='softmax')], name='classification_head')
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=['accuracy'])
    warm = head.fit(features['train'], y['train'], validation_data=(features['val'], y['val']),
                    epochs=args.warmup, batch_size=32, class_weight=weights, verbose=2,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                               tf.keras.callbacks.ModelCheckpoint(str(output / 'head_best.keras'), save_best_only=True)])
    head = tf.keras.models.load_model(output / 'head_best.keras')
    inputs = tf.keras.Input((96, 96, 3), name='rgb_0_255')
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(5 / 360, fill_mode='reflect', seed=args.seed),
        tf.keras.layers.RandomTranslation(0.03, 0.03, seed=args.seed + 1),
        tf.keras.layers.RandomZoom(0.05, seed=args.seed + 2)], name='train_augmentation')
    normalized = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(augmentation(inputs))
    model = tf.keras.Model(inputs, head(base(normalized, training=False)))
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-5), loss=loss, metrics=['accuracy'])
    warm_loss = float(model.evaluate(x['val'], y['val'], verbose=0)[0])
    model.save(output / 'warmup.keras')
    base.trainable = True
    for index, layer in enumerate(base.layers):
        layer.trainable = index >= len(base.layers) // 2 and not isinstance(layer, tf.keras.layers.BatchNormalization)
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-5), loss=loss, metrics=['accuracy'])
    fine = model.fit(x['train'], y['train'], validation_data=(x['val'], y['val']),
                     epochs=args.finetune, batch_size=32, class_weight=weights, verbose=2,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                                tf.keras.callbacks.ModelCheckpoint(str(output / 'finetune_best.keras'), save_best_only=True),
                                tf.keras.callbacks.CSVLogger(str(output / 'finetune.csv'))])
    model = tf.keras.models.load_model(output / 'finetune_best.keras')
    base = model.get_layer(base.name)
    head = model.get_layer('classification_head')
    fine_loss = float(model.evaluate(x['val'], y['val'], verbose=0)[0])
    selected = 'finetune' if fine_loss < warm_loss else 'warmup'
    if selected == 'warmup':
        model = tf.keras.models.load_model(output / 'warmup.keras')
        base = model.get_layer(base.name)
        head = model.get_layer('classification_head')
    # Export a graph without random augmentation; input contract remains RGB 0..255.
    inference_input = tf.keras.Input((96, 96, 3), name='rgb_0_255')
    norm = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inference_input)
    inference = tf.keras.Model(inference_input, head(base(norm, training=False), training=False))
    inference.save(output / 'model.keras')
    converter = tf.lite.TFLiteConverter.from_keras_model(inference)
    (output / 'model_float32.tflite').write_bytes(converter.convert())
    converter = tf.lite.TFLiteConverter.from_keras_model(inference)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    rng = np.random.default_rng(args.seed)
    # Train-only, class-balanced calibration; validation/test are never calibration data.
    indices = np.concatenate([rng.choice(np.flatnonzero(y['train'][:, i]),
                             min(100, int(counts[i])), replace=False) for i in range(3)])
    def representative():
        for i in indices:
            yield [x['train'][i:i+1]]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    (output / 'model_int8.tflite').write_bytes(converter.convert())
    metadata = {'classes': CLASSES, 'input_shape': [1, 96, 96, 3],
                'preprocessing': 'PIL RGB, bilinear resize 96x96, float32 0..255; rescale [-1,1] inside model',
                'seed': args.seed, 'tensorflow': tf.__version__, 'class_weights': weights,
                'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                'selected_stage': selected, 'warmup_val_loss': warm_loss, 'finetune_val_loss': fine_loss,
                'warmup_history': warm.history, 'finetune_history': fine.history,
                'test_used_for_selection': False,
                'artifacts': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in output.glob('model*') if p.is_file()}}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (output / 'labels.txt').write_text('\n'.join(CLASSES) + '\n', encoding='utf-8')
    print(f'Export complete: {output}; selected={selected}', flush=True)


if __name__ == '__main__':
    main()
