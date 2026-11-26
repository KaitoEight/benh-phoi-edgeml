#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Transfer Learning & Medical Augmentation Training Script
Huấn luyện mô hình MobileNetV2 0.35 với dữ liệu tăng cường y tế & Label Smoothing
Xuất ra mô hình SavedModel, .h5 và TFLite INT8 tối ưu cho TinyML / EdgeML
"""

import os
import sys
import math
import json
import argparse
import numpy as np

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện tăng cường mô hình phát hiện viêm phổi EdgeML")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Đường dẫn thư mục chứa dữ liệu (normal, bacteria, virus)")
    parser.add_argument("--epochs_warmup", type=int, default=15, help="Số epochs huấn luyện lớp phân loại đầu ra")
    parser.add_argument("--epochs_finetune", type=int, default=15, help="Số epochs tinh chỉnh sâu base model")
    parser.add_argument("--batch_size", type=int, default=32, help="Kích thước batch")
    parser.add_argument("--alpha", type=float, default=0.35, help="Hệ số thu gọn MobileNetV2 (0.35 cho TinyML)")
    parser.add_argument("--output_dir", type=str, default="./trained_output", help="Thư mục xuất mô hình kết quả")
    return parser.parse_args()

def build_enhanced_model(input_shape=(96, 96, 3), num_classes=3, alpha=0.35):
    """
    Xây dựng kiến trúc MobileNetV2 tối ưu hóa cho chẩn đoán X-quang:
    - Lớp tăng cường dữ liệu y tế tích hợp trực tiếp trong mô hình
    - GlobalAveragePooling2D giảm mạnh số tham số chống quá khớp
    - Lớp Dropout và Dense(32) tinh chỉnh
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Sequential

    # 1. Pipeline Tăng cường Hình ảnh Y tế (Medical Data Augmentation)
    data_augmentation = Sequential([
        layers.RandomRotation(factor=0.03, fill_mode='reflect'),       # Xoay giải phẫu ~5 độ
        layers.RandomZoom(height_factor=(-0.05, 0.05), fill_mode='reflect'), # Zoom co giãn 5%
        layers.RandomTranslation(0.03, 0.03, fill_mode='reflect'),   # Dịch chuyển nhẹ
    ], name="medical_augmentation")

    # 2. Base Model MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        alpha=alpha,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    # 3. Kết nối kiến trúc
    inputs = layers.Input(shape=input_shape, name="x_input")
    x = data_augmentation(inputs)
    x = layers.Rescaling(scale=1.0/255.0, name="rescaling")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(32, activation='relu', name="dense_feature")(x)
    x = layers.Dropout(0.25, name="dropout_regularization")(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="Identity")(x)

    model = Model(inputs=inputs, outputs=outputs, name=f"MobileNetV2_Alpha{alpha}_Enhanced")
    return model, base_model

def export_tflite(model, output_dir, val_dataset=None):
    """
    Chuyển đổi và lượng tử hóa mô hình sang TFLite INT8 siêu nhẹ cho vi điều khiển
    """
    import tensorflow as tf

    os.makedirs(output_dir, exist_ok=True)
    float_path = os.path.join(output_dir, "trained_enhanced_float32.tflite")
    int8_path = os.path.join(output_dir, "trained_enhanced_int8.tflite")

    # 1. Xuất Float32 TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_float = converter.convert()
    with open(float_path, 'wb') as f:
        f.write(tflite_float)
    print(f"[✓] Đã xuất TFLite Float32 ({len(tflite_float)} bytes): {float_path}")

    # 2. Lượng tử hóa INT8 (Full Integer Quantization cho Edge/TinyML)
    try:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if val_dataset:
            def representative_data_gen():
                for input_value, _ in val_dataset.take(100):
                    yield [input_value]
            converter.representative_dataset = representative_data_gen
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8

        tflite_int8 = converter.convert()
        with open(int8_path, 'wb') as f:
            f.write(tflite_int8)
        print(f"[✓] Đã xuất TFLite INT8 ({len(tflite_int8)} bytes): {int8_path}")
    except Exception as e:
        print(f"[!] Chú ý khi lượng tử hóa INT8: {e}")

def main():
    args = parse_args()
    print("=" * 65)
    print("   HUAN LUYEN TANG CUONG MO HINH EDGEML (TRANSFER LEARNING)")
    print("=" * 65)
    print(f" * Thu muc du lieu : {args.data_dir}")
    print(f" * Kich thuoc anh  : 96x96x3")
    print(f" * He so Alpha     : {args.alpha}")
    print(f" * Epochs Warmup   : {args.epochs_warmup}")
    print(f" * Epochs Finetune : {args.epochs_finetune}")
    print("=" * 65)

    try:
        import tensorflow as tf
    except ImportError:
        print("[!] TensorFlow chua duoc cai dat tren moi truong may cuc bo.")
        print("[*] Ban co the chay script nay truc tiep tren Google Colab (co san GPU mien phi)!")
        print("[*] Hoac cai dat qua: pip install tensorflow")
        return

    # Kiem tra thu muc du lieu
    if not os.path.exists(args.data_dir):
        print(f"[!] Khong tim thay thu muc du lieu tai: {args.data_dir}")
        print("[*] Thu muc du lieu can co 3 lop con: normal/, bacteria/, virus/")
        return

    # Load dataset: Hỗ trợ cấu trúc train/val sẵn có hoặc tự động chia tách theo Bệnh nhân (Patient-Aware Split)
    train_path = os.path.join(args.data_dir, "train")
    val_path = os.path.join(args.data_dir, "val")

    if os.path.exists(train_path) and os.path.exists(val_path):
        print("[✓] Phát hiện cấu trúc thư mục train/ và val/ đã được phân chia theo Bệnh nhân (Patient-Level Split).")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_path,
            image_size=(96, 96),
            batch_size=args.batch_size,
            label_mode='categorical'
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_path,
            image_size=(96, 96),
            batch_size=args.batch_size,
            label_mode='categorical'
        )
    else:
        print("[*] Đang tải và phân chia tập dữ liệu từ thư mục chung...")
        print("[!] Khuyến nghị: Để ngăn ngừa hoàn toàn hiện tượng rò rỉ bệnh nhân (Patient Data Leakage), hãy chạy 'patient_aware_split.py' trước khi huấn luyện.")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            args.data_dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=(96, 96),
            batch_size=args.batch_size,
            label_mode='categorical'
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            args.data_dir,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=(96, 96),
            batch_size=args.batch_size,
            label_mode='categorical'
        )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"[✓] Cac lop nhan dien ({num_classes}): {class_names}")

    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    # Xay dung mo hinh
    model, base_model = build_enhanced_model(input_shape=(96, 96, 3), num_classes=num_classes, alpha=args.alpha)
    model.summary()

    # GIAI DOAN 1: Warmup Classifier
    print("\n>>> GIAI DOAN 1: Huan luyen lop phan loai dau ra (Warmup)...")
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1) # Chống overconfidence
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=loss_fn,
        metrics=['accuracy']
    )
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    ]

    history_p1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_warmup,
        callbacks=callbacks
    )

    # GIAI DOAN 2: Fine-Tuning cac layer sau cua Base Model
    print("\n>>> GIAI DOAN 2: Mo khoa va tinh chinh sau (Fine-Tuning MobileNetV2)...")
    base_model.trainable = True
    # Dong bang 50% so layer dau, chi tinh chinh 50% layer sau
    fine_tune_at = len(base_model.layers) // 2
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Learning rate cuc nho de tranh pha vo trong so ImageNet
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
        loss=loss_fn,
        metrics=['accuracy']
    )

    history_p2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_finetune,
        callbacks=callbacks
    )

    # Xuat ket qua
    os.makedirs(args.output_dir, exist_ok=True)
    h5_path = os.path.join(args.output_dir, "model_enhanced.h5")
    model.save(h5_path)
    print(f"\n[✓] Da luu mo hinh Keras tai: {h5_path}")

    # Xuat TFLite
    export_tflite(model, args.output_dir, val_ds)

    print("\n[✓] HOAN TAT TOAN BO TIEN TRINH HUAN LUYEN TANG CUONG!")

if __name__ == '__main__':
    main()
