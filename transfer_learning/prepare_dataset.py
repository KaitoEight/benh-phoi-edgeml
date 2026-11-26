#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Preparation & 3-Class Splitter for Chest X-Ray Pneumonia Detection
Tự động gom và chuẩn hóa tập dữ liệu từ TEST/archive/chest_xray thành 3 lớp:
1. normal (Bình thường - gồm cả ảnh nhi và ảnh người lớn)
2. bacteria (Viêm phổi vi khuẩn)
3. virus (Viêm phổi do virus)
Áp dụng phân chia theo cấp độ Bệnh nhân (Patient-Aware Split) ngăn chặn rò rỉ dữ liệu.
"""

import os
import sys
import re
import shutil
import random
from collections import defaultdict

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def extract_patient_id(filename):
    base = os.path.splitext(filename)[0]
    m = re.match(r'^(person\d+)', base, re.I)
    if m:
        return m.group(1).lower()
    m = re.match(r'^(NORMAL\d*-IM-\d+)', base, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r'^(IM-\d+)', base, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r'^(\d{6,})', base)
    if m:
        return f"patient_{m.group(1)}"
    return base

def organize_raw_3classes(source_archive, dest_raw_dir):
    """
    Quét toàn bộ thư mục archive (train, val, test) và gom thành 3 thư mục:
    raw_dataset/normal
    raw_dataset/bacteria
    raw_dataset/virus
    """
    print("=" * 65)
    print("  CHUẨN BỊ VÀ PHÂN LOẠI DỮ LIỆU 3 LỚP (NORMAL, BACTERIA, VIRUS)")
    print("=" * 65)

    os.makedirs(os.path.join(dest_raw_dir, 'normal'), exist_ok=True)
    os.makedirs(os.path.join(dest_raw_dir, 'bacteria'), exist_ok=True)
    os.makedirs(os.path.join(dest_raw_dir, 'virus'), exist_ok=True)

    counts = {'normal': 0, 'bacteria': 0, 'virus': 0}

    for root, dirs, files in os.walk(source_archive):
        for fn in files:
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            src_path = os.path.join(root, fn)
            parent = os.path.basename(root).upper()
            fn_lower = fn.lower()

            if 'bacteria' in fn_lower:
                dest = os.path.join(dest_raw_dir, 'bacteria', fn)
                if not os.path.exists(dest):
                    shutil.copy2(src_path, dest)
                counts['bacteria'] += 1
            elif 'virus' in fn_lower:
                dest = os.path.join(dest_raw_dir, 'virus', fn)
                if not os.path.exists(dest):
                    shutil.copy2(src_path, dest)
                counts['virus'] += 1
            elif 'NORMAL' in parent or 'normal' in fn_lower:
                dest = os.path.join(dest_raw_dir, 'normal', fn)
                if not os.path.exists(dest):
                    shutil.copy2(src_path, dest)
                counts['normal'] += 1

    # Thêm ảnh người lớn mẫu từ TEST/BINH_THUONG nếu có
    adult_normal_dir = 'TEST/BINH_THUONG'
    if os.path.exists(adult_normal_dir):
        for fn in os.listdir(adult_normal_dir):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                dest = os.path.join(dest_raw_dir, 'normal', f"adult_{fn}")
                if not os.path.exists(dest):
                    shutil.copy2(os.path.join(adult_normal_dir, fn), dest)
                    counts['normal'] += 1

    print(f"[✓] Đã gom tổng cộng:")
    print(f"    - normal   : {counts['normal']} ảnh")
    print(f"    - bacteria : {counts['bacteria']} ảnh")
    print(f"    - virus    : {counts['virus']} ảnh")
    print(f"    Tổng cộng  : {sum(counts.values())} ảnh")
    return counts

def patient_level_split(raw_dir, split_dir, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Phân chia train/val/test theo ID bệnh nhân để chống rò rỉ dữ liệu (Zero Leakage)
    """
    random.seed(seed)
    print("\n[*] Đang tiến hành phân chia tập Train / Val / Test theo Bệnh nhân...")
    classes = ['normal', 'bacteria', 'virus']
    
    summary = {}
    for cls in classes:
        cls_path = os.path.join(raw_dir, cls)
        if not os.path.exists(cls_path):
            continue

        patient_map = defaultdict(list)
        for fn in os.listdir(cls_path):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                pid = extract_patient_id(fn)
                patient_map[pid].append(os.path.join(cls_path, fn))

        pids = list(patient_map.keys())
        random.shuffle(pids)

        n_total = len(pids)
        n_test = max(1, int(n_total * test_ratio))
        n_val = max(1, int(n_total * val_ratio))
        n_train = n_total - n_test - n_val

        test_pids = set(pids[:n_test])
        val_pids = set(pids[n_test:n_test + n_val])
        train_pids = set(pids[n_test + n_val:])

        summary[cls] = {
            'total_patients': n_total,
            'train_patients': len(train_pids),
            'val_patients': len(val_pids),
            'test_patients': len(test_pids)
        }

        for split_name, split_set in [('train', train_pids), ('val', val_pids), ('test', test_pids)]:
            target_dir = os.path.join(split_dir, split_name, cls)
            os.makedirs(target_dir, exist_ok=True)
            for pid in split_set:
                for img_p in patient_map[pid]:
                    shutil.copy2(img_p, os.path.join(target_dir, os.path.basename(img_p)))

    print("[✓] Hoàn tất phân chia chuẩn Y tế (Patient-Level Group Split):")
    for cls, s in summary.items():
        print(f"    - {cls:8s}: {s['total_patients']} BN -> Train: {s['train_patients']} BN, Val: {s['val_patients']} BN, Test: {s['test_patients']} BN")
    print(f"[✓] Thư mục sẵn sàng để huấn luyện: {split_dir}")

if __name__ == '__main__':
    source = 'TEST/archive/chest_xray'
    raw_target = 'transfer_learning/raw_dataset_3class'
    split_target = 'transfer_learning/split_dataset_3class'

    if not os.path.exists(source):
        print(f"[!] Không tìm thấy: {source}")
        sys.exit(1)

    organize_raw_3classes(source, raw_target)
    patient_level_split(raw_target, split_target)
