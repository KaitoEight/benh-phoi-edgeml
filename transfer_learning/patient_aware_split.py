#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patient-Aware Stratified Dataset Splitting & Leakage Audit Tool
Công cụ Kiểm toán rò rỉ dữ liệu Y tế & Phân chia tập dữ liệu chuẩn Bệnh nhân (Patient-Level Split)

Mục tiêu cốt lõi:
1. Phát hiện ảnh trùng lặp tuyệt đối (Exact Duplicates qua MD5/SHA256).
2. Phát hiện ảnh biến thể gần giống (Near Duplicates qua Perceptual dHash/pHash).
3. Gom cụm các ca chụp cùng nguồn/cùng bệnh nhân (Patient/Source Clustering).
4. Phân chia Train / Validation / Test theo Bệnh nhân (Patient-Aware Group Split), 
   đảm bảo 100% không rò rỉ dữ liệu cùng nguồn (Zero Patient Leakage).
"""

import os
import sys
import re
import hashlib
import json
from collections import defaultdict
import numpy as np
import cv2

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def extract_patient_id(filename):
    """
    Trích xuất định danh bệnh nhân (Patient ID) từ quy ước đặt tên file X-quang:
    - Quy ước Kaggle Kermany: 'person100_bacteria_181.jpeg' -> 'person100'
    - Quy ước Kermany Normal: 'NORMAL2-IM-0315-0001.jpeg' -> 'NORMAL2-IM-0315'
    - Quy ước NIH ChestX-ray: '000001-1.jpg' -> 'patient_000001'
    - Quy ước ca mẫu dự án: 'sample_xr01_normal.jpg' -> 'sample_xr01'
    """
    base = os.path.splitext(filename)[0]
    
    # 1. Pattern: personXXX_...
    m = re.match(r'^(person\d+)', base, re.IGNORECASE)
    if m:
        return m.group(1).lower()

    # 2. Pattern: NORMAL2-IM-XXXX-... hoặc IM-XXXX-...
    m = re.match(r'^(NORMAL\d*-IM-\d+)', base, re.IGNORECASE)
    if m:
        return m.group(1).upper()
        
    m = re.match(r'^(IM-\d+)', base, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 3. Pattern: 000001-XX...
    m = re.match(r'^(\d{6,})', base)
    if m:
        return f"patient_{m.group(1)}"

    # 4. Pattern: sample_xrXX...
    m = re.match(r'^(sample_xr\d+)', base, re.IGNORECASE)
    if m:
        return m.group(1).lower()

    # Mặc định: Coi như ảnh độc lập (sử dụng stem name)
    return base

def compute_md5(filepath):
    """Tính hash MD5 kiểm tra trùng lặp bit nhị phân chính xác 100%."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def compute_dhash(img_bgr, hash_size=8):
    """Tính Difference Hash (dHash) để phát hiện ảnh tương đồng thị giác / nén khác mức."""
    if img_bgr is None:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()

class DatasetAuditor:
    def __init__(self, target_dir):
        self.target_dir = target_dir
        self.files = []
        self._scan_images()

    def _scan_images(self):
        valid_exts = {'.jpg', '.jpeg', '.png'}
        for root, _, filenames in os.walk(self.target_dir):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in valid_exts:
                    self.files.append(os.path.join(root, fn))

    def audit(self, dhash_threshold=4):
        """
        Kiểm toán toàn diện:
        1. Ảnh trùng lặp nhị phân tuyệt đối
        2. Ảnh biến thể thị giác (Near Duplicates)
        3. Cụm ảnh chung bệnh nhân (Multi-scan clusters)
        """
        print("=" * 70)
        print("       BÁO CÁO KIỂM TOÁN TẬP DỮ LIỆU X-QUANG (DATASET AUDIT)")
        print("=" * 70)
        print(f" * Thư mục khảo sát : {self.target_dir}")
        print(f" * Tổng số ảnh quét : {len(self.files)}")
        print("-" * 70)

        # 1. Exact Duplicate Audit (MD5)
        md5_clusters = defaultdict(list)
        dhashes = {}
        patient_clusters = defaultdict(list)

        for p in self.files:
            fn = os.path.basename(p)
            # MD5
            h = compute_md5(p)
            md5_clusters[h].append(p)
            
            # Patient ID
            pid = extract_patient_id(fn)
            patient_clusters[pid].append(p)

            # dHash
            img = cv2.imread(p)
            dh = compute_dhash(img)
            if dh is not None:
                dhashes[p] = dh

        exact_dupes = {h: paths for h, paths in md5_clusters.items() if len(paths) > 1}
        print(f"[1] ẢNH TRÙNG LẶP TUYỆT ĐỐI (Exact MD5 Duplicates): {len(exact_dupes)} nhóm")
        for idx, (h, paths) in enumerate(exact_dupes.items(), 1):
            print(f"   Nhóm {idx} (MD5: {h[:8]}...):")
            for p in paths:
                print(f"     -> {os.path.relpath(p, self.target_dir)}")

        # 2. Near Duplicate Audit (dHash distance <= threshold)
        near_dupes = []
        checked = set()
        paths_list = list(dhashes.keys())
        for i in range(len(paths_list)):
            for j in range(i + 1, len(paths_list)):
                p1, p2 = paths_list[i], paths_list[j]
                # Bỏ qua nếu đã là exact dupe
                if compute_md5(p1) == compute_md5(p2):
                    continue
                dist = np.count_nonzero(dhashes[p1] != dhashes[p2])
                if dist <= dhash_threshold:
                    near_dupes.append((p1, p2, dist))

        print(f"\n[2] BIẾN THỂ GẦN TRÙNG (Near Duplicates - Khoảng cách dHash <= {dhash_threshold}): {len(near_dupes)} cặp")
        for p1, p2, dist in near_dupes:
            print(f"   Khoảng cách {dist}:")
            print(f"     A: {os.path.relpath(p1, self.target_dir)}")
            print(f"     B: {os.path.relpath(p2, self.target_dir)}")

        # 3. Patient Source Clustering
        multi_scans = {pid: paths for pid, paths in patient_clusters.items() if len(paths) > 1}
        print(f"\n[3] BIẾN THỂ CÙNG NGUỒN / CÙNG BỆNH NHÂN (Multi-scan Patient Clusters): {len(multi_scans)} bệnh nhân")
        for pid, paths in multi_scans.items():
            print(f"   Bệnh nhân '{pid}' ({len(paths)} phim chụp):")
            for p in paths:
                print(f"     -> {os.path.basename(p)}")

        print("=" * 70)
        return {
            'total_files': len(self.files),
            'exact_duplicates': exact_dupes,
            'near_duplicates': near_dupes,
            'patient_clusters': multi_scans
        }

def patient_aware_train_val_test_split(dataset_dir, output_dir, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Phân chia dữ liệu theo Bệnh nhân (Patient-Level Group Split):
    - Đảm bảo toàn bộ ảnh của cùng 1 bệnh nhân CHỈ thuộc về duy nhất Train, Val hoặc Test.
    - Tuyệt đối ngăn chặn hiện tượng rò rỉ dữ liệu (Data Leakage) giữa các tập.
    """
    import shutil
    import random

    random.seed(seed)
    np.random.seed(seed)

    print(f"\n[*] Bắt đầu phân chia tập dữ liệu chuẩn Bệnh nhân (Patient-Aware Split)...")
    print(f"    Tỷ lệ phân bổ: Train={1.0 - val_ratio - test_ratio:.2f} | Val={val_ratio:.2f} | Test={test_ratio:.2f}")

    classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        # Gom nhóm theo Patient ID
        patient_images = defaultdict(list)
        for fn in os.listdir(cls_dir):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                pid = extract_patient_id(fn)
                patient_images[pid].append(os.path.join(cls_dir, fn))

        pids = list(patient_images.keys())
        random.shuffle(pids)

        n_total = len(pids)
        n_test = int(n_total * test_ratio)
        n_val = int(n_total * val_ratio)
        n_train = n_total - n_test - n_val

        test_pids = set(pids[:n_test])
        val_pids = set(pids[n_test:n_test + n_val])
        train_pids = set(pids[n_test + n_val:])

        print(f" -> Lớp '{cls}': {n_total} bệnh nhân | Train: {len(train_pids)} BN | Val: {len(val_pids)} BN | Test: {len(test_pids)} BN")

        for split_name, split_set in [('train', train_pids), ('val', val_pids), ('test', test_pids)]:
            target_cls_dir = os.path.join(output_dir, split_name, cls)
            os.makedirs(target_cls_dir, exist_ok=True)
            for pid in split_set:
                for img_path in patient_images[pid]:
                    dest = os.path.join(target_cls_dir, os.path.basename(img_path))
                    shutil.copy2(img_path, dest)

    print(f"[✓] Đã tạo thành công cấu trúc tập dữ liệu không rò rỉ tại: {output_dir}")

if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else '.'
    auditor = DatasetAuditor(target)
    auditor.audit()
