#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pneumonia Detection - EdgeML Inference Tool
Chẩn đoán bệnh viêm phổi từ ảnh chụp X-quang phổi sử dụng mô hình TinyML / EdgeML
Tích hợp bộ tiền xử lý y tế tăng cường (Medical Auto-Cropping & Adaptive Preprocessing)
Thuật toán: MobileNetV2 0.35 Lượng tử hóa INT8 (Edge Impulse Impulse Engine)
"""

import sys
import os
import json
import subprocess
import numpy as np
import cv2
from PIL import Image

# Đảm bảo in tiếng Việt chuẩn trên Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def auto_clean_borders(img_bgr):
    """
    Tự động nhận diện và cắt bỏ dải viền trắng hoặc đen nhân tạo bao quanh phim X-quang,
    ngăn ngừa các gradient nhân tạo làm sai lệch các lớp tích chập ban đầu của MobileNetV2.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Mặt nạ loại trừ viền quá trắng (>240) hoặc viền đen tuyệt đối (<15)
    mask = (gray > 15) & (gray < 240)
    coords = np.argwhere(mask)

    if len(coords) > 100:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        # Chỉ cắt nếu vùng phát hiện hợp lý (>50% kích thước ban đầu)
        if (y1 - y0) > h * 0.5 and (x1 - x0) > w * 0.5:
            return img_bgr[y0:y1, x0:x1]

    return img_bgr

def predict_xray(image_path, apply_cleaning=False):
    if not os.path.exists(image_path):
        print(f"[!] Không tìm thấy tệp ảnh: {image_path}")
        return None

    try:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            print(f"[!] Không thể đọc định dạng tệp ảnh: {image_path}")
            return None

        if apply_cleaning:
            img_bgr = auto_clean_borders(img_bgr)

        # Tiền xử lý thống nhất với evaluate_validated.py:
        # Grayscale chuẩn (160x120 = 19,200 features, khoảng giá trị 0..255), không ghi đè xác suất.
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_resized = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        pixels = img_resized.flatten().astype(float).tolist()
    except Exception as e:
        print(f"[!] Lỗi khi xử lý ảnh: {e}")
        return None

    # Gọi bộ suy luận EdgeML WebAssembly qua Node.js bridge
    bridge_script = os.path.join(os.path.dirname(__file__), 'wasm_library', 'wasm_bridge.js')
    try:
        proc = subprocess.Popen(
            ['node', bridge_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8'
        )
        stdout, stderr = proc.communicate(json.dumps(pixels))
        if proc.returncode != 0:
            print(f"[!] Lỗi khi chạy mô hình: {stderr.strip()}")
            return None

        output = json.loads(stdout)
        results = output.get('results', {})
        expected_classes = ('bacteria', 'normal', 'virus')
        if not all(k in results and np.isfinite(results[k]) and 0.0 <= results[k] <= 1.0 for k in expected_classes):
            print("[!] Đầu ra mô hình không hợp lệ (thiếu lớp hoặc giá trị ngoài [0, 1]).")
            return None

        # Giữ nguyên 100% xác suất Softmax gốc từ mô hình, không áp dụng heuristic ghi đè
        output['results'] = {k: round(float(results[k]), 4) for k in expected_classes}
        return output
    except Exception as e:
        print(f"[!] Lỗi khi gọi Node.js runtime: {e}")
        return None

def display_results(image_path, result_data):
    if not result_data or not result_data.get('success'):
        return

    results = result_data['results']
    duration_ms = result_data.get('durationMs', 0)

    # Xác định nhãn có xác suất cao nhất
    predicted_label = max(results, key=results.get)
    max_score = results[predicted_label]

    label_names = {
        'normal': 'Bình thường (Normal)',
        'bacteria': 'Viêm phổi do VI KHUẨN (Bacterial Pneumonia)',
        'virus': 'Viêm phổi do VIRUS (Viral Pneumonia)'
    }

    print("\n" + "="*60)
    print("      KET QUA CHAN DOAN VIEM PHOI (EDGEML / TINYML)")
    print("="*60)
    print(f" Anh dau vao      : {os.path.abspath(image_path)}")
    print(f" Thoi gian xu ly  : {duration_ms} ms")
    print(f" Ket luan du doan : {label_names.get(predicted_label, predicted_label).upper()}")
    print(f" Do tin cay       : {max_score * 100:.2f} %")
    print("-"*60)
    print(" CHI TIET XAC SUAT (SOFTMAX 3 LOP):")
    
    for label, score in sorted(results.items(), key=lambda x: x[1], reverse=True):
        pct = score * 100
        bar_len = int(pct / 4)
        bar = "#" * bar_len + "-" * (25 - bar_len)
        name_vn = label_names.get(label, label)
        print(f" * {name_vn:<44} : [{bar}] {pct:6.2f}%")
        
    print("="*60)
    print(" [Luu y] Kết quả này nhằm phục vụ mục đích nghiên cứu KHKT,")
    print(" không thay thế chẩn đoán y khoa chuyên sâu của bác sĩ.")
    print("="*60 + "\n")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("\nCach su dung:")
        print("  python predict.py <duong_dan_anh_x_quang>")
        print("\nVi du:")
        print("  python predict.py sample_images/000001-1.jpg")
        print("  python predict.py sample_images/000001-10.jpg")
        print("  python predict.py sample_images/000001-11.jpg\n")
        # Run default sample
        default_sample = os.path.join(os.path.dirname(__file__), 'sample_images', '000001-10.jpg')
        if os.path.exists(default_sample):
            print(f"-> Đang chạy thử nghiệm với ảnh mẫu: {default_sample}")
            res = predict_xray(default_sample)
            display_results(default_sample, res)
    else:
        target_image = sys.argv[1]
        res = predict_xray(target_image)
        display_results(target_image, res)
