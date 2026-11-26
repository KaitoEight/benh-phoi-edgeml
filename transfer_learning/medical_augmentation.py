#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Medical Data Augmentation & Preprocessing Pipeline
Chuyên dụng cho ảnh X-quang lồng ngực (Chest X-Ray) trong hệ thống EdgeML / TinyML
"""

import os
import sys
import cv2
import numpy as np
import random
from PIL import Image

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

class MedicalAugmentor:
    """
    Bộ công cụ tiền xử lý & tăng cường dữ liệu y tế chuẩn mực:
    - Loại bỏ viền ngoài & watermark
    - Cân bằng độ tương phản thích nghi (CLAHE)
    - Tăng cường biến đổi hình học giải phẫu an toàn (Rotation, Zoom, Shift)
    """

    def __init__(self, target_size=(96, 96), clip_limit=2.0, grid_size=(8, 8)):
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)

    def auto_crop_borders(self, img_bgr):
        """
        Tự động phát hiện và cắt bỏ dải viền trắng/đen nhân tạo bao quanh phim X-quang.
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Ngưỡng loại bỏ dải trắng tinh (>240) hoặc đen rìa (<15)
        mask = (gray > 15) & (gray < 240)
        coords = np.argwhere(mask)

        if len(coords) > 100:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0) + 1
            # Đảm bảo không cắt quá lẹm (> 80% diện tích gốc)
            if (y1 - y0) > h * 0.5 and (x1 - x0) > w * 0.5:
                return img_bgr[y0:y1, x0:x1]

        return img_bgr

    def apply_clahe(self, img_bgr):
        """
        Áp dụng thuật toán cân bằng biểu đồ sáng thích nghi cục bộ (CLAHE)
        giúp làm rõ các vân phế quản và các đám mờ thâm nhiễm nhu mô phổi.
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = self.clahe.apply(gray)
        # Giữ nguyên cấu trúc 3 kênh RGB cho MobileNetV2
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def preprocess(self, img_bgr, enable_crop=True, enable_clahe=True):
        """
        Pipeline tiền xử lý chuẩn hóa trước khi đưa vào mạng nơ-ron hoặc tăng cường.
        """
        res = img_bgr.copy()
        if enable_crop:
            res = self.auto_crop_borders(res)
        if enable_clahe:
            res = self.apply_clahe(res)
        res = cv2.resize(res, self.target_size, interpolation=cv2.INTER_AREA)
        return res

    def augment_sample(self, img_bgr):
        """
        Sinh ra 1 biến thể ảnh mới tuân thủ nghiêm ngặt tính giải phẫu học X-quang:
        - Xoay nhẹ [-5 độ, +5 độ]
        - Thu phóng [0.95, 1.05]
        - Dịch chuyển nhẹ [-3%, +3%]
        - Biến thiên gamma sáng tối nhẹ
        """
        h, w = img_bgr.shape[:2]

        # 1. Xoay góc nhỏ (Rotation)
        angle = random.uniform(-5.0, 5.0)

        # 2. Thu phóng (Zoom)
        scale = random.uniform(0.95, 1.05)

        # 3. Dịch chuyển tâm (Translation)
        tx = random.uniform(-0.03, 0.03) * w
        ty = random.uniform(-0.03, 0.03) * h

        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty

        aug = cv2.warpAffine(
            img_bgr, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )

        # 4. Biến thiên độ phơi sáng gamma nhẹ (Gamma Correction)
        gamma = random.uniform(0.85, 1.15)
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        aug = cv2.LUT(aug, table)

        return aug

    def generate_augmented_dataset(self, input_dir, output_dir, multiplier=3):
        """
        Đọc thư mục dữ liệu phân lớp:
        input_dir/
          normal/
          bacteria/
          virus/
        Tự động tăng cường gấp `multiplier` lần và lưu vào output_dir.
        """
        classes = ['normal', 'bacteria', 'virus']
        total_generated = 0

        for cls in classes:
            src_cls_dir = os.path.join(input_dir, cls)
            dst_cls_dir = os.path.join(output_dir, cls)
            os.makedirs(dst_cls_dir, exist_ok=True)

            if not os.path.exists(src_cls_dir):
                continue

            files = [f for f in os.listdir(src_cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"[*] Đang tăng cường lớp '{cls}': {len(files)} ảnh gốc...")

            for idx, fname in enumerate(files):
                img_path = os.path.join(src_cls_dir, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                # Lưu ảnh gốc đã tiền xử lý
                base_img = self.preprocess(img)
                cv2.imwrite(os.path.join(dst_cls_dir, f"base_{fname}"), base_img)
                total_generated += 1

                # Sinh các biến thể augmented
                for m in range(multiplier - 1):
                    aug_img = self.augment_sample(base_img)
                    out_name = f"aug_{m+1}_{fname}"
                    cv2.imwrite(os.path.join(dst_cls_dir, out_name), aug_img)
                    total_generated += 1

        print(f"[✓] Đã tạo thành công {total_generated} ảnh tăng cường tại: {output_dir}")
        return total_generated


if __name__ == '__main__':
    # Kiểm thử nhanh trên ảnh test hiện có
    augmentor = MedicalAugmentor(target_size=(96, 96))
    test_sample = "G:/SMLab_KHKT/DE_TAI/BENH_PHOI/TEST/BINH_THUONG/724c3f94-x-quang-phoi-binh-thuong-3.jpg"

    if os.path.exists(test_sample):
        print("[*] Đang kiểm thử bộ tăng cường trên ảnh:", test_sample)
        raw = cv2.imread(test_sample)
        preprocessed = augmentor.preprocess(raw)
        augmented = augmentor.augment_sample(preprocessed)

        out_demo_dir = "G:/SMLab_KHKT/DE_TAI/BENH_PHOI/transfer_learning/demo_augmented"
        os.makedirs(out_demo_dir, exist_ok=True)

        cv2.imwrite(os.path.join(out_demo_dir, "demo_preprocessed_96x96.jpg"), preprocessed)
        cv2.imwrite(os.path.join(out_demo_dir, "demo_augmented_sample.jpg"), augmented)
        print(f"[✓] Đã xuất ảnh kiểm thử vào: {out_demo_dir}")
