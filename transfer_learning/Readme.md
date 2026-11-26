# Huấn Luyện Tăng Cường Mô Hình (Enhanced Transfer Learning & Medical Augmentation)

> **Quy trình mới (11/11/2026):** dùng [gói Colab đã kiểm toán](../delivery/colab/HUONG_DAN.md) và [trạng thái đo thực](../TRAINING_STATUS.md). Pipeline `validated_training.py` sử dụng manifest độc lập, chuẩn hóa MobileNetV2 đúng miền [-1,1], chọn checkpoint bằng validation và đánh giá test riêng. Các script/hướng dẫn bên dưới là phiên bản trước; không sử dụng các tuyên bố “100% không rò rỉ” hoặc “khắc phục domain shift” như kết quả đã được chứng minh.

Thư mục này chứa toàn bộ mã nguồn phục vụ việc huấn luyện nâng cấp mô hình phân loại viêm phổi TinyML / EdgeML, khắc phục hiện tượng lệch miền dữ liệu (Domain Shift) giữa trẻ em và người lớn.

---

## 📁 Danh sách tệp tin

1. **`medical_augmentation.py`**:
   - Module tăng cường dữ liệu ảnh y tế: Xoay góc nhỏ ($\pm 5^\circ$), thu phóng ($0.95 \to 1.05$), dịch chuyển tâm ($\pm 3\%$), biến thiên tương phản Gamma.
   - Thuật toán **Auto-Crop Bounding Box**: Tự động loại bỏ dải viền trắng/đen nhân tạo và watermark.
   - Thuật toán **CLAHE** (Contrast Limited Adaptive Histogram Equalization): Cân bằng độ sáng cục bộ làm nổi bật phế trường phổi.

2. **`train_enhanced_model.py`**:
   - Kịch bản huấn luyện Transfer Learning chuẩn Keras / TensorFlow.
   - Tích hợp lớp tăng cường y tế trực tiếp trong đồ thị tính toán (`Sequential`).
   - Mạng cơ sở: `MobileNetV2` ($\alpha = 0.35$, kích thước đầu vào $96 \times 96 \times 3$).
   - Sử dụng `GlobalAveragePooling2D()` + `Dense(32, relu)` + `Dropout(0.25)`.
   - Hàm mất mát: `CategoricalCrossentropy(label_smoothing=0.1)` giúp chống hiện tượng dự đoán tự tin thái quá (overconfidence) khi gặp ảnh khó.
   - Chiến lược 2 pha:
     - **Phase 1 (Warmup):** Đóng băng Base Model, chỉ huấn luyện classifier đầu ra (15 epochs, lr = $0.001$).
     - **Phase 2 (Fine-Tuning):** Mở khóa 50% các lớp sâu của MobileNetV2 (15 epochs, lr = $0.00005$).
   - Tự động xuất ra:
     - `model_enhanced.h5`
     - `trained_enhanced_int8.tflite` (Lượng tử hóa INT8 siêu nhẹ cho OpenMV Cam và Himax WE-1).

3. **`Enhanced_Pneumonia_EdgeML_Colab.ipynb`**:
   - Sổ tay Jupyter chạy trên Google Colab với GPU T4 miễn phí.
   - Tải về và mở trực tiếp trên Colab để huấn luyện mà không cần cấu hình máy tính cá nhân.

4. **`neuralnet.py`**:
   - Kịch bản gốc dành cho chế độ Expert Mode của Edge Impulse Studio (đã sửa lỗi `import math` và đường dẫn trọng số).

5. **`patient_aware_split.py`**:
   - Công cụ kiểm toán rò rỉ dữ liệu Y tế: Quét tìm ảnh trùng lặp tuyệt đối (MD5), ảnh biến thể gần trùng (dHash) và gom nhóm các phim chụp cùng nguồn bệnh nhân.
   - Thuật toán **Patient-Aware Stratified Group Split**: Phân chia tập dữ liệu theo cấp độ Bệnh nhân, đảm bảo toàn bộ ảnh chụp của 1 bệnh nhân chỉ nằm trong duy nhất 1 tập (Train, Val hoặc Test), ngăn ngừa 100% rò rỉ thông tin (Data Leakage).

---

## 🚀 Cách chạy huấn luyện & Kiểm toán dữ liệu

### Bước 1: Kiểm toán và chia tập dữ liệu theo Bệnh nhân (Ngăn rò rỉ dữ liệu)
```bash
# Quét kiểm tra ảnh trùng và gom cụm bệnh nhân:
python patient_aware_split.py ./raw_dataset

# Phân chia dữ liệu chuẩn bệnh nhân ra thư mục split_dataset:
python -c "from patient_aware_split import patient_aware_train_val_test_split; patient_aware_train_val_test_split('./raw_dataset', './split_dataset')"
```

### Bước 2: Chạy huấn luyện (Hỗ trợ nạp trực tiếp train/ và val/ đã chia)
```bash
python train_enhanced_model.py --data_dir ./split_dataset --epochs_warmup 15 --epochs_finetune 15 --alpha 0.35
```

### Cách 2: Tăng cường tập ảnh trước khi huấn luyện
```bash
python -c "from medical_augmentation import MedicalAugmentor; m = MedicalAugmentor(); m.generate_augmented_dataset('raw_data', 'augmented_dataset', multiplier=3)"
```

### Cách 3: Chạy trên Google Colab (Khuyên dùng)
- Mở [Google Colab](https://colab.research.google.com/).
- Tải tệp `Enhanced_Pneumonia_EdgeML_Colab.ipynb` lên.
- Chọn Runtime $\to$ Change runtime type $\to$ **T4 GPU**.
- Chạy toàn bộ các ô để nhận tệp `trained_enhanced_int8.tflite`.
