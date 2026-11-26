# Running the inference on an OpenMV Cam H7 Plus Dev Board

Thư mục này chứa mã nguồn và các tệp mô hình TensorFlow Lite để chạy suy luận trực tiếp trên kit camera thông minh **OpenMV Cam H7 Plus** (sử dụng MicroPython và vi điều khiển STM32H7).

---

## 📁 Danh sách tệp mô hình

1. **`trained_enhanced_int8.tflite` (618 KB) - [MỚI / KHUYÊN DÙNG]**:
   - Mô hình huấn luyện tăng cường (Enhanced Transfer Learning) với **MobileNetV2 0.35**.
   - Áp dụng kỹ thuật tiền xử lý tăng cường y tế (Medical Data Augmentation) và **Label Smoothing (0.1)**.
   - Lượng tử hóa số nguyên toàn phần (Full Integer INT8), tối ưu hóa dung lượng bộ nhớ SRAM và Flash trên OpenMV.
2. **`trained.tflite` (733 KB)**:
   - Mô hình ban đầu của tác giả dự án.
3. **`labels.txt`**:
   - 3 nhãn phân loại: `bacteria`, `normal`, `virus`.
4. **`ei_image_classification.py`**:
   - Kịch bản MicroPython chạy trên OpenMV IDE, tự động ưu tiên nạp mô hình tăng cường mới `trained_enhanced_int8.tflite` (nếu có trong ổ đĩa).

---

## 🚀 Hướng dẫn nạp vào OpenMV Cam H7 Plus

1. Cắm cáp Micro-USB nối kit **OpenMV Cam H7 Plus** với máy tính (bo mạch sẽ xuất hiện như một ổ đĩa USB `OpenMV Cam`).
2. Sao chép tệp **`trained_enhanced_int8.tflite`** (hoặc `trained.tflite`) và **`labels.txt`** vào thư mục gốc của ổ đĩa `OpenMV Cam`.
3. Mở phần mềm **OpenMV IDE**, mở tệp `ei_image_classification.py`.
4. Nhấn nút **Play (Tam giác xanh)** ở góc dưới bên trái để chạy mô hình và xem hình ảnh chụp kèm chẩn đoán theo thời gian thực.
