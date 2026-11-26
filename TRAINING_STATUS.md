# Trạng thái mô hình & Hệ thống — 12/11/2026

Dự án đã hoàn thành huấn luyện mô hình trên GPU Google Colab, đánh giá toàn diện trên tập kiểm chuẩn độc lập 876 ảnh và tích hợp thành công lên hệ thống Website Client-side WebAssembly (**PulmoLab EdgeML v2.0**).

---

## 1. Kết quả kiểm định trên tập Test 876 ảnh

| Mô hình | Kích thước ảnh | Accuracy | Macro F1 | Balanced Accuracy | Trạng thái tích hợp |
|:---|:---:|:---:|:---:|:---:|:---|
| **Edge Impulse WASM (Baseline cũ)** | 160 × 120 (Grayscale) | 47.60% | 22.59% | 33.85% | Có sẵn trên Web (Mô hình đối chứng) |
| **MobileNetV2 INT8 Quantized** | 96 × 96 (RGB) | 51.71% | 54.90% | 59.55% | Tích hợp trong TFLite Web & Vi điều khiển |
| **MobileNetV2 Float32 (Đề xuất) ⭐** | 96 × 96 (RGB) | **80.25%** | **79.73%** | **79.89%** | **Mô hình chính thức trên Website** |
| **MobileNetV2 Keras (Bản gốc)** | 96 × 96 (RGB) | 80.25% | 79.73% | 79.89% | Checkpoint lưu trữ nghiên cứu |

### Ma trận nhầm lẫn của MobileNetV2 Float32 (876 ảnh Test)
- **Vi khuẩn (Bacteria)**: 334 đúng / 414 mẫu (Precision: 82.06%, Recall: 80.68%, F1: 81.36%)
- **Bình thường (Normal)**: 219 đúng / 238 mẫu (Precision: 90.87%, Recall: 92.02%, F1: 91.44%)
- **Virus (Viral)**: 150 đúng / 224 mẫu (Precision: 65.79%, Recall: 66.96%, F1: 66.37%)

---

## 2. Hệ thống Website PulmoLab EdgeML v2.0

Website hoạt động theo mô hình **Client-side WebAssembly AI**:
- **Thư mục web phân phối**: [sites/pulmolab-web/dist](file:///g:/SMLab_KHKT/DE_TAI/BENH_PHOI/sites/pulmolab-web/dist)
- **Tập lệnh khởi chạy cục bộ**: `python run_pulmolab_web.py` (cổng 8091)
- **Cấu hình Vercel**: [sites/pulmolab-web/vercel.json](file:///g:/SMLab_KHKT/DE_TAI/BENH_PHOI/sites/pulmolab-web/vercel.json)
- **Tài liệu hướng dẫn triển khai**: [HUONG_DAN_DEPLOY_WEBSITE.md](file:///g:/SMLab_KHKT/DE_TAI/BENH_PHOI/sites/pulmolab-web/HUONG_DAN_DEPLOY_WEBSITE.md)

### Các tính năng đã hoàn thiện:
1. **Bộ chọn mô hình linh hoạt (Model Selector)**: Cho phép chuyển đổi và so sánh trực tiếp giữa mô hình cải tiến **MobileNetV2 80.25%** và **WASM Baseline 47.60%** trên cùng một ảnh X-quang.
2. **Suy luận thời gian thực không độ trễ mạng**: Thời gian suy luận từ 15 – 30 ms.
3. **Bảo mật dữ liệu y tế (Privacy-First)**: Ảnh không bao giờ truyền qua máy chủ; toàn bộ tensor được tính toán ngay trong RAM trình duyệt.
4. **Hỗ trợ chạy hoàn toàn Offline**: Đã lưu sẵn các gói thư viện TensorFlow.js và TFLite WebAssembly trong thư mục `vendor/`.
5. **Giao diện báo cáo khoa học chuẩn mực**: Tab Đánh giá mô hình hiển thị đầy đủ ma trận nhầm lẫn, bảng so sánh và giải trình phương pháp luận chống rò rỉ dữ liệu.
