# So sánh mô hình trên cùng tập test

| Mô hình | Số ảnh | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| edge-impulse-standalone.wasm | 876 | 47.60% | 22.59% | 33.85% |
| model.keras | 876 | 80.25% | 79.73% | 79.89% |
| model_float32.tflite | 876 | 80.25% | 79.73% | 79.89% |
| model_int8.tflite | 876 | 51.71% | 54.90% | 59.55% |

Các chỉ số là kết quả nội bộ trên dữ liệu đã chia theo nhóm ID suy ra từ tên tệp.
Nguồn huấn luyện của WASM cũ không được kiểm chứng: tập này chỉ chắc chắn được giữ riêng khỏi huấn luyện ứng viên mới.
Không dùng tập test để chọn checkpoint hoặc điều chỉnh ngưỡng. Không suy ra hiệu quả lâm sàng.
TFLite mới chưa tự động được tích hợp vào WASM cũ; cần kiểm thử thiết bị trước triển khai.
