# Gói huấn luyện MobileNetV2 trên Google Colab

## Chạy
1. Tải `pneumonia_colab_bundle.zip` lên thư mục gốc **My Drive** của tài khoản Google Drive.
2. Vào https://colab.research.google.com/ → **File → Upload notebook**, chọn `Validated_Pneumonia_Training.ipynb`.
3. Chọn **Runtime → Change runtime type → GPU**. GPU được cấp tùy tài nguyên tài khoản; không bắt buộc mua dịch vụ.
4. Chạy lần lượt các ô. Ô đầu kết nối Google Drive; sửa biến `ARCHIVE` nếu bạn lưu ZIP ở vị trí khác.
5. Notebook kiểm tra dữ liệu và chạy thử huấn luyện/xuất mô hình trên một phần nhỏ train/validation trước khi chạy đầy đủ.
6. Kết quả được lưu trong `MyDrive/PneumoniaRuns/<thời_gian_chạy>/`; bản ZIP kết quả nằm cạnh thư mục đó.

Không cần tải kho GitHub, không cần chuẩn bị lại dữ liệu hoặc sửa đường dẫn Windows. ZIP chứa ảnh gốc, manifest, mã huấn luyện, unit test và kết quả baseline đo sẵn. Notebook dùng TensorFlow có sẵn trong runtime Colab, ghi phiên bản môi trường vào kết quả. Nếu bước thử nhanh thất bại, giữ log lỗi; phần TensorFlow chưa được chạy thành công trên máy Windows vì Application Control chặn DLL.

## Kết quả nhận được
- `model.keras`, `model_float32.tflite`, `model_int8.tflite`.
- `labels.txt`: thứ tự **bacteria, normal, virus**.
- `metadata.json`: chuẩn tiền xử lý, SHA256, seed, checkpoint được chọn và lịch sử huấn luyện.
- `*_test.json`: dự đoán từng ảnh, confusion matrix và metric của từng định dạng mô hình.
- `COMPARISON.md`: so sánh WASM baseline, Keras, TFLite float và TFLite INT8 trên cùng 876 ảnh.
- Checkpoint warmup/fine-tuning, log và phiên bản thư viện để truy vết.

## Dữ liệu và cách đánh giá
| Tập | Bacteria | Normal | Virus | Tổng |
|---|---:|---:|---:|---:|
| Train | 1.930 | 1.105 | 1.039 | 4.074 |
| Validation | 416 | 237 | 222 | 875 |
| Test | 414 | 238 | 224 | 876 |

Đã loại 5.856 tệp metadata/không hỗ trợ và 32 bản sao pixel. Không có ID suy ra từ tên tệp hoặc hash pixel giao nhau giữa các tập. Các ảnh cùng ID được gom trên toàn bộ lớp, không chia từng lớp độc lập. ID tên tệp chỉ là proxy; chưa xác minh danh tính từ hồ sơ bệnh nhân và chưa chứng minh không có ảnh gần trùng. Dữ liệu nguồn đã được gộp trước phiên làm việc này; bộ chia mới không giữ nguyên split công bố ban đầu. Một ảnh người lớn được đưa vào nguồn từ trước không đủ chứng minh khả năng khái quát sang người lớn.

Mô hình mới dùng MobileNetV2 alpha 0,35, RGB 96×96, chuẩn hóa [-1,1] trong mô hình, trọng số lớp từ train, tăng cường nhẹ khi fine-tuning, giữ BatchNormalization đóng băng, chọn checkpoint bằng validation loss. Tập calibration INT8 lấy từ train. Test không tham gia chọn mô hình.

Baseline WASM: **accuracy 47,60%; macro F1 22,59%**. Dùng grayscale 160×120 và đầu ra gốc, không sửa điểm số theo độ sáng. Nguồn huấn luyện của WASM cũ không xác minh được; test chỉ được đảm bảo tách khỏi huấn luyện ứng viên mới. Không đối chiếu trực tiếp độ trễ hai runtime vì cách đo khác nhau.

## Trạng thái
Đã kiểm toán dữ liệu, chạy baseline trên 876 ảnh và vượt qua 8 unit test cục bộ. Notebook đã kiểm tra cú pháp từng ô và gói ZIP được kiểm tra toàn vẹn. **Chưa huấn luyện mô hình mới trên Colab, chưa có bằng chứng cải thiện độ chính xác và chưa kiểm chứng xuất TFLite trên GPU runtime.** Notebook có bước thử nhanh để phát hiện lỗi môi trường trước lượt đầy đủ.

Mô hình TFLite mới không tự thay thế mô hình trong `edge-impulse-standalone.wasm`. Giao diện cũ và các quy tắc điều chỉnh điểm số của nó chưa thay đổi trong phạm vi này. Không ghi đè các mô hình cũ trước khi đánh giá và kiểm thử thiết bị.

## Tài liệu chính thức
- GPU Colab: https://research.google.com/colaboratory/faq.html
- MobileNetV2 và chuẩn hóa đầu vào: https://keras.io/api/applications/mobilenet/mobilenet_preprocessing/
- TFLite conversion: https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter
