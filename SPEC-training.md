# Huấn luyện và đánh giá mô hình

Phạm vi theo lựa chọn người dùng: cải thiện mô hình bằng huấn luyện và đánh giá dữ liệu.

## Tiêu chí hoàn thành
- Loại tệp AppleDouble và ảnh hỏng; gom nhóm ID bệnh nhân trên toàn bộ các lớp, đồng thời gom ảnh trùng nội dung trước khi chia.
- Manifest train/val/test có seed, SHA256 và kiểm tra không giao nhau theo nhóm/ảnh. ID suy ra từ tên tệp chỉ là proxy, không chứng minh danh tính bệnh nhân thực tế.
- MobileNetV2 sử dụng đầu vào [-1, 1], trọng số lớp từ train, chọn checkpoint bằng validation; test không dùng để chọn mô hình.
- Đánh giá baseline và mô hình mới trên cùng manifest test, xuất confusion matrix, precision/recall/F1 và dự đoán từng ảnh.
- Xuất Keras, TFLite và metadata thứ tự nhãn/tiền xử lý; chỉ công bố cải thiện nếu số đo thực tế hỗ trợ.

## Thiết kế
Pipeline mới độc lập trong transfer_learning, giữ nguyên dữ liệu và artifact cũ. Môi trường .venv cục bộ Python 3.10/TensorFlow 2.15.1. Không thay mô hình WASM tự động: TFLite và WASM là hai artifact khác nhau.

## Kiểm chứng
Unit test bằng unittest cho lọc dữ liệu, chia nhóm, ảnh trùng, metric; chạy huấn luyện thực và suy luận TFLite trên tập test. Không yêu cầu đạt một tỷ lệ chính xác định trước.

## Giới hạn
Không khẳng định hiệu quả lâm sàng, không suy diễn nguyên nhân lỗi từ một ảnh, không dùng heuristic để sửa xác suất. Không thêm tài khoản hoặc thay giao diện trong phạm vi này.
