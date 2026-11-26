# Kế hoạch cải thiện mô hình

1. Kiểm toán dữ liệu và tạo manifest mới không ghi đè tập cũ.
2. Kiểm thử logic chia nhóm và metric; sửa quy trình huấn luyện đầu vào đúng chuẩn.
3. Huấn luyện, chọn checkpoint bằng validation, xuất TFLite.
4. Đánh giá baseline và mô hình mới trên cùng test; lưu kết quả và hướng dẫn tái lập.

Phạm vi đã được người dùng xác định: huấn luyện và đánh giá dữ liệu. Thực hiện tuần tự, giữ thay đổi hiện có.

Cập nhật: TensorFlow bị Windows Application Control chặn DLL. Người dùng chọn chuẩn bị gói Google Colab GPU. Đích bàn giao hiện tại là notebook + ZIP dữ liệu/mã nguồn đã kiểm chứng và baseline đo thực; không tuyên bố đã huấn luyện mô hình mới.
