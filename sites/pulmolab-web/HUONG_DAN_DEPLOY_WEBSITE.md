# Hướng Dẫn Triển Khai Hệ Thống Website PulmoLab EdgeML

Hệ thống web **PulmoLab EdgeML v2.0** được thiết kế theo kiến trúc **Client-side WebAssembly AI** (toàn bộ quá trình tiền xử lý ảnh và suy luận mô hình Deep Learning diễn ra 100% ngay trên trình duyệt web của người dùng).

---

## 🌟 Điểm nổi bật của kiến trúc
- **Tốc độ cực nhanh**: Độ trễ suy luận chỉ từ **15 – 30 ms** nhờ tăng tốc WebAssembly.
- **Bảo mật dữ liệu y tế tuyệt đối (Privacy-by-Design)**: Ảnh X-quang không bao giờ rời khỏi thiết bị người dùng.
- **Hoạt động Offline 100%**: Đã tích hợp sẵn bộ thư viện TensorFlow.js & TFLite trong thư mục `vendor/`, không phụ thuộc mạng Internet khi chạy.
- **Chi phí Hosting = 0 đồng**: Không cần máy chủ backend (không cần GPU Server đắt tiền), có thể lưu trữ trên các nền tảng web tĩnh miễn phí.

---

## 🚀 1. Chạy trên máy cục bộ & Trình chiếu thi KHKT

### Cách 1: Chạy bằng file script tiện ích
Tại thư mục gốc của dự án `g:\SMLab_KHKT\DE_TAI\BENH_PHOI`:
```powershell
python run_pulmolab_web.py
```
Trình duyệt sẽ tự động mở trang web tại địa chỉ: **`http://localhost:8091`**

### Cách 2: Chia sẻ qua mạng Wi-Fi nội bộ (LAN) cho điện thoại / máy tính bảng
Nếu bạn đang trong phòng thi KHKT hoặc muốn ban giám khảo quét mã QR trải nghiệm trực tiếp trên điện thoại:
1. Xem địa chỉ IP máy tính của bạn (mở PowerShell gõ `ipconfig`, tìm dòng `IPv4 Address`, ví dụ: `192.168.1.15`).
2. Mở trình duyệt trên điện thoại và truy cập: `http://192.168.1.15:8091`.
3. Tạo mã QR chứa đường dẫn trên để dán lên poster báo cáo đề tài.

---

## 🌐 2. Triển khai Online miễn phí lên Vercel (Đề xuất hàng đầu)

Vercel là nền tảng máy chủ biên toàn cầu, cấp tên miền HTTPS miễn phí (ví dụ: `https://pulmolab.vercel.app`), tải trang cực nhanh và tự động có chứng chỉ bảo mật SSL.

### Bước thực hiện qua Vercel CLI:
1. Cài đặt Vercel CLI (nếu chưa có):
   ```powershell
   npm install -g vercel
   ```
2. Di chuyển vào thư mục web và chạy deploy:
   ```powershell
   cd sites/pulmolab-web
   vercel
   ```
3. Đăng nhập tài khoản Vercel (miễn phí), chọn xác nhận các thiết lập mặc định (đã có sẵn file `vercel.json`).
4. Khi cần đẩy bản chính thức (Production):
   ```powershell
   vercel --prod
   ```

---

## 🐙 3. Triển khai lên GitHub Pages

Nếu bạn lưu mã nguồn trên GitHub:
1. Đẩy mã nguồn lên repository GitHub của bạn.
2. Vào mục **Settings** của repository trên GitHub.
3. Chọn tab **Pages** ở thanh bên trái.
4. Tại phần **Build and deployment**, chọn:
   - Source: `Deploy from a branch`
   - Branch: `main` (hoặc `master`), thư mục: `/docs` hoặc sử dụng GitHub Actions workflow deploy thư mục `sites/pulmolab-web/dist`.
5. Sau 1-2 phút, trang web sẽ hoạt động tại địa chỉ: `https://<ten-user>.github.io/<ten-repo>/`.

---

## 📦 4. Đóng gói chạy Offline từ USB (Dự phòng phòng thi không có Internet)

Toàn bộ các tệp cần thiết nằm trọn gói trong thư mục:
`g:\SMLab_KHKT\DE_TAI\BENH_PHOI\sites\pulmolab-web\dist\`

Thư mục này đã bao gồm:
- `index.html`, `styles.css`, `app.js`
- `model_float32.tflite` (Mô hình 80.25% Accuracy)
- `model_int8.tflite` (Mô hình lượng tử hóa)
- `edge-impulse-standalone.wasm` (Mô hình đối chứng baseline)
- `vendor/` (Thư viện TensorFlow.js và TFLite WebAssembly chạy ngoại tuyến)
- `samples/` (Các ảnh mẫu thử nghiệm)

Chỉ cần copy thư mục `dist` vào USB, cắm vào bất kỳ máy tính nào có Python hoặc Visual Studio Code (Live Server) là có thể mở và phân tích bình thường mà không cần kết nối mạng.
