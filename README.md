# SmartLearn8 – Nhận diện đồ vật bằng MobileNetV2 và Dense

**Võ Khôi Nguyên · B2305594**  
Niên luận cơ sở ngành · Thực nghiệm 3 · Đại học Cần Thơ

SmartLearn Studio phân loại một vật từ webcam hoặc tệp ảnh. Người dùng có thể giữ một khung hình để so sánh các phiên bản, lưu mẫu đã gán nhãn và xem ma trận nhầm lẫn.

Tám lớp gồm chuột máy tính, bút, điện thoại, chai, bàn phím, sách, tách cà phê và kính râm. Khi điểm phù hợp dưới ngưỡng, hệ thống hiển thị **Vật lạ hoặc chưa rõ**.

![Nhận diện chuột máy tính trong SmartLearn Studio](internet8/screenshots/mouse.png)

## Chạy thử trên Windows

1. Cài [Python 3.12 bản 64 bit](https://www.python.org/downloads/windows/) và Python Launcher.
2. Chạy `CAI_DAT.cmd` lần đầu khi có Internet. Chương trình tạo môi trường riêng và cài các thư viện trong [requirements.txt](requirements.txt).
3. Chạy `CHAY_DEMO.cmd` và giữ cửa sổ lệnh mở. Nếu trình duyệt chưa tự mở, sao chép địa chỉ phần mềm in ra, bao gồm cả số cổng.
4. Chờ trạng thái **Sẵn sàng**. Trong **Huấn luyện**, chọn `M8_net1600_42` rồi bấm **Áp dụng** để xem phiên bản dùng ảnh Internet. Mặc định là `M8_cam`.
5. Vào **Nhận diện → Mở ảnh**. Thử một ảnh trong [data/test/mouse](data/test/mouse), sau đó thử [ảnh ngoài lớp](data/unknown_test). Khi dùng webcam, đặt một vật vào giữa khung hình.
6. Mở **Đánh giá** và chọn đúng phiên bản để xem lịch sử học. Nhấn Ctrl+C trong cửa sổ lệnh để dừng.

Các mô hình đã học nằm trong [results](results). Có thể chạy demo ngay sau khi cài thư viện. Nếu không chạy được lệnh py, kiểm tra bằng `py -3.12 --version`.

## Cách hoạt động

Ảnh RGB được đưa về 224 × 224 pixel và chuẩn hóa về đoạn [−1, 1]. MobileNetV2 giữ nguyên trọng số, tạo 1.280 đặc trưng. Bộ phân loại gồm Dense 128 nút dùng ReLU, Dropout 30% và Dense 8 nút dùng Softmax. Bộ lọc kết hợp điểm Softmax cao nhất và độ tương đồng với tâm lớp dự đoán.

| Phiên bản | Dữ liệu học |
|---|---|
| M8 | 1.600 ảnh Open Images |
| M8_fix | M8 bổ sung 20 ảnh webcam từng bị nhận sai |
| M8_cam | 1.600 ảnh mạng và 130 ảnh học webcam |
| M8_net1400 và M8_net1600 | Chỉ ảnh mạng, mỗi mức chạy với hạt giống 42, 43 và 44 |

## Thực nghiệm học lại tám lớp

Từ 2.240 ảnh Open Images có sẵn, nhóm chọn 175 ảnh học mỗi lớp rồi bổ sung 25 ảnh mỗi lớp. Mỗi lần học khởi tạo lại Dense. Nhóm dùng 200 ảnh xác thực và 100 ảnh lạ để hiệu chỉnh ngưỡng. Bộ thử riêng gồm 200 ảnh trong lớp và 50 ảnh lạ. Cả sáu lượt dùng cùng bộ thử.

| Ảnh học | Seed 42 | Seed 43 | Seed 44 | Tỷ lệ đúng trung bình sau lọc |
|---|---:|---:|---:|---:|
| 1.400 | 226/250 | 227/250 | 223/250 | 90,13% |
| 1.600 | 225/250 | 222/250 | 223/250 | 89,33% |

Với M8_net1600_42, mô hình nhận đúng 195/200 ảnh quen trước lọc. Sau lọc, mô hình nhận đúng 191 ảnh quen và từ chối đúng 34 ảnh lạ. Việc thêm ảnh học chưa cải thiện tỷ lệ đúng trung bình trên bộ thử này. Kết quả chưa đo khả năng nhận diện đủ tám lớp qua webcam.

![Ma trận quyết định trên 250 ảnh](internet8/screenshots/test201600.png)

- [Danh sách chia tập](internet8/split.csv) · [Kết quả sáu lượt](internet8/summary.csv) · [Dự đoán từng ảnh](results/M8_net1600_42/predictions.csv)
- [Ảnh minh chứng](internet8/screenshots) · [Nguồn ảnh minh chứng](internet8/screenshots.csv)

## Tái lập kết quả

Chạy `KIEM_TRA.cmd` để kiểm tra dữ liệu gốc và các kết quả đã lưu của nhóm mô hình M8. Để chạy lại sáu lượt chỉ dùng ảnh mạng, chạy `HOC_INTERNET.cmd` trong **bản sao riêng** vì chương trình ghi lại kết quả M8_net. Nút học thông thường của Studio có sử dụng dữ liệu webcam cũ. Khác biệt phần cứng và thư viện có thể làm thay đổi số epoch hoặc dự đoán.

| Tệp | Vai trò |
|---|---|
| [engine.py](engine.py) | Tiền xử lý, học Dense, chọn ngưỡng và dự đoán |
| [internet8.py](internet8.py) | Chia tập và chạy sáu lượt học với ảnh mạng |
| [studio8.py](studio8.py) và [studio8.html](studio8.html) | Máy chủ cục bộ và giao diện |
| [DOC_TRUOC.txt](DOC_TRUOC.txt) | Hướng dẫn chi tiết cho dự án gốc |

## Dữ liệu và quyền riêng tư

Ảnh từ [Open Images](https://storage.googleapis.com/openimages/web/index.html) đã được cắt và đổi kích thước. [manifest.csv](manifest.csv) lưu nguồn, tác giả, giấy phép từng ảnh và mã SHA-256. Chú thích Open Images theo CC BY 4.0. Giữ thông tin tác giả và kiểm tra điều kiện sử dụng trước khi phân phối lại.

Git bỏ qua thư mục webcam chứa ảnh cá nhân và studio8 chứa dữ liệu phiên mới. Bản tải từ GitHub vẫn có mô hình đã học, đặc trưng và nhật ký cũ. Muốn trích xuất lại đặc trưng từ ảnh webcam gốc, cần khôi phục thư mục webcam từ bản lưu riêng. Không đưa ảnh kiểm thử vào tập học.
