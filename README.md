# SmartLearn8 – Nhận diện đồ vật bằng MobileNetV2 và Dense

**Võ Khôi Nguyên · B2305594**  
Niên luận cơ sở ngành · Thực nghiệm 3 · Đại học Cần Thơ

SmartLearn Studio phân loại một vật từ webcam hoặc tệp ảnh. Người dùng có thể giữ một khung hình để so sánh các phiên bản, lưu mẫu đã gán nhãn và xem ma trận nhầm lẫn.

Tám lớp gồm chuột máy tính, bút, điện thoại, chai, bàn phím, sách, tách cà phê và kính râm. Khi điểm phù hợp dưới ngưỡng, hệ thống hiển thị **Vật lạ hoặc chưa rõ**.

![Nhận diện chuột máy tính trong SmartLearn Studio](results/internet8/screenshots/mouse.png)

## Chạy thử trên Windows

1. Cài [Python 3.12 bản 64 bit](https://www.python.org/downloads/windows/) và Python Launcher.
2. Chạy `scripts/CAI_DAT.cmd` lần đầu khi có Internet. Chương trình tạo môi trường riêng và cài các thư viện trong [requirements.txt](requirements.txt).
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

![Ma trận quyết định trên 250 ảnh](results/internet8/screenshots/test201600.png)

- [Danh sách chia tập](results/internet8/split.csv) · [Kết quả sáu lượt](results/internet8/summary.csv) · [Dự đoán từng ảnh](results/M8_net1600_42/predictions.csv)
- [Ảnh minh chứng](results/internet8/screenshots) · [Nguồn ảnh minh chứng](results/internet8/screenshots.csv)

## Cấu trúc dự án

| Thư mục | Nội dung |
|---|---|
| [backend](backend) | Máy chủ Python, xử lý ảnh, quản lý phiên bản và lưu mẫu |
| [frontend](frontend) | Giao diện SmartLearn Studio trong trình duyệt |
| [data](data) | Ảnh học, xác thực, kiểm thử và danh sách phân chia trong `meta` |
| [ml](ml) | Trích xuất đặc trưng, huấn luyện, dự đoán và đánh giá |
| [models](models) | MobileNetV2 và đặc trưng đã tính sẵn |
| [results](results) | Mỗi phiên bản giữ Dense, tâm lớp, ngưỡng, lịch sử và dự đoán cùng nhau |
| [scripts](scripts) | Lệnh Windows để cài đặt, kiểm tra và chạy lại thực nghiệm |
| [test](test) | Kiểm tra dữ liệu, giao diện và suy luận |

## Kiểm tra và tái lập

- **Kiểm tra nhanh** — Chạy `scripts/KIEM_TRA.cmd` để kiểm tra mã băm 2.240 ảnh, đối chiếu nhật ký và thử nạp từng phiên bản trong Studio. Từ môi trường Python đã cài thư viện, có thể chạy `python -m test.check8` và `python -m test.smoke` ở thư mục chính.
- **Học bằng ảnh mạng** — Chạy `scripts/HOC_INTERNET.cmd` trong bản sao riêng. [internet8.py](ml/internet8.py) ghi lại sáu phiên bản M8_net cùng kết quả trong [results/internet8](results/internet8). Trường first gồm 1.400 ảnh, extra gồm 200 ảnh bổ sung, val và cal dùng để chọn mô hình và ngưỡng, known và other dành cho kiểm thử.
- **Tái lập thực nghiệm gốc** — Chạy `scripts/TAI_LAP.cmd` trong bản sao riêng có đủ ảnh webcam gốc. Lệnh ghi lại đặc trưng và kết quả M8, M8_fix, M8_cam cùng các đối chứng. Sai số tính toán có thể thay đổi theo thiết bị và thư viện.

[engine.py](ml/engine.py) dùng Adam với tốc độ học 0,001, mỗi lô 32 ảnh, tối đa 30 epoch. Sau 5 epoch liên tiếp không giảm mất mát xác thực, chương trình khôi phục trọng số tốt nhất.

## Học bổ sung và kiểm thử riêng

Để sửa dự đoán, chọn **Học bổ sung**, kiểm tra nhãn thật và lưu mẫu. Xem lại dữ liệu trước khi huấn luyện phiên bản mới. Studio dùng 1.730 ảnh nền và các mẫu luyện được giữ lại. Chọn **Áp dụng** để chuyển phiên bản. Quy trình này khác với thực nghiệm chỉ dùng ảnh mạng.

Để đo chất lượng, chọn **Kiểm thử riêng**, nhập nhãn thật, điều kiện và mã vật. Mỗi lần thử có một dòng trong `data/studio8/webcam_test.csv`. Không chuyển ảnh kiểm thử sang tập học. Các khung liên tiếp của cùng một vật cần được phân biệt với các vật độc lập.

## Dữ liệu và quyền riêng tư

Ảnh từ [Open Images](https://storage.googleapis.com/openimages/web/index.html) đã được cắt và đổi kích thước. [manifest.csv](data/meta/manifest.csv) lưu nguồn, tác giả, giấy phép từng ảnh và mã SHA-256. Chú thích Open Images theo CC BY 4.0. Giữ thông tin tác giả và kiểm tra điều kiện sử dụng trước khi phân phối lại.

Git bỏ qua ảnh cá nhân trong `data/webcam`, dữ liệu phiên trong `data/studio8` và các phiên bản học bổ sung có tên theo thời gian. Bản GitHub vẫn có đặc trưng và nhật ký cũ. Dữ liệu webcam gốc chỉ cần khi trích xuất lại đặc trưng webcam. Các đường dẫn lịch sử bắt đầu bằng `webcam/` được đọc từ thư mục `data`.

Khi nâng cấp, giải nén riêng và giữ bản cũ để sao lưu. Nếu đã có thư mục `studio8` ở gốc dự án, ứng dụng ưu tiên đọc lại thư mục đó. Để chuyển dữ liệu thủ công sang bản mới, sao chép thư mục phiên cũ vào `data/studio8` và các phiên bản tự học tương ứng vào `results` khi các thư mục đích chưa có dữ liệu.
