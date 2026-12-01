# Multimedia Database

Ứng dụng lưu trữ video và tìm kiếm video phong cảnh tương tự từ ảnh truy vấn. Dự án dùng MongoDB để lưu metadata/đặc trưng; tìm kiếm xếp hạng bằng NumPy.

## Yêu cầu

- Windows, Python 3.10 trở lên.
- MongoDB đang chạy tại `mongodb://localhost:27017/` (hoặc đặt biến môi trường `MONGO_URI`).
- Các thư viện Python của dự án:

```powershell
python -m pip install pymongo numpy opencv-python scikit-image
```

Nếu dùng môi trường ảo có sẵn trong dự án:

```powershell
.\.venv\Scripts\Activate.ps1
```

Mặc định đường dẫn dataset được khai báo trong `src\config.py`. Hãy điều chỉnh `DATASET_DIR` nếu dataset nằm ở nơi khác.

## Nạp video và dựng chỉ mục

Từ thư mục gốc của dự án:

```powershell
python src\main.py
```

Trong menu:

1. Chọn `1` để nạp một video, hoặc `2` để nạp các thư mục lớp trong dataset.
2. Sau khi nạp xong, chọn `3` để chuẩn hóa đặc trưng, dựng chỉ mục và kiểm tra CSDL.
3. Có thể chọn `6` để kiểm tra CSDL hoặc `7` để xem thống kê.

Sau khi thêm hoặc cập nhật video, hãy chạy lại mục `3` trước khi tìm kiếm.

## Chạy giao diện tìm kiếm trên localhost

Đảm bảo MongoDB đã chạy, video đã được nạp và chỉ mục đã được dựng. Từ thư mục gốc:

```powershell
python src\web_app.py
```

Mở địa chỉ được in ra, mặc định là <http://127.0.0.1:8000>. Chọn một ảnh JPG, PNG, BMP hoặc WebP (tối đa 10 MB), xem ảnh xem trước rồi bấm **Tìm 5 video**.

Mỗi kết quả hiển thị video có thể phát, nhãn lớp, điểm tương đồng quy đổi, keyframe khớp nhất và thời điểm của keyframe trong video. Nhấn `Ctrl+C` trong terminal để dừng máy chủ. Máy chủ chỉ bind vào `127.0.0.1` theo mặc định.

Trong mỗi kết quả, mở **“Vì sao video này được xếp hạng?”** để xem biểu đồ 5 vector mà `extract_131_features` trả về: màu (35D), ánh sáng (17D), bố cục (13D), kết cấu/bề mặt (66D) và bộ gộp (131D). Bốn nhóm đầu hiển thị điểm quy đổi từ khoảng cách nhóm đã chuẩn hóa cùng tỷ trọng đóng góp vào khoảng cách tổng; phần gộp là điểm xếp hạng thực tế.

## Tìm kiếm bằng menu console

Chạy `python src\main.py`, chọn mục `4`, rồi nhập đường dẫn ảnh truy vấn. Mục `5` tìm kiếm bằng video.

## Đánh giá bằng ảnh truy vấn

Đặt ảnh theo cấu trúc sau (tên thư mục lớp phải khớp với nhãn trong CSDL):

```text
queries\
├── giu_lai\<Lớp>\*.jpg
└── ngoai\<Lớp>\*.jpg
```

Tên ảnh trong `giu_lai` nên theo dạng `<nhãn>_<mã nguồn 11 ký tự>_<số clip>.jpg` để chương trình loại trừ các clip cùng nguồn khi đánh giá.

Chạy:

```powershell
python src\evaluate.py --queries queries --out eval_results.csv
```

Kết quả gồm P@5, Top1, Hit@5, so sánh các bộ đặc trưng/độ đo và được lưu vào `eval_results.csv`. Cần có tập query đủ lớn và độc lập với video trong CSDL để đánh giá có ý nghĩa.

## Lưu ý về điểm phần trăm

Điểm hiển thị được tính từ khoảng cách đặc trưng theo công thức `100 / (1 + distance)`. Đây là điểm xếp hạng quy đổi, không phải xác suất hoặc phần trăm giống nhau đã được hiệu chuẩn.
