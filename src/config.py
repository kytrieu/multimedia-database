"""
config.py
Cấu hình tập trung toàn bộ tham số kỹ thuật, đường dẫn dữ liệu và kết nối MongoDB.
"""
import os

# 1. Kích thước chuẩn hóa khung hình (Trang 14 & 16 Báo cáo)
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
TOTAL_PIXELS = FRAME_WIDTH * FRAME_HEIGHT  # 57600
TARGET_ASPECT_RATIO = 16.0 / 9.0

# 2. Tham số trích xuất khung hình đại diện Keyframe (Mục 1.4 Báo cáo)
SAMPLE_START_SEC = 0.5         # Lấy mẫu từ giây 0.5 để tránh khung hình đen mở đầu
SAMPLE_INTERVAL_SEC = 1.0      # Lấy mẫu đều đặn mỗi 1 giây
KEYFRAME_DIFF_THRESHOLD = 0.15  # Ngưỡng sai khác giao thoa màu d(Ft, M) >= 0.15
MAX_KEYFRAMES_PER_VIDEO = 5    # Tối đa 5 khung hình đại diện mỗi video

# 3. Kích thước các vector đặc trưng (Mục 2.1 & 2.7)
DIM_COLOR = 35       # Bộ màu (Mục 2.7.1)
DIM_LIGHT = 17       # Bộ ánh sáng (Mục 2.7.2)
DIM_LAYOUT = 13      # Bộ bố cục (Mục 2.7.3)
DIM_TEXTURE = 66     # Bộ bề mặt (Mục 2.7.4)
DIM_COMBINED = 131   # Bộ gộp (Mục 2.7.5) = 35 + 17 + 13 + 66

# 4. Trọng số kết hợp các bộ con khi tính độ tương đồng (Mục 2.7 & Bài giảng 8)
WEIGHT_COLOR = 0.35
WEIGHT_LIGHT = 0.20
WEIGHT_LAYOUT = 0.25
WEIGHT_TEXTURE = 0.20

# 4b. Tham số chuẩn hóa khi so khớp
STD_FLOOR = 1e-3   # Sàn độ lệch chuẩn từng chiều, tránh chia cho ~0

# 5. Đường dẫn thư mục dữ liệu 17 lớp video
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Thư mục chứa 17 thư mục con video của nhóm:
DATASET_DIR = r"D:\Project Github\multimedia_database\data"
KEYFRAMES_DIR = os.path.join(BASE_DIR, "extracted_keyframes")

# 6. Cấu hình CSDL MongoDB: 2 collection liên kết (Mục 1.5 Báo cáo)
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = "multimedia_video_db"
VIDEOS_COLLECTION = "videos"          # bảng video
KEYFRAMES_COLLECTION = "keyframes"    # bảng khung hình đại diện (khóa ngoại video_id)