"""
config.py
Cấu hình tập trung (bản theo Kế hoạch BTL, vẫn lưu trữ bằng MongoDB).
"""
import os

# 1. Chuẩn hóa khung hình
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
TOTAL_PIXELS = FRAME_WIDTH * FRAME_HEIGHT  # 57600
TARGET_ASPECT_RATIO = 16.0 / 9.0

# 2. Trích keyframe (Mục 1.4)
SAMPLE_START_SEC = 0.5
SAMPLE_INTERVAL_SEC = 1.0
KEYFRAME_DIFF_THRESHOLD = 0.15
MAX_KEYFRAMES_PER_VIDEO = 5

# 3. Bố cục vector 131 chiều: (tên bộ, chỉ số đầu, số chiều)
FEATURE_SETS = [
    ("color", 0, 35),
    ("light", 35, 17),
    ("layout", 52, 13),
    ("surface", 65, 66),
]
DIM_COMBINED = 131

# 94 chiều là lược đồ (giữ nguyên, không chuẩn hóa): HSV 27, hướng cạnh 8, LBP 59
HIST_RANGES = [(0, 27), (57, 65), (69, 128)]
HIST_DIMS = sorted(i for a, b in HIST_RANGES for i in range(a, b))
SCALAR_DIMS = [i for i in range(DIM_COMBINED) if i not in set(HIST_DIMS)]  # 37 chiều

# 4. Chuẩn hóa vô hướng theo phân vị
PCT_LOW, PCT_HIGH = 1, 99
DEGENERATE_EPS = 1e-3      # p99 - p01 nhỏ hơn mức này thì chuyển sang min/max

# 5. Độ đo và trọng số
SCALE_N_PAIRS = 10000      # số cặp keyframe khác video để tính thang s
RANDOM_SEED = 42
DEFAULT_WEIGHTS = {"color": 0.25, "light": 0.25, "layout": 0.25, "surface": 0.25}

# 6. Độ mịn bề mặt: K (chạy calibrate_k.py để chọn K = 1 / trung vị phương sai Laplacian)
SMOOTHNESS_K = 735.0

# 7. Nhóm lớp dễ nhầm (Mục 1.3 Báo cáo); 4 lớp lẻ tự thành nhóm
CLASS_GROUPS = [
    {"antarctica", "winterforest"},
    {"field", "hill", "riceterraces"},
    {"aurora", "starnight"},
    {"volcano", "sunrise"},
    {"cities", "road"},
    {"autumn", "rainforest"},
]

# 8. Đường dẫn
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = r"D:\Project Github\multimedia_database\data"
KEYFRAMES_DIR = os.path.join(BASE_DIR, "extracted_keyframes")

# 9. MongoDB
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = "multimedia_video_db"
VIDEOS_COLLECTION = "videos"
KEYFRAMES_COLLECTION = "keyframes"
FEATURE_DIM_COLLECTION = "feature_dim"   # 131 dòng: tên, bộ, loại chuẩn hóa, p01, p99
FEATURE_SET_COLLECTION = "feature_set"   # 4 dòng: thang s, trọng số w
