"""
database_manager.py
Nhiệm vụ: Quản trị CSDL Đa phương tiện bằng MongoDB, theo đúng Mục 1.5 Báo cáo:
hai bảng (collection) liên kết với nhau.

- videos:    video_id, file_name, file_path, class_label, duration, fps, num_keyframes
- keyframes: keyframe_id, video_id (khóa ngoại tới videos), keyframe_index,
             timestamp, image_path, features{color, light, layout, texture, combined}
"""
from pymongo import MongoClient, ASCENDING
import numpy as np
import config


def make_video_id(class_label, file_name):
    """Mã video duy nhất: 'Lớp/tên_file' (tránh trùng tên file giữa các lớp)."""
    return f"{class_label}/{file_name}"


class MongoDatabaseManager:
    def __init__(self, uri=config.MONGO_URI, db_name=config.MONGO_DB_NAME):
        self.uri = uri
        self.db_name = db_name
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=3000)
        self.db = self.client[self.db_name]
        self.videos_col = self.db[config.VIDEOS_COLLECTION]
        self.keyframes_col = self.db[config.KEYFRAMES_COLLECTION]
        self._ensure_indexes()

    def check_connection(self):
        """Kiểm tra kết nối tới server MongoDB"""
        try:
            self.client.admin.command('ping')
            return True, "Kết nối MongoDB thành công!"
        except Exception as e:
            return False, f"Không thể kết nối MongoDB ({self.uri}): {e}"

    def _ensure_indexes(self):
        """Tạo chỉ mục (khóa chính logic, khóa ngoại, lớp)"""
        try:
            self.videos_col.create_index([("video_id", ASCENDING)], unique=True)
            self.videos_col.create_index([("class_label", ASCENDING)])
            self.keyframes_col.create_index([("keyframe_id", ASCENDING)], unique=True)
            self.keyframes_col.create_index([("video_id", ASCENDING)])
        except Exception:
            pass

    def insert_or_update_video(self, video_doc, keyframe_docs):
        """
        Lưu hoặc cập nhật 1 video và các khung hình đại diện của nó.
        video_doc: {"video_id", "file_name", "file_path", "class_label",
                    "duration", "fps", "num_keyframes"}
        keyframe_docs: danh sách {"keyframe_id", "video_id", "keyframe_index",
                    "timestamp", "image_path",
                    "features": {"color","light","layout","texture","combined"}}
        """
        vid = video_doc["video_id"]
        self.videos_col.replace_one({"video_id": vid}, video_doc, upsert=True)
        self.keyframes_col.delete_many({"video_id": vid})
        if keyframe_docs:
            self.keyframes_col.insert_many(keyframe_docs)

    def load_all_keyframe_features(self):
        """
        Tải toàn bộ khung hình đại diện (kèm thông tin video qua khóa ngoại video_id)
        để phục vụ tìm kiếm.
        """
        videos = {
            v["video_id"]: v
            for v in self.videos_col.find({}, {"video_id": 1, "file_name": 1,
                                               "file_path": 1, "class_label": 1})
        }
        records = []
        for kf in self.keyframes_col.find({}):
            v = videos.get(kf.get("video_id"))
            if v is None:
                continue
            feats = kf.get("features", {})
            if feats.get("combined") is None:
                continue
            records.append({
                "video_id": v["video_id"],
                "file_name": v.get("file_name"),
                "video_path": v.get("file_path"),
                "class_label": v.get("class_label"),
                "timestamp": kf.get("timestamp"),
                "keyframe_path": kf.get("image_path"),
                "vector_color": np.array(feats.get("color", []), dtype=np.float32),
                "vector_light": np.array(feats.get("light", []), dtype=np.float32),
                "vector_layout": np.array(feats.get("layout", []), dtype=np.float32),
                "vector_texture": np.array(feats.get("texture", []), dtype=np.float32),
                "vector_combined": np.array(feats["combined"], dtype=np.float32),
            })
        return records

    def count_videos(self):
        return self.videos_col.count_documents({})

    def count_keyframes(self):
        return self.keyframes_col.count_documents({})

    def close(self):
        self.client.close()