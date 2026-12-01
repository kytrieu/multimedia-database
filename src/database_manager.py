"""
database_manager.py
CSDL MongoDB theo Kế hoạch BTL:
- videos:       video_id, file_name, file_path, class_label, source_id, clip_no, duration, fps, num_keyframes
- keyframes:    keyframe_id, video_id (khóa ngoại), keyframe_index, timestamp, image_path,
                f_raw (131), f_color(35), f_light(17), f_layout(13), f_surface(66), f_all(131)
- feature_dim:  131 dòng mô tả từng chiều (tên, bộ, loại chuẩn hóa, p01, p99, ...)
- feature_set:  4 dòng (bộ): thang s và trọng số w
"""
import os
from pymongo import MongoClient, ASCENDING, UpdateOne
import numpy as np
import config


def make_video_id(class_label, file_name):
    return f"{class_label}/{file_name}"


def parse_source_info(file_name):
    """'antarctica_OfO6zxvhtBg_11.mp4' -> ('OfO6zxvhtBg', 11): 11 ký tự trước dấu '_' cuối là mã nguồn."""
    stem = os.path.splitext(os.path.basename(file_name))[0]
    if "_" in stem:
        head, num = stem.rsplit("_", 1)
        if num.isdigit() and len(head) >= 11:
            return head[-11:], int(num)
    return None, None


class MongoDatabaseManager:
    def __init__(self, uri=config.MONGO_URI, db_name=config.MONGO_DB_NAME):
        self.uri = uri
        self.db_name = db_name
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=3000)
        self.db = self.client[self.db_name]
        self.videos_col = self.db[config.VIDEOS_COLLECTION]
        self.keyframes_col = self.db[config.KEYFRAMES_COLLECTION]
        self.dim_col = self.db[config.FEATURE_DIM_COLLECTION]
        self.set_col = self.db[config.FEATURE_SET_COLLECTION]
        self._search_index = None
        self._ensure_indexes()

    def check_connection(self):
        try:
            self.client.admin.command('ping')
            return True, "Kết nối MongoDB thành công!"
        except Exception as e:
            return False, f"Không thể kết nối MongoDB ({self.uri}): {e}"

    def _ensure_indexes(self):
        try:
            self.videos_col.create_index([("video_id", ASCENDING)], unique=True)
            self.videos_col.create_index([("class_label", ASCENDING)])
            self.keyframes_col.create_index([("keyframe_id", ASCENDING)], unique=True)
            self.keyframes_col.create_index([("video_id", ASCENDING)])
        except Exception:
            pass

    # ------------------------------------------------------------------ nạp
    def insert_or_update_video(self, video_doc, keyframe_docs):
        vid = video_doc["video_id"]
        self.videos_col.replace_one({"video_id": vid}, video_doc, upsert=True)
        self.keyframes_col.delete_many({"video_id": vid})
        if keyframe_docs:
            self.keyframes_col.insert_many(keyframe_docs)
        self._search_index = None

    # ------------------------------------------------------- dựng chỉ mục
    def load_raw_keyframes(self):
        """Trả về (danh sách keyframe_id, danh sách video_id, ma trận f_raw N x 131)."""
        ids, vids, rows = [], [], []
        skipped = 0
        for kf in self.keyframes_col.find({}, {"keyframe_id": 1, "video_id": 1, "f_raw": 1}):
            if "f_raw" not in kf:
                skipped += 1
                continue
            ids.append(kf["keyframe_id"])
            vids.append(kf["video_id"])
            rows.append(kf["f_raw"])
        if skipped:
            print(f"[!] Bỏ qua {skipped} keyframe cũ không có f_raw (hãy xóa CSDL cũ và nạp lại).")
        return ids, vids, np.asarray(rows, dtype=np.float64)

    def save_derived(self, ids, mats):
        """Ghi các vector dẫn xuất: mats = {'f_color': ndarray(N, d), ...}."""
        ops = []
        for i, kid in enumerate(ids):
            ops.append(UpdateOne({"keyframe_id": kid},
                                 {"$set": {k: m[i].tolist() for k, m in mats.items()}}))
            if len(ops) >= 500:
                self.keyframes_col.bulk_write(ops, ordered=False)
                ops = []
        if ops:
            self.keyframes_col.bulk_write(ops, ordered=False)
        self._search_index = None

    def save_meta(self, dim_docs, set_docs):
        self.dim_col.delete_many({})
        self.dim_col.insert_many(dim_docs)
        self.set_col.delete_many({})
        self.set_col.insert_many(set_docs)
        self._search_index = None

    def load_meta(self):
        dims = sorted(self.dim_col.find({}, {"_id": 0}), key=lambda d: d["dim_index"])
        sets = list(self.set_col.find({}, {"_id": 0}))
        if len(dims) != config.DIM_COMBINED or not sets:
            return None
        return {"dims": dims, "sets": sets}

    def update_set_fields(self, set_name, fields):
        self.set_col.update_one({"set_name": set_name}, {"$set": fields})
        self._search_index = None

    # --------------------------------------------------------- tìm kiếm
    def load_search_index(self):
        meta = self.load_meta()
        if meta is None:
            return None
        videos = list(self.videos_col.find({}, {"_id": 0}))
        proj = {"_id": 0, "keyframe_id": 1, "video_id": 1, "timestamp": 1, "image_path": 1,
                "f_raw": 1, "f_color": 1, "f_light": 1, "f_layout": 1, "f_surface": 1, "f_all": 1}
        kfs = list(self.keyframes_col.find({}, proj))
        return {"dims": meta["dims"], "sets": meta["sets"], "videos": videos, "keyframes": kfs}

    # ------------------------------------------------------- thống kê
    def count_videos(self):
        return self.videos_col.count_documents({})

    def count_keyframes(self):
        return self.keyframes_col.count_documents({})

    def count_by_class(self):
        res = self.videos_col.aggregate([{"$group": {"_id": "$class_label", "n": {"$sum": 1}}}])
        return {r["_id"]: r["n"] for r in res}

    def keyframe_counts(self):
        res = self.keyframes_col.aggregate([{"$group": {"_id": "$video_id", "n": {"$sum": 1}}}])
        return {r["_id"]: r["n"] for r in res}

    def close(self):
        self.client.close()
