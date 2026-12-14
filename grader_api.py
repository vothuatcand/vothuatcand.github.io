import base64
import glob
import json
import mimetypes
import urllib.error
import urllib.parse
import urllib.request
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_file() -> None:
    """Tự động nạp file .env cùng thư mục grader_api.py (hữu ích khi chạy qua service/systemprofile)."""
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                os.environ[k] = v
    except Exception as exc:
        print(f"[WARN] Không thể đọc file .env: {exc}")


def resolve_gemini_api_key() -> str:
    load_dotenv_file()
    for var_name in ("GEMINI_API_KEY", "VERTEX_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var_name, "").strip().strip('"').strip("'")
        if val:
            return val
    return ""


def detect_key_mode(api_key: str) -> str:
    if not api_key:
        return "missing"
    force_vertex = os.environ.get("GEMINI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
    if force_vertex or api_key.startswith("AQ."):
        return "vertex_ai_express"
    if api_key.startswith("AIza"):
        return "google_ai_studio"
    return "google_ai_studio_custom"


load_dotenv_file()

DB_PATH = BASE_DIR / "vothuat_cand.db"
UPLOAD_DIR = BASE_DIR / "uploads"
VIDEO_LIB_DIR = UPLOAD_DIR / "library"
ASSESSMENT_DIR = UPLOAD_DIR / "assessments"

for d in (UPLOAD_DIR, VIDEO_LIB_DIR, ASSESSMENT_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Võ thuật CAND - Digital Training & DG-01 AI Grading API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


# ==============================================================================
# BỘ CÔNG CỤ ĐÁNH GIÁ DG-01 (THANG CAND–SRA — 6 NHÓM, 18 CHỈ BÁO, 100 ĐIỂM)
# ==============================================================================
DG01_GROUPS: List[Dict[str, Any]] = [
    {"code": "I", "name": "Nhận diện nguy cơ", "max": 15, "rubric_key": "I_nhan_dien_nguy_co_15d"},
    {"code": "II", "name": "Lựa chọn phương án", "max": 20, "rubric_key": "II_lua_chon_phuong_an_20d"},
    {"code": "III", "name": "Tốc độ phản ứng", "max": 15, "rubric_key": "III_toc_do_phan_ung_15d"},
    {"code": "IV", "name": "Thực hiện kỹ thuật", "max": 20, "rubric_key": "IV_thuc_hien_ky_thuat_20d"},
    {"code": "V", "name": "Kiểm soát và phối hợp", "max": 15, "rubric_key": "V_kiem_soat_phoi_hop_15d"},
    {"code": "VI", "name": "An toàn và yêu cầu nghiệp vụ", "max": 15, "rubric_key": "VI_an_toan_nghiep_vu_15d"},
]

DG01_INDICATORS: List[Dict[str, Any]] = [
    # Nhóm I (15đ)
    {"code": "I.1", "group": "I", "name": "Phát hiện dấu hiệu liên quan", "max": 5, "rubric_key": "I_1_phat_hien_dau_hieu_5d", "observable": "Phát hiện các dấu hiệu có ý nghĩa đối với nhiệm vụ; không bỏ sót dấu hiệu trọng yếu"},
    {"code": "I.2", "group": "I", "name": "Đánh giá mức độ nguy cơ", "max": 5, "rubric_key": "I_2_danh_gia_muc_do_nguy_co_5d", "observable": "Nhận định phù hợp với biểu hiện và diễn biến; tránh chủ quan hoặc đánh giá quá mức không có căn cứ"},
    {"code": "I.3", "group": "I", "name": "Theo dõi, đánh giá lại", "max": 5, "rubric_key": "I_3_theo_doi_danh_gia_lai_5d", "observable": "Phát hiện sự thay đổi và cập nhật nhận định trong quá trình xử lý"},
    # Nhóm II (20đ)
    {"code": "II.1", "group": "II", "name": "Phù hợp với tình huống", "max": 8, "rubric_key": "II_1_phu_hop_tinh_huong_8d", "observable": "Lựa chọn phương án đáp ứng nhiệm vụ, diễn biến và điều kiện thực tế"},
    {"code": "II.2", "group": "II", "name": "Tính cần thiết, tương xứng", "max": 6, "rubric_key": "II_2_can_thiet_tuong_xung_6d", "observable": "Lựa chọn biện pháp phù hợp mức độ nguy cơ, không can thiệp vượt quá mức cần thiết"},
    {"code": "II.3", "group": "II", "name": "Điều chỉnh quyết định", "max": 6, "rubric_key": "II_3_dieu_chinh_quyet_dinh_6d", "observable": "Thay đổi phương án khi điều kiện thay đổi; không máy móc duy trì quyết định ban đầu"},
    # Nhóm III (15đ)
    {"code": "III.1", "group": "III", "name": "Thời gian bắt đầu phản ứng", "max": 10, "rubric_key": "III_1_thoi_gian_phan_ung_10d", "observable": "Khoảng thời gian từ mốc kích thích được quy định đến hành vi phản ứng đầu tiên phù hợp"},
    {"code": "III.2", "group": "III", "name": "Đúng thời điểm, đúng trình tự", "max": 5, "rubric_key": "III_2_dung_thoi_diem_trinh_tu_5d", "observable": "Phản ứng kịp thời, có trình tự; không chậm trễ không cần thiết hoặc hành động vội vàng khi chưa đủ căn cứ"},
    # Nhóm IV (20đ)
    {"code": "IV.1", "group": "IV", "name": "Độ chính xác kỹ thuật", "max": 8, "rubric_key": "IV_1_do_chinh_xac_ky_thuat_8d", "observable": "Thực hiện đúng yêu cầu kỹ thuật đã được huấn luyện và quy định trong bài tập"},
    {"code": "IV.2", "group": "IV", "name": "Trình tự, kiểm soát động tác", "max": 6, "rubric_key": "IV_2_trinh_tu_kiem_soat_dong_tac_6d", "observable": "Thực hiện đúng trình tự, duy trì kiểm soát và không mắc sai sót trọng yếu"},
    {"code": "IV.3", "group": "IV", "name": "Vận dụng, điều chỉnh kỹ thuật", "max": 6, "rubric_key": "IV_3_van_dung_dieu_chinh_ky_thuat_6d", "observable": "Vận dụng phù hợp diễn biến, điều chỉnh khi điều kiện thay đổi"},
    # Nhóm V (15đ)
    {"code": "V.1", "group": "V", "name": "Duy trì kiểm soát tình huống", "max": 5, "rubric_key": "V_1_duy_tri_kiem_soat_5d", "observable": "Theo dõi diễn biến, duy trì mức kiểm soát phù hợp với nhiệm vụ"},
    {"code": "V.2", "group": "V", "name": "Phối hợp và thông tin", "max": 5, "rubric_key": "V_2_phoi_hop_thong_tin_5d", "observable": "Thực hiện đúng vai trò, phối hợp và truyền đạt thông tin cần thiết khi tình huống yêu cầu"},
    {"code": "V.3", "group": "V", "name": "Xử lý khi tình huống thay đổi", "max": 5, "rubric_key": "V_3_xu_ly_khi_tinh_huong_thay_doi_5d", "observable": "Điều chỉnh hành động, duy trì kiểm soát và chuyển phương án phù hợp"},
    # Nhóm VI (15đ)
    {"code": "VI.1", "group": "VI", "name": "Tuân thủ quy định, giới hạn nhiệm vụ", "max": 6, "rubric_key": "VI_1_tuan_thu_gioi_han_nhiem_vu_6d", "observable": "Thực hiện đúng phạm vi được giao, quy trình và yêu cầu nghiệp vụ"},
    {"code": "VI.2", "group": "VI", "name": "Bảo đảm an toàn", "max": 5, "rubric_key": "VI_2_bao_dam_an_toan_5d", "observable": "Kiểm soát hành động, hạn chế nguy cơ gây thương tích không cần thiết"},
    {"code": "VI.3", "group": "VI", "name": "Nhận biết điều kiện dừng, kết thúc", "max": 4, "rubric_key": "VI_3_nhan_biet_dieu_kien_dung_4d", "observable": "Dừng, giảm mức can thiệp hoặc kết thúc khi điều kiện đã đáp ứng"},
]

DG01_INDICATOR_BY_CODE = {item["code"]: item for item in DG01_INDICATORS}

# Bảng quy đổi điểm nguyên thống nhất (Mục 4a - DG-01)
CAND_SRA_SCORE_MAP: Dict[int, Dict[int, int]] = {
    4: {0: 0, 1: 2, 2: 3, 3: 4},
    5: {0: 0, 1: 2, 2: 4, 3: 5},
    6: {0: 0, 1: 3, 2: 5, 3: 6},
    8: {0: 0, 1: 4, 2: 6, 3: 8},
    10: {0: 0, 1: 5, 2: 8, 3: 10},
}

METHOD_LABELS = {
    "direct": "Phương thức 1: Giảng viên đánh giá trực tiếp (không dùng AI)",
    "ai_video": "Phương thức 2: Đánh giá qua video có AI hỗ trợ",
    "hybrid": "Phương thức 3: Kết hợp đánh giá trực tiếp và video có AI hỗ trợ",
}

TRAINING_DRILL_CATALOG: Dict[str, Dict[str, Any]] = {
    "I": {
        "module_ref": "Bộ tình huống ẩn & Ma trận biến số",
        "exercise_name": "Bài tập quan sát tiền dấu hiệu & đọc ý đồ đối tượng (quét vai, hông, tay, cự ly 1,5–2m)",
        "volume_frequency": "3 hiệp × 5 tình huống ẩn / buổi, 3 buổi/tuần",
        "pass_criteria": "Phát hiện dấu hiệu nguy cơ trước mốc phát đòn ≥ 0,5s và duy trì cự ly an toàn ổn định trên 4/5 lượt",
    },
    "II": {
        "module_ref": "Ngân hàng 90 tình huống & Ma trận biến số",
        "exercise_name": "Bài tập ra quyết định phân bậc vũ lực & chuyển đổi phương án khi biến số tình huống thay đổi",
        "volume_frequency": "2 hiệp × 6 kịch bản biến thiên / buổi, 3 buổi/tuần",
        "pass_criteria": "Chọn phương án tương xứng mức độ nguy cơ và điều chỉnh phương án kịp thời trong 100% tình huống thử nghiệm",
    },
    "III": {
        "module_ref": "Mô-đun '60 giây phản xạ'",
        "exercise_name": "Bài tập phản xạ tốc độ phát đòn đỡ/né theo tín hiệu bất ngờ và chuỗi nhịp trình tự chuẩn",
        "volume_frequency": "4 hiệp × 60 giây (nghỉ 45 giây/hiệp), duy trì hàng ngày",
        "pass_criteria": "Thời gian bắt đầu phản ứng đạt ≤ mốc mục tiêu của tình huống (≤ 0,5s) kèm chọn đúng phương án",
    },
    "IV": {
        "module_ref": "Thư viện huấn luyện (Video chuẩn AI)",
        "exercise_name": "Bài tập tách nhịp kỹ thuật cốt lõi (giữ trục trọng tâm, góc gạt đỡ, che chắn vùng mặt và liên hoàn khống chế)",
        "volume_frequency": "3 hiệp × 15 lần tập chậm chuẩn biên độ + 10 lần tốc độ thực chiến",
        "pass_criteria": "Giữ thăng bằng vững sau đòn né/gạt, không hạ tay bảo vệ mặt và hoàn thành đúng trình tự khóa khống chế",
    },
    "V": {
        "module_ref": "Ngân hàng 90 tình huống (Thực hành tổ/nhóm)",
        "exercise_name": "Bài tập tái lập cự ly kiểm soát, phát khẩu lệnh dứt khoát và cảnh giới bao quát sau xử lý",
        "volume_frequency": "3 hiệp × 4 lượt mô phỏng có ghi âm khẩu lệnh / buổi",
        "pass_criteria": "Phát khẩu lệnh to, rõ trước và sau xử lý; kiểm soát tốt đối tượng và quan sát an toàn xung quanh",
    },
    "VI": {
        "module_ref": "Quy trình an toàn & Điều lệnh CAND",
        "exercise_name": "Bài tập kiểm soát lực khống chế an toàn, nhận biết điểm dừng và tuân thủ giới hạn nhiệm vụ",
        "volume_frequency": "2 hiệp × 5 tình huống mô phỏng có đối kháng kiểm soát",
        "pass_criteria": "Không phát sinh sai sót an toàn/vượt giới hạn vũ lực; dừng tác động lực ngay khi đối tượng ngừng kháng cự",
    },
}


# ==============================================================================
# NẠP KHO KỊCH BẢN CHUẨN TỪ FILE JSONL
# ==============================================================================
SCENARIOS_CACHE: Dict[str, Dict[str, Any]] = {}


def _extract_character_desc(raw: Dict[str, Any]) -> Dict[str, str]:
    resp = raw.get("response_ground_truth") or {}
    stim = raw.get("stimulus_ground_truth") or {}
    ch = resp.get("nhan_dien_nhan_vat_khong_trang_phuc") or stim.get("nhan_dien_nhan_vat_khong_trang_phuc") or {}
    return {
        "trainee": str(ch.get("hoc_vien_trainee", "")).strip(),
        "actor": str(ch.get("doi_tuong_actor", "")).strip(),
    }


def _extract_common_errors(raw: Dict[str, Any]) -> List[str]:
    resp = raw.get("response_ground_truth") or {}
    stim = raw.get("stimulus_ground_truth") or {}
    errs = resp.get("loi_sai_thuong_gap_cua_hoc_vien") or stim.get("loi_sai_thuong_gap_cua_hoc_vien") or []
    return [str(x).strip() for x in errs if str(x).strip()]


def load_scenarios_from_disk() -> Dict[str, Dict[str, Any]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    candidate_files: List[Path] = []
    for pattern in ("dataset_*candsra*.jsonl", "dataset_*.jsonl", "*.jsonl"):
        for path_str in sorted(glob.glob(str(BASE_DIR / pattern))):
            p = Path(path_str)
            if p not in candidate_files:
                candidate_files.append(p)

    for fp in candidate_files:
        try:
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    sid = str(raw.get("scenario_id") or "").strip()
                    if not sid:
                        continue
                    timing = raw.get("active_timing") or {}
                    target_rt = timing.get("thoi_gian_phan_ung_muc_tieu_giay")
                    try:
                        target_rt = float(target_rt) if target_rt is not None else 0.5
                    except (TypeError, ValueError):
                        target_rt = 0.5

                    loaded[sid] = {
                        "scenario_id": sid,
                        "source_dataset": fp.name,
                        "camera_angle": raw.get("camera_angle", "front"),
                        "group_code": raw.get("group_code", ""),
                        "group_name": raw.get("group_name", ""),
                        "webapp_topic": raw.get("webapp_topic", "Xử lý tình huống"),
                        "px_folder": raw.get("px_folder", ""),
                        "px_index": raw.get("px_index", 0),
                        "weapon_type": raw.get("weapon_type", "tay_khong"),
                        "data_status": raw.get("data_status", "complete"),
                        "source_files": raw.get("source_files") or {},
                        "active_rubric_source": raw.get("active_rubric_source", ""),
                        "active_rubric": raw.get("active_rubric") or {},
                        "active_timeline": raw.get("active_timeline") or [],
                        "active_timing": {
                            "t_bat_dau_kich_thich_giay": timing.get("t_bat_dau_kich_thich_giay"),
                            "t_hoc_vien_bat_dau_phan_ung_giay": timing.get("t_hoc_vien_bat_dau_phan_ung_giay"),
                            "thoi_gian_phan_ung_muc_tieu_giay": target_rt,
                            "t_ket_thuc_khong_che_giay": timing.get("t_ket_thuc_khong_che_giay"),
                        },
                        "character_desc": _extract_character_desc(raw),
                        "common_errors": _extract_common_errors(raw),
                        "label": f"[{sid}] {raw.get('group_name', '')} ({raw.get('px_folder', '')})",
                    }
        except Exception as exc:
            print(f"[WARN] Không thể nạp kịch bản từ {fp.name}: {exc}")

    return loaded


SCENARIOS_CACHE = load_scenarios_from_disk()


# ==============================================================================
# CƠ SỞ DỮ LIỆU SQLITE & MIGRATION AN TOÀN
# ==============================================================================
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_record_columns(cur: sqlite3.Cursor) -> None:
    existing = {row[1] for row in cur.execute("PRAGMA table_info(records)").fetchall()}
    migrations = [
        ("scenario_id", "TEXT DEFAULT ''"),
        ("scenario_version", "TEXT DEFAULT 'v1.0'"),
        ("method", "TEXT DEFAULT 'ai_video'"),
        ("evaluator_name", "TEXT DEFAULT ''"),
        ("objective", "TEXT DEFAULT ''"),
        ("data_limitations", "TEXT DEFAULT ''"),
        ("reaction_time_target", "REAL"),
        ("reaction_time_actual", "REAL"),
        ("dg01_json", "TEXT DEFAULT '{}'"),
        ("record_validity", "TEXT DEFAULT 'pending'"),
        ("has_serious_error", "INTEGER DEFAULT 0"),
    ]
    for col, col_def in migrations:
        if col not in existing:
            cur.execute(f"ALTER TABLE records ADD COLUMN {col} {col_def}")


def init_db() -> None:
    conn = get_db()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'User',
            unit TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            duration TEXT DEFAULT 'Video thực tế',
            views INTEGER NOT NULL DEFAULT 0,
            level TEXT DEFAULT 'Bài giảng',
            tag TEXT DEFAULT 'BÀI GIẢNG',
            tone TEXT DEFAULT 'blue',
            description TEXT DEFAULT '',
            file_url TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT DEFAULT 'Kiến thức chung',
            question TEXT NOT NULL,
            options_json TEXT NOT NULL,
            correct_index INTEGER NOT NULL,
            explanation TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS topic_configs (
            topic TEXT PRIMARY KEY,
            description TEXT DEFAULT '',
            question_count INTEGER NOT NULL DEFAULT 10,
            duration_minutes INTEGER NOT NULL DEFAULT 12,
            pass_score INTEGER NOT NULL DEFAULT 80,
            weight INTEGER NOT NULL DEFAULT 2,
            tone TEXT DEFAULT 'blue',
            enabled INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS exam_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            user_name TEXT NOT NULL,
            title TEXT NOT NULL,
            duration_minutes INTEGER NOT NULL DEFAULT 12,
            questions_count INTEGER NOT NULL,
            correct_count INTEGER NOT NULL,
            score INTEGER NOT NULL,
            submitted_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY,
            code TEXT NOT NULL,
            name TEXT NOT NULL,
            unit TEXT DEFAULT '',
            topic TEXT NOT NULL,
            assessment_date TEXT NOT NULL,
            score INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            note TEXT DEFAULT '',
            criteria_json TEXT DEFAULT '[]',
            confidence INTEGER DEFAULT 0,
            video_url TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            scenario_id TEXT DEFAULT '',
            scenario_version TEXT DEFAULT 'v1.0',
            method TEXT DEFAULT 'ai_video',
            evaluator_name TEXT DEFAULT '',
            objective TEXT DEFAULT '',
            data_limitations TEXT DEFAULT '',
            reaction_time_target REAL,
            reaction_time_actual REAL,
            dg01_json TEXT DEFAULT '{}',
            record_validity TEXT DEFAULT 'pending',
            has_serious_error INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )

    ensure_record_columns(cur)
    now_iso = datetime.now().isoformat(timespec="seconds")

    user_count = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        default_users = [
            ("Quản trị viên", "admin", "cand2026", "Admin", "Quản trị hệ thống", "active", now_iso),
            ("Nguyễn Minh Đức", "hv2026024", "hv2026", "User", "Lớp B2-K56", "active", now_iso),
        ]
        cur.executemany(
            "INSERT INTO users (name, username, password, role, unit, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            default_users,
        )

    topic_count = cur.execute("SELECT COUNT(*) FROM topic_configs").fetchone()[0]
    if topic_count == 0:
        default_topics = [
            ("Nguyên tắc an toàn & Khởi động", "Quy định bảo đảm an toàn bãi tập, khởi động khớp và phòng ngừa chấn thương.", 5, 8, 85, 2, "blue", 1),
            ("Kỹ thuật cơ bản (Tấn pháp, Đấm, Đá)", "Nguyên lý giữ trọng tâm, kỹ thuật tấn cơ bản, đòn đấm, đá và đỡ gạt chuẩn xác.", 8, 10, 80, 3, "green", 1),
            ("Phòng vệ & Khống chế đối tượng", "Kỹ thuật áp sát, khóa tay, quật ngã và khống chế đối tượng bảo đảm an toàn.", 8, 12, 80, 3, "purple", 1),
            ("Chiến thuật xử lý tình huống & Gỡ khóa", "Xử lý khi bị túm áo, ôm khóa, đối tượng chống đối hoặc sử dụng hung khí.", 6, 10, 80, 2, "orange", 1),
            ("Pháp luật & Quy tắc sử dụng vũ lực", "Giới hạn phòng vệ chính đáng, nguyên tắc sử dụng vũ lực và công cụ hỗ trợ trong CAND.", 6, 10, 90, 2, "blue", 1),
            ("Quy trình đánh giá thực hành AI (DG-01)", "Tiêu chuẩn góc quay, ánh sáng, quy tắc KĐG và 18 chỉ báo CAND–SRA.", 5, 8, 80, 1, "green", 1),
        ]
        cur.executemany(
            """
            INSERT INTO topic_configs (topic, description, question_count, duration_minutes, pass_score, weight, tone, enabled)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            default_topics,
        )

    q_count = cur.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    if q_count == 0:
        default_questions = [
            (
                "Nguyên tắc an toàn & Khởi động",
                "Trước khi bắt đầu một buổi thực hành võ thuật CAND, việc nào cần được ưu tiên hàng đầu?",
                json.dumps([
                    "Bỏ qua khởi động để tiết kiệm thời gian",
                    "Kiểm tra điều kiện an toàn bãi tập và thực hiện khởi động chuyên môn phù hợp",
                    "Thực hiện động tác đối kháng cường độ cao ngay lập tức",
                    "Chỉ kiểm tra trang bị khi có sự cố xảy ra",
                ], ensure_ascii=False),
                1,
                "Cần kiểm tra môi trường, điều kiện an toàn và thực hiện khởi động kỹ trước khi vào nội dung chính.",
            ),
            (
                "Nguyên tắc an toàn & Khởi động",
                "Thời gian khởi động chung và khởi động chuyên môn tối thiểu cho một buổi tập võ thuật thường kéo dài bao lâu?",
                json.dumps([
                    "1 - 2 phút",
                    "10 - 15 phút để làm nóng cơ khớp và tăng nhịp tim từ từ",
                    "Chỉ cần xoay cổ tay 30 giây",
                    "Không cần khởi động nếu thời tiết ấm",
                ], ensure_ascii=False),
                1,
                "Khởi động 10 - 15 phút giúp tăng lưu thông máu, bôi trơn ổ khớp và hạn chế tối đa chấn thương cơ dây chằng.",
            ),
            (
                "Nguyên tắc an toàn & Khởi động",
                "Khi tập luyện các đòn khóa bẻ khớp với đồng đội, nguyên tắc an toàn bắt buộc là gì?",
                json.dumps([
                    "Thực hiện hết lực đột ngột để tăng tính thực chiến",
                    "Tăng lực từ từ, có kiểm soát và dừng ngay lập tức khi đồng đội vỗ tay báo hiệu",
                    "Không cần tín hiệu dừng giữa hai người tập",
                    "Chỉ tập ở tốc độ tối đa ngay từ lần đầu",
                ], ensure_ascii=False),
                1,
                "Kiểm soát biên độ lực và tuân thủ tín hiệu báo dừng giúp bảo vệ khớp của đồng đội trong huấn luyện.",
            ),
            (
                "Kỹ thuật cơ bản (Tấn pháp, Đấm, Đá)",
                "Khi tự ôn luyện một kỹ thuật mới, phương pháp tiếp cận nào bảo đảm chuẩn xác nhất?",
                json.dumps([
                    "Tự ý tăng tốc độ trước khi nắm vững quỹ đạo động tác",
                    "Chỉ xem video mà không cần tập luyện thực tế",
                    "Tập đúng trình tự từng nhịp theo giáo án, kiểm soát thăng bằng và tiếp nhận nhận xét của giảng viên",
                    "Bỏ qua tư thế tấn và bộ pháp nền tảng",
                ], ensure_ascii=False),
                2,
                "Luyện tập đúng trình tự từ chậm đến nhanh giúp hình thành phản xạ kỹ thuật chuẩn xác.",
            ),
            (
                "Kỹ thuật cơ bản (Tấn pháp, Đấm, Đá)",
                "Yếu tố nào quyết định sự vững chắc của tư thế tấn trong võ thuật CAND?",
                json.dumps([
                    "Giữ trọng tâm thấp vừa phải, hai bàn chân bám chắc mặt sân và cột sống thẳng tự nhiên",
                    "Kiễng cao hai gót chân và ngả người tối đa về phía trước",
                    "Khép sát hai bàn chân trên một đường thẳng",
                    "Gồng cứng toàn bộ vai và nín thở liên tục",
                ], ensure_ascii=False),
                0,
                "Tấn vững giúp phát lực hiệu quả, chuyển hướng linh hoạt và giữ thăng bằng khi va chạm.",
            ),
            (
                "Kỹ thuật cơ bản (Tấn pháp, Đấm, Đá)",
                "Trong kỹ thuật đấm thẳng, lực phát ra được tạo thành từ sự phối hợp nào?",
                json.dumps([
                    "Chỉ sử dụng lực cơ bắp cánh tay",
                    "Đạp chân, xoay hông, chuyển vai kết hợp duỗi thẳng cánh tay và khóa cổ tay tại điểm chạm",
                    "Nghiêng đầu sang một bên để lấy đà",
                    "Nhảy lên khỏi mặt đất trước khi ra đòn",
                ], ensure_ascii=False),
                1,
                "Đòn đấm chuẩn huy động chuỗi động lực từ chân - hông - vai - tay thay vì chỉ dùng sức tay.",
            ),
            (
                "Phòng vệ & Khống chế đối tượng",
                "Yêu cầu cốt lõi khi thực hiện kỹ thuật phòng vệ và khống chế đối tượng là gì?",
                json.dumps([
                    "Ra đòn tối đa bất kể tình huống",
                    "Giữ vững trọng tâm, khống chế hiệu quả, bảo đảm an toàn và đúng quy định pháp luật",
                    "Đứng thẳng người, hai tay buông lỏng",
                    "Chỉ sử dụng lực tay mà không phối hợp di chuyển bộ pháp",
                ], ensure_ascii=False),
                1,
                "Kỹ thuật phòng vệ và khống chế đòi hỏi sự phối hợp giữa bộ pháp, trọng tâm và kiểm soát lực an toàn.",
            ),
            (
                "Phòng vệ & Khống chế đối tượng",
                "Sau khi quật ngã và khóa tay đối tượng xuống mặt đất, cán bộ thực hiện bước tiếp theo nào?",
                json.dumps([
                    "Thả lỏng hoàn toàn và quay lưng lại với đối tượng",
                    "Duy trì kiểm soát trọng tâm, khóa chặt khớp, quan sát xung quanh và thực hiện còng khóa số 8",
                    "Đứng dậy rời khỏi vị trí ngay lập tức",
                    "Ngồi hẳn lên lưng đối tượng trong thời gian dài",
                ], ensure_ascii=False),
                1,
                "Giữ thế chủ động, khóa an toàn và quan sát cảnh giới xung quanh là nguyên tắc bắt buộc khi khống chế.",
            ),
            (
                "Phòng vệ & Khống chế đối tượng",
                "Khi phòng chống đòn đấm thẳng tầm trung, hướng di chuyển bộ pháp tối ưu là gì?",
                json.dumps([
                    "Lùi thẳng theo trục đòn đánh của đối phương",
                    "Bước chếch góc 45 độ ra ngoài trục tấn công kết hợp đỡ gạt và phản công",
                    "Đứng yên tại chỗ và nhắm mắt",
                    "Cúi thấp đầu xuống dưới thắt lưng",
                ], ensure_ascii=False),
                1,
                "Di chuyển chếch góc 45 độ giúp thoát khỏi đường lực chính và mở góc áp sát khống chế.",
            ),
            (
                "Chiến thuật xử lý tình huống & Gỡ khóa",
                "Nguyên lý chung khi thực hiện các động tác gỡ khóa khi bị đối tượng nắm cổ tay là gì?",
                json.dumps([
                    "Kéo giật mạnh thẳng về phía sau ngược chiều ngón cái của đối phương",
                    "Lợi dụng khe hở giữa ngón cái và các ngón còn lại, xoay cổ tay kết hợp bước bộ pháp áp sát",
                    "Đứng yên chờ đối phương tự buông tay",
                    "Dùng tay còn lại đẩy vào ngực đối phương mà không di chuyển chân",
                ], ensure_ascii=False),
                1,
                "Điểm yếu nhất của bàn tay nắm là khe hở ngón cái; xoay đúng chiều giúp thoát khóa nhanh ít tốn sức.",
            ),
            (
                "Chiến thuật xử lý tình huống & Gỡ khóa",
                "Khi đối mặt với đối tượng cầm hung khí (dao, gậy) ở cự ly gần, ưu tiên chiến thuật đầu tiên là gì?",
                json.dumps([
                    "Lao vào bắt tay cầm hung khí bằng tay không khi chưa tạo khoảng cách an toàn",
                    "Giữ khoảng cách an toàn, quan sát tay cầm hung khí, tận dụng vật cản/công cụ hỗ trợ và kêu gọi hỗ trợ",
                    "Quay lưng bỏ chạy mất kiểm soát",
                    "Đứng sát trong tầm vung hung khí để thuyết phục",
                ], ensure_ascii=False),
                1,
                "Giữ cự ly an toàn, kiểm soát góc tiếp cận và sử dụng công cụ hỗ trợ đúng quy định là ưu tiên hàng đầu.",
            ),
            (
                "Pháp luật & Quy tắc sử dụng vũ lực",
                "Việc sử dụng võ thuật và vũ lực trong thi hành công vụ của lực lượng CAND phải tuân thủ nguyên tắc nào?",
                json.dumps([
                    "Tùy ý sử dụng ở mức cao nhất để răn đe",
                    "Phù hợp với tính chất, mức độ hành vi vi phạm, chỉ sử dụng khi cần thiết và dừng ngay khi đối tượng chấm dứt chống đối",
                    "Chỉ áp dụng khi có sự đồng ý của đối tượng",
                    "Không cần cảnh báo trước trong mọi trường hợp",
                ], ensure_ascii=False),
                1,
                "Sử dụng vũ lực phải tương xứng, cần thiết, đúng quy định pháp luật và chấm dứt ngay khi mục tiêu đạt được.",
            ),
            (
                "Quy trình đánh giá thực hành AI (DG-01)",
                "Theo bộ công cụ DG-01, thang điểm CAND–SRA gồm bao nhiêu nhóm tiêu chí và chỉ báo?",
                json.dumps([
                    "4 nhóm tiêu chí · 12 chỉ báo · 50 điểm",
                    "6 nhóm tiêu chí · 18 chỉ báo · 100 điểm",
                    "5 nhóm tiêu chí · 15 chỉ báo · 100 điểm",
                    "6 nhóm tiêu chí · 6 chỉ báo · 100 điểm",
                ], ensure_ascii=False),
                1,
                "Thang điểm CAND–SRA gồm 6 nhóm tiêu chí (15–20–15–20–15–15), 18 chỉ báo và tổng tối đa 100 điểm.",
            ),
            (
                "Quy trình đánh giá thực hành AI (DG-01)",
                "Khi một chỉ báo không thể quan sát do che khuất góc quay hoặc mất tiếng, cần xử lý theo quy tắc nào của DG-01?",
                json.dumps([
                    "Tự động chấm 0 điểm",
                    "Tự động quy đổi trọng số các chỉ báo còn lại lên 100 điểm",
                    "Ghi KĐG (Không đánh giá được), không tự quy đổi điểm tổng và tổ chức đánh giá bổ sung trước khi xác nhận chính thức",
                    "Lấy điểm trung bình cộng của AI làm điểm cuối cùng",
                ], ensure_ascii=False),
                2,
                "Theo Mục 4c của DG-01, chỉ báo thiếu minh chứng phải ghi KĐG và không được tự ý chấm 0 hay phân bổ lại trọng số.",
            ),
        ]
        cur.executemany(
            "INSERT INTO questions (topic, question, options_json, correct_index, explanation) VALUES (?, ?, ?, ?, ?)",
            default_questions,
        )

    default_settings = {
        "notify_enabled": "true",
        "study_reminder": "true",
        "allow_export": "true",
        "require_teacher_confirm": "true",
        "flag_low_confidence": "true",
        "pass_score": "80",
        "exam_question_count": "10",
        "exam_duration": "12",
        "default_password": "cand2026",
        "username_rule": "ten_hodem",
        "rubric_version": "DG-01 CAND-SRA v2.0",
    }
    for k, v in default_settings.items():
        cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))

    conn.commit()
    conn.close()


init_db()


# ==============================================================================
# LOGIC TÍNH ĐIỂM CHUẨN DG-01 & SINH PHƯƠNG ÁN HUẤN LUYỆN
# ==============================================================================
def normalize_level(raw_val: Any) -> Any:
    if raw_val is None:
        return "KDG"
    s = str(raw_val).strip().upper()
    if s in ("KDG", "KĐG", "NA", "N/A", "NONE", "NULL", ""):
        return "KDG"
    if s.startswith("MỨC ") or s.startswith("MUC "):
        s = s.split()[-1]
    try:
        lvl = int(round(float(s)))
        return max(0, min(3, lvl))
    except (TypeError, ValueError):
        return "KDG"


def level_to_score(max_score: int, level: Any) -> Optional[int]:
    if level == "KDG":
        return None
    mapping = CAND_SRA_SCORE_MAP.get(max_score)
    if mapping and level in mapping:
        return mapping[level]
    ratios = {0: 0.0, 1: 0.5, 2: 0.75, 3: 1.0}
    return int(round(max_score * ratios.get(int(level), 0.0)))


def compute_reaction_time_level(
    target_sec: Optional[float],
    actual_sec: Optional[float],
    wrong_method: bool = False,
) -> Optional[int]:
    """Quy tắc riêng Mục 4b cho chỉ báo III.1."""
    if wrong_method:
        return 0
    if target_sec is None or actual_sec is None:
        return None
    try:
        t = float(target_sec)
        a = float(actual_sec)
    except (TypeError, ValueError):
        return None
    if t <= 0 or a < 0:
        return None
    delay_ratio = (a - t) / t
    if delay_ratio <= 0.0:
        return 3
    if delay_ratio <= 0.20:
        return 2
    if delay_ratio <= 0.40:
        return 1
    return 0


def build_rule_based_training_plan(
    indicators: List[Dict[str, Any]],
    groups_summary: List[Dict[str, Any]],
    scenario: Optional[Dict[str, Any]] = None,
    ai_plan: Optional[Dict[str, Any]] = None,
    has_serious_error: bool = False,
    kdg_list: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    ai_plan = ai_plan or {}
    kdg_list = kdg_list or []

    strengths = [str(x).strip() for x in (ai_plan.get("strengths") or []) if str(x).strip()]
    weaknesses = [str(x).strip() for x in (ai_plan.get("weaknesses") or []) if str(x).strip()]
    drills: List[Dict[str, Any]] = []

    # Nếu AI đã đề xuất drills hợp lệ, chuẩn hóa trước
    for d in (ai_plan.get("drills") or []):
        if isinstance(d, dict) and str(d.get("exercise_name", "")).strip():
            targets = d.get("target_indicators") or []
            if isinstance(targets, str):
                targets = [x.strip() for x in targets.split(",") if x.strip()]
            drills.append(
                {
                    "target_indicators": targets,
                    "module_ref": str(d.get("module_ref") or "Luyện tập theo tình huống DG-01").strip(),
                    "exercise_name": str(d.get("exercise_name")).strip(),
                    "volume_frequency": str(d.get("volume_frequency") or "3 hiệp × 5 lượt/buổi").strip(),
                    "pass_criteria": str(d.get("pass_criteria") or "Đạt Mức 2–3 ổn định trên 4/5 lượt thực hiện").strip(),
                }
            )

    # Phân tích tự động điểm mạnh / điểm yếu từ 18 chỉ báo
    strong_codes = [ind for ind in indicators if ind["level"] == 3]
    weak_inds = [ind for ind in indicators if ind["level"] in (0, 1)]
    mid_inds = [ind for ind in indicators if ind["level"] == 2]

    if not strengths:
        if strong_codes:
            for ind in strong_codes[:4]:
                strengths.append(f"[{ind['code']}] {ind['name']}: đạt Mức 3 ({ind['score']}/{ind['max']}đ) — thực hiện ổn định, đúng yêu cầu.")
        elif mid_inds:
            for ind in mid_inds[:3]:
                strengths.append(f"[{ind['code']}] {ind['name']}: cơ bản đạt yêu cầu ({ind['score']}/{ind['max']}đ).")
        else:
            strengths.append("Học viên hoàn thành lượt diễn tập theo kịch bản; cần tiếp tục rèn luyện toàn diện 6 nhóm năng lực.")

    if not weaknesses:
        if weak_inds:
            for ind in weak_inds:
                detail = f" — {ind['comment']}" if ind.get("comment") else ""
                weaknesses.append(f"[{ind['code']}] {ind['name']} mới đạt Mức {ind['level']} ({ind['score']}/{ind['max']}đ){detail}")
        elif mid_inds:
            for ind in mid_inds[:3]:
                weaknesses.append(f"[{ind['code']}] {ind['name']} đạt Mức 2 ({ind['score']}/{ind['max']}đ) — cần hoàn thiện độ ổn định lên Mức 3.")
        else:
            weaknesses.append("Không phát hiện thiếu sót trọng yếu; duy trì cường độ tập luyện để giữ vững phản xạ.")

    # Bảo đảm mọi nhóm yếu (có chỉ báo Mức 0/1 hoặc < 70% điểm nhóm) đều có bài tập cụ thể
    covered_groups = set()
    for d in drills:
        for code in d.get("target_indicators", []):
            grp = str(code).split(".")[0].strip()
            if grp:
                covered_groups.add(grp)

    for grp in groups_summary:
        gcode = grp["code"]
        grp_weak = [ind for ind in indicators if ind["group"] == gcode and ind["level"] in (0, 1)]
        assessed_max = grp.get("assessed_max", 0)
        assessed_score = grp.get("score", 0)
        ratio = (assessed_score / assessed_max) if assessed_max > 0 else 1.0

        if (grp_weak or ratio < 0.75) and gcode not in covered_groups:
            tpl = TRAINING_DRILL_CATALOG.get(gcode)
            if tpl:
                target_codes = [x["code"] for x in grp_weak] or [
                    x["code"] for x in indicators if x["group"] == gcode and x["level"] != "KDG"
                ]
                drills.append(
                    {
                        "target_indicators": target_codes,
                        "module_ref": tpl["module_ref"],
                        "exercise_name": tpl["exercise_name"],
                        "volume_frequency": tpl["volume_frequency"],
                        "pass_criteria": tpl["pass_criteria"],
                    }
                )
                covered_groups.add(gcode)

    # Nếu kết quả tốt nhưng vẫn có chỉ báo Mức 2, tạo bài tập nâng cao để đẩy lên Mức 3
    if not drills:
        target_mid = [x["code"] for x in mid_inds[:3]] or ["III.1", "IV.1"]
        drills.append(
            {
                "target_indicators": target_mid,
                "module_ref": "Mô-đun '60 giây phản xạ' & Bộ tình huống ẩn",
                "exercise_name": "Bài tập củng cố nâng cao với biến số tốc độ và không gian hẹp để ổn định Mức 3",
                "volume_frequency": "2 hiệp × 5 tình huống biến thể / tuần",
                "pass_criteria": "Duy trì tổng điểm CAND–SRA ≥ 90/100 trong 2 lượt liên tiếp không phát sinh lỗi an toàn",
            }
        )

    # Quy tắc đề xuất đánh giá lại
    total_scored = sum(g["score"] for g in groups_summary)
    retest_recommended = bool(
        ai_plan.get("retest_recommended")
        or has_serious_error
        or len(kdg_list) > 0
        or len(weak_inds) >= 3
        or total_scored < 80
    )
    retest_condition = str(ai_plan.get("retest_condition") or "").strip()
    if not retest_condition:
        if has_serious_error:
            retest_condition = "Bắt buộc huấn luyện bổ sung về an toàn/quy trình nghiệp vụ và đánh giá lại sau khi giảng viên kiểm tra đạt yêu cầu."
        elif kdg_list:
            kdg_codes = ", ".join(x["code"] for x in kdg_list)
            retest_condition = f"Tổ chức đánh giá bổ sung các chỉ báo chưa đủ minh chứng ({kdg_codes}) với góc quay toàn thân và thu âm khẩu lệnh rõ."
        elif retest_recommended:
            sid_hint = scenario["scenario_id"] if scenario else "tình huống tương đương về độ khó"
            retest_condition = f"Đánh giá lại sau 1–2 tuần luyện tập bổ sung trên {sid_hint} hoặc tình huống ẩn cùng nhóm."
        else:
            retest_condition = "Không bắt buộc đánh giá lại; chuyển sang cấp độ biến số khó hơn theo kế hoạch huấn luyện."

    return {
        "strengths": strengths[:6],
        "weaknesses": weaknesses[:8],
        "drills": drills[:6],
        "retest_recommended": retest_recommended,
        "retest_condition": retest_condition,
    }


TRAINEE_POSITION_LABELS = {
    "auto": "Tự động nhận diện theo hành vi nghiệp vụ & khẩu lệnh",
    "left": "Học viên đứng bên TRÁI khung hình lúc bắt đầu video",
    "right": "Học viên đứng bên PHẢI khung hình lúc bắt đầu video",
    "center": "Học viên ở vị trí GIỮA / đối diện trực tiếp camera",
    "solo": "Tự quay 1 mình (không có bạn diễn đối kháng)",
}


def normalize_role_identification(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    pos = str(src.get("anchor_position") or "auto").strip().lower()
    if pos not in TRAINEE_POSITION_LABELS:
        pos = "auto"
    return {
        "anchor_position": pos,
        "anchor_position_label": TRAINEE_POSITION_LABELS[pos],
        "anchor_appearance": str(src.get("anchor_appearance") or "").strip(),
        "trainee_detected": str(src.get("trainee_detected") or "").strip(),
        "actor_detected": str(src.get("actor_detected") or "").strip(),
        "identification_basis": str(src.get("identification_basis") or "").strip(),
        "role_ambiguous": bool(src.get("role_ambiguous", False)),
        "ambiguity_note": str(src.get("ambiguity_note") or "").strip(),
    }


def normalize_dg01_payload(
    raw_indicators: List[Dict[str, Any]],
    method: str = "ai_video",
    scenario: Optional[Dict[str, Any]] = None,
    reaction_time_target: Optional[float] = None,
    reaction_time_actual: Optional[float] = None,
    wrong_method_for_iii1: bool = False,
    direct_levels_map: Optional[Dict[str, Any]] = None,
    ai_levels_map: Optional[Dict[str, Any]] = None,
    evidences: Optional[List[Dict[str, Any]]] = None,
    safety: Optional[Dict[str, Any]] = None,
    reconciliation: Optional[Dict[str, Any]] = None,
    raw_training_plan: Optional[Dict[str, Any]] = None,
    role_identification: Optional[Dict[str, Any]] = None,
    auto_apply_iii1_formula: bool = True,
) -> Dict[str, Any]:
    """Chuẩn hóa toàn bộ cấu trúc phiếu DG-01, tính điểm chính xác trên backend và không tự quy đổi KĐG."""
    by_code: Dict[str, Dict[str, Any]] = {}
    for item in (raw_indicators or []):
        if isinstance(item, dict) and item.get("code"):
            by_code[str(item["code"]).strip()] = item

    direct_levels_map = direct_levels_map or {}
    ai_levels_map = ai_levels_map or {}

    normalized_indicators: List[Dict[str, Any]] = []
    kdg_list: List[Dict[str, Any]] = []

    for meta in DG01_INDICATORS:
        code = meta["code"]
        src = by_code.get(code, {})
        lvl = normalize_level(src.get("level"))

        # Tự động áp dụng quy tắc Mục 4b cho III.1 nếu có đủ target & actual và được phép áp dụng
        if code == "III.1" and auto_apply_iii1_formula:
            computed_lvl = compute_reaction_time_level(
                reaction_time_target, reaction_time_actual, wrong_method=wrong_method_for_iii1
            )
            if computed_lvl is not None and lvl != "KDG":
                lvl = computed_lvl

        sc = level_to_score(meta["max"], lvl)
        kdg_reason = str(src.get("kdg_reason") or "").strip()
        if lvl == "KDG":
            if not kdg_reason:
                kdg_reason = "Thiếu minh chứng quan sát hoặc tình huống không phát sinh yếu tố đánh giá."
            kdg_list.append({"code": code, "name": meta["name"], "reason": kdg_reason})

        ai_lvl = normalize_level(src.get("ai_level")) if "ai_level" in src else (
            normalize_level(ai_levels_map[code]) if code in ai_levels_map else (lvl if method in ("ai_video", "hybrid") else None)
        )
        direct_lvl = normalize_level(src.get("direct_level")) if "direct_level" in src else (
            normalize_level(direct_levels_map[code]) if code in direct_levels_map else (lvl if method == "direct" else None)
        )

        normalized_indicators.append(
            {
                "code": code,
                "group": meta["group"],
                "name": meta["name"],
                "max": meta["max"],
                "level": lvl,
                "score": sc,
                "ai_level": ai_lvl,
                "direct_level": direct_lvl,
                "comment": str(src.get("comment") or "").strip(),
                "kdg_reason": kdg_reason,
                "timestamp_start": src.get("timestamp_start"),
                "timestamp_end": src.get("timestamp_end"),
            }
        )

    groups_summary: List[Dict[str, Any]] = []
    total_score = 0
    assessed_max_total = 0
    for grp in DG01_GROUPS:
        g_inds = [x for x in normalized_indicators if x["group"] == grp["code"]]
        g_score = sum(int(x["score"]) for x in g_inds if x["score"] is not None)
        g_assessed_max = sum(int(x["max"]) for x in g_inds if x["score"] is not None)
        g_kdg_count = sum(1 for x in g_inds if x["level"] == "KDG")
        total_score += g_score
        assessed_max_total += g_assessed_max
        groups_summary.append(
            {
                "code": grp["code"],
                "name": f"{grp['code']}. {grp['name']}",
                "short_name": grp["name"],
                "score": g_score,
                "max": grp["max"],
                "assessed_max": g_assessed_max,
                "kdg_count": g_kdg_count,
                "comment": "; ".join(
                    f"[{x['code']}] {x['comment']}" for x in g_inds if x.get("comment")
                )[:240],
            }
        )

    # Chuẩn hóa minh chứng (Mục C)
    norm_evidences: List[Dict[str, Any]] = []
    for ev in (evidences or []):
        if isinstance(ev, dict) and (ev.get("behavior") or ev.get("indicator_code")):
            norm_evidences.append(
                {
                    "indicator_code": str(ev.get("indicator_code") or "").strip(),
                    "timestamp_start": ev.get("timestamp_start"),
                    "timestamp_end": ev.get("timestamp_end"),
                    "behavior": str(ev.get("behavior") or "").strip(),
                    "source": str(ev.get("source") or ("Video/AI" if method != "direct" else "Trực tiếp")).strip(),
                    "comment": str(ev.get("comment") or "").strip(),
                }
            )
    if not norm_evidences:
        for ind in normalized_indicators:
            if ind.get("comment") or ind.get("timestamp_start") is not None:
                norm_evidences.append(
                    {
                        "indicator_code": ind["code"],
                        "timestamp_start": ind.get("timestamp_start"),
                        "timestamp_end": ind.get("timestamp_end"),
                        "behavior": ind.get("comment") or f"Biểu hiện chỉ báo {ind['code']} ({ind['name']})",
                        "source": "Video/AI" if method != "direct" else "Trực tiếp",
                        "comment": f"Đạt Mức {ind['level']}" if ind["level"] != "KDG" else f"KĐG: {ind['kdg_reason']}",
                    }
                )

    # Chuẩn hóa an toàn & sai sót nghiêm trọng (Mục D)
    safety = safety or {}
    norm_safety = {
        "has_incident": bool(safety.get("has_incident", False)),
        "detail": str(safety.get("detail") or "").strip(),
        "action_taken": str(safety.get("action_taken") or "").strip(),
        "need_report": bool(safety.get("need_report", False)),
        "serious_error_note": str(safety.get("serious_error_note") or "").strip(),
        "note": str(safety.get("note") or "").strip(),
    }
    has_serious_error = bool(norm_safety["has_incident"] or norm_safety["need_report"] or norm_safety["serious_error_note"])

    # Chuẩn hóa đối chiếu (Mục Đ)
    reconciliation = reconciliation or {}
    diffs = list(reconciliation.get("diffs") or [])
    if not diffs:
        for ind in normalized_indicators:
            d_lvl = ind.get("direct_level")
            a_lvl = ind.get("ai_level")
            c_lvl = ind.get("level")
            if d_lvl is not None and a_lvl is not None and str(d_lvl) != str(a_lvl):
                diffs.append(
                    {
                        "indicator_code": ind["code"],
                        "direct_result": f"Mức {d_lvl}" if d_lvl != "KDG" else "KĐG",
                        "ai_result": f"Mức {a_lvl}" if a_lvl != "KDG" else "KĐG",
                        "confirmed_result": f"Mức {c_lvl}" if c_lvl != "KDG" else "KĐG",
                        "timestamp": f"{ind['timestamp_start']}s" if ind.get("timestamp_start") is not None else "",
                    }
                )
            elif a_lvl is not None and str(a_lvl) != str(c_lvl):
                diffs.append(
                    {
                        "indicator_code": ind["code"],
                        "direct_result": "Giảng viên điều chỉnh",
                        "ai_result": f"Mức {a_lvl}" if a_lvl != "KDG" else "KĐG",
                        "confirmed_result": f"Mức {c_lvl}" if c_lvl != "KDG" else "KĐG",
                        "timestamp": f"{ind['timestamp_start']}s" if ind.get("timestamp_start") is not None else "",
                    }
                )

    norm_reconciliation = {
        "diffs": diffs,
        "ai_proposed_summary": str(reconciliation.get("ai_proposed_summary") or "").strip(),
        "instructor_adjustments": str(reconciliation.get("instructor_adjustments") or "").strip(),
        "adjustment_reason": str(reconciliation.get("adjustment_reason") or "").strip(),
        "reviewer_name": str(reconciliation.get("reviewer_name") or "").strip(),
    }

    training_plan = build_rule_based_training_plan(
        normalized_indicators,
        groups_summary,
        scenario=scenario,
        ai_plan=raw_training_plan,
        has_serious_error=has_serious_error,
        kdg_list=kdg_list,
    )

    has_kdg = len(kdg_list) > 0
    return {
        "schema_version": "DG-01-CAND-SRA-2.0",
        "method": method,
        "method_label": METHOD_LABELS.get(method, METHOD_LABELS["ai_video"]),
        "total_score": total_score,
        "assessed_max": assessed_max_total,
        "has_kdg": has_kdg,
        "kdg_list": kdg_list,
        "is_complete_evidence": not has_kdg,
        "has_serious_error": has_serious_error,
        "groups": groups_summary,
        "indicators": normalized_indicators,
        "evidences": norm_evidences[:30],
        "safety": norm_safety,
        "reconciliation": norm_reconciliation,
        "training_plan": training_plan,
        "role_identification": normalize_role_identification(role_identification),
    }


# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================
class LoginRequest(BaseModel):
    role: str
    username: str
    password: str


class CreateUserRequest(BaseModel):
    name: str
    username: str
    password: str = "cand2026"
    role: str = "User"
    unit: str = ""


class BulkUsersRequest(BaseModel):
    users: List[CreateUserRequest]


class ResetPasswordRequest(BaseModel):
    new_password: str = "cand2026"


class UpdateVideoRequest(BaseModel):
    title: str
    category: str
    level: str = "Bài giảng"
    duration: str = "Video tải lên"
    desc: str = ""


class CreateQuestionItem(BaseModel):
    topic: str = "Kiến thức chung"
    question: str
    options: List[str]
    correct_index: int = 0
    explanation: str = ""


class BulkQuestionsRequest(BaseModel):
    questions: List[CreateQuestionItem]


class TopicConfigRequest(BaseModel):
    old_topic: Optional[str] = None
    topic: str
    description: str = ""
    question_count: int = 10
    duration_minutes: int = 12
    pass_score: int = 80
    weight: int = 2
    tone: str = "blue"
    enabled: bool = True


class RenameTopicRequest(BaseModel):
    old_topic: str
    new_topic: str


class SubmitExamRequest(BaseModel):
    username: str
    user_name: str
    title: str
    duration_minutes: int = 12
    questions_count: int
    correct_count: int
    score: int


class DirectAssessmentRequest(BaseModel):
    code: str
    name: str
    unit: str = ""
    assessment_date: str
    topic: str
    scenario_id: str = ""
    scenario_version: str = "v1.0"
    evaluator_name: str = ""
    objective: str = ""
    data_limitations: str = ""
    note: str = ""
    reaction_time_target: Optional[float] = None
    reaction_time_actual: Optional[float] = None
    wrong_method_for_iii1: bool = False
    indicators: List[Dict[str, Any]]
    evidences: List[Dict[str, Any]] = []
    safety: Dict[str, Any] = {}
    status: str = "success"


class UpdateRecordRequest(BaseModel):
    score: Optional[int] = None
    status: Optional[str] = None
    note: Optional[str] = None
    evaluator_name: Optional[str] = None
    objective: Optional[str] = None
    data_limitations: Optional[str] = None
    reaction_time_target: Optional[float] = None
    reaction_time_actual: Optional[float] = None
    wrong_method_for_iii1: Optional[bool] = False
    auto_apply_iii1_formula: Optional[bool] = False
    dg01: Optional[Dict[str, Any]] = None


class SettingsUpdateRequest(BaseModel):
    settings: Dict[str, str]


# ==============================================================================
# HELPER FUNCTIONS & GEMINI AI GRADING (DG-01)
# ==============================================================================
def ensure_topic_exists(conn: sqlite3.Connection, topic_name: str) -> None:
    clean = topic_name.strip() or "Kiến thức chung"
    conn.execute(
        """
        INSERT OR IGNORE INTO topic_configs (topic, description, question_count, duration_minutes, pass_score, weight, tone, enabled)
        VALUES (?, ?, 10, 12, 80, 2, 'blue', 1)
        """,
        (clean, f"Chuyên đề kiểm tra kiến thức: {clean}"),
    )


def parse_gemini_json(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def serialize_record_row(r: sqlite3.Row) -> Dict[str, Any]:
    dg01_raw = {}
    try:
        dg01_raw = json.loads(r["dg01_json"] or "{}") if "dg01_json" in r.keys() else {}
    except Exception:
        dg01_raw = {}

    criteria = []
    try:
        criteria = json.loads(r["criteria_json"] or "[]")
    except Exception:
        criteria = []

    return {
        "id": r["id"],
        "code": r["code"],
        "name": r["name"],
        "unit": r["unit"],
        "topic": r["topic"],
        "date": r["assessment_date"],
        "score": r["score"],
        "status": r["status"],
        "note": r["note"],
        "criteria": criteria,
        "confidence": r["confidence"],
        "video_url": r["video_url"],
        "created_at": r["created_at"],
        "scenario_id": r["scenario_id"] if "scenario_id" in r.keys() else "",
        "scenario_version": r["scenario_version"] if "scenario_version" in r.keys() else "v1.0",
        "method": r["method"] if "method" in r.keys() else "ai_video",
        "evaluator_name": r["evaluator_name"] if "evaluator_name" in r.keys() else "",
        "objective": r["objective"] if "objective" in r.keys() else "",
        "data_limitations": r["data_limitations"] if "data_limitations" in r.keys() else "",
        "reaction_time_target": r["reaction_time_target"] if "reaction_time_target" in r.keys() else None,
        "reaction_time_actual": r["reaction_time_actual"] if "reaction_time_actual" in r.keys() else None,
        "dg01": dg01_raw,
        "record_validity": r["record_validity"] if "record_validity" in r.keys() else ("confirmed" if r["status"] == "success" else "pending"),
        "has_serious_error": bool(r["has_serious_error"]) if "has_serious_error" in r.keys() else False,
    }


def build_dg01_gemini_prompt(
    topic: str,
    note: str,
    scenario: Optional[Dict[str, Any]],
    reaction_time_target: Optional[float],
    data_limitations: str,
    trainee_position: str = "auto",
    trainee_appearance: str = "",
) -> str:
    indicators_spec = "\n".join(
        f"- {ind['code']} ({ind['name']} — tối đa {ind['max']}đ): {ind['observable']}"
        for ind in DG01_INDICATORS
    )

    pos_key = trainee_position if trainee_position in TRAINEE_POSITION_LABELS else "auto"
    pos_label = TRAINEE_POSITION_LABELS[pos_key]
    app_clean = trainee_appearance.strip()

    if pos_key == "solo":
        anchor_instruction = f"""
CHẾ ĐỘ TỰ QUAY 1 MÌNH (SOLO — KHÔNG CÓ BẠN DIỄN ĐỐI KHÁNG):
- Người duy nhất thực hiện động tác trong khung hình CHÍNH LÀ HỌC VIÊN (có thể mặc thường phục).
- Đặc điểm trang phục cán bộ/học viên khai báo: "{app_clean or 'Không khai báo thêm'}".
- Đánh giá các chỉ báo có thể quan sát trên động tác đơn (tư thế thủ, bộ pháp né/đỡ, tốc độ phát đòn, độ chính xác kỹ thuật, trình tự, khẩu lệnh V.2 nếu có âm thanh, giữ thăng bằng).
- Đối với các chỉ báo bắt buộc phải có tương tác đối kháng trực tiếp mới đo được mà video 1 mình không thể hiện rõ (ví dụ II.3, V.3 hoặc mốc kích thích III.1 nếu không có tín hiệu kích thích), hãy gán "KDG" kèm kdg_reason giải thích rõ là video tự quay 1 mình.
"""
    else:
        anchor_instruction = f"""
QUY TẮC NHẬN DIỆN VAI TRÒ 3 TẦNG (KHÔNG PHỤ THUỘC QUÂN PHỤC):
Học viên trong video nộp có thể mặc THƯỜNG PHỤC (áo phông, đồ thể thao, áo khoác...) và đứng ở vị trí KHÁC so với video mẫu. Tuyệt đối KHÔNG dùng quân phục hay mặc định vị trí trái/phải của video mẫu để nhận diện. Xác định đúng người cần chấm theo thứ tự ưu tiên sau:
1. TẦNG 1 — NEO NHẬN DIỆN CÁN BỘ KHAI BÁO (ưu tiên cao nhất nếu có):
   - Vị trí Học viên lúc bắt đầu video: {pos_label}
   - Đặc điểm trang phục / dấu hiệu nhận diện Học viên: "{app_clean or 'Không khai báo — chuyển sang Tầng 2'}"
   - Nếu có neo vị trí hoặc đặc điểm trang phục khớp rõ ràng trong khung hình, bám sát đúng cá nhân đó xuyên suốt video kể cả khi hai người di chuyển, giằng co đổi chỗ.
2. TẦNG 2 — CHỮ KÝ HÀNH VI NGHIỆP VỤ & KHẨU LỆNH (dùng khi chọn Tự động hoặc để kiểm chứng chéo):
   - ĐỐI TƯỢNG (Actor — KHÔNG phải người cần chấm): là người khởi phát hành vi gây hấn, chỉ tay khiêu khích, chửi bới, tiến vào áp sát đe dọa hoặc chủ động tung đòn đấm/đá/xô đẩy đầu tiên.
   - HỌC VIÊN (Trainee — NGƯỜI CẦN CHẤM ĐIỂM): là người giữ thế thủ cảnh giác, mở lòng bàn tay ra hiệu lệnh dừng, phát khẩu lệnh nghiệp vụ CAND ("Đứng yên!", "Yêu cầu chấp hành!", "Lùi lại!"), thực hiện chuỗi Né/Đỡ -> Phản công/Khống chế -> Tái lập khoảng cách an toàn.
3. TẦNG 3 — TỰ KHAI BÁO KIỂM CHỨNG BẮT BUỘC:
   - Phải điền đầy đủ đối tượng "role_identification" mô tả lại màu áo/trang phục thực tế, vị trí lúc bắt đầu và căn cứ xác định Học viên để giảng viên kiểm tra trong 2 giây.
   - Nếu hai người mặc đồ quá giống nhau, video không có tiếng và hành vi mập mờ khó chắc chắn ai là Học viên, đặt "role_ambiguous": true, giải thích rõ trong "ambiguity_note" và hạ confidence tương ứng.
"""

    scenario_block = "Không chọn mã tình huống cố định từ kho JSONL; hãy phân tích trực tiếp theo nội dung thực hành."
    if scenario:
        rubric_str = json.dumps(scenario.get("active_rubric", {}), ensure_ascii=False, indent=2)
        timeline_str = json.dumps(scenario.get("active_timeline", []), ensure_ascii=False, indent=2)
        timing_str = json.dumps(scenario.get("active_timing", {}), ensure_ascii=False)
        char_desc = scenario.get("character_desc") or {}
        err_list = "\n".join(f"  * {e}" for e in (scenario.get("common_errors") or []))
        scenario_block = f"""
KỊCH BẢN MẪU THAM KHẢO TỪ KHO DỮ LIỆU JSONL:
(LƯU Ý QUAN TRỌNG: Bố cục đứng trái/phải hoặc trang phục trong mô tả dưới đây chỉ thuộc video mẫu tham khảo; khi chấm video học viên nộp, chỉ lấy CHUẨN HÀNH VI, RUBRIC VÀ MỐC PHẢN ỨNG, KHÔNG ép vị trí đứng theo video mẫu.)
- Mã tình huống: {scenario.get('scenario_id')} ({scenario.get('group_name')} — {scenario.get('px_folder')})
- Loại hung khí / bối cảnh: {scenario.get('weapon_type')}
- Vai trò hành vi chuẩn trong kịch bản mẫu:
  * Hành vi chuẩn Học viên (Trainee): {char_desc.get('trainee') or 'Phòng thủ, phát khẩu lệnh, né đỡ và khống chế'}
  * Hành vi Đối tượng (Actor): {char_desc.get('actor') or 'Khiêu khích, áp sát và tấn công trước'}
- Mốc thời gian chuẩn tham khảo: {timing_str}
- Diễn biến 6 giai đoạn chuẩn:
{timeline_str}
- Rubric 17 chỉ báo chi tiết của tình huống:
{rubric_str}
- Lỗi sai thường gặp cần soi kỹ:
{err_list or '  * Chưa có danh sách lỗi mẫu'}
"""

    target_hint = f"{reaction_time_target} giây" if reaction_time_target is not None else "Theo mốc chuẩn kịch bản (thường 0.5 giây)"

    return f"""
Bạn là Hệ thống AI hỗ trợ đánh giá thực hành Võ thuật Công an nhân dân (CAND) theo Bộ công cụ DG-01 (thang CAND–SRA 100 điểm, 6 nhóm, 17 chỉ báo).

THÔNG TIN PHIÊN ĐÁNH GIÁ:
- Nội dung thực hành: "{topic}"
- Thời gian phản ứng mục tiêu: {target_hint}
- Hạn chế dữ liệu cán bộ ghi nhận: "{data_limitations or 'Không có'}"
- Ghi chú cán bộ: "{note or 'Không có'}"

{anchor_instruction}

{scenario_block}

NGUYÊN TẮC BẮT BUỘC CỦA DG-01:
1. Chấm dựa trên MINH CHỨNG QUAN SÁT ĐƯỢC trong video (kèm mốc giây bắt đầu – kết thúc) đối với đúng cá nhân HỌC VIÊN đã xác định ở trên.
2. Phân biệt rõ năng lực kỹ thuật (Nhóm IV) và năng lực lựa chọn phương án (Nhóm II).
3. Quy ước 4 mức biểu hiện cho từng chỉ báo trong 17 chỉ báo:
   - level = 0: Không thể hiện yêu cầu, sai trọng yếu hoặc không đạt.
   - level = 1: Đạt một phần; thiếu sót rõ rệt, cần điều chỉnh đáng kể.
   - level = 2: Cơ bản đạt; còn thiếu sót nhỏ nhưng không làm thay đổi căn bản tính phù hợp.
   - level = 3: Đạt đầy đủ yêu cầu; chính xác, phù hợp và ổn định.
   - level = "KDG": CHỈ dùng khi không thể quan sát/đo lường (che khuất, mất tiếng không nghe được khẩu lệnh V.2, video solo thiếu bạn diễn, hoặc kịch bản không xuất hiện yếu tố thay đổi cho II.3 / V.3). Khi gán "KDG", bắt buộc ghi rõ kdg_reason.
4. Nếu video không có người thực hiện động tác võ thuật, quá tối hoặc bị che khuất nặng, đặt confidence < 50 và gán "KDG" cho các chỉ báo không quan sát được.
5. Không suy diễn trạng thái tâm lý hay kết luận vi phạm pháp lý; chỉ nêu hành vi quan sát được và gắn cảnh báo an toàn nếu thấy dấu hiệu nguy hiểm.
6. Đề xuất PHƯƠNG ÁN HUẤN LUYỆN CẢI THIỆN TRÌNH ĐỘ cụ thể, nhắm thẳng vào các chỉ báo đạt Mức 0, Mức 1 (hoặc Mức 2 cần nâng chuẩn), gắn với các mô-đun: Ngân hàng 90 tình huống, Ma trận biến số, Bộ tình huống ẩn, Mô-đun '60 giây phản xạ', Thư viện huấn luyện.

DANH SÁCH 17 CHỈ BÁO BẮT BUỘC PHẢI TRẢ VỀ ĐẦY ĐỦ:
{indicators_spec}

TRẢ VỀ DUY NHẤT 1 ĐỐI TƯỢNG JSON HỢP LỆ THEO ĐÚNG CẤU TRÚC SAU:
{{
  "confidence": 86,
  "role_identification": {{
    "trainee_detected": "Mô tả trang phục thực tế (màu áo, quần), vị trí đứng lúc bắt đầu và hành vi đặc trưng của người AI xác định là Học viên",
    "actor_detected": "Mô tả trang phục thực tế và vị trí của người đóng vai Đối tượng (hoặc 'Không có - chế độ tự quay 1 mình')",
    "identification_basis": "Căn cứ xác định vai trò (khớp neo vị trí/trang phục, khẩu lệnh, trình tự phòng thủ)",
    "role_ambiguous": false,
    "ambiguity_note": ""
  }},
  "data_limitations_detected": "Ghi rõ nếu có che khuất, mờ, mất tiếng; nếu tốt ghi 'Hình ảnh và góc quay rõ ràng'",
  "reaction_timing": {{
    "t_stimulus_sec": 2.8,
    "t_response_sec": 3.2,
    "reaction_time_actual": 0.4,
    "wrong_method_flag": false,
    "timing_note": "Mô tả mốc kích thích và hành vi phản ứng đầu tiên"
  }},
  "indicators": [
    {{
      "code": "I.1",
      "level": 3,
      "kdg_reason": "",
      "timestamp_start": 0.0,
      "timestamp_end": 2.0,
      "comment": "Nhận xét ngắn gọn gắn hành vi cụ thể"
    }}
  ],
  "evidences": [
    {{
      "indicator_code": "III.1",
      "timestamp_start": 2.8,
      "timestamp_end": 3.2,
      "behavior": "Mô tả cụ thể hành vi quan sát được trong video",
      "source": "Video/AI",
      "comment": "Nhận định đối chiếu chỉ báo"
    }}
  ],
  "safety": {{
    "has_incident": false,
    "detail": "",
    "action_taken": "",
    "need_report": false,
    "serious_error_note": ""
  }},
  "training_plan": {{
    "strengths": ["Điểm mạnh 1", "Điểm mạnh 2"],
    "weaknesses": ["Hạn chế 1 cần khắc phục"],
    "drills": [
      {{
        "target_indicators": ["III.1", "IV.1"],
        "module_ref": "Mô-đun '60 giây phản xạ'",
        "exercise_name": "Tên bài tập rèn luyện cụ thể",
        "volume_frequency": "3 hiệp × 60 giây, 4 buổi/tuần",
        "pass_criteria": "Tiêu chí hoàn thành cụ thể"
      }}
    ],
    "retest_recommended": false,
    "retest_condition": "Điều kiện hoặc tình huống đánh giá lại nếu cần"
  }},
  "summary_note": "Nhận xét tổng hợp chuyên môn ngắn gọn, khách quan theo DG-01."
}}
"""


def guess_video_mime_type(video_path: Path) -> str:
    ext_map = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".3gp": "video/3gpp",
    }
    ext = video_path.suffix.lower()
    if ext in ext_map:
        return ext_map[ext]
    guessed, _ = mimetypes.guess_type(str(video_path))
    return guessed or "video/mp4"


def prepare_inline_video_bytes(video_path: Path, max_bytes: int = 19 * 1024 * 1024) -> tuple[bytes, str]:
    """Đọc byte video để gửi trực tiếp (dùng cho Vertex AI Express Mode AQ.*). Tự nén bằng ffmpeg nếu vượt 19MB."""
    file_size = video_path.stat().st_size
    mime_type = guess_video_mime_type(video_path)
    if file_size <= max_bytes:
        return video_path.read_bytes(), mime_type

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-i", str(video_path),
                    "-vf", "scale='min(640,iw)':-2",
                    "-r", "12",
                    "-c:v", "libx264", "-crf", "30", "-preset", "veryfast",
                    "-c:a", "aac", "-b:a", "64k",
                    str(tmp_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            if tmp_path.exists() and tmp_path.stat().st_size <= max_bytes:
                return tmp_path.read_bytes(), "video/mp4"
        except Exception:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)

    size_mb = file_size / (1024 * 1024)
    raise HTTPException(
        status_code=413,
        detail=(
            f"Video dung lượng {size_mb:.1f} MB vượt giới hạn gửi trực tiếp (~19 MB) của khóa Vertex AI (AQ.*). "
            "Hãy cắt ngắn/nén video xuống dưới 19 MB, cài ffmpeg, hoặc dùng khóa Google AI Studio (AIzaSy...) để tải video lớn."
        ),
    )


def _call_gemini_rest_v1beta(
    api_key: str,
    model_name: str,
    video_path: Path,
    prompt: str,
):
    """Gọi trực tiếp REST API v1beta qua header x-goog-api-key (chuẩn cURL của Google AI Studio cho khóa AQ.* miễn phí)."""
    video_bytes, mime_type = prepare_inline_video_bytes(video_path)
    b64_video = base64.b64encode(video_bytes).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": mime_type, "data": b64_video}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.2,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as he:
        err_detail = he.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {he.code}: {err_detail}") from he

    parsed = json.loads(raw_body)
    candidates = parsed.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini không trả về candidates: {raw_body[:400]}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text_out = "".join(str(p.get("text", "")) for p in parts).strip()
    if not text_out:
        raise RuntimeError(f"Phản hồi Gemini trống: {raw_body[:400]}")

    class _RestResponse:
        text = text_out

    return _RestResponse()


def _call_gemini_single_attempt(
    mode: str,
    api_key: str,
    model_name: str,
    video_path: Path,
    prompt: str,
):
    """Thực hiện 1 lượt gọi Gemini theo từng chế độ xác thực cụ thể."""
    if mode == "ai_studio_rest_v1beta":
        return _call_gemini_rest_v1beta(
            api_key=api_key,
            model_name=model_name,
            video_path=video_path,
            prompt=prompt,
        )

    uploaded_file = None
    client = None
    try:
        if mode == "ai_studio_v1beta":
            # Truyền rõ vertexai=False để SDK không tự chuyển khóa AQ.* sang Vertex AI (aiplatform.googleapis.com)
            client = genai.Client(
                vertexai=False,
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            video_bytes, mime_type = prepare_inline_video_bytes(video_path)
            contents = [types.Part.from_bytes(data=video_bytes, mime_type=mime_type), prompt]
        elif mode == "ai_studio_inline":
            client = genai.Client(vertexai=False, api_key=api_key)
            video_bytes, mime_type = prepare_inline_video_bytes(video_path)
            contents = [types.Part.from_bytes(data=video_bytes, mime_type=mime_type), prompt]
        elif mode == "vertex_ai_v1":
            client = genai.Client(
                vertexai=True,
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1"),
            )
            video_bytes, mime_type = prepare_inline_video_bytes(video_path)
            contents = [types.Part.from_bytes(data=video_bytes, mime_type=mime_type), prompt]
        elif mode == "vertex_ai_v1beta1":
            client = genai.Client(vertexai=True, api_key=api_key)
            video_bytes, mime_type = prepare_inline_video_bytes(video_path)
            contents = [types.Part.from_bytes(data=video_bytes, mime_type=mime_type), prompt]
        else:  # ai_studio_files
            client = genai.Client(vertexai=False, api_key=api_key)
            uploaded_file = client.files.upload(file=str(video_path))
            for _ in range(60):
                file_info = client.files.get(name=uploaded_file.name)
                state_name = getattr(file_info.state, "name", str(file_info.state))
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise HTTPException(status_code=500, detail="Gemini File API xử lý video thất bại.")
                time.sleep(2)
            contents = [uploaded_file, prompt]

        return client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
    finally:
        if uploaded_file is not None and client is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
EXCLUDED_MODEL_TOKENS = ("-tts", "embedding", "imagen", "veo", "aqa", "bisect", "native-audio", "live-", "customtools", "-pro")


def is_supported_multimodal_model(short_name: str) -> bool:
    low = short_name.lower()
    if not low.startswith("gemini-"):
        return False
    return not any(tok in low for tok in EXCLUDED_MODEL_TOKENS)


def discover_available_gemini_models(api_key: str) -> List[str]:
    """Tự động truy vấn danh sách model Gemini Flash đa phương thức khả dụng trên bậc miễn phí."""
    url = "https://generativelanguage.googleapis.com/v1beta/models"
    req = urllib.request.Request(
        url,
        headers={"x-goog-api-key": api_key},
        method="GET",
    )
    candidates: List[str] = []
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("models") or []:
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            raw_name = str(item.get("name") or "").strip()
            short_name = raw_name.replace("models/", "", 1) if raw_name.startswith("models/") else raw_name
            if is_supported_multimodal_model(short_name):
                candidates.append(short_name)
    except Exception:
        pass

    for builtin in (
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.8-flash",
        "gemini-flash-latest",
    ):
        if builtin not in candidates:
            candidates.append(builtin)

    preferred_prefixes = (
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.8-flash",
        "gemini-flash-latest",
        "gemini-3",
    )
    ranked: List[str] = []
    for pref in preferred_prefixes:
        for m in candidates:
            if m.startswith(pref) and m not in ranked:
                ranked.append(m)
    for m in candidates:
        if m not in ranked:
            ranked.append(m)
    return ranked


def grade_video_with_gemini_dg01(
    video_path: Path,
    topic: str,
    note: str,
    scenario: Optional[Dict[str, Any]] = None,
    reaction_time_target: Optional[float] = None,
    data_limitations: str = "",
    trainee_position: str = "auto",
    trainee_appearance: str = "",
) -> Dict[str, Any]:
    api_key = resolve_gemini_api_key()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Chưa cấu hình GEMINI_API_KEY (trong biến môi trường hoặc file .env cạnh grader_api.py).",
        )

    key_mode = detect_key_mode(api_key)
    primary_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    force_vertex = os.environ.get("GEMINI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")

    prompt = build_dg01_gemini_prompt(
        topic=topic,
        note=note,
        scenario=scenario,
        reaction_time_target=reaction_time_target,
        data_limitations=data_limitations,
        trainee_position=trainee_position,
        trainee_appearance=trainee_appearance,
    )

    if force_vertex:
        attempt_modes = ["vertex_ai_v1", "vertex_ai_v1beta1"]
    elif api_key.startswith("AQ."):
        # Khóa AQ.* trên Google AI Studio miễn phí chỉ dùng cổng REST v1beta (không đẩy sang Vertex AI trả phí)
        attempt_modes = ["ai_studio_rest_v1beta"]
    else:
        attempt_modes = ["ai_studio_files", "ai_studio_rest_v1beta"] if HAS_GENAI else ["ai_studio_rest_v1beta"]

    def _try_with_model(target_model: str):
        errs: List[str] = []
        for mode in attempt_modes:
            try:
                res = _call_gemini_single_attempt(
                    mode=mode,
                    api_key=api_key,
                    model_name=target_model,
                    video_path=video_path,
                    prompt=prompt,
                )
                return res, errs
            except HTTPException as http_ex:
                if http_ex.status_code == 413:
                    raise
                errs.append(f"[{mode}] {http_ex.detail}")
            except Exception as exc:
                err_str = str(exc)
                # Nếu gặp 503 quá tải tạm thời, thử lại 3 nhịp (2s -> 4s -> 6s) trên chính model đó
                for wait_sec in (2.0, 4.0, 6.0):
                    if "503" not in err_str and "UNAVAILABLE" not in err_str:
                        break
                    time.sleep(wait_sec)
                    try:
                        res = _call_gemini_single_attempt(
                            mode=mode,
                            api_key=api_key,
                            model_name=target_model,
                            video_path=video_path,
                            prompt=prompt,
                        )
                        return res, errs
                    except Exception as retry_exc:
                        err_str = str(retry_exc)
                errs.append(f"[{mode}] {err_str}")
                if mode == "ai_studio_rest_v1beta" and any(k in err_str for k in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                    break
        return None, errs

    used_model = primary_model
    response, attempt_errors = _try_with_model(primary_model)

    # Tự động chuyển sang các model Flash dự phòng khả dụng nếu model chính gặp 404, 503 hoặc 429
    if response is None and any(k in e for e in attempt_errors for k in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
        discovered = [m for m in discover_available_gemini_models(api_key) if m != primary_model]
        for alt_model in discovered[:3]:
            response, alt_errors = _try_with_model(alt_model)
            if response is not None:
                used_model = alt_model
                break
            attempt_errors.extend([f"({alt_model}) {x}" for x in alt_errors])

    if response is None:
        combined = " | ".join(attempt_errors)
        if "503" in combined or "UNAVAILABLE" in combined:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Máy chủ Gemini AI ({used_model}) đang quá tải tạm thời (503 High Demand). "
                    "Khóa API của bạn vẫn hợp lệ — vui lòng đợi 15–30 giây rồi bấm Phân tích Video AI lại. "
                    f"Chi tiết: {combined[:600]}"
                ),
            )
        if "429" in combined or "RESOURCE_EXHAUSTED" in combined:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Khóa API đã hết hạn mức miễn phí trong ngày trên model ({used_model}). "
                    "Vui lòng đợi hạn mức đặt lại hoặc chuyển sang khóa API khác trong .env. "
                    f"Chi tiết: {combined[:600]}"
                ),
            )
        if "401" in combined or "403" in combined or "UNAUTHENTICATED" in combined or "API_KEY_INVALID" in combined:
            raise HTTPException(
                status_code=401,
                detail=(
                    f"Khóa API ({key_mode}) bị Google từ chối xác thực. "
                    "Hãy kiểm tra lại GEMINI_API_KEY trong .env và quyền Generative Language API. "
                    f"Chi tiết: {combined[:600]}"
                ),
            )
        raise HTTPException(
            status_code=502,
            detail=f"Lỗi khi gọi Gemini AI ({used_model}): {combined[:600]}",
        )

    data = parse_gemini_json(response.text)
    confidence = max(0, min(100, int(round(float(data.get("confidence", 80))))))
    timing = data.get("reaction_timing") or {}
    actual_rt = timing.get("reaction_time_actual")
    try:
        actual_rt = round(float(actual_rt), 2) if actual_rt is not None else None
    except (TypeError, ValueError):
        actual_rt = None

    raw_role = data.get("role_identification") if isinstance(data.get("role_identification"), dict) else {}
    role_identification = normalize_role_identification({
        **raw_role,
        "anchor_position": trainee_position,
        "anchor_appearance": trainee_appearance,
    })

    return {
        "raw_indicators": data.get("indicators") or [],
        "evidences": data.get("evidences") or [],
        "safety": data.get("safety") or {},
        "training_plan": data.get("training_plan") or {},
        "role_identification": role_identification,
        "confidence": confidence,
        "data_limitations_detected": str(data.get("data_limitations_detected") or "").strip(),
        "reaction_time_actual": actual_rt,
        "wrong_method_flag": bool(timing.get("wrong_method_flag", False)),
        "timing_detail": timing,
        "summary_note": str(data.get("summary_note") or "").strip(),
        "model_used": used_model,
    }


# ==============================================================================
# ROUTES
# ==============================================================================
@app.get("/")
def serve_frontend():
    html_file = BASE_DIR / "WEB APP 2026.html"
    if html_file.exists():
        return FileResponse(str(html_file))
    return {"status": "ok", "message": "Võ thuật CAND DG-01 API đang hoạt động."}


@app.get("/api/health")
def health_check():
    api_key = resolve_gemini_api_key()
    key_mode = detect_key_mode(api_key)
    has_key = bool(api_key)
    return {
        "status": "online",
        "ai_ready": has_key,
        "key_mode": key_mode,
        "model": os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        "rubric": "DG-01 CAND-SRA (17 chỉ báo / 100 điểm)",
        "scenarios_count": len(SCENARIOS_CACHE),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/scenarios")
def list_scenarios(reload: bool = False):
    global SCENARIOS_CACHE
    if reload:
        SCENARIOS_CACHE = load_scenarios_from_disk()
    return {
        "count": len(SCENARIOS_CACHE),
        "scenarios": list(SCENARIOS_CACHE.values()),
    }


@app.get("/api/dg01/schema")
def get_dg01_schema():
    return {
        "groups": DG01_GROUPS,
        "indicators": DG01_INDICATORS,
        "score_map": CAND_SRA_SCORE_MAP,
        "methods": METHOD_LABELS,
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (payload.username.strip(),)
    ).fetchone()
    conn.close()

    if not row or row["password"] != payload.password:
        raise HTTPException(status_code=401, detail="Tên đăng nhập hoặc mật khẩu không chính xác.")
    if row["status"] != "active":
        raise HTTPException(status_code=403, detail="Tài khoản này hiện đang bị khóa.")
    if row["role"].lower() != payload.role.lower():
        raise HTTPException(
            status_code=403,
            detail=f"Tài khoản thuộc phân quyền {row['role']}, không khớp với chế độ đăng nhập đã chọn.",
        )

    return {
        "id": row["id"],
        "name": row["name"],
        "username": row["username"],
        "role": row["role"].lower(),
        "unit": row["unit"],
    }


@app.get("/api/bootstrap")
def get_bootstrap_data():
    conn = get_db()
    users = [
        {
            "id": r["id"],
            "name": r["name"],
            "username": r["username"],
            "role": r["role"],
            "unit": r["unit"],
            "status": r["status"],
            "initial": (r["name"].split()[-1][0].upper() if r["name"].strip() else "U"),
        }
        for r in conn.execute("SELECT * FROM users ORDER BY id DESC").fetchall()
    ]

    videos = [
        {
            "id": r["id"],
            "title": r["title"],
            "category": r["category"],
            "duration": r["duration"],
            "views": r["views"],
            "level": r["level"],
            "tag": r["tag"],
            "tone": r["tone"],
            "desc": r["description"],
            "url": r["file_url"],
            "created_at": r["created_at"],
        }
        for r in conn.execute("SELECT * FROM videos ORDER BY id DESC").fetchall()
    ]

    questions = [
        {
            "id": r["id"],
            "topic": r["topic"],
            "q": r["question"],
            "a": json.loads(r["options_json"]),
            "correct": r["correct_index"],
            "explain": r["explanation"],
        }
        for r in conn.execute("SELECT * FROM questions ORDER BY id ASC").fetchall()
    ]

    topic_configs = {
        r["topic"]: {
            "description": r["description"],
            "questionCount": r["question_count"],
            "duration": r["duration_minutes"],
            "passScore": r["pass_score"],
            "weight": r["weight"],
            "tone": r["tone"],
            "enabled": bool(r["enabled"]),
        }
        for r in conn.execute("SELECT * FROM topic_configs ORDER BY rowid ASC").fetchall()
    }

    exam_history = [
        {
            "id": r["id"],
            "username": r["username"],
            "user_name": r["user_name"],
            "title": r["title"],
            "time": r["duration_minutes"],
            "questions": r["questions_count"],
            "correct": r["correct_count"],
            "score": r["score"],
            "date": r["submitted_at"],
        }
        for r in conn.execute("SELECT * FROM exam_history ORDER BY id DESC").fetchall()
    ]

    records = [
        serialize_record_row(r)
        for r in conn.execute("SELECT * FROM records ORDER BY created_at DESC").fetchall()
    ]

    settings = {r["key"]: r["value"] for r in conn.execute("SELECT * FROM settings").fetchall()}
    conn.close()

    return {
        "users": users,
        "videos": videos,
        "questions": questions,
        "topicConfigs": topic_configs,
        "examHistory": exam_history,
        "records": records,
        "settings": settings,
        "scenarios": list(SCENARIOS_CACHE.values()),
    }


# ---------- Users Routes ----------
@app.post("/api/users")
def create_user(payload: CreateUserRequest):
    conn = get_db()
    exists = conn.execute(
        "SELECT 1 FROM users WHERE LOWER(username) = LOWER(?)", (payload.username.strip(),)
    ).fetchone()
    if exists:
        conn.close()
        raise HTTPException(status_code=400, detail="Tên đăng nhập đã tồn tại trong hệ thống.")

    now_iso = datetime.now().isoformat(timespec="seconds")
    cur = conn.execute(
        "INSERT INTO users (name, username, password, role, unit, status, created_at) VALUES (?, ?, ?, ?, ?, 'active', ?)",
        (payload.name.strip(), payload.username.strip(), payload.password, payload.role, payload.unit.strip(), now_iso),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return {"id": new_id, "message": "Đã tạo tài khoản thành công."}


@app.post("/api/users/bulk")
def create_users_bulk(payload: BulkUsersRequest):
    conn = get_db()
    existing = {r["username"].lower() for r in conn.execute("SELECT username FROM users").fetchall()}
    now_iso = datetime.now().isoformat(timespec="seconds")
    created_items = []

    for u in payload.users:
        name = u.name.strip()
        base_user = re.sub(r"[^a-zA-Z0-9._-]", "", u.username.strip().lower())
        if not name or not base_user:
            continue

        candidate = base_user
        suffix = 2
        while candidate in existing:
            candidate = f"{base_user}{suffix}"
            suffix += 1
        existing.add(candidate)

        conn.execute(
            """
            INSERT INTO users (name, username, password, role, unit, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'active', ?)
            """,
            (name, candidate, u.password.strip() or "cand2026", u.role, u.unit.strip(), now_iso),
        )
        created_items.append(
            {
                "name": name,
                "username": candidate,
                "password": u.password.strip() or "cand2026",
                "role": u.role,
                "unit": u.unit.strip(),
            }
        )

    conn.commit()
    conn.close()
    return {"created_count": len(created_items), "users": created_items}


@app.patch("/api/users/{user_id}/toggle")
def toggle_user(user_id: int):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
    if row["username"].lower() == "admin":
        conn.close()
        raise HTTPException(status_code=400, detail="Không thể khóa tài khoản quản trị gốc.")

    new_status = "inactive" if row["status"] == "active" else "active"
    conn.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, user_id))
    conn.commit()
    conn.close()
    return {"id": user_id, "status": new_status}


@app.post("/api/users/{user_id}/reset-password")
def reset_user_password(user_id: int, payload: ResetPasswordRequest):
    conn = get_db()
    row = conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
    conn.execute(
        "UPDATE users SET password = ? WHERE id = ?",
        (payload.new_password.strip() or "cand2026", user_id),
    )
    conn.commit()
    conn.close()
    return {"id": user_id, "username": row["username"], "reset": True}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int):
    conn = get_db()
    row = conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản.")
    if row["username"].lower() == "admin":
        conn.close()
        raise HTTPException(status_code=400, detail="Không thể xóa tài khoản quản trị gốc.")
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    return {"deleted": True}


# ---------- Videos Routes ----------
@app.post("/api/videos")
async def upload_video(
    title: str = Form(...),
    category: str = Form(...),
    level: str = Form("Bài giảng"),
    desc: str = Form(""),
    duration: str = Form("Video tải lên"),
    file: UploadFile = File(...),
):
    safe_name = f"{int(time.time())}_{re.sub(r'[^a-zA-Z0-9._-]', '_', file.filename or 'video.mp4')}"
    dest = VIDEO_LIB_DIR / safe_name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    tones = {"Kỹ thuật cơ bản": "blue", "Phòng vệ": "green", "Tình huống": "orange", "Chuẩn AI": "purple"}
    tone = tones.get(category, "blue")
    file_url = f"/uploads/library/{safe_name}"
    now_iso = datetime.now().isoformat(timespec="seconds")

    conn = get_db()
    cur = conn.execute(
        """
        INSERT INTO videos (title, category, duration, views, level, tag, tone, description, file_url, created_at)
        VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
        """,
        (title.strip(), category, duration, level, level.upper(), tone, desc.strip(), file_url, now_iso),
    )
    conn.commit()
    vid_id = cur.lastrowid
    conn.close()
    return {"id": vid_id, "url": file_url, "message": "Đã tải lên video học liệu thành công."}


@app.put("/api/videos/{video_id}")
def update_video(video_id: int, payload: UpdateVideoRequest):
    title_clean = payload.title.strip()
    if not title_clean:
        raise HTTPException(status_code=400, detail="Tên video không được để trống.")
    category_clean = payload.category.strip() or "Kỹ thuật cơ bản"
    level_clean = payload.level.strip() or "Bài giảng"
    duration_clean = payload.duration.strip() or "Video tải lên"
    desc_clean = payload.desc.strip()
    tones = {"Kỹ thuật cơ bản": "blue", "Phòng vệ": "green", "Tình huống": "orange", "Chuẩn AI": "purple"}
    tone = tones.get(category_clean, "blue")

    conn = get_db()
    row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy video học liệu.")

    conn.execute(
        """
        UPDATE videos
        SET title = ?, category = ?, duration = ?, level = ?, tag = ?, tone = ?, description = ?
        WHERE id = ?
        """,
        (title_clean, category_clean, duration_clean, level_clean, level_clean.upper(), tone, desc_clean, video_id),
    )
    conn.commit()
    updated = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    conn.close()
    return {
        "id": updated["id"],
        "title": updated["title"],
        "category": updated["category"],
        "duration": updated["duration"],
        "views": updated["views"],
        "level": updated["level"],
        "tag": updated["tag"],
        "tone": updated["tone"],
        "desc": updated["description"],
        "url": updated["file_url"],
        "created_at": updated["created_at"],
    }


@app.post("/api/videos/{video_id}/view")
def increment_video_view(video_id: int):
    conn = get_db()
    conn.execute("UPDATE videos SET views = views + 1 WHERE id = ?", (video_id,))
    conn.commit()
    row = conn.execute("SELECT views FROM videos WHERE id = ?", (video_id,)).fetchone()
    conn.close()
    return {"id": video_id, "views": row["views"] if row else 0}


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: int):
    conn = get_db()
    row = conn.execute("SELECT file_url FROM videos WHERE id = ?", (video_id,)).fetchone()
    if row and row["file_url"].startswith("/uploads/"):
        f_path = BASE_DIR / row["file_url"].lstrip("/")
        if f_path.exists():
            f_path.unlink(missing_ok=True)
    conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    conn.commit()
    conn.close()
    return {"deleted": True}


# ---------- Questions & Topics Routes ----------
@app.post("/api/questions")
def add_question(payload: CreateQuestionItem):
    if len(payload.options) < 2:
        raise HTTPException(status_code=400, detail="Câu hỏi cần ít nhất 2 phương án trả lời.")
    topic_clean = payload.topic.strip() or "Kiến thức chung"
    conn = get_db()
    ensure_topic_exists(conn, topic_clean)
    cur = conn.execute(
        "INSERT INTO questions (topic, question, options_json, correct_index, explanation) VALUES (?, ?, ?, ?, ?)",
        (
            topic_clean,
            payload.question.strip(),
            json.dumps(payload.options, ensure_ascii=False),
            max(0, min(len(payload.options) - 1, int(payload.correct_index))),
            payload.explanation.strip(),
        ),
    )
    conn.commit()
    q_id = cur.lastrowid
    conn.close()
    return {"id": q_id}


@app.post("/api/questions/bulk")
def create_questions_bulk(payload: BulkQuestionsRequest):
    conn = get_db()
    inserted = 0
    for item in payload.questions:
        q_text = item.question.strip()
        opts = [str(o).strip() for o in item.options if str(o).strip()]
        if not q_text or len(opts) < 2:
            continue
        topic_clean = item.topic.strip() or "Kiến thức chung"
        ensure_topic_exists(conn, topic_clean)
        idx = max(0, min(len(opts) - 1, int(item.correct_index)))
        conn.execute(
            """
            INSERT INTO questions (topic, question, options_json, correct_index, explanation)
            VALUES (?, ?, ?, ?, ?)
            """,
            (topic_clean, q_text, json.dumps(opts, ensure_ascii=False), idx, item.explanation.strip()),
        )
        inserted += 1
    conn.commit()
    conn.close()
    return {"inserted_count": inserted}


@app.put("/api/questions/{question_id}")
def update_question(question_id: int, payload: CreateQuestionItem):
    conn = get_db()
    row = conn.execute("SELECT id FROM questions WHERE id = ?", (question_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy câu hỏi.")
    opts = [str(o).strip() for o in payload.options if str(o).strip()]
    if len(opts) < 2:
        conn.close()
        raise HTTPException(status_code=400, detail="Câu hỏi cần ít nhất 2 phương án.")
    topic_clean = payload.topic.strip() or "Kiến thức chung"
    ensure_topic_exists(conn, topic_clean)
    idx = max(0, min(len(opts) - 1, int(payload.correct_index)))
    conn.execute(
        """
        UPDATE questions
        SET topic = ?, question = ?, options_json = ?, correct_index = ?, explanation = ?
        WHERE id = ?
        """,
        (topic_clean, payload.question.strip(), json.dumps(opts, ensure_ascii=False), idx, payload.explanation.strip(), question_id),
    )
    conn.commit()
    conn.close()
    return {"id": question_id, "updated": True}


@app.delete("/api/questions/{question_id}")
def delete_question(question_id: int):
    conn = get_db()
    conn.execute("DELETE FROM questions WHERE id = ?", (question_id,))
    conn.commit()
    conn.close()
    return {"deleted": True}


@app.post("/api/topics/config")
def upsert_topic_config(payload: TopicConfigRequest):
    new_t = payload.topic.strip()
    if not new_t:
        raise HTTPException(status_code=400, detail="Tên chuyên đề không được để trống.")
    old_t = (payload.old_topic or "").strip()

    conn = get_db()
    if old_t and old_t != new_t:
        conn.execute("UPDATE questions SET topic = ? WHERE topic = ?", (new_t, old_t))
        conn.execute("DELETE FROM topic_configs WHERE topic = ?", (old_t,))

    conn.execute(
        """
        INSERT INTO topic_configs (topic, description, question_count, duration_minutes, pass_score, weight, tone, enabled)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(topic) DO UPDATE SET
            description = excluded.description,
            question_count = excluded.question_count,
            duration_minutes = excluded.duration_minutes,
            pass_score = excluded.pass_score,
            weight = excluded.weight,
            tone = excluded.tone,
            enabled = excluded.enabled
        """,
        (
            new_t,
            payload.description.strip(),
            max(1, min(100, int(payload.question_count))),
            max(1, min(180, int(payload.duration_minutes))),
            max(10, min(100, int(payload.pass_score))),
            max(0, min(50, int(payload.weight))),
            payload.tone or "blue",
            1 if payload.enabled else 0,
        ),
    )
    conn.commit()
    conn.close()
    return {"topic": new_t, "saved": True}


@app.post("/api/topics/rename")
def rename_topic(payload: RenameTopicRequest):
    old_t = payload.old_topic.strip()
    new_t = payload.new_topic.strip()
    if not old_t or not new_t:
        raise HTTPException(status_code=400, detail="Tên chuyên đề không hợp lệ.")
    conn = get_db()
    conn.execute("UPDATE questions SET topic = ? WHERE topic = ?", (new_t, old_t))
    conn.execute("UPDATE topic_configs SET topic = ? WHERE topic = ?", (new_t, old_t))
    conn.commit()
    conn.close()
    return {"old_topic": old_t, "new_topic": new_t}


@app.delete("/api/topics")
def delete_topic(topic: str, delete_questions: bool = True):
    t = topic.strip()
    conn = get_db()
    conn.execute("DELETE FROM topic_configs WHERE topic = ?", (t,))
    if delete_questions:
        conn.execute("DELETE FROM questions WHERE topic = ?", (t,))
    else:
        ensure_topic_exists(conn, "Kiến thức chung")
        conn.execute("UPDATE questions SET topic = 'Kiến thức chung' WHERE topic = ?", (t,))
    conn.commit()
    conn.close()
    return {"deleted_topic": t}


@app.post("/api/exams/submit")
def submit_exam(payload: SubmitExamRequest):
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    conn = get_db()
    cur = conn.execute(
        """
        INSERT INTO exam_history (username, user_name, title, duration_minutes, questions_count, correct_count, score, submitted_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload.username,
            payload.user_name,
            payload.title,
            payload.duration_minutes,
            payload.questions_count,
            payload.correct_count,
            payload.score,
            now_str,
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return {"id": new_id, "date": now_str}


# ---------- DG-01 Assessment & Records Routes ----------
@app.post("/api/assessments/direct")
def create_direct_assessment(payload: DirectAssessmentRequest):
    """Phương thức 1: Giảng viên đánh giá trực tiếp theo 18 chỉ báo DG-01 (không dùng AI)."""
    scenario = SCENARIOS_CACHE.get(payload.scenario_id.strip()) if payload.scenario_id else None
    target_rt = payload.reaction_time_target
    if target_rt is None and scenario:
        target_rt = scenario["active_timing"].get("thoi_gian_phan_ung_muc_tieu_giay")

    direct_map = {str(x.get("code")): x.get("level") for x in payload.indicators if x.get("code")}
    dg01 = normalize_dg01_payload(
        raw_indicators=payload.indicators,
        method="direct",
        scenario=scenario,
        reaction_time_target=target_rt,
        reaction_time_actual=payload.reaction_time_actual,
        wrong_method_for_iii1=payload.wrong_method_for_iii1,
        direct_levels_map=direct_map,
        evidences=payload.evidences,
        safety=payload.safety,
        auto_apply_iii1_formula=(payload.reaction_time_actual is not None),
    )

    rec_id = f"DG01-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    now_iso = datetime.now().isoformat(timespec="seconds")
    final_status = "pending" if dg01["has_kdg"] else (payload.status if payload.status in ("success", "pending") else "success")
    validity = "insufficient_evidence" if dg01["has_kdg"] else ("confirmed" if final_status == "success" else "pending")

    summary_note = payload.note.strip()
    if not summary_note:
        summary_note = (
            f"Đánh giá trực tiếp theo bộ công cụ DG-01 đạt {dg01['total_score']}/{dg01['assessed_max']} điểm. "
            + ("Cần tổ chức đánh giá bổ sung chỉ báo KĐG." if dg01["has_kdg"] else "Đủ minh chứng xác nhận.")
        )

    conn = get_db()
    conn.execute(
        """
        INSERT INTO records (
            id, code, name, unit, topic, assessment_date, score, status, note,
            criteria_json, confidence, video_url, created_at,
            scenario_id, scenario_version, method, evaluator_name, objective,
            data_limitations, reaction_time_target, reaction_time_actual,
            dg01_json, record_validity, has_serious_error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            rec_id,
            payload.code.strip(),
            payload.name.strip(),
            payload.unit.strip() or "Chưa cập nhật",
            payload.topic.strip(),
            payload.assessment_date,
            dg01["total_score"],
            final_status,
            summary_note,
            json.dumps(dg01["groups"], ensure_ascii=False),
            100,
            "",
            now_iso,
            payload.scenario_id.strip(),
            payload.scenario_version.strip() or "v1.0",
            "direct",
            payload.evaluator_name.strip() or "Giảng viên đánh giá",
            payload.objective.strip(),
            payload.data_limitations.strip(),
            target_rt,
            payload.reaction_time_actual,
            json.dumps(dg01, ensure_ascii=False),
            validity,
            1 if dg01["has_serious_error"] else 0,
        ),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM records WHERE id = ?", (rec_id,)).fetchone()
    conn.close()
    return serialize_record_row(row)


@app.post("/api/assessments/grade")
async def grade_assessment(
    code: str = Form(...),
    name: str = Form(...),
    unit: str = Form(""),
    assessment_date: str = Form(...),
    topic: str = Form(...),
    note: str = Form(""),
    scenario_id: str = Form(""),
    scenario_version: str = Form("v1.0"),
    method: str = Form("ai_video"),
    evaluator_name: str = Form(""),
    objective: str = Form(""),
    data_limitations: str = Form(""),
    reaction_time_target: str = Form(""),
    direct_indicators_json: str = Form(""),
    trainee_position: str = Form("auto"),
    trainee_appearance: str = Form(""),
    video: UploadFile = File(...),
):
    """Phương thức 2 (Video AI) và Phương thức 3 (Kết hợp Trực tiếp + Video AI)."""
    method_clean = method if method in ("ai_video", "hybrid") else "ai_video"
    safe_name = f"{int(time.time())}_{re.sub(r'[^a-zA-Z0-9._-]', '_', video.filename or 'practice.mp4')}"
    dest = ASSESSMENT_DIR / safe_name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    scenario = SCENARIOS_CACHE.get(scenario_id.strip()) if scenario_id else None
    target_rt: Optional[float] = None
    if reaction_time_target.strip():
        try:
            target_rt = float(reaction_time_target.strip())
        except ValueError:
            target_rt = None
    if target_rt is None and scenario:
        target_rt = scenario["active_timing"].get("thoi_gian_phan_ung_muc_tieu_giay")

    ai_raw = grade_video_with_gemini_dg01(
        video_path=dest,
        topic=topic,
        note=note,
        scenario=scenario,
        reaction_time_target=target_rt,
        data_limitations=data_limitations,
        trainee_position=trainee_position.strip().lower() or "auto",
        trainee_appearance=trainee_appearance.strip(),
    )

    ai_levels_map = {
        str(x.get("code")).strip(): normalize_level(x.get("level"))
        for x in (ai_raw.get("raw_indicators") or [])
        if isinstance(x, dict) and x.get("code")
    }

    # Nếu Phương thức 3 (hybrid): ưu tiên điểm trực tiếp của giảng viên làm điểm tạm xác nhận và lập bảng đối chiếu chênh lệch với AI
    direct_levels_map: Dict[str, Any] = {}
    chosen_indicators = ai_raw["raw_indicators"]
    if method_clean == "hybrid" and direct_indicators_json.strip():
        try:
            direct_list = json.loads(direct_indicators_json)
            if isinstance(direct_list, list) and direct_list:
                direct_by_code = {str(x.get("code")).strip(): x for x in direct_list if isinstance(x, dict) and x.get("code")}
                direct_levels_map = {k: normalize_level(v.get("level")) for k, v in direct_by_code.items()}
                ai_by_code = {str(x.get("code")).strip(): x for x in ai_raw["raw_indicators"] if isinstance(x, dict) and x.get("code")}
                merged = []
                for meta in DG01_INDICATORS:
                    c = meta["code"]
                    d_item = direct_by_code.get(c, {})
                    a_item = ai_by_code.get(c, {})
                    d_lvl = normalize_level(d_item.get("level")) if d_item else "KDG"
                    a_lvl = normalize_level(a_item.get("level")) if a_item else "KDG"
                    # Nếu trực tiếp thiếu minh chứng (KĐG) thì tham chiếu minh chứng AI (Mục 4c)
                    eff_lvl = a_lvl if (d_lvl == "KDG" and a_lvl != "KDG") else d_lvl
                    merged.append(
                        {
                            "code": c,
                            "level": eff_lvl,
                            "direct_level": d_lvl,
                            "ai_level": a_lvl,
                            "comment": str(d_item.get("comment") or a_item.get("comment") or "").strip(),
                            "kdg_reason": str(d_item.get("kdg_reason") or a_item.get("kdg_reason") or "").strip(),
                            "timestamp_start": a_item.get("timestamp_start"),
                            "timestamp_end": a_item.get("timestamp_end"),
                        }
                    )
                chosen_indicators = merged
        except Exception:
            pass

    ai_proposed_dg01 = normalize_dg01_payload(
        raw_indicators=ai_raw["raw_indicators"],
        method="ai_video",
        scenario=scenario,
        reaction_time_target=target_rt,
        reaction_time_actual=ai_raw.get("reaction_time_actual"),
        wrong_method_for_iii1=ai_raw.get("wrong_method_flag", False),
        ai_levels_map=ai_levels_map,
        evidences=ai_raw.get("evidences"),
        safety=ai_raw.get("safety"),
        raw_training_plan=ai_raw.get("training_plan"),
        auto_apply_iii1_formula=True,
    )

    reconciliation_init = {
        "ai_proposed_summary": f"AI đề xuất {ai_proposed_dg01['total_score']}/{ai_proposed_dg01['assessed_max']} điểm (Độ tin cậy: {ai_raw['confidence']}%).",
        "instructor_adjustments": "Chờ giảng viên đối chiếu video gốc và xác nhận chính thức.",
        "adjustment_reason": "",
    }

    dg01 = normalize_dg01_payload(
        raw_indicators=chosen_indicators,
        method=method_clean,
        scenario=scenario,
        reaction_time_target=target_rt,
        reaction_time_actual=ai_raw.get("reaction_time_actual"),
        wrong_method_for_iii1=ai_raw.get("wrong_method_flag", False),
        direct_levels_map=direct_levels_map,
        ai_levels_map=ai_levels_map,
        evidences=ai_raw.get("evidences"),
        safety=ai_raw.get("safety"),
        reconciliation=reconciliation_init,
        raw_training_plan=ai_raw.get("training_plan"),
        role_identification=ai_raw.get("role_identification"),
        auto_apply_iii1_formula=(method_clean == "ai_video"),
    )

    combined_limitations = " | ".join(
        x for x in [data_limitations.strip(), ai_raw.get("data_limitations_detected", "").strip()] if x
    )
    summary_note = ai_raw.get("summary_note") or note.strip() or "Đã phân tích video theo bộ tiêu chí DG-01; chờ giảng viên kiểm chứng."

    rec_id = f"DG01-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    now_iso = datetime.now().isoformat(timespec="seconds")
    video_url = f"/uploads/assessments/{safe_name}"
    validity = "insufficient_evidence" if dg01["has_kdg"] else "pending"

    conn = get_db()
    conn.execute(
        """
        INSERT INTO records (
            id, code, name, unit, topic, assessment_date, score, status, note,
            criteria_json, confidence, video_url, created_at,
            scenario_id, scenario_version, method, evaluator_name, objective,
            data_limitations, reaction_time_target, reaction_time_actual,
            dg01_json, record_validity, has_serious_error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            rec_id,
            code.strip(),
            name.strip(),
            unit.strip() or "Chưa cập nhật",
            topic.strip(),
            assessment_date,
            dg01["total_score"],
            summary_note,
            json.dumps(dg01["groups"], ensure_ascii=False),
            ai_raw["confidence"],
            video_url,
            now_iso,
            scenario_id.strip(),
            scenario_version.strip() or "v1.0",
            method_clean,
            evaluator_name.strip() or "Giảng viên thẩm định",
            objective.strip(),
            combined_limitations,
            target_rt,
            ai_raw.get("reaction_time_actual"),
            json.dumps(dg01, ensure_ascii=False),
            validity,
            1 if dg01["has_serious_error"] else 0,
        ),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM records WHERE id = ?", (rec_id,)).fetchone()
    conn.close()
    return serialize_record_row(row)


@app.patch("/api/records/{record_id}")
def update_record(record_id: str, payload: UpdateRecordRequest):
    conn = get_db()
    row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ.")

    current = serialize_record_row(row)
    new_evaluator = payload.evaluator_name if payload.evaluator_name is not None else current["evaluator_name"]
    new_objective = payload.objective if payload.objective is not None else current["objective"]
    new_limitations = payload.data_limitations if payload.data_limitations is not None else current["data_limitations"]
    new_rt_target = payload.reaction_time_target if payload.reaction_time_target is not None else current["reaction_time_target"]
    new_rt_actual = payload.reaction_time_actual if payload.reaction_time_actual is not None else current["reaction_time_actual"]
    new_note = payload.note if payload.note is not None else current["note"]
    new_status = payload.status if payload.status is not None else current["status"]

    dg01_data = current["dg01"] or {}
    criteria_json_str = row["criteria_json"]
    new_score = payload.score if payload.score is not None else current["score"]
    has_serious = current["has_serious_error"]
    validity = current["record_validity"]

    if payload.dg01 and isinstance(payload.dg01, dict) and payload.dg01.get("indicators"):
        scenario = SCENARIOS_CACHE.get(current.get("scenario_id") or "")
        normalized = normalize_dg01_payload(
            raw_indicators=payload.dg01.get("indicators", []),
            method=current.get("method") or "ai_video",
            scenario=scenario,
            reaction_time_target=new_rt_target,
            reaction_time_actual=new_rt_actual,
            wrong_method_for_iii1=bool(payload.wrong_method_for_iii1),
            evidences=payload.dg01.get("evidences"),
            safety=payload.dg01.get("safety"),
            reconciliation=payload.dg01.get("reconciliation"),
            raw_training_plan=payload.dg01.get("training_plan"),
            role_identification=payload.dg01.get("role_identification") or dg01_data.get("role_identification"),
            auto_apply_iii1_formula=bool(payload.auto_apply_iii1_formula),
        )
        dg01_data = normalized
        new_score = normalized["total_score"]
        criteria_json_str = json.dumps(normalized["groups"], ensure_ascii=False)
        has_serious = normalized["has_serious_error"]
        if normalized["has_kdg"]:
            validity = "insufficient_evidence"
        else:
            validity = "confirmed" if new_status == "success" else "pending"
    else:
        validity = "confirmed" if new_status == "success" else "pending"

    conn.execute(
        """
        UPDATE records
        SET score = ?, status = ?, note = ?, criteria_json = ?,
            evaluator_name = ?, objective = ?, data_limitations = ?,
            reaction_time_target = ?, reaction_time_actual = ?,
            dg01_json = ?, record_validity = ?, has_serious_error = ?
        WHERE id = ?
        """,
        (
            new_score,
            new_status,
            new_note,
            criteria_json_str,
            new_evaluator,
            new_objective,
            new_limitations,
            new_rt_target,
            new_rt_actual,
            json.dumps(dg01_data, ensure_ascii=False),
            validity,
            1 if has_serious else 0,
            record_id,
        ),
    )
    conn.commit()
    updated_row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    conn.close()
    return serialize_record_row(updated_row)


@app.post("/api/records/{record_id}/regenerate-plan")
def regenerate_training_plan(record_id: str):
    conn = get_db()
    row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ.")

    rec = serialize_record_row(row)
    dg01 = rec.get("dg01") or {}
    if not dg01.get("indicators"):
        conn.close()
        raise HTTPException(status_code=400, detail="Hồ sơ này không có dữ liệu 18 chỉ báo DG-01.")

    scenario = SCENARIOS_CACHE.get(rec.get("scenario_id") or "")
    new_plan = build_rule_based_training_plan(
        dg01["indicators"],
        dg01.get("groups") or [],
        scenario=scenario,
        ai_plan={},
        has_serious_error=bool(dg01.get("has_serious_error")),
        kdg_list=dg01.get("kdg_list") or [],
    )
    dg01["training_plan"] = new_plan
    conn.execute(
        "UPDATE records SET dg01_json = ? WHERE id = ?",
        (json.dumps(dg01, ensure_ascii=False), record_id),
    )
    conn.commit()
    conn.close()
    return {"id": record_id, "training_plan": new_plan}


@app.delete("/api/records/{record_id}")
def delete_record(record_id: str):
    conn = get_db()
    conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()
    return {"deleted": True}


@app.post("/api/settings")
def save_settings(payload: SettingsUpdateRequest):
    conn = get_db()
    for k, v in payload.settings.items():
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (k, str(v)),
        )
    conn.commit()
    conn.close()
    return {"saved": True}
