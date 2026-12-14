from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import tempfile
import traceback
from typing import Any, Dict

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
import numpy as np
import uvicorn

BASE_DIR = Path(__file__).resolve().parent

# Tự động nạp biến môi trường từ tệp .env nếu có
env_file = BASE_DIR / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

DATASET_FILES = [
    BASE_DIR / "dataset_front_candsra_clean.jsonl",
    BASE_DIR / "dataset_after_candsra_clean.jsonl",
]

SCENARIO_DB: Dict[str, Dict[str, Any]] = {}

# Bản đồ trọng số tối đa của bộ chỉ báo CAND-SRA (Tổng = 100 điểm)
INDICATOR_MAX_SCORES = {
    "I_1_phat_hien_dau_hieu_5d": 5.0,
    "I_2_danh_gia_muc_do_nguy_co_5d": 5.0,
    "I_3_theo_doi_danh_gia_lai_5d": 5.0,
    "II_1_phu_hop_tinh_huong_8d": 8.0,
    "II_2_can_thiet_tuong_xung_6d": 6.0,
    "II_3_dieu_chinh_quyet_dinh_6d": 6.0,
    "III_1_thoi_gian_phan_ung_10d": 10.0,
    "III_2_dung_thoi_diem_trinh_tu_5d": 5.0,
    "IV_1_do_chinh_xac_ky_thuat_8d": 8.0,
    "IV_2_trinh_tu_kiem_soat_dong_tac_6d": 6.0,
    "IV_3_van_dung_dieu_chinh_ky_thuat_6d": 6.0,
    "V_1_duy_tri_kiem_soat_5d": 5.0,
    "V_2_phoi_hop_thong_tin_5d": 5.0,
    "V_3_xu_ly_khi_tinh_huong_thay_doi_5d": 5.0,
    "VI_1_tuan_thu_gioi_han_nhiem_vu_6d": 6.0,
    "VI_2_bao_dam_an_toan_5d": 5.0,
    "VI_3_nhan_biet_dieu_kien_dung_4d": 4.0,
}


def post_patch_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Vá tự động các ngoại lệ ngữ nghĩa còn sót sau khi làm sạch JSONL."""
    raw_str = json.dumps(rec, ensure_ascii=False)
    raw_str = raw_str.replace("Đối tượng áo trắng", "Đối tượng đi bên cạnh")
    raw_str = raw_str.replace("Đối tượng áo đen", "Đối tượng vác thùng hàng")
    rec = json.loads(raw_str)

    timeline = rec.get("active_timeline", [])
    if len(timeline) < 6:
        last_t = timeline[-1]["den_giay"] if timeline else 5.0
        default_tails = [
            ("4. Thực hiện kỹ thuật phản công", last_t, last_t + 1.0),
            ("5. Kiểm soát & Khống chế", last_t + 1.0, last_t + 2.0),
            ("6. Kết thúc an toàn", last_t + 2.0, last_t + 2.5),
        ]
        for idx in range(len(timeline), 6):
            name, t0, t1 = default_tails[idx - 3]
            timeline.append({
                "giai_doan": name,
                "tu_giay": round(t0, 1),
                "den_giay": round(t1, 1),
                "hanh_vi_doi_tuong": "Giảm cường độ kháng cự hoặc chuyển trạng thái",
                "hanh_vi_chuan_hoc_vien": "Duy trì cự ly kiểm soát an toàn, khóa giữ và cảnh giác xung quanh",
                "khop_trong_tam": ["vai", "khuyu_tay", "hong", "goi"],
            })
        rec["active_timeline"] = timeline
    return rec


def load_datasets() -> None:
    SCENARIO_DB.clear()
    for path in DATASET_FILES:
        if not path.exists():
            print(f"[CẢNH BÁO] Chưa tìm thấy tệp dữ liệu: {path.name}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = post_patch_record(json.loads(line))
                SCENARIO_DB[rec["scenario_id"]] = rec
    print(f"[READY] Đã nạp {len(SCENARIO_DB)} phương án chuẩn vào bộ nhớ chấm điểm.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_datasets()
    yield
    SCENARIO_DB.clear()


app = FastAPI(
    title="CAND-SRA AI Tactical Grader API",
    version="2026.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_webapp():
    """Phục vụ giao diện WEB APP 2026.html tại trang chủ."""
    webapp_path = BASE_DIR / "WEB APP 2026.html"
    if not webapp_path.exists():
        raise HTTPException(status_code=404, detail="Chưa tìm thấy tệp WEB APP 2026.html")
    return FileResponse(webapp_path)


@app.get("/api/scenarios")
def list_scenarios():
    """Trả về danh sách tình huống để WEB APP 2026 đổ vào menu chọn bài."""
    items = []
    for sid, rec in sorted(SCENARIO_DB.items()):
        items.append({
            "scenario_id": sid,
            "camera_angle": rec.get("camera_angle"),
            "webapp_topic": rec.get("webapp_topic"),
            "group_code": rec.get("group_code"),
            "group_name": rec.get("group_name"),
            "px_folder": rec.get("px_folder"),
            "data_status": rec.get("data_status"),
            "rubric_source": rec.get("active_rubric_source"),
            "target_reaction_sec": rec.get("active_timing", {}).get("thoi_gian_phan_ung_muc_tieu_giay", 0.5),
        })
    return {"total": len(items), "scenarios": items}


def extract_kinematic_summary(video_path: str, lock_x: float, lock_y: float) -> Dict[str, Any]:
    """Trích xuất thông số video và vùng chuyển động quanh tọa độ Học viên đã click khóa."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = round(frame_count / fps, 2) if fps > 0 else 0.0

    cx, cy = int(lock_x * width), int(lock_y * height)
    roi_w, roi_h = int(width * 0.28), int(height * 0.65)
    x1, y1 = max(0, cx - roi_w // 2), max(0, cy - roi_h // 2)
    x2, y2 = min(width, cx + roi_w // 2), min(height, cy + roi_h // 2)

    prev_gray = None
    motion_peaks = []
    frame_idx = 0
    step = max(1, int(fps // 5))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0 and y2 > y1 and x2 > x1:
            roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            roi = cv2.GaussianBlur(roi, (11, 11), 0)
            if prev_gray is not None and prev_gray.shape == roi.shape:
                diff = cv2.absdiff(prev_gray, roi)
                score = float(np.mean(diff))
                motion_peaks.append({"t": round(frame_idx / fps, 2), "energy": round(score, 2)})
            prev_gray = roi
        frame_idx += 1

    cap.release()
    side_label = "nửa bên phải khung hình" if lock_x >= 0.5 else "nửa bên trái khung hình"
    return {
        "fps": round(fps, 2),
        "duration_sec": duration,
        "resolution": f"{width}x{height}",
        "trainee_anchor": {
            "norm_x": round(lock_x, 3),
            "norm_y": round(lock_y, 3),
            "spatial_hint": f"Học viên được khóa tại tọa độ ({lock_x:.2f}, {lock_y:.2f}) thuộc {side_label}",
        },
        "trainee_roi_motion_curve": motion_peaks[:60],
    }


def flatten_indicators(raw_indicators: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Chuẩn hóa danh sách chỉ báo về dạng phẳng 1 cấp kể cả khi LLM trả về lồng theo nhóm."""
    flat: Dict[str, Dict[str, Any]] = {}
    if not isinstance(raw_indicators, dict):
        return flat
    for k, v in raw_indicators.items():
        if k in INDICATOR_MAX_SCORES and isinstance(v, dict):
            flat[k] = v
        elif isinstance(v, dict):
            for sub_k, sub_v in v.items():
                if sub_k in INDICATOR_MAX_SCORES and isinstance(sub_v, dict):
                    flat[sub_k] = sub_v
    return flat


def compute_final_score(indicator_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Tính tổng điểm các chỉ báo CAND-SRA, loại trừ KĐG và quy đổi chuẩn thang 100."""
    raw_earned = 0.0
    raw_applicable_max = 0.0
    kdg_count = 0

    for key, max_pt in INDICATOR_MAX_SCORES.items():
        item = indicator_results.get(key, {})
        if item.get("is_kdg", False):
            kdg_count += 1
            continue
        raw_applicable_max += max_pt
        score = min(max_pt, max(0.0, float(item.get("score", 0.0))))
        raw_earned += score

    normalized_100 = round((raw_earned / raw_applicable_max) * 100.0, 2) if raw_applicable_max > 0 else 0.0

    if normalized_100 >= 85.0:
        rank = "Giỏi (Đạt chuẩn phản xạ nghiệp vụ)"
    elif normalized_100 >= 70.0:
        rank = "Khá (Đạt yêu cầu xử lý tình huống)"
    elif normalized_100 >= 50.0:
        rank = "Trung bình (Cần rèn luyện thêm tốc độ & kỹ thuật)"
    else:
        rank = "Chưa đạt (Vi phạm nguyên tắc an toàn hoặc phản ứng quá chậm)"

    return {
        "raw_earned": round(raw_earned, 2),
        "raw_applicable_max": round(raw_applicable_max, 2),
        "kdg_indicators_count": kdg_count,
        "final_score_100": normalized_100,
        "classification": rank,
    }


@app.post("/api/evaluate")
async def evaluate_trainee_video(
    video: UploadFile = File(...),
    scenario_id: str = Form(...),
    trainee_name: str = Form("Học viên thực hành"),
    trainee_unit: str = Form("Trung đội B10D54"),
    lock_x: float = Form(0.72),
    lock_y: float = Form(0.50),
):
    if scenario_id not in SCENARIO_DB:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy mã tình huống: {scenario_id}")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="Chưa thiết lập biến môi trường GEMINI_API_KEY")

    scenario = SCENARIO_DB[scenario_id]
    suffix = Path(video.filename or "input.mp4").suffix or ".mp4"
    video_bytes = await video.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        kinematics = extract_kinematic_summary(tmp_path, lock_x, lock_y)

        # Khởi tạo Client qua cổng Google AI Studio và đóng gói dữ liệu video
        client = genai.Client(api_key=api_key)
        video_part = types.Part.from_bytes(
            data=video_bytes,
            mime_type=video.content_type or "video/mp4",
        )

        expected_keys = list(INDICATOR_MAX_SCORES.keys())

        prompt = f"""
Bạn là Giám khảo chấm thi thực hành Võ thuật & Xử lý tình huống Công an nhân dân theo chuẩn CAND-SRA.
Hãy đánh giá video bài thi thực hành của HỌC VIÊN (TRAINEE) dựa trên bộ tiêu chí chuẩn dưới đây:

1. THÔNG TIN TÌNH HUỐNG:
- Mã tình huống: {scenario_id} ({scenario['group_name']} - {scenario['webapp_topic']})
- Định vị Học viên (do giảng viên click khóa trên khung hình đầu): {kinematics['trainee_anchor']['spatial_hint']}
- Đường cong năng lượng chuyển động ROI của Học viên: {json.dumps(kinematics['trainee_roi_motion_curve'], ensure_ascii=False)}

2. DIỄN BIẾN CHUẨN 6 GIAI ĐOẠN:
{json.dumps(scenario['active_timeline'], ensure_ascii=False)}

3. MỐC THỜI GIAN CHUẨN:
{json.dumps(scenario['active_timing'], ensure_ascii=False)}

4. RUBRIC CHỈ BÁO CAND-SRA (Nếu tiêu chí ghi 'KDG' thì đặt is_kdg=true và score=0):
{json.dumps(scenario['active_rubric'], ensure_ascii=False)}

5. DANH SÁCH KHÓA CHỈ BÁO BẮT BUỘC TRONG OBJECT "indicators" (đặt phẳng 1 cấp, không lồng nhóm):
{json.dumps(expected_keys, ensure_ascii=False)}

YÊU CẦU ĐẦU RA (JSON thuần túy, không markdown):
{{
  "measured_timing": {{
    "t_stimulus_onset_sec": <float>,
    "t_trainee_reaction_sec": <float>,
    "reaction_delta_sec": <float>,
    "t_control_completed_sec": <float hoặc null>
  }},
  "indicators": {{
    "<khóa_chỉ_báo_trong_danh_sách_5>": {{
      "score": <float>,
      "max_score": <float>,
      "is_kdg": <bool>,
      "timestamp_evidence": "<mốc giây dẫn chứng>",
      "comment": "<nhận xét kỹ thuật ngắn gọn>"
    }}
  }},
  "detected_errors": ["<lỗi sai cụ thể kèm mốc giây nếu có>"],
  "instructor_recommendation": "<nhận xét tổng hợp và bài tập khắc phục cho học viên>"
}}
"""
        response = None
        last_err = None
        for model_name in ["gemini-2.5-pro", "gemini-2.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[video_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                break
            except Exception as model_err:
                last_err = model_err
                print(f"[CẢNH BÁO] Lỗi gọi model {model_name}: {model_err}")

        if response is None:
            raise RuntimeError(f"Không gọi được Gemini API: {last_err}")

        raw_json = (response.text or "").strip()
        if raw_json.startswith("```"):
            raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.DOTALL).strip()

        eval_payload = json.loads(raw_json)
        flat_indicators = flatten_indicators(eval_payload.get("indicators", {}))
        score_summary = compute_final_score(flat_indicators)

        return {
            "form_code": "DG-01",
            "trainee_info": {"full_name": trainee_name, "unit": trainee_unit},
            "scenario_info": {
                "scenario_id": scenario_id,
                "group_name": scenario["group_name"],
                "webapp_topic": scenario["webapp_topic"],
                "rubric_source": scenario["active_rubric_source"],
            },
            "kinematics": kinematics,
            "timing_analysis": eval_payload.get("measured_timing", {}),
            "score_summary": score_summary,
            "indicators": flat_indicators,
            "detected_errors": eval_payload.get("detected_errors", []),
            "instructor_recommendation": eval_payload.get("instructor_recommendation", ""),
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    uvicorn.run("grader_api:app", host="127.0.0.1", port=8000, reload=True)