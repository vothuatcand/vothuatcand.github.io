import json
import re
from pathlib import Path

INPUT_FILES = [
    Path("dataset_front_candsra.jsonl"),
    Path("dataset_after_candsra.jsonl"),
]

# Từ điển chuẩn hóa các khóa JSON bị LLM sinh lệch chính tả
KEY_FIXES = {
    "I_3_theo_dio_danh_gia_lai_5d": "I_3_theo_doi_danh_gia_lai_5d",
    "dien_bien_6_giai_doan_hdGV02": "dien_bien_6_giai_doan_hdgv02",
}

# Biểu thức loại bỏ mô tả trang phục/màu áo quần trong ngoặc đơn
CLOTHING_PATTERN = re.compile(
    r"\s*\([^)]*(?:áo|quần|quân phục|cảnh phục|thường phục|màu trắng|màu đen|xám)[^)]*\)",
    re.IGNORECASE,
)

def fix_keys_recursive(obj):
    if isinstance(obj, dict):
        new_dict = {}
        for k, v in obj.items():
            clean_k = KEY_FIXES.get(k, k)
            new_dict[clean_k] = fix_keys_recursive(v)
        return new_dict
    elif isinstance(obj, list):
        return [fix_keys_recursive(item) for item in obj]
    elif isinstance(obj, str):
        return CLOTHING_PATTERN.sub("", obj).strip()
    return obj

def sanitize_record(record: dict) -> dict:
    record = fix_keys_recursive(record)

    # 1. Đảm bảo video stimulus không chứa mốc thời gian phản ứng ảo của học viên
    stim = record.get("stimulus_ground_truth")
    if isinstance(stim, dict):
        moc = stim.get("moc_thoi_gian_chuan")
        if isinstance(moc, dict):
            moc["t_hoc_vien_bat_dau_phan_ung_giay"] = None
            moc["t_ket_thuc_khong_che_giay"] = None

    # 2. Tạo trường active_rubric hợp nhất để Backend chấm điểm gọi trực tiếp
    # Ưu tiên lấy chuẩn từ video response thực tế; nếu thiếu thì lấy từ stimulus
    resp = record.get("response_ground_truth")
    if isinstance(resp, dict) and resp.get("rubric_cand_sra_18_chi_bao"):
        record["active_rubric_source"] = "response_ground_truth"
        record["active_rubric"] = resp["rubric_cand_sra_18_chi_bao"]
        record["active_timeline"] = resp.get("dien_bien_6_giai_doan_hdgv02", [])
        record["active_timing"] = resp.get("moc_thoi_gian_chuan", {})
    elif isinstance(stim, dict) and stim.get("rubric_cand_sra_18_chi_bao"):
        record["active_rubric_source"] = "stimulus_ground_truth_fallback"
        record["active_rubric"] = stim["rubric_cand_sra_18_chi_bao"]
        record["active_timeline"] = stim.get("dien_bien_6_giai_doan_hdgv02", [])
        record["active_timing"] = stim.get("moc_thoi_gian_chuan", {})

    return record

def process_file(input_path: Path):
    if not input_path.exists():
        print(f"[BỎ QUA] Chưa tìm thấy tệp {input_path}")
        return

    output_path = input_path.with_name(input_path.stem + "_clean.jsonl")
    total, complete, fallback, warnings = 0, 0, 0, []

    with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            raw = json.loads(line)
            clean = sanitize_record(raw)
            total += 1

            if clean.get("data_status") == "complete":
                complete += 1
            else:
                fallback += 1

            # Kiểm tra cảnh báo nhầm vai trò video
            for role_key in ("stimulus_ground_truth", "response_ground_truth"):
                block = clean.get(role_key)
                if isinstance(block, dict) and block.get("canh_bao_nham_vai_tro"):
                    warnings.append(f"{clean['scenario_id']} ({role_key})")

            fout.write(json.dumps(clean, ensure_ascii=False) + "\n")

    print(f"=== BÁO CÁO CHUẨN HÓA: {output_path.name} ===")
    print(f"  - Tổng số phương án đã xử lý : {total}")
    print(f"  - Đủ cặp Stimulus + Response : {complete}")
    print(f"  - Dùng Rubric dự phòng       : {fallback}")
    print(f"  - Cảnh báo nhầm vai trò video: {len(warnings)} {warnings if warnings else ''}\n")

if __name__ == "__main__":
    for path in INPUT_FILES:
        process_file(path)