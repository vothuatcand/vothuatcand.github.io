import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DEFAULT_MODEL = "gemini-3.8-flash"
EXCLUDED_TOKENS = ("-tts", "embedding", "imagen", "veo", "aqa", "bisect", "native-audio", "live-")


def pause_exit(code: int = 0) -> None:
    try:
        input("\nNhan phim Enter de dong cua so...")
    except EOFError:
        pass
    sys.exit(code)


def list_available_models(api_key: str) -> list:
    url = "https://generativelanguage.googleapis.com/v1beta/models"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key}, method="GET")
    out = []
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("models") or []:
            if "generateContent" not in (item.get("supportedGenerationMethods") or []):
                continue
            name = str(item.get("name") or "").replace("models/", "", 1)
            low = name.lower()
            if low.startswith("gemini-") and not any(t in low for t in EXCLUDED_TOKENS):
                out.append(name)
    except Exception:
        pass

    for fallback in ("gemini-3.8-flash", "gemini-flash-latest", "gemini-3.1-pro-preview", "gemini-flash-lite-latest"):
        if fallback not in out:
            out.append(fallback)
    return out


def call_rest_v1beta(api_key: str, model_name: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {"contents": [{"parts": [{"text": "Tra loi dung 1 tu: OK"}]}]}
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
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {he.code}: {body}") from he
    cands = data.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    return "".join(str(p.get("text", "")) for p in parts).strip() or "OK"


def main() -> None:
    print("=" * 64)
    print("  KIEM TRA KET NOI GEMINI API & HE THONG DANH GIA DG-01")
    print("=" * 64)

    if not ENV_PATH.exists():
        print(f"[LOI] Khong tim thay tep .env tai: {ENV_PATH}")
        pause_exit(1)

    api_key = ""
    model_name = DEFAULT_MODEL
    for raw_line in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in ("GEMINI_API_KEY", "VERTEX_API_KEY", "GOOGLE_API_KEY") and v:
            api_key = v
        elif k == "GEMINI_MODEL" and v:
            model_name = v

    if not api_key:
        print("[LOI] Tep .env chua co dong GEMINI_API_KEY=...")
        pause_exit(1)

    try:
        api_key.encode("ascii")
    except UnicodeEncodeError:
        print("[LOI] Khoa API trong .env dang dinh ky tu tieng Viet (khong phai ASCII)!")
        pause_exit(1)

    masked = f"{api_key[:6]}...{api_key[-4:]}"
    print(f"[1/3] Da doc khoa tu .env: {masked} | Model uu tien: {model_name}")

    discovered = list_available_models(api_key)
    models_to_try = [model_name] + [m for m in discovered if m != model_name]
    print(f"      Danh sach model da phuong thuc se thu: {', '.join(models_to_try[:5])}")

    success_mode = None
    errors = []
    for m_try in models_to_try[:5]:
        print(f"      Dang thu model [{m_try}]...")
        try:
            reply = call_rest_v1beta(api_key, m_try)
            success_mode = f"REST AI Studio v1beta [{m_try}] -> Phan hoi: {reply}"
            break
        except Exception as exc:
            err_s = str(exc)
            if "503" in err_s or "UNAVAILABLE" in err_s:
                print(f"      -> [{m_try}] dang qua tai tam thoi (503), thu lai sau 2s...")
                time.sleep(2.0)
                try:
                    reply = call_rest_v1beta(api_key, m_try)
                    success_mode = f"REST AI Studio v1beta [{m_try}] -> Phan hoi: {reply}"
                    break
                except Exception as exc2:
                    err_s = str(exc2)
            errors.append(f"[{m_try}] {err_s}")

    if not success_mode:
        print("\n[2/3] KET NOI GEMINI THAT BAI!")
        for err in errors:
            print(" -", err)
        pause_exit(1)

    print(f"\n[2/3] KET NOI GEMINI THANH CONG! ({success_mode})")

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=3) as r:
            health = json.loads(r.read().decode("utf-8"))
            print(f"[3/3] May chu Web App dang chay: ai_ready={health.get('ai_ready')} | model={health.get('model')}")
            print("\n>>> TAT CA DA SAN SANG! Hay mo http://127.0.0.1:8000 de cham video ngay.")
    except (urllib.error.URLError, TimeoutError):
        print("[3/3] May chu Web App (port 8000) chua bat.")
        print("-> Hay chay lenh sau trong PowerShell de mo Web App:")
        print("   uvicorn grader_api:app --host 127.0.0.1 --port 8000")

    pause_exit(0)


if __name__ == "__main__":
    main()
