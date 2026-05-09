"""Quick API checker for the remote OpenAI-compatible server.

Usage:
    python remote_server/test_openai_api.py

Optional environment variables:
    REMOTE_SERVER_URL=https://your-public-url
    REMOTE_API_KEY=your-api-key
    TTS_TEXT=Text to synthesize
    TTS_VOICE=my_voice_01
    TTS_ALT_VOICE=my_voice_02
    TEST_LEGACY_TTS=1
    TEST_STREAM=1
    STT_AUDIO_PATH=path/to/audio.wav
"""
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


DEFAULT_URL = "http://36.50.134.215:10006"
DEFAULT_API_KEY = "CHANGE_THIS_KEY"

SERVER_URL = os.getenv("REMOTE_SERVER_URL", DEFAULT_URL).rstrip("/")
API_KEY = os.getenv("REMOTE_API_KEY", DEFAULT_API_KEY)
TTS_TEXT = os.getenv(
    "TTS_TEXT",
    "Nhưng chính sự tiện nghi tuyệt đối ấy lại là một nấm mồ chôn vùi ý chí và mục đích sống. Những nỗ lực vươn lên, những khát khao sáng tạo, hay thậm chí là cả những sai lầm ngớ ngẩn mang tính bản năng của con người đều trở nên thừa thãi và bị đánh giá là kém hiệu quả trước sự tối ưu hóa của thuật toán. Beta mang nỗi đau của những vị thần mắc kẹt trong xác phàm. Họ có trong tay mọi công nghệ định hình cả thực tại, có thể can thiệp vào mã gen để xóa bỏ bệnh tật, có thể kéo dài tuổi thọ đến mức gần như bất tử, nhưng tận sâu thẳm, họ là những vị thần cô độc, mục rỗng và lạc lối "
)
TTS_VOICE = os.getenv("TTS_VOICE", "my_voice_01").strip() or "my_voice_01"
TTS_ALT_VOICE = os.getenv("TTS_ALT_VOICE", "my_voice_02").strip() or "my_voice_02"
STT_AUDIO_PATH = os.getenv("STT_AUDIO_PATH", "").strip()
TEST_LEGACY_TTS = os.getenv("TEST_LEGACY_TTS", "0").strip().lower() in ("1", "true", "yes", "on")
TEST_STREAM = os.getenv("TEST_STREAM", "1").strip().lower() in ("1", "true", "yes", "on")

HEADERS = {"Authorization": f"Bearer {API_KEY}"}
LEGACY_HEADERS = {"X-API-Key": API_KEY}
SCRIPT_DIR = Path(__file__).resolve().parent


available_voices: List[Dict[str, Any]] = []
selected_voice: str = TTS_VOICE


def print_step(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    sys.exit(1)


def _print_response(resp: requests.Response, limit: int = 2000) -> None:
    print(f"HTTP {resp.status_code}")
    print(f"Content-Type: {resp.headers.get('content-type')}")
    if resp.text:
        print(resp.text[:limit])


def check_health() -> None:
    print_step("1. Check legacy /health")
    url = f"{SERVER_URL}/health"
    resp = requests.get(url, timeout=20)
    print(f"GET {url}")
    _print_response(resp, 1000)
    if resp.status_code != 200:
        fail("/health failed")


def check_models() -> None:
    print_step("2. Check OpenAI-compatible /v1/models")
    url = f"{SERVER_URL}/v1/models"
    resp = requests.get(url, headers=HEADERS, timeout=20)
    print(f"GET {url}")
    _print_response(resp)
    if resp.status_code != 200:
        fail("/v1/models failed. Check API key and Authorization Bearer auth.")


def check_voices() -> None:
    global available_voices, selected_voice
    print_step("3. Check legacy /tts/voices preset list")
    url = f"{SERVER_URL}/tts/voices"
    resp = requests.get(url, headers=LEGACY_HEADERS, timeout=30)
    print(f"GET {url}")
    _print_response(resp, 4000)
    if resp.status_code != 200:
        fail("/tts/voices failed. Check X-API-Key auth and latest server.py.")

    data = resp.json()
    available_voices = data.get("voices", []) if isinstance(data, dict) else []
    voice_ids = [str(v.get("id")) for v in available_voices if isinstance(v, dict) and v.get("id")]
    print(f"Detected voices: {voice_ids}")

    if TTS_VOICE in voice_ids:
        selected_voice = TTS_VOICE
    elif TTS_ALT_VOICE in voice_ids:
        selected_voice = TTS_ALT_VOICE
    elif voice_ids:
        selected_voice = voice_ids[0]
    else:
        selected_voice = "default"
        print("[WARN] No preset voices returned; falling back to voice='default'.")
    print(f"Selected test voice: {selected_voice}")


def check_select_voice() -> None:
    print_step("4. Check legacy /tts/voices/select")
    if selected_voice == "default":
        print("Skipped: no preset voice available.")
        return

    url = f"{SERVER_URL}/tts/voices/select"
    payload = {"voice_id": selected_voice}
    resp = requests.post(url, headers={**LEGACY_HEADERS, "Content-Type": "application/json"}, json=payload, timeout=30)
    print(f"POST {url}")
    print(f"Payload: {payload}")
    _print_response(resp, 4000)
    if resp.status_code != 200:
        fail("/tts/voices/select failed")


def check_tts(voice: Optional[str] = None, suffix: str = "") -> None:
    test_voice = voice or selected_voice
    print_step(f"5{suffix}. Check OpenAI-compatible /v1/audio/speech voice={test_voice}")
    url = f"{SERVER_URL}/v1/audio/speech"
    payload = {
        "model": "tts-1",
        "input": TTS_TEXT,
        "voice": test_voice,
        "response_format": "wav",
        "speed": 1.0,
    }
    resp = requests.post(url, headers={**HEADERS, "Content-Type": "application/json"}, json=payload, timeout=240)
    print(f"POST {url}")
    print(f"Payload voice: {test_voice}")
    print(f"HTTP {resp.status_code}")
    print(f"Content-Type: {resp.headers.get('content-type')}")
    print(f"Bytes: {len(resp.content)}")
    if resp.status_code != 200:
        print(resp.text[:4000])
        fail("/v1/audio/speech failed")

    safe_voice = test_voice.replace("/", "_").replace("\\", "_")
    out_path = SCRIPT_DIR / f"test_openai_tts_output_{safe_voice}.wav"
    out_path.write_bytes(resp.content)
    print(f"Saved: {out_path}")


def check_alt_voice_if_available() -> None:
    voice_ids = [str(v.get("id")) for v in available_voices if isinstance(v, dict) and v.get("id")]
    if TTS_ALT_VOICE and TTS_ALT_VOICE in voice_ids and TTS_ALT_VOICE != selected_voice:
        check_tts(TTS_ALT_VOICE, suffix="b")
    else:
        print_step("5b. Check alternate preset voice")
        print(f"Skipped: TTS_ALT_VOICE={TTS_ALT_VOICE!r} not available or same as selected voice.")


def check_tts_stream() -> None:
    print_step(f"6. Check OpenAI-compatible /v1/audio/speech/stream raw FLAC voice={selected_voice}")
    if not TEST_STREAM:
        print("Skipped: TEST_STREAM=0")
        return

    url = f"{SERVER_URL}/v1/audio/speech/stream"
    payload = {
        "model": "tts-1",
        "input": TTS_TEXT,
        "voice": selected_voice,
        "response_format": "flac",
        "speed": 1.0,
        "stream_format": "raw",
    }
    with requests.post(
        url,
        headers={**HEADERS, "Content-Type": "application/json"},
        json=payload,
        stream=True,
        timeout=240,
    ) as resp:
        print(f"POST {url}")
        print(f"Payload voice: {selected_voice}")
        print(f"HTTP {resp.status_code}")
        print(f"Content-Type: {resp.headers.get('content-type')}")
        if resp.status_code != 200:
            print(resp.text[:4000])
            fail("/v1/audio/speech/stream failed")

        safe_voice = selected_voice.replace("/", "_").replace("\\", "_")
        out_path = SCRIPT_DIR / f"test_openai_tts_stream_output_{safe_voice}.flac"
        total = 0
        with out_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total += len(chunk)
                f.write(chunk)
                print(f"received {total} bytes", end="\r")
        print(f"\nSaved: {out_path} ({total} bytes)")
        if total <= 0:
            fail("stream returned no audio bytes")


def check_legacy_tts_if_enabled() -> None:
    print_step(f"7. Check legacy /tts voice={selected_voice}")
    if not TEST_LEGACY_TTS:
        print("Skipped: set TEST_LEGACY_TTS=1 to test legacy /tts.")
        return

    url = f"{SERVER_URL}/tts"
    payload = {"text": TTS_TEXT, "voice": selected_voice, "speed": 1.0}
    resp = requests.post(url, headers={**LEGACY_HEADERS, "Content-Type": "application/json"}, json=payload, timeout=240)
    print(f"POST {url}")
    print(f"Payload voice: {selected_voice}")
    print(f"HTTP {resp.status_code}")
    print(f"Content-Type: {resp.headers.get('content-type')}")
    print(f"Bytes: {len(resp.content)}")
    if resp.status_code != 200:
        print(resp.text[:4000])
        fail("legacy /tts failed")

    safe_voice = selected_voice.replace("/", "_").replace("\\", "_")
    out_path = SCRIPT_DIR / f"test_legacy_tts_output_{safe_voice}.wav"
    out_path.write_bytes(resp.content)
    print(f"Saved: {out_path}")


def check_stt_if_audio_exists() -> None:
    print_step("8. Check OpenAI-compatible /v1/audio/transcriptions")
    if not STT_AUDIO_PATH:
        print("Skipped: set STT_AUDIO_PATH=path/to/audio.wav to test transcription.")
        return

    audio_path = Path(STT_AUDIO_PATH)
    if not audio_path.is_file():
        fail(f"STT_AUDIO_PATH does not exist: {audio_path}")

    url = f"{SERVER_URL}/v1/audio/transcriptions"
    with audio_path.open("rb") as f:
        files = {"file": (audio_path.name, f, "audio/wav")}
        data = {"model": "whisper-1", "language": "vi", "response_format": "json"}
        resp = requests.post(url, headers=HEADERS, files=files, data=data, timeout=180)

    print(f"POST {url}")
    _print_response(resp)
    if resp.status_code != 200:
        fail("/v1/audio/transcriptions failed")


def main() -> None:
    print(f"Server URL : {SERVER_URL}")
    print(f"API Key    : {API_KEY[:4]}...{API_KEY[-4:] if len(API_KEY) >= 4 else API_KEY}")
    print(f"TTS_VOICE  : {TTS_VOICE}")
    print(f"ALT_VOICE  : {TTS_ALT_VOICE}")
    check_health()
    check_models()
    check_voices()
    check_select_voice()
    check_tts()
    check_alt_voice_if_available()
    check_tts_stream()
    check_legacy_tts_if_enabled()
    check_stt_if_audio_exists()
    print("\n[OK] All requested API checks completed.")


if __name__ == "__main__":
    main()
