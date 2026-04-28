# Real-Time Voice Translator — Trình dịch giọng nói thời gian thực

Ứng dụng desktop Python/PyQt5 giúp nghe âm thanh từ micro hoặc âm thanh hệ thống, nhận diện giọng nói, dịch sang ngôn ngữ đích, tổng hợp giọng đọc AI và phát lại gần thời gian thực.

Dự án phù hợp cho các nhu cầu như:

- Dịch livestream, video, game, cuộc họp hoặc bài giảng.
- Dịch giọng nói từ tiếng Anh/Trung/Nhật/Hàn/... sang tiếng Việt hoặc ngược lại.
- Thử nghiệm nhiều engine STT, dịch thuật và TTS trong cùng một giao diện.
- Chạy TTS local, remote server hoặc SaaS gateway tuỳ cấu hình.

> Dự án được phát triển bởi VivuCloud Lab. Vui lòng giữ thông tin tác giả khi chia sẻ lại.

---

## Mục lục

- [Tính năng chính](#tính-năng-chính)
- [Luồng hoạt động](#luồng-hoạt-động)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Cài đặt nhanh trên Windows](#cài-đặt-nhanh-trên-windows)
- [Cấu hình lần đầu](#cấu-hình-lần-đầu)
- [Cách sử dụng cơ bản](#cách-sử-dụng-cơ-bản)
- [Chọn engine STT, dịch và TTS](#chọn-engine-stt-dịch-và-tts)
- [Thu âm âm thanh hệ thống bằng VB-CABLE](#thu-âm-âm-thanh-hệ-thống-bằng-vb-cable)
- [Cấu hình Gemini Live TTS](#cấu-hình-gemini-live-tts)
- [Cấu hình LLM Translation](#cấu-hình-llm-translation)
- [Cấu hình Qwen3-ASR local](#cấu-hình-qwen3-asr-local)
- [Cấu hình VieNeu-TTS-v2-Turbo local](#cấu-hình-vieneu-tts-v2-turbo-local)
- [Cấu hình Remote GPU Server](#cấu-hình-remote-gpu-server)
- [Cấu hình OmniVoice / SaaS Gateway](#cấu-hình-omnivoice--saas-gateway)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Bảo mật API key](#bảo-mật-api-key)
- [Khắc phục lỗi thường gặp](#khắc-phục-lỗi-thường-gặp)
- [Đóng góp phát triển](#đóng-góp-phát-triển)

---

## Tính năng chính

### 1. Dịch giọng nói thời gian thực

Ứng dụng xử lý pipeline:

```text
Audio Input → STT → Translation → TTS → Audio Output
```

Âm thanh đầu vào có thể đến từ:

- Micro.
- VB-CABLE loopback để nghe âm thanh hệ thống.
- Nguồn audio ảo khác tương thích với Windows.

### 2. Nhiều engine STT

Hỗ trợ nhiều lựa chọn nhận diện giọng nói:

| Engine | Mục đích | Ghi chú |
|---|---|---|
| Faster Whisper | Local STT nhanh | Phù hợp hầu hết người dùng |
| HF Whisper / OpenAI Whisper | Local STT qua Hugging Face hoặc Whisper | Có thể cần GPU/token |
| Groq Cloud API | STT cloud nhanh | Cần Groq API key |
| Remote API | Offload sang server GPU riêng | Dùng thư mục `remote_server/` |
| Qwen3-ASR | Local đa ngôn ngữ, tiếng Trung tốt | Cần model `Qwen3-ASR-1.7B/` |

### 3. Nhiều engine dịch thuật

- Google Translate qua thư viện `translators`.
- LLM Translation qua endpoint OpenAI-compatible như OpenAI, DeepSeek, Gemini-compatible, Ollama local hoặc gateway riêng.
- Hỗ trợ context window để bản dịch tự nhiên hơn giữa các câu.

### 4. Nhiều engine TTS

| Engine | Kiểu chạy | Ghi chú |
|---|---|---|
| gTTS | Cloud đơn giản | Dễ dùng, cần internet |
| Gemini Live TTS | Google AI Studio Live API | Streaming, nhiều worker song song |
| VieNeu-TTS-v2-Turbo | Local/offline | Cần model và codec ONNX/GGUF |
| OmniVoice Local | REST server local | Có prompt cache |
| OmniVoice SaaS Gateway | Gateway/API | Có retry/fallback gTTS |
| Remote VieNeu | Server GPU riêng | Legacy/offload |

### 5. Giao diện dễ dùng

Giao diện PyQt5 chia theo tab:

- **Cơ Bản**: thiết bị âm thanh, STT, dịch thuật, VAD, noise reduction.
- **Giọng Đọc**: chọn TTS, voice cloning, Gemini/VieNeu/OmniVoice/SaaS.
- **Remote Server**: cấu hình remote STT/TTS.

---

## Luồng hoạt động

```text
[Micro / VB-CABLE]
    ↓ audio float32 16kHz
[STT]
    ↓ văn bản gốc
[Translation]
    ↓ văn bản dịch
[TTS]
    ↓ PCM audio
[Loa / tai nghe / thiết bị output]
```

Ứng dụng dùng các thread riêng cho audio capture, STT, dịch và TTS để tránh treo giao diện. Với các engine streaming, audio được đưa vào buffer `deque` để phát ổn định hơn.

---

## Yêu cầu hệ thống

### Khuyến nghị

| Thành phần | Khuyến nghị |
|---|---|
| Hệ điều hành | Windows 10/11 |
| Python | 3.10–3.12 |
| RAM | 8GB trở lên, 16GB+ nếu chạy model local |
| GPU | NVIDIA CUDA nếu chạy STT/TTS local nặng |
| FFmpeg | Nên cài và thêm vào PATH |
| VB-CABLE | Cần nếu muốn thu âm thanh hệ thống |

### Phần mềm nên cài trước

1. Python 3.10–3.12: https://www.python.org/downloads/
2. Git: https://git-scm.com/downloads
3. FFmpeg: https://ffmpeg.org/download.html
4. VB-CABLE: https://vb-audio.com/Cable/

> Nếu chỉ dùng micro, bạn có thể không cần VB-CABLE. Nếu muốn dịch âm thanh từ trình duyệt/game/video thì nên cài VB-CABLE.

---

## Cài đặt nhanh trên Windows

### 1. Clone repo

```bat
git clone https://github.com/caotranquochoai/Voice-Translator-V2
cd Voice-Translator-V2
```

### 2. Tạo môi trường ảo

```bat
python -m venv .venv
.venv\Scripts\activate
```

### 3. Cài dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu dùng MP3 cho voice cloning, đảm bảo `pydub` và FFmpeg hoạt động:

```bat
pip install pydub
```

### 4. Tạo file cấu hình cá nhân

```bat
copy config.example.json config.json
```

Sau đó mở `config.json` và nhập API key nếu bạn dùng các dịch vụ cloud.

### 5. Chạy ứng dụng

```bat
.\run.ps1
```

Nếu PowerShell chặn script, chạy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run.ps1
```

Hoặc chạy trực tiếp:

```bat
python app.py
```

---

## Cấu hình lần đầu

Sau khi mở app:

1. Vào tab **Cơ Bản**.
2. Chọn **Input Device**:
   - Micro nếu muốn dịch giọng nói trực tiếp.
   - `CABLE Output` nếu muốn dịch âm thanh hệ thống qua VB-CABLE.
3. Chọn **Output Device** là loa hoặc tai nghe.
4. Chọn **Source Language** và **Target Language**.
5. Chọn STT engine phù hợp.
6. Chọn engine dịch:
   - Google Translate để dùng nhanh.
   - LLM nếu đã có API key.
7. Vào tab **Giọng Đọc** để chọn TTS engine.
8. Bấm **Bắt đầu**.

Cấu hình sẽ được lưu tự động vào `config.json` khi đóng ứng dụng.

---

## Cách sử dụng cơ bản

### Dịch từ micro sang tiếng Việt

1. Chọn input là micro.
2. Chọn output là loa/tai nghe.
3. Chọn source language là English hoặc ngôn ngữ bạn nói.
4. Chọn target language là Vietnamese.
5. Chọn STT engine `faster_whisper` hoặc engine có sẵn trong UI.
6. Chọn TTS đơn giản như gTTS nếu mới dùng.
7. Bấm **Bắt đầu**.

### Dịch âm thanh từ trình duyệt/game/video

1. Cài VB-CABLE.
2. Trong Windows Sound Settings, đặt output của trình duyệt/game/video sang `CABLE Input`.
3. Trong app, chọn input là `CABLE Output`.
4. Chọn output là tai nghe/loa thật.
5. Bấm **Bắt đầu**.

### Tạm dừng/dừng

- **Tạm dừng**: giữ pipeline nhưng ngừng xử lý tạm thời.
- **Tiếp tục**: xử lý lại.
- **Dừng**: dừng toàn bộ pipeline.
- **Xoá**: xoá text/log trên giao diện.

---

## Chọn engine STT, dịch và TTS

### Cấu hình dễ nhất cho người mới

| Thành phần | Gợi ý |
|---|---|
| STT | Faster Whisper `base` hoặc `small` |
| Translation | Google Translate |
| TTS | gTTS |
| Input | Micro hoặc CABLE Output |
| Output | Tai nghe/loa |

Ưu điểm: dễ chạy, ít cần API key. Nhược điểm: chất lượng/độ trễ tuỳ mạng và máy.

### Cấu hình chất lượng tốt hơn

| Thành phần | Gợi ý |
|---|---|
| STT | Qwen3-ASR hoặc Faster Whisper large |
| Translation | LLM Translation qua DeepSeek/OpenAI-compatible |
| TTS | Gemini Live TTS hoặc OmniVoice SaaS |

Ưu điểm: bản dịch và giọng đọc tự nhiên hơn. Nhược điểm: cần API key hoặc model/server riêng.

### Cấu hình offline/local nhiều nhất

| Thành phần | Gợi ý |
|---|---|
| STT | Faster Whisper hoặc Qwen3-ASR local |
| Translation | Ollama local qua OpenAI-compatible endpoint |
| TTS | VieNeu-TTS-v2-Turbo local |

Ưu điểm: ít phụ thuộc cloud. Nhược điểm: cài đặt phức tạp, cần GPU/RAM tốt.

---

## Thu âm âm thanh hệ thống bằng VB-CABLE

Windows không cho app thu trực tiếp âm thanh của app khác. VB-CABLE tạo một thiết bị âm thanh ảo:

```text
Trình duyệt/game/video → CABLE Input → CABLE Output → Real-Time Voice Translator → Loa/tai nghe
```

Cách thiết lập:

1. Cài VB-CABLE từ https://vb-audio.com/Cable/
2. Mở Windows Sound Settings.
3. Chọn app nguồn phát, đặt output sang `CABLE Input`.
4. Trong Real-Time Voice Translator, chọn input là `CABLE Output`.
5. Chọn output trong app là tai nghe/loa thật.
6. Nhấn Test để nghe âm thanh

Nếu không nghe thấy âm thanh gốc, hãy bật monitor audio trong app hoặc kiểm tra routing âm thanh của Windows.

---

## Cấu hình Gemini Live TTS

Gemini Live TTS dùng Google AI Studio Live API để tổng hợp giọng nói dạng streaming.

### Cần chuẩn bị

- Google AI Studio API key.
- Gói `google-genai` đã có trong `requirements.txt`.

### Cấu hình

Trong `config.json` hoặc UI:

```json
{
  "gemini_tts": true,
  "gemini_api_key": "YOUR_GEMINI_API_KEY",
  "gemini_voice": "Charon",
  "gemini_workers": 3
}
```

Gợi ý:

- `gemini_workers`: 2–4 là hợp lý cho đa số máy.
- Nếu bị quota/rate limit, giảm số worker.
- Nếu audio bị chậm, kiểm tra mạng và log API.

---

## Cấu hình LLM Translation

LLM Translation dùng endpoint tương thích OpenAI API.

Ví dụ OpenAI:

```json
{
  "translate_engine": "LLM",
  "llm_base_url": "https://api.openai.com/v1",
  "llm_api_key": "YOUR_OPENAI_API_KEY",
  "llm_model": "gpt-4o-mini",
  "llm_context_size": 5,
  "llm_timeout": 8
}
```

Ví dụ Ollama local:

```json
{
  "llm_base_url": "http://localhost:11434/v1",
  "llm_api_key": "ollama",
  "llm_model": "qwen2.5:7b"
}
```

Lưu ý:

- Base URL phải kết thúc ở endpoint `/v1` nếu server dùng chuẩn OpenAI-compatible.
- Nếu LLM timeout, app có thể fallback sang Google Translate tuỳ logic hiện tại.
- Không commit `config.json` có API key lên GitHub.

---

## Cấu hình Qwen3-ASR local

Qwen3-ASR phù hợp khi cần nhận diện đa ngôn ngữ, đặc biệt tiếng Trung.

### Cách chuẩn bị model

Đặt model vào thư mục:

```text
Qwen3-ASR-1.7B/
├── config.json
├── tokenizer_config.json
├── model-00001-of-00002.safetensors
├── model-00002-of-00002.safetensors
└── ...
```

Cấu hình trong `config.json`:

```json
{
  "stt_engine": "qwen3_asr",
  "qwen3_model_path": "./Qwen3-ASR-1.7B"
}
```

Lưu ý:

- Thư mục model lớn không được commit lên GitHub.
- Nên dùng GPU nếu có.
- Nếu thiếu package, chạy `pip install qwen-asr`.

---

## Cấu hình VieNeu-TTS-v2-Turbo local

VieNeu-TTS-v2-Turbo là TTS local/offline, có thể dùng voice cloning.

### Cần chuẩn bị

Các thư mục/runtime này không nằm sẵn trong repo public vì dung lượng lớn:

```text
codec/
├── vieneu_encoder.onnx
└── vieneu_decoder.onnx

voice_samples/
├── voice_1.wav
└── voice_2.wav

VieNeu-TTS-v2-Turbo/
└── ... source/model tham chiếu ...
```

Trong một số cấu hình, app có thể tự tải hoặc clone `codec/` nếu thiếu. Nếu không, bạn cần tải thủ công theo hướng dẫn trong tài liệu dự án.

### Cấu hình mẫu

```json
{
  "vieneu_turbo": true,
  "vieneu_turbo_voice": "Tên giọng trong voice_samples",
  "vieneu_turbo_device": "CUDA"
}
```

Nếu dùng voice cloning:

```json
{
  "clone_voice": true,
  "ref_audio": "C:/path/to/reference.wav",
  "ref_text": "Nội dung câu mẫu trong file audio"
}
```

Lưu ý:

- File WAV mẫu nên rõ tiếng, ít nhiễu.
- MP3 cần `pydub` và FFmpeg.
- Local TTS có thể cần `llama-cpp-python` build CUDA để chạy nhanh.

---

## Cấu hình Remote GPU Server

Thư mục `remote_server/` dùng để chạy STT/TTS trên máy GPU khác, sau đó client gửi audio/text qua HTTP.

### Trên server

```bash
cd remote_server
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp config.example.json config.json  # nếu bạn tự tạo file mẫu cho server
./run_server.sh
```

Trên Windows server có thể dùng:

```powershell
cd remote_server
.\run_server.ps1
```

### File cấu hình server mẫu

Tạo `remote_server/config.json` trên server, không commit lên GitHub:

```json
{
  "api_key": "YOUR_PRIVATE_SERVER_KEY",
  "enable_tts": true,
  "tts_workers": 2,
  "default_voice": {
    "audio_file": "/path/to/voice.wav",
    "ref_text": "Xin chào, đây là giọng mẫu."
  }
}
```

### Trên client

Trong app:

1. Mở tab **Remote Server**.
2. Nhập URL server, ví dụ `http://192.168.1.10:8000`.
3. Nhập API key nếu server yêu cầu.
4. Bấm test kết nối.
5. Bật Remote STT hoặc Remote TTS.

---

## Cấu hình OmniVoice / SaaS Gateway

Nếu bạn có OmniVoice local REST server hoặc SaaS Gateway, cấu hình trong tab **Giọng Đọc** hoặc `config.json`.

### OmniVoice local

```json
{
  "omnivoice_tts": true,
  "omnivoice_url": "http://127.0.0.1:8000",
  "omnivoice_lang": "vi",
  "omnivoice_api_key": ""
}
```

### SaaS Gateway

```json
{
  "saas_tts": true,
  "saas_url": "https://your-gateway.example.com/api/v1/stream",
  "saas_api_key": "YOUR_SAAS_API_KEY",
  "saas_lang": "vi",
  "saas_num_step": 12
}
```

Lưu ý:

- SaaS key là secret, không đưa lên repo.
- Nếu gateway trả lỗi quota/503, app có cơ chế retry/fallback tuỳ engine.

---

## Cấu trúc thư mục

```text
voice-translator/
├── app.py                    # GUI orchestrator
├── audio_capture.py          # Thu âm input/micro/loopback
├── audio_monitor.py          # Monitor audio output
├── stt_module.py             # STT engines
├── translate_module.py       # Google/LLM translation
├── tts_module.py             # TTS engines
├── vntts_core.py             # VieNeu local core/legacy
├── requirements.txt          # Dependencies Python
├── run.ps1                   # Script chạy Windows
├── config.example.json       # Config mẫu an toàn
├── README.md                 # Tài liệu người dùng
├── AI.md                     # Tài liệu kiến trúc cho developer/AI
├── API_CLIENT.md             # Ghi chú API client nếu có
├── changelog.md              # Lịch sử thay đổi
├── i18n/                     # File ngôn ngữ UI
├── mixins/                   # Các mixin chia nhỏ app.py
├── utils/                    # Logger/i18n helper
└── remote_server/            # Server GPU/API tuỳ chọn
```

Các thư mục không commit nhưng có thể cần khi chạy local:

```text
.venv/                  # môi trường ảo Python
Qwen3-ASR-1.7B/          # model ASR lớn
codec/                  # ONNX codec cho VieNeu
voice_samples/          # giọng mẫu WAV
VieNeu-TTS-v2-Turbo/    # source/model tham chiếu
logs/                   # log runtime
ghiam/                  # audio ghi âm cá nhân
```

---

## Bảo mật API key

Repo public chỉ nên chứa `config.example.json`. Người dùng tự tạo `config.json` trên máy cá nhân.

Không commit các thông tin sau:

- Gemini API key.
- OpenAI/DeepSeek/Groq API key.
- Hugging Face token.
- SaaS/OmniVoice API key.
- Đường dẫn file cá nhân.
- Audio mẫu/ghi âm cá nhân nếu không muốn public.

Nếu lỡ commit key lên GitHub:

1. Thu hồi hoặc rotate key ngay.
2. Xoá key khỏi lịch sử Git bằng `git filter-repo` hoặc BFG Repo-Cleaner.
3. Force push lại nếu repo đã public.

---

## Khắc phục lỗi thường gặp

### Không thấy thiết bị CABLE Output

- Kiểm tra đã cài VB-CABLE chưa.
- Khởi động lại Windows sau khi cài driver.
- Mở Sound Settings để xác nhận thiết bị xuất hiện.

### Không nghe thấy âm thanh dịch

- Kiểm tra Output Device trong app.
- Bấm nút test loa nếu UI có.
- Kiểm tra âm lượng Windows và app.
- Đảm bảo không chọn nhầm `CABLE Input` làm output cuối.

### App báo lỗi FFmpeg hoặc không đọc được MP3

- Cài FFmpeg.
- Thêm thư mục `bin` của FFmpeg vào PATH.
- Đóng/mở lại terminal hoặc VS Code.

### Lỗi PyTorch/CUDA trên Windows

- Cài đúng bản PyTorch theo CUDA của máy.
- Nếu không cần GPU, bật CPU mode trong UI.
- Tránh import/chạy lung tung trong môi trường khác với `.venv` của project.

### Lỗi thiếu package

Chạy lại:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
```

Nếu vẫn thiếu package cụ thể:

```bat
pip install ten-package-bi-thieu
```

### Lỗi API key

- Kiểm tra `config.json` đã có key chưa.
- Kiểm tra key còn hạn/quota không.
- Kiểm tra base URL có đúng chuẩn `/v1` với LLM OpenAI-compatible không.

### Độ trễ cao

- Dùng model STT nhỏ hơn.
- Giảm số Gemini workers nếu bị rate limit.
- Dùng GPU cho STT/TTS local.
- Tắt noise reduction nếu CPU yếu.
- Giảm backlog bằng cách dùng TTS nhanh hơn.

---

## Đóng góp phát triển

Nếu muốn sửa code:

1. Đọc `AI.md` trước để hiểu kiến trúc.
2. Không đổi tên widget nếu chưa cập nhật `load_settings()` và `save_settings()`.
3. Không xử lý nặng trong callback audio.
4. Không commit model, audio cá nhân, config thật hoặc môi trường ảo.
5. Kiểm tra cú pháp trước khi commit:

```bat
python -m py_compile app.py audio_capture.py audio_monitor.py stt_module.py translate_module.py tts_module.py vntts_core.py
```

---

## Phiên bản

Tài liệu kiến trúc hiện ghi phiên bản **1.8.0** với các bổ sung OmniVoice SaaS Gateway và Voice Library. Một số phần lịch sử thay đổi cũ có thể xem trong `changelog.md`.

---

## Tác giả

Dự án phát triển bởi **VivuCloud Lab**.

- Facebook: https://www.facebook.com/VivuCloud

*Vui lòng giữ thông tin tác giả khi chia sẻ.*
