import logging
import queue
import numpy as np

# Pre-initialize torch TRƯỚC PyQt5 để CUDA DLLs được load trước Qt DLLs.
# Bắt buộc trong subprocess (whisper_worker): Python mới khởi động,
# nếu PyQt5/Qt load DLL trước, torch/CUDA sẽ fail với WinError 1114.
try:
    import torch as _torch_pre
    _torch_pre.cuda.is_available()
except Exception:
    pass

from PyQt5.QtCore import QThread, pyqtSignal
import time
import multiprocessing as mp
import traceback

# =====================================================================================
# Silero VAD Loader
# =====================================================================================
def load_silero_vad(device="cpu"):
    """
    Load Silero VAD model từ torch.hub (cache sau lần đầu).
    Returns model hoặc None nếu load thất bại.
    """
    import torch
    try:
        model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            verbose=False,
            trust_repo=True,
        )
        model.to(device)
        model.eval()
        logging.info(f"[VAD] Silero VAD model loaded on {device}.")
        return model
    except Exception as e:
        logging.warning(f"[VAD] Could not load Silero VAD: {e}. Falling back to Energy VAD.")
        return None


# Language code → Qwen3-ASR full language name mapping
QWEN3_LANG_MAP = {
    "en": "English", "zh": "Chinese", "vi": "Vietnamese",
    "ja": "Japanese", "ko": "Korean", "fr": "French",
    "de": "German", "es": "Spanish", "ar": "Arabic",
    "pt": "Portuguese", "ru": "Russian", "th": "Thai",
    "hi": "Hindi", "it": "Italian", "tr": "Turkish",
}


# =====================================================================================
# Whisper Worker Process
# =====================================================================================
def whisper_worker(model_name, language, hf_token, in_queue, out_queue,
                   stt_engine="faster_whisper", use_cpu=False,
                   groq_key="", remote_url="", remote_api_key="",
                   qwen3_model_path=""):
    """
    Worker function that runs in a separate process.
    Loads the appropriate STT model and processes audio.
    Input items from in_queue: dict {"audio": np.array, "prompt": str}
    """
    import torch
    model = None
    pipe = None
    faster_model = None

    device = "cpu" if use_cpu else ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float32 if use_cpu else (torch.float16 if torch.cuda.is_available() else torch.float32)

    logging.info(f"[Worker] Args: engine={stt_engine!r} model={model_name!r} device={device} cpu={use_cpu}")

    if not model_name:
        model_name = "openai/whisper-large-v3-turbo"
        logging.warning(f"[Worker] model_name was empty, falling back to {model_name!r}")

    is_distil_model = "distil" in model_name

    try:
        if stt_engine == "faster_whisper":
            from faster_whisper import WhisperModel
            size_map = {
                "openai/whisper-tiny": "tiny", "openai/whisper-base": "base",
                "openai/whisper-small": "small", "openai/whisper-large-v3-turbo": "large-v3-turbo"
            }
            f_model = size_map.get(model_name, model_name)
            compute_type = "int8" if use_cpu else ("float16" if device == "cuda:0" else "int8")
            faster_model = WhisperModel(f_model, device="cuda" if device == "cuda:0" else "cpu",
                                        compute_type=compute_type)
            logging.info(f"[Worker] Faster Whisper {f_model} loaded on {device}.")

        elif stt_engine == "hf_whisper":
            if is_distil_model:
                model_id = f"distil-whisper/{model_name}"
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
                token_arg = {"token": hf_token} if hf_token else {}
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True,
                    use_safetensors=True, **token_arg)
                model.to(device)
                processor = AutoProcessor.from_pretrained(model_id, **token_arg)
                pipe = pipeline(
                    "automatic-speech-recognition", model=model,
                    tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor,
                    max_new_tokens=128, chunk_length_s=15, batch_size=16,
                    return_timestamps=True, dtype=torch_dtype, device=device,
                )
                logging.info("[Worker] HF pipeline loaded.")
            else:
                import whisper
                model = whisper.load_model(model_name, device=device)
                logging.info("[Worker] OpenAI Whisper loaded.")

        elif stt_engine == "qwen3_asr":
            import torch as _torch
            from qwen_asr import Qwen3ASRModel
            model_path = qwen3_model_path or "./Qwen3-ASR-1.7B"
            _device = "cpu" if use_cpu else ("cuda:0" if _torch.cuda.is_available() else "cpu")
            model = Qwen3ASRModel.from_pretrained(
                model_path,
                dtype=_torch.bfloat16,
                device_map=_device,
                max_inference_batch_size=1,
                max_new_tokens=512,
            )
            logging.info(f"[Worker] Qwen3-ASR loaded from {model_path} on {_device}.")

    except Exception as e:
        tb = traceback.format_exc()
        logging.error(f"[Worker] Failed to load {stt_engine}: {e}\n{tb}")
        out_queue.put({"error": f"Failed to load engine {stt_engine}: {e}"})
        return

    while True:
        try:
            item = in_queue.get()
            if item is None:
                break

            # Support both old bare array and new dict format
            if isinstance(item, dict):
                audio_chunk = item["audio"]
                initial_prompt = item.get("prompt", "")
            else:
                audio_chunk = item
                initial_prompt = ""

            out_queue.put({"status": "processing"})
            transcribed_text = ""

            if stt_engine == "groq_api":
                if not groq_key:
                    transcribed_text = "[Lỗi: Chưa nhập Groq API Key]"
                else:
                    import requests, io, scipy.io.wavfile as wavfile
                    audio_int16 = (audio_chunk * 32767).astype(np.int16)
                    wav_io = io.BytesIO()
                    wavfile.write(wav_io, 16000, audio_int16)
                    headers = {"Authorization": f"Bearer {groq_key}"}
                    files = {"file": ("audio.wav", wav_io.getvalue(), "audio/wav")}
                    data = {"model": "whisper-large-v3-turbo", "response_format": "json"}
                    if language:
                        data["language"] = language
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers=headers, files=files, data=data, timeout=10
                    )
                    transcribed_text = resp.json().get("text", "").strip() if resp.status_code == 200 \
                        else f"[Groq Lỗi {resp.status_code}]"

            elif stt_engine == "remote_api":
                if not remote_url:
                    transcribed_text = "[Lỗi: Chưa nhập Remote Server URL]"
                else:
                    import requests, io, soundfile as sf
                    flac_io = io.BytesIO()
                    sf.write(flac_io, audio_chunk.astype(np.float32), 16000, format='FLAC')
                    headers = {"X-API-Key": remote_api_key}
                    files = {"file": ("audio.flac", flac_io.getvalue(), "audio/flac")}
                    params = {"language": language} if language else {}
                    resp = requests.post(f"{remote_url}/stt", headers=headers, files=files,
                                         params=params, timeout=15)
                    if resp.status_code == 200:
                        transcribed_text = resp.json().get("text", "").strip()
                    elif resp.status_code == 403:
                        transcribed_text = "[Lỗi: Remote API Key không đúng]"
                    else:
                        transcribed_text = f"[Remote STT Lỗi {resp.status_code}]"

            elif stt_engine == "faster_whisper":
                kwargs = {"beam_size": 5, "condition_on_previous_text": False}
                if language:
                    kwargs["language"] = language
                if initial_prompt:
                    kwargs["initial_prompt"] = initial_prompt
                audio_np = audio_chunk.astype(np.float32)
                segments, _ = faster_model.transcribe(audio_np, **kwargs)
                transcribed_text = " ".join([s.text for s in segments]).strip()

            elif stt_engine == "hf_whisper":
                if is_distil_model:
                    gen_kwargs = {}
                    if language:
                        gen_kwargs["language"] = language
                    result = pipe(audio_chunk, generate_kwargs=gen_kwargs)
                    transcribed_text = result.get("text", "").strip()
                else:
                    result = model.transcribe(audio_chunk, language=language,
                                              fp16=(torch_dtype == torch.float16),
                                              initial_prompt=initial_prompt if initial_prompt else None)
                    transcribed_text = result.get("text", "").strip()

            elif stt_engine == "qwen3_asr":
                qwen_lang = QWEN3_LANG_MAP.get(language) if language else None
                results = model.transcribe(
                    audio=(audio_chunk.astype(np.float32), 16000),
                    language=qwen_lang,
                )
                transcribed_text = results[0].text.strip() if results else ""
                if not language and results:
                    detected = getattr(results[0], "language", "")
                    if detected:
                        logging.info(f"[Qwen3-ASR] Detected language: {detected}")

            if transcribed_text:
                out_queue.put({"text": transcribed_text})
            else:
                out_queue.put({"status": "done_silent"})

        except Exception as e:
            logging.error(f"[Worker] Transcription error: {e}")
            out_queue.put({"error": f"Transcription error: {e}"})

    logging.info("[Worker] Whisper worker process finished.")


# =====================================================================================
# Base STT Thread
# =====================================================================================
class SttBaseThread(QThread):
    transcription_updated = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, audio_queue, stt_queue, parent=None):
        super().__init__(parent)
        self.audio_queue = audio_queue
        self.stt_queue = stt_queue
        self._is_running = False
        self._is_paused = False

    def run(self):
        raise NotImplementedError

    def stop(self):
        logging.info("Stopping STT thread.")
        self._is_running = False
        self.wait()

    def pause(self):
        logging.info("Pausing STT thread.")
        self._is_paused = True

    def resume(self):
        logging.info("Resuming STT thread.")
        self._is_paused = False


# =====================================================================================
# Main Whisper STT Thread
# =====================================================================================
class WhisperLocalThread(SttBaseThread):
    def __init__(self, audio_queue, translate_queue,
                 model_name="openai/whisper-large-v3-turbo",
                 language=None, silence_duration=0.8, energy_threshold=300,
                 max_processing_length=20.0, enable_noise_reduction=True,
                 hf_token=None, stt_engine="faster_whisper",
                 use_cpu=False, groq_key="", remote_url="", remote_api_key="",
                 # --- Silero VAD params ---
                 use_silero_vad=True, vad_threshold=0.5,
                 vad_device="cpu", min_silence_ms=600,
                 # --- Short Segment Filter ---
                 min_segment_words=5, fragment_timeout=3.0,
                 qwen3_model_path="",
                 parent=None):
        super().__init__(audio_queue, translate_queue, parent)

        self.model_name = model_name
        self.language = language
        self.hf_token = hf_token
        self.silence_duration = silence_duration
        self.energy_threshold = energy_threshold
        self.max_processing_length = max_processing_length
        self.enable_noise_reduction = enable_noise_reduction
        self.stt_engine = stt_engine
        self.use_cpu = use_cpu
        self.groq_key = groq_key
        self.remote_url = remote_url
        self.remote_api_key = remote_api_key
        self.qwen3_model_path = qwen3_model_path

        # Silero VAD
        self.use_silero_vad = use_silero_vad
        self.vad_threshold = vad_threshold
        self.vad_device = vad_device
        self.min_silence_ms = min_silence_ms

        # Short Segment Filter
        self.min_segment_words = max(1, int(min_segment_words))
        self.fragment_timeout = fragment_timeout

        self.worker_in_queue = mp.Queue()
        self.worker_out_queue = mp.Queue()

        self.audio_buffer = np.array([], dtype=np.float32)
        self.sample_rate = 16000
        self.last_speech_time = time.time()
        self.worker_process = None

        # Context prompt: 40 từ cuối của transcript trước
        self._last_prompt: str = ""
        # Short segment pending buffer
        self._pending_fragment: str = ""
        self._pending_since: float = 0.0

    # ------------------------------------------------------------------
    def _update_prompt(self, text: str):
        """Giữ 40 từ cuối làm initial_prompt cho lần transcribe tiếp theo."""
        words = text.split()
        self._last_prompt = " ".join(words[-40:]) if len(words) > 40 else text

    # ------------------------------------------------------------------
    def _push_to_queue(self, text: str):
        """Gui text xuong translate_queue, emit UI signal va cap nhat initial_prompt."""
        text = text.strip()
        if not text:
            return
        logging.info(f"[STT→Q] {text[:80]}")
        self.stt_queue.put(text)
        self.transcription_updated.emit(text)  # Chi hien thi khi da du tu
        self._update_prompt(text)

    # ------------------------------------------------------------------
    def _receive_text(self, text: str):
        """
        Short Segment Filter: gộp mảnh câu ngắn trước khi đưa xuống translate.
        - Segment đủ dài (>= min_segment_words) → flush pending + send ngay
        - Segment ngắn → tích vào pending, kiểm tra lại tổng
        """
        combined = (self._pending_fragment + " " + text).strip() if self._pending_fragment else text
        word_count = len(combined.split())

        if word_count >= self.min_segment_words:
            # Đủ dài → gửi ngay, zero extra latency
            self._push_to_queue(combined)
            self._pending_fragment = ""
            self._pending_since = 0.0
        else:
            # Ngắn → tiếp tục tích
            self._pending_fragment = combined
            if self._pending_since == 0.0:
                self._pending_since = time.time()
            logging.debug(f"[SSF] Pending ({word_count}w): {combined[:60]}")

    # ------------------------------------------------------------------
    def _check_timeout_flush(self):
        """Nếu pending đã chờ quá fragment_timeout → flush bất kể."""
        if (self._pending_fragment
                and self._pending_since > 0
                and time.time() - self._pending_since >= self.fragment_timeout):
            logging.info(f"[SSF] Timeout flush: {self._pending_fragment[:60]}")
            self._push_to_queue(self._pending_fragment)
            self._pending_fragment = ""
            self._pending_since = 0.0

    # ------------------------------------------------------------------
    def run(self):
        self._is_running = True
        self._is_paused = False

        # --- Khởi động worker process ---
        try:
            logging.info("Starting Whisper worker process...")
            self.worker_process = mp.Process(
                target=whisper_worker,
                args=(self.model_name, self.language, self.hf_token,
                      self.worker_in_queue, self.worker_out_queue,
                      self.stt_engine, self.use_cpu, self.groq_key,
                      self.remote_url, self.remote_api_key,
                      self.qwen3_model_path)
            )
            self.worker_process.start()
            logging.info("Whisper STT thread and worker process started.")
        except Exception as e:
            self.error.emit(f"Failed to start worker process: {e}")
            return

        # --- Load Silero VAD (nếu bật) ---
        vad_model = None
        if self.use_silero_vad:
            vad_model = load_silero_vad(self.vad_device)
            # Nếu load thất bại, vad_model = None → tự động dùng Energy VAD

        # --- Tính số silence frames ---
        # Silero VAD xử lý 512 samples/chunk = 32ms tại 16kHz
        VAD_CHUNK = 512
        VAD_CHUNK_MS = VAD_CHUNK / self.sample_rate * 1000  # 32ms
        min_silence_frames = max(1, int(self.min_silence_ms / VAD_CHUNK_MS))

        # --- Silero VAD state ---
        silence_counter = 0

        # --- Main loop ---
        while self._is_running:
            # Đọc kết quả từ worker
            try:
                result = self.worker_out_queue.get_nowait()
                if "error" in result:
                    self.error.emit(result["error"])
                elif "text" in result:
                    text = result["text"]
                    logging.info(f"Transcribed: {text}")
                    # Khong emit UI o day nua - de _push_to_queue xu ly
                    # (chi hien thi khi da gop du min_segment_words tu)
                    self._receive_text(text)  # Short Segment Filter
                elif "status" in result:
                    logging.info(f"[Worker] Status: {result['status']}")
            except queue.Empty:
                pass
            # Periodic timeout flush (mỗi vòng lặp khi không có audio)
            self._check_timeout_flush()

            if self._is_paused:
                self.msleep(50)
                continue

            # Đọc audio chunk từ mic/loopback
            try:
                audio_chunk = self.audio_queue.get(timeout=0.05)
            except queue.Empty:
                # Kiểm tra force-flush (energy VAD timeout)
                if not vad_model:
                    if (time.time() - self.last_speech_time > self.silence_duration
                            and len(self.audio_buffer) > 0):
                        self._process_buffer()
                continue
            except Exception as e:
                logging.error(f"STT thread audio read error: {e}")
                self.error.emit(str(e))
                continue

            # ---- Silero VAD path ----
            if vad_model is not None:
                try:
                    # --- Đảm bảo mono 1D trước khi đưa vào Silero ---
                    chunk = audio_chunk
                    if chunk.ndim > 1:
                        # Stereo/multi-channel → lấy trung bình các kênh → mono
                        chunk = chunk.mean(axis=-1)

                    # Lấy đúng 512 mẫu (zero-pad nếu chunk ngắn hơn)
                    if len(chunk) >= VAD_CHUNK:
                        chunk_512 = chunk[:VAD_CHUNK].astype(np.float32)
                    else:
                        chunk_512 = np.pad(chunk.astype(np.float32), (0, VAD_CHUNK - len(chunk)))

                    # Shape: (1, 512) — đúng yêu cầu Silero VAD
                    import torch
                    wav_tensor = torch.from_numpy(chunk_512).unsqueeze(0).to(self.vad_device)
                    with torch.no_grad():
                        speech_prob = vad_model(wav_tensor, self.sample_rate).item()

                    if speech_prob >= self.vad_threshold:
                        # Có giọng nói → tích vào buffer
                        self.audio_buffer = np.append(self.audio_buffer, audio_chunk)
                        silence_counter = 0
                        self.last_speech_time = time.time()
                        # Force-cut nếu buffer quá dài
                        if len(self.audio_buffer) / self.sample_rate >= self.max_processing_length:
                            logging.info(f"[VAD] Force-cut at {self.max_processing_length}s")
                            self._process_buffer()
                            silence_counter = 0
                    else:
                        # Im lặng
                        if len(self.audio_buffer) > 0:
                            silence_counter += 1
                            if silence_counter >= min_silence_frames:
                                # Im lặng đủ lâu → cắt
                                self._process_buffer()
                                silence_counter = 0

                except Exception as e:
                    logging.warning(f"[VAD] Silero inference error: {e}, skipping chunk")
                    continue

            # ---- Energy VAD path (fallback) ----
            else:
                rms = np.sqrt(np.mean((audio_chunk * 32767) ** 2))
                is_speech = rms > self.energy_threshold

                if is_speech:
                    self.audio_buffer = np.append(self.audio_buffer, audio_chunk)
                    self.last_speech_time = time.time()
                    if len(self.audio_buffer) / self.sample_rate >= self.max_processing_length:
                        self._process_buffer()
                else:
                    if (time.time() - self.last_speech_time > self.silence_duration
                            and len(self.audio_buffer) > 0):
                        self._process_buffer()

        # --- Dừng worker ---
        if self.worker_process:
            logging.info("Sending stop signal to worker process...")
            self.worker_in_queue.put(None)
            self.worker_process.join(timeout=5)
            if self.worker_process.is_alive():
                logging.warning("Worker did not terminate. Terminating forcefully.")
                self.worker_process.terminate()

        logging.info("Whisper STT thread finished.")

    # ------------------------------------------------------------------
    def _process_buffer(self):
        """Gửi audio_buffer sang worker process để transcribe."""
        if len(self.audio_buffer) < self.sample_rate * 0.3:
            self.audio_buffer = np.array([], dtype=np.float32)
            return

        try:
            duration = len(self.audio_buffer) / self.sample_rate
            logging.info(f"Processing audio buffer of length {duration:.2f}s.")
            audio_to_process = self.audio_buffer.copy()
            self.audio_buffer = np.array([], dtype=np.float32)

            if self.enable_noise_reduction:
                logging.info("Applying noise reduction to buffer.")
                import noisereduce as nr
                audio_to_process = nr.reduce_noise(
                    y=audio_to_process, sr=self.sample_rate,
                    stationary=True, prop_decrease=0.8
                )

            logging.info("Sending buffer to worker.")
            self.worker_in_queue.put({
                "audio": audio_to_process,
                "prompt": self._last_prompt,
            })

        except Exception as e:
            logging.error(f"Error sending buffer to worker: {e}")
            self.error.emit(f"Worker communication error: {e}")
