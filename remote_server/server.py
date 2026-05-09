"""
Remote Inference Server — Chạy trên máy chủ GPU từ xa
Cung cấp 2 endpoint AI:
  POST /stt  — nhận WAV bytes, trả text JSON (Whisper Large-v3)
  POST /tts  — nhận JSON {text, speed}, trả WAV bytes (VieNeu-TTS)
Bảo mật: Header X-API-Key kiểm tra mỗi request.
"""
import os
import io
import sys
import json
import struct
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import base64

import numpy as np
import scipy.io.wavfile as wavfile
from fastapi import FastAPI, File, Form, UploadFile, Header, HTTPException, Depends
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

# ─── Load config ──────────────────────────────────────────────────────────────
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    SERVER_CONFIG = json.load(f)

# Them ca thu muc hien tai va thu muc cha vao sys.path de import vntts_core
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR  = os.path.dirname(CURRENT_DIR)
for _d in [CURRENT_DIR, PARENT_DIR]:
    if _d not in sys.path:
        sys.path.insert(0, _d)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="Voice Translator Remote Inference Server", version="1.0.0")

# Global model references (lazy-loaded luc startup)
whisper_model = None
tts_engine   = None
current_voice_info = {"voice_file": None, "ref_text": None, "active": False}

# Thu muc luu giong mac dinh
VOICES_DIR = os.path.join(os.path.dirname(__file__), "voices")
os.makedirs(VOICES_DIR, exist_ok=True)

# Thread pool cho TTS inference (non-blocking, parallel)
_TTS_WORKERS = int(SERVER_CONFIG.get("tts_workers", 2))
_tts_executor = ThreadPoolExecutor(max_workers=_TTS_WORKERS, thread_name_prefix="tts")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.info(f"[Server] TTS workers: {_TTS_WORKERS}")


# ─── API Key Auth ────────────────────────────────────────────────────────────
async def verify_api_key(x_api_key: str = Header(...)):
    """Dependency: xác thực API Key ở mọi endpoint legacy được bảo vệ."""
    configured_key = SERVER_CONFIG.get("api_key", "")
    if not configured_key or x_api_key != configured_key:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")


def _openai_error(message: str, code: str, status_code: int = 400):
    """Tạo lỗi JSON gần chuẩn OpenAI cho các endpoint /v1/*."""
    raise HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": None,
                "code": code,
            }
        },
    )


async def verify_bearer_token(authorization: Optional[str] = Header(None)):
    """Dependency: xác thực Authorization: Bearer <api_key> cho API OpenAI-compatible."""
    configured_key = SERVER_CONFIG.get("api_key", "")
    if not configured_key:
        _openai_error("Server API key is not configured", "server_auth_not_configured", 401)
    if not authorization or not authorization.lower().startswith("bearer "):
        _openai_error("Missing Authorization Bearer token", "missing_api_key", 401)
    token = authorization.split(" ", 1)[1].strip()
    if token != configured_key:
        _openai_error("Invalid authentication credentials", "invalid_api_key", 401)


# ─── LMDeploy TTS Wrapper ─────────────────────────────────────────────────────
class LMDeployTTSWrapper:
    """
    Wrap lmdeploy pipeline + NeuCodec de expose cung interface voi MinimalVieNeuTTS.
    lmdeploy su dung TurboMind engine: KV cache + CUDA kernels toi uu = 3-6x nhanh hon torch raw.
    """
    def __init__(self, repo_id: str, device: str = "cuda:0"):
        import torch
        from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig
        from neucodec import DistillNeuCodec
        from sea_g2p import G2P, Normalizer
        from transformers import AutoTokenizer

        logging.info(f"[TTS/lmdeploy] Loading TurboMind pipeline for {repo_id}...")
        self._pipe = pipeline(
            repo_id,
            backend_config=TurbomindEngineConfig(tp=1, cache_max_entry_count=0.8),
        )
        self._gen_cfg = GenerationConfig(max_new_tokens=2048, temperature=1.0, do_sample=True)

        self._tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self._normalizer = Normalizer()
        self._g2p = G2P(lang="vi")

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self._codec = DistillNeuCodec.from_pretrained("neuphonic/distill-neucodec").to(dev)
        self._codec.eval()
        self._device = dev
        self._torch = torch

        # Cache voice
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""

        self._preset_voices = {}
        self._default_voice = None
        self._active_voice_id = None
        self._load_preset_voices()

        # Prefetch special tokens
        self._speech_end_id = self._tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        self._text_replace_id = self._tokenizer.convert_tokens_to_ids("<|TEXT_REPLACE|>")
        self._text_start_id = self._tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        self._text_end_id = self._tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")
        self._speech_replace_id = self._tokenizer.convert_tokens_to_ids("<|SPEECH_REPLACE|>")
        self._speech_start_id = self._tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")

        import re as _re
        self._RE_SPEECH = _re.compile(r"<\|speech_(\d+)\|>")
        logging.info("[TTS/lmdeploy] TurboMind pipeline ready.")

    def _load_preset_voices(self):
        candidates = [
            os.path.join(VOICES_DIR, "voices.json"),
            os.path.join(VOICES_DIR, "voices.local.json"),
        ]
        for path in candidates:
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                presets = data.get("presets", {})
                if isinstance(presets, dict):
                    self._preset_voices.update(presets)
                    logging.info(f"[TTS/lmdeploy] Loaded {len(presets)} preset voice(s) from {path}")
                if data.get("default_voice") and not self._default_voice:
                    self._default_voice = data.get("default_voice")
            except Exception as e:
                logging.warning(f"[TTS/lmdeploy] Cannot load voices file {path}: {e}")
        if self._default_voice is None and self._preset_voices:
            self._default_voice = next(iter(self._preset_voices))
        if self._default_voice:
            try:
                self.set_preset_voice(self._default_voice)
            except Exception as e:
                logging.warning(f"[TTS/lmdeploy] Cannot activate default preset voice {self._default_voice}: {e}")

    def list_preset_voices(self):
        return [
            {
                "id": vid,
                "description": data.get("description", vid) if isinstance(data, dict) else vid,
                "is_default": vid == self._default_voice,
                "is_active": vid == self._active_voice_id,
                "codes_count": len(data.get("codes", [])) if isinstance(data, dict) else 0,
            }
            for vid, data in self._preset_voices.items()
        ]

    def get_preset_voice(self, voice_id=None):
        vid = (voice_id or self._default_voice or "").strip()
        if not vid:
            raise ValueError("No voice_id specified and no default voice available.")
        if vid not in self._preset_voices:
            raise ValueError(f"Voice '{vid}' not found. Available: {list(self._preset_voices.keys())}")
        voice = self._preset_voices[vid]
        if not isinstance(voice, dict) or "codes" not in voice or "text" not in voice:
            raise ValueError(f"Voice '{vid}' is invalid; expected codes + text.")
        return voice

    def set_preset_voice(self, voice_id=None):
        vid = (voice_id or self._default_voice or "").strip()
        voice = self.get_preset_voice(vid)
        self.cached_ref_codes = [int(x) for x in voice.get("codes", [])]
        ref_text = voice.get("text", "") or ""
        self.cached_ref_phonemes = self._g2p.phonemize_batch([self._normalizer.normalize(ref_text)])[0] if ref_text else ""
        self._active_voice_id = vid
        logging.info(f"[TTS/lmdeploy] Preset voice active: {vid} | codes={len(self.cached_ref_codes)} | ref_text_len={len(ref_text)}")
        return {"id": vid, "description": voice.get("description", vid), "codes_count": len(self.cached_ref_codes)}

    def set_reference_voice(self, ref_audio_path=None, ref_text=None):
        import torch, librosa
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""
        self._active_voice_id = None
        if ref_audio_path and ref_text:
            try:
                wav, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
                wav_t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(self._device)
                with torch.no_grad():
                    codes = self._codec.encode_code(audio_or_path=wav_t).squeeze(0).squeeze(0)
                self.cached_ref_codes = codes.cpu().tolist()
                self.cached_ref_phonemes = self._g2p.phonemize_batch(
                    [self._normalizer.normalize(ref_text)])[0]
                logging.info("[TTS/lmdeploy] Reference voice cached.")
            except Exception as e:
                logging.error(f"[TTS/lmdeploy] set_reference_voice error: {e}")

    def _build_prompt_str(self, text: str) -> str:
        """Tra prompt string (khong tensor) de truyen vao lmdeploy pipeline."""
        phonemes = self._g2p.phonemize_batch([self._normalizer.normalize(text)])[0]
        full_ph = f"{self.cached_ref_phonemes} {phonemes}" if self.cached_ref_phonemes else f" {phonemes}"
        ids = self._tokenizer.encode(full_ph, add_special_tokens=False)
        chat = "user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>"
        all_ids = self._tokenizer.encode(chat)
        tr_idx = all_ids.index(self._text_replace_id)
        all_ids = all_ids[:tr_idx] + [self._text_start_id] + ids + [self._text_end_id] + all_ids[tr_idx+1:]
        sr_idx = all_ids.index(self._speech_replace_id)
        if self.cached_ref_codes:
            ref_str = "".join([f"<|speech_{i}|>" for i in self.cached_ref_codes])
            ref_toks = self._tokenizer.encode(ref_str, add_special_tokens=False)
            all_ids = all_ids[:sr_idx] + [self._speech_start_id] + list(ref_toks)
        else:
            all_ids = all_ids[:sr_idx] + [self._speech_start_id]
        return self._tokenizer.decode(all_ids)

    def infer(self, text: str, voice: str = None):
        import numpy as np
        if not text.strip():
            return np.array([], dtype=np.float32)
        try:
            if voice and voice not in ("default", "alloy", "echo", "fable", "onyx", "nova", "shimmer"):
                self.set_preset_voice(voice)
            prompt = self._build_prompt_str(text)
            result = self._pipe(prompt, gen_config=self._gen_cfg)
            output_str = result.text if hasattr(result, "text") else str(result)
            ids = [int(m) for m in self._RE_SPEECH.findall(output_str)]
            if not ids:
                return np.array([], dtype=np.float32)
            with self._torch.no_grad():
                codes = self._torch.tensor(ids, dtype=self._torch.long)[None, None, :].to(self._device)
                wav = self._codec.decode_code(codes).cpu().numpy()
            return wav[0, 0, :]
        except Exception as e:
            logging.error(f"[TTS/lmdeploy] infer error: {e}")
            import numpy as np
            return np.array([], dtype=np.float32)

    def stream_infer(self, text: str, chunk_tokens: int = 50, voice: str = None):
        """Fallback: lmdeploy stream dung generator; decode tung 50 speech tokens."""
        import numpy as np
        if not text.strip():
            return
        try:
            if voice and voice not in ("default", "alloy", "echo", "fable", "onyx", "nova", "shimmer"):
                self.set_preset_voice(voice)
            prompt = self._build_prompt_str(text)
            speech_buf = []
            for response in self._pipe.stream_infer(prompt, gen_config=self._gen_cfg):
                chunk_text = response.text if hasattr(response, "text") else str(response)
                speech_buf.extend([int(m) for m in self._RE_SPEECH.findall(chunk_text)])
                if len(speech_buf) >= chunk_tokens:
                    with self._torch.no_grad():
                        codes = self._torch.tensor(speech_buf, dtype=self._torch.long)[
                            None, None, :].to(self._device)
                        wav = self._codec.decode_code(codes).cpu().numpy()[0, 0, :]
                    yield wav
                    speech_buf = []
            if speech_buf:
                with self._torch.no_grad():
                    codes = self._torch.tensor(speech_buf, dtype=self._torch.long)[
                        None, None, :].to(self._device)
                    wav = self._codec.decode_code(codes).cpu().numpy()[0, 0, :]
                yield wav
        except Exception as e:
            logging.error(f"[TTS/lmdeploy] stream_infer error: {e}")


# ─── Startup: Load Models ────────────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global whisper_model, tts_engine

    if SERVER_CONFIG.get("enable_stt", True):
        try:
            from faster_whisper import WhisperModel
            model_name = SERVER_CONFIG.get("whisper_model", "large-v3")
            compute_type = SERVER_CONFIG.get("whisper_compute_type", "float16")
            logging.info(f"[STT] Loading Whisper {model_name} on CUDA ({compute_type})...")
            whisper_model = WhisperModel(model_name, device="cuda", compute_type=compute_type)
            logging.info(f"[STT] Whisper {model_name} loaded successfully.")
        except Exception as e:
            logging.error(f"[STT] Failed to load Whisper: {e}")

    if SERVER_CONFIG.get("enable_tts", True):
        vntts_model = SERVER_CONFIG.get("vntts_model", "pnnbao-ump/VieNeu-TTS-0.3B")
        tts_backend = SERVER_CONFIG.get("tts_backend", "torch")  # "torch" | "lmdeploy"
        try:
            if tts_backend == "lmdeploy":
                logging.info(f"[TTS] Backend: lmdeploy TurboMind — {vntts_model}")
                tts_engine = LMDeployTTSWrapper(repo_id=vntts_model, device="cuda:0")
            else:
                from vntts_core import MinimalVieNeuTTS
                logging.info(f"[TTS] Backend: torch (BF16+FlashAttn) — {vntts_model}")
                tts_engine = MinimalVieNeuTTS(repo_id=vntts_model, device="cuda:0")
            logging.info(f"[TTS] Engine loaded successfully (backend={tts_backend}).")

            # Auto-load default_voice tu config neu co
            dv = SERVER_CONFIG.get("default_voice", {})
            dv_file = dv.get("audio_file", "").strip()
            dv_text = dv.get("ref_text", "").strip()
            if dv_file and os.path.isfile(dv_file):
                try:
                    tts_engine.set_reference_voice(ref_audio_path=dv_file, ref_text=dv_text)
                    current_voice_info.update({"voice_file": os.path.basename(dv_file),
                                               "ref_text": dv_text, "active": True})
                    logging.info(f"[TTS] Default voice loaded: {dv_file!r}")
                except Exception as ve:
                    logging.warning(f"[TTS] Could not load default_voice: {ve}")
        except Exception as e:
            import traceback
            logging.error(f"[TTS] Failed to load engine (backend={tts_backend}): {e}\n{traceback.format_exc()}")



# ─── Shared helpers for legacy + OpenAI-compatible endpoints ─────────────────
def _decode_audio_upload_to_float32(audio_bytes: bytes):
    """Decode WAV/FLAC bytes -> mono float32 numpy array + sample_rate."""
    try:
        import soundfile as sf
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception:
        sample_rate, audio_data = wavfile.read(io.BytesIO(audio_bytes))
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32767.0
        elif audio_data.dtype == np.float32:
            audio_data = audio_data.astype(np.float32)
        else:
            audio_data = audio_data.astype(np.float32)

    if audio_data.ndim > 1:
        audio_data = audio_data[:, 0]
    return audio_data.astype(np.float32), sample_rate


def _run_whisper_transcription(audio_float: np.ndarray, language: Optional[str] = None) -> str:
    """Run faster-whisper transcription and return merged text."""
    kwargs = {"beam_size": 5, "condition_on_previous_text": False}
    if language:
        kwargs["language"] = language
    segments, _ = whisper_model.transcribe(audio_float, **kwargs)
    return " ".join([seg.text for seg in segments]).strip()


def _apply_tts_speed(audio_data: np.ndarray, speed: float) -> np.ndarray:
    if speed == 1.0:
        return audio_data
    try:
        import librosa
        return librosa.effects.time_stretch(audio_data, rate=speed).astype(np.float32)
    except Exception as e:
        logging.warning(f"[TTS] Speed adjustment failed: {e}")
        return audio_data


def _encode_audio_bytes(audio_data: np.ndarray, response_format: str = "wav", sample_rate: int = 24000):
    """Encode float32 audio to requested OpenAI-compatible binary format."""
    fmt = (response_format or "wav").lower()
    audio_data = np.asarray(audio_data, dtype=np.float32)
    audio_i16 = np.clip(audio_data * 32767, -32768, 32767).astype(np.int16)

    if fmt == "pcm":
        return audio_i16.tobytes(), "audio/pcm"
    if fmt == "flac":
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio_data, sample_rate, format="FLAC")
        return buf.getvalue(), "audio/flac"
    if fmt in ("wav", "mp3", "opus", "aac"):
        # VieNeu local chỉ encode native WAV/FLAC/PCM; các format OpenAI khác fallback WAV.
        buf = io.BytesIO()
        wavfile.write(buf, sample_rate, audio_i16)
        return buf.getvalue(), "audio/wav"
    _openai_error(f"Unsupported response_format: {response_format}", "unsupported_response_format", 400)


def _encode_audio_response(audio_data: np.ndarray, response_format: str = "wav", sample_rate: int = 24000):
    content, media_type = _encode_audio_bytes(audio_data, response_format, sample_rate)
    return Response(content=content, media_type=media_type)


async def _synthesize_audio_float32(text: str, speed: float = 1.0, voice: str = None) -> np.ndarray:
    """Run TTS inference in executor and return float32 PCM."""
    if not text or not text.strip():
        _openai_error("Input text is required", "input_required", 400)
    loop = asyncio.get_event_loop()
    audio_data = await loop.run_in_executor(_tts_executor, lambda: tts_engine.infer(text, voice=voice))
    if audio_data is None or len(audio_data) == 0:
        raise HTTPException(status_code=500, detail="TTS returned empty audio.")
    return _apply_tts_speed(np.asarray(audio_data, dtype=np.float32), speed)


def _iter_tts_audio_chunks(text: str, speed: float, response_format: str, stream_format: str, voice: str = None):
    """Yield OpenAI-compatible TTS streaming bytes. No legacy length-prefix."""
    fmt = (response_format or "flac").lower()
    s_fmt = (stream_format or "raw").lower()

    def _iter_audio_arrays():
        if hasattr(tts_engine, "stream_infer"):
            yield from tts_engine.stream_infer(text, voice=voice)
        else:
            yield tts_engine.infer(text, voice=voice)

    for wav_chunk in _iter_audio_arrays():
        if wav_chunk is None or len(wav_chunk) == 0:
            continue
        wav_chunk = _apply_tts_speed(np.asarray(wav_chunk, dtype=np.float32), speed)
        chunk_bytes, _media_type = _encode_audio_bytes(wav_chunk, fmt, 24000)
        if s_fmt == "sse":
            payload = json.dumps({
                "type": "audio.delta",
                "audio": base64.b64encode(chunk_bytes).decode("ascii"),
            }, ensure_ascii=False)
            yield f"data: {payload}\n\n".encode("utf-8")
        else:
            yield chunk_bytes

    if s_fmt == "sse":
        yield b'data: {"type":"audio.done"}\n\n'


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """Kiem tra server con song — khong can API Key."""
    return {
        "status": "ok",
        "stt_enabled": SERVER_CONFIG.get("enable_stt", True),
        "tts_enabled": SERVER_CONFIG.get("enable_tts", True),
        "stt_loaded": whisper_model is not None,
        "tts_loaded": tts_engine is not None,
        "voice_active": current_voice_info["active"],
        "voice_file": current_voice_info["voice_file"],
    }


@app.post("/stt", dependencies=[Depends(verify_api_key)])
async def transcribe(
    file: UploadFile = File(..., description="WAV audio file (16kHz, mono, float32 or int16)"),
    language: str = "en",
):
    """
    Nhận WAV bytes → Whisper Large-v3 → trả {"text": "..."}.
    Audio phải là 16kHz mono. Gửi dưới dạng multipart/form-data field 'file'.
    """
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="STT model not loaded. Set enable_stt=true in config.json.")

    try:
        audio_bytes = await file.read()
        audio_float, _sample_rate = _decode_audio_upload_to_float32(audio_bytes)
        text = _run_whisper_transcription(audio_float, language)

        logging.info(f"[STT] Transcribed ({language}): {text[:80]}{'...' if len(text) > 80 else ''}")
        return {"text": text}

    except Exception as e:
        logging.error(f"[STT] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0
    voice: str = "default"


class OpenAITTSRequest(BaseModel):
    model: str = "tts-1"
    input: str
    voice: str = "default"
    response_format: str = "wav"
    speed: float = 1.0
    stream_format: str = "raw"


@app.post("/tts", dependencies=[Depends(verify_api_key)])
async def synthesize(request: TTSRequest):
    """
    Nhan {"text": "...", "speed": 1.0} - VieNeu-TTS - tra WAV bytes (24kHz mono).
    Chay inference trong ThreadPoolExecutor de khong block event loop.
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")

    try:
        logging.info(f"[TTS] Synthesizing voice={request.voice} (speed={request.speed:.2f}x): {request.text[:60]}")
        audio_data = await _synthesize_audio_float32(request.text, request.speed, request.voice)
        return _encode_audio_response(audio_data, "wav", 24000)

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"[TTS] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts/stream", dependencies=[Depends(verify_api_key)])
async def stream_synthesize(request: TTSRequest):
    """
    Streaming TTS: tra FLAC chunks ngay khi sinh speech tokens. (Lossless, ~50% nho hon WAV)
    Format: [4-byte uint32 length][FLAC bytes] ... [4-byte 0x00000000 sentinel]
    Client bat dau phat am ngay khi co chunk dau tien (~200ms latency).
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")

    speed = request.speed
    text  = request.text
    voice = request.voice
    logging.info(f"[TTS/stream] voice={voice} '{text[:60]}' speed={speed:.2f}x")

    def _generate():
        import soundfile as sf
        try:
            for wav_chunk in tts_engine.stream_infer(text, voice=voice):
                if len(wav_chunk) == 0:
                    continue
                if speed != 1.0:
                    try:
                        import librosa
                        wav_chunk = librosa.effects.time_stretch(wav_chunk, rate=speed)
                    except Exception:
                        pass
                # Encode FLAC (lossless, ~50% nho hon WAV)
                buf = io.BytesIO()
                sf.write(buf, wav_chunk, 24000, format='FLAC')
                chunk_bytes = buf.getvalue()
                yield struct.pack(">I", len(chunk_bytes)) + chunk_bytes
        except Exception as e:
            logging.error(f"[TTS/stream] Error: {e}")
        # Sentinel: 4 zero bytes ket thuc stream
        yield struct.pack(">I", 0)

    return StreamingResponse(_generate(), media_type="application/octet-stream")

@app.get("/v1/models", dependencies=[Depends(verify_bearer_token)])
async def openai_models():
    """OpenAI-compatible model list."""
    whisper_name = SERVER_CONFIG.get("whisper_model", "large-v3")
    tts_name = SERVER_CONFIG.get("vntts_model", "pnnbao-ump/VieNeu-TTS-0.3B")
    data = [
        {"id": "whisper-1", "object": "model", "created": 0, "owned_by": "voice-remote-server"},
        {"id": f"whisper-{whisper_name}", "object": "model", "created": 0, "owned_by": "voice-remote-server"},
        {"id": "tts-1", "object": "model", "created": 0, "owned_by": "voice-remote-server"},
        {"id": "tts-1-hd", "object": "model", "created": 0, "owned_by": "voice-remote-server"},
        {"id": "vieneu-tts", "object": "model", "created": 0, "owned_by": "voice-remote-server"},
        {"id": tts_name, "object": "model", "created": 0, "owned_by": "voice-remote-server"},
    ]
    return {"object": "list", "data": data}


@app.post("/v1/audio/transcriptions", dependencies=[Depends(verify_bearer_token)])
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
):
    """OpenAI-compatible audio transcription endpoint."""
    del model, prompt, temperature
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="STT model not loaded. Set enable_stt=true in config.json.")
    try:
        audio_bytes = await file.read()
        audio_float, _sample_rate = _decode_audio_upload_to_float32(audio_bytes)
        text = _run_whisper_transcription(audio_float, language)
        logging.info(f"[OpenAI/STT] Transcribed ({language or 'auto'}): {text[:80]}{'...' if len(text) > 80 else ''}")
        if response_format == "text":
            return Response(content=text, media_type="text/plain; charset=utf-8")
        if response_format in ("json", "verbose_json"):
            return {"text": text}
        _openai_error(f"Unsupported response_format: {response_format}", "unsupported_response_format", 400)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"[OpenAI/STT] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/audio/speech", dependencies=[Depends(verify_bearer_token)])
async def openai_speech(request: OpenAITTSRequest):
    """OpenAI-compatible non-streaming audio speech endpoint."""
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")
    try:
        logging.info(
            f"[OpenAI/TTS] Speech model={request.model} voice={request.voice} "
            f"format={request.response_format} speed={request.speed:.2f}x: {request.input[:60]}"
        )
        audio_data = await _synthesize_audio_float32(request.input, request.speed, request.voice)
        return _encode_audio_response(audio_data, request.response_format, 24000)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"[OpenAI/TTS] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/audio/speech/stream", dependencies=[Depends(verify_bearer_token)])
async def openai_speech_stream(request: OpenAITTSRequest):
    """OpenAI-compatible streaming audio speech endpoint: raw audio bytes or SSE."""
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")
    if not request.input or not request.input.strip():
        _openai_error("Input text is required", "input_required", 400)

    stream_format = (request.stream_format or "raw").lower()
    response_format = (request.response_format or "flac").lower()
    if stream_format not in ("raw", "sse"):
        _openai_error(f"Unsupported stream_format: {request.stream_format}", "unsupported_stream_format", 400)

    logging.info(
        f"[OpenAI/TTS/stream] model={request.model} voice={request.voice} "
        f"format={response_format} stream={stream_format} speed={request.speed:.2f}x: {request.input[:60]}"
    )
    media_type = "text/event-stream" if stream_format == "sse" else _encode_audio_bytes(
        np.zeros(1, dtype=np.float32), response_format, 24000)[1]
    return StreamingResponse(
        _iter_tts_audio_chunks(request.input, request.speed, response_format, stream_format, request.voice),
        media_type=media_type,
    )


@app.post("/tts/set_voice", dependencies=[Depends(verify_api_key)])
async def set_voice(
    file: UploadFile = File(..., description="WAV reference audio (16kHz mono)"),
    ref_text: str = Form(""),   # phai khai bao Form() de parse tu multipart body
):
    """
    Upload giong mau + ref_text de server dung cho Voice Cloning.
    Server luu file vao voices/ va goi tts_engine.set_reference_voice().
    """
    global current_voice_info
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")

    try:
        # Luu file WAV vao thu muc voices/
        safe_name = os.path.basename(file.filename or "custom_voice.wav")
        save_path = os.path.join(VOICES_DIR, safe_name)
        audio_bytes = await file.read()
        with open(save_path, "wb") as f:
            f.write(audio_bytes)

        # Ap dung vao TTS engine
        tts_engine.set_reference_voice(ref_audio_path=save_path, ref_text=ref_text)

        current_voice_info = {"voice_file": safe_name, "ref_text": ref_text, "active": True}
        logging.info(f"[TTS] Voice set: {safe_name!r}, ref_text={ref_text[:60]!r}")
        return {"status": "ok", "voice_file": safe_name, "ref_text": ref_text}

    except Exception as e:
        logging.error(f"[TTS] set_voice error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts/clear_voice", dependencies=[Depends(verify_api_key)])
async def clear_voice():
    """Reset ve giong mac dinh (khong dung voice cloning)."""
    global current_voice_info
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")
    tts_engine.set_reference_voice(ref_audio_path=None, ref_text=None)
    current_voice_info = {"voice_file": None, "ref_text": None, "active": False}
    logging.info("[TTS] Voice cleared — using default voice.")
    return {"status": "ok", "voice_active": False}


@app.get("/tts/voices", dependencies=[Depends(verify_api_key)])
async def list_voices():
    """List preset voices loaded by the TTS engine."""
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")
    if hasattr(tts_engine, "list_preset_voices"):
        return {"voices": tts_engine.list_preset_voices()}
    return {"voices": []}


@app.post("/tts/voices/select", dependencies=[Depends(verify_api_key)])
async def select_voice(payload: dict):
    """Select a preset voice as active runtime voice."""
    global current_voice_info
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")
    voice_id = str(payload.get("voice_id") or payload.get("voice") or "").strip()
    if not voice_id:
        raise HTTPException(status_code=400, detail="voice_id is required")
    if not hasattr(tts_engine, "set_preset_voice"):
        raise HTTPException(status_code=501, detail="TTS engine does not support preset voices")
    try:
        info = tts_engine.set_preset_voice(voice_id)
        current_voice_info = {"voice_file": None, "ref_text": None, "active": True, "voice_id": info.get("id"), "preset": True}
        return {"status": "ok", "voice": info}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/tts/voice_info", dependencies=[Depends(verify_api_key)])
async def voice_info():
    """Tra thong tin giong dang su dung."""
    return current_voice_info


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=SERVER_CONFIG.get("host", "0.0.0.0"),
        port=SERVER_CONFIG.get("port", 8765),
        log_level="info",
    )
