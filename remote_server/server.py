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

import numpy as np
import scipy.io.wavfile as wavfile
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, Depends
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
    """Dependency: xác thực API Key ở mọi endpoint được bảo vệ."""
    configured_key = SERVER_CONFIG.get("api_key", "")
    if not configured_key or x_api_key != configured_key:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")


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

    def set_reference_voice(self, ref_audio_path=None, ref_text=None):
        import torch, librosa
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""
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

    def infer(self, text: str):
        import numpy as np
        if not text.strip():
            return np.array([], dtype=np.float32)
        try:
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

    def stream_infer(self, text: str, chunk_tokens: int = 50):
        """Fallback: lmdeploy stream dung generator; decode tung 50 speech tokens."""
        import numpy as np
        if not text.strip():
            return
        try:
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
        wav_io = io.BytesIO(audio_bytes)
        sample_rate, audio_data = wavfile.read(wav_io)

        # Chuẩn hoá về float32
        if audio_data.dtype == np.int16:
            audio_float = audio_data.astype(np.float32) / 32767.0
        elif audio_data.dtype == np.float32:
            audio_float = audio_data
        else:
            audio_float = audio_data.astype(np.float32)

        # Mono: nếu stereo thì lấy kênh đầu
        if audio_float.ndim > 1:
            audio_float = audio_float[:, 0]

        kwargs = {"beam_size": 5, "condition_on_previous_text": False}
        if language:
            kwargs["language"] = language

        segments, _ = whisper_model.transcribe(audio_float, **kwargs)
        text = " ".join([seg.text for seg in segments]).strip()

        logging.info(f"[STT] Transcribed ({language}): {text[:80]}{'...' if len(text) > 80 else ''}")
        return {"text": text}

    except Exception as e:
        logging.error(f"[STT] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0


@app.post("/tts", dependencies=[Depends(verify_api_key)])
async def synthesize(request: TTSRequest):
    """
    Nhan {"text": "...", "speed": 1.0} - VieNeu-TTS - tra WAV bytes (24kHz mono).
    Chay inference trong ThreadPoolExecutor de khong block event loop.
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded.")

    try:
        logging.info(f"[TTS] Synthesizing (speed={request.speed:.2f}x): {request.text[:60]}")

        loop = asyncio.get_event_loop()
        audio_data = await loop.run_in_executor(_tts_executor, tts_engine.infer, request.text)

        if len(audio_data) == 0:
            raise HTTPException(status_code=500, detail="TTS returned empty audio.")

        if request.speed != 1.0:
            try:
                import librosa
                audio_data = librosa.effects.time_stretch(audio_data, rate=request.speed)
            except Exception as e:
                logging.warning(f"[TTS] Speed adjustment failed: {e}")

        audio_int16 = np.clip(audio_data * 32767, -32768, 32767).astype(np.int16)
        wav_io = io.BytesIO()
        wavfile.write(wav_io, 24000, audio_int16)
        return Response(content=wav_io.getvalue(), media_type="audio/wav")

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
    logging.info(f"[TTS/stream] '{text[:60]}' speed={speed:.2f}x")

    def _generate():
        import soundfile as sf
        try:
            for wav_chunk in tts_engine.stream_infer(text):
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

@app.post("/tts/set_voice", dependencies=[Depends(verify_api_key)])
async def set_voice(
    file: UploadFile = File(..., description="WAV reference audio (16kHz mono)"),
    ref_text: str = "",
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
