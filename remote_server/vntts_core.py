"""
vntts_core.py — Remote Server Edition (v2.0.0)
Self-contained VieNeu-TTS-v2 inference engine.

Thay doi so voi v1.x:
  - Prompt format v2: <|TEXT_PROMPT_START|><|emotion_0|>{ph}<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>{ref}
  - GGUF backend (llama-cpp-python): uu tien, nhanh 3-5x so voi PyTorch
  - Text chunking: split <=256 chars, tranh nuot chu doan dai
  - temperature=0.7, top_k=20: gion on dinh hon
  - Auto git clone model tu HuggingFace neu chua co
  - Hoan toan doc lap voi thu muc du an chinh
"""
import os
import re
import json
import glob
import shutil
import struct
import subprocess
import threading
import logging
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from neucodec import DistillNeuCodec
from sea_g2p import G2P, Normalizer

logger = logging.getLogger("VNTTS_Core")
RE_SPEECH_TOKEN = re.compile(r"<\|speech_(\d+)\|>")

# ---------------------------------------------------------------------------
# HuggingFace repo
# ---------------------------------------------------------------------------
HF_REPO_URL = "https://huggingface.co/pnnbao-ump/VieNeu-TTS-v2"
HF_REPO_ID  = "pnnbao-ump/VieNeu-TTS-v2"
_MODEL_REQUIRED_FILES = ["config.json", "voices.json", "tokenizer.json"]


def _model_dir_valid(model_dir: str) -> bool:
    """Kiem tra thu muc model ton tai va co du file toi thieu."""
    if not os.path.isdir(model_dir):
        return False
    return all(os.path.isfile(os.path.join(model_dir, f)) for f in _MODEL_REQUIRED_FILES)


def _ensure_model_dir(base_dir: str) -> str:
    """
    Dam bao thu muc VieNeu-TTS-v2 ton tai va hop le.
    Thu tu uu tien:
      1. {base_dir}/VieNeu-TTS-v2/ da co du file  -> dung ngay
      2. git clone --depth=1 tu HuggingFace
      3. hf_hub snapshot_download (fallback)
    Returns: duong dan tuyet doi den thu muc model.
    """
    model_dir = os.path.join(base_dir, "VieNeu-TTS-v2")

    if _model_dir_valid(model_dir):
        logger.info(f"[VieNeu] Model found at: {model_dir}")
        return model_dir

    logger.info("[VieNeu] Model not found. Attempting git clone...")
    os.makedirs(model_dir, exist_ok=True)

    git_ok = False
    if shutil.which("git"):
        try:
            result = subprocess.run(
                ["git", "clone", "--depth=1", HF_REPO_URL, model_dir],
                capture_output=True, text=True, timeout=600,
            )
            if result.returncode == 0 and _model_dir_valid(model_dir):
                logger.info("[VieNeu] git clone successful.")
                git_ok = True
            else:
                logger.warning(f"[VieNeu] git clone failed (code={result.returncode}): "
                               f"{result.stderr.strip()[:300]}")
        except subprocess.TimeoutExpired:
            logger.warning("[VieNeu] git clone timed out (600s).")
        except Exception as e:
            logger.warning(f"[VieNeu] git clone error: {e}")
    else:
        logger.warning("[VieNeu] git not found in PATH.")

    if not git_ok:
        try:
            from huggingface_hub import snapshot_download
            logger.info(f"[VieNeu] Fallback: snapshot_download {HF_REPO_ID}...")
            snapshot_download(repo_id=HF_REPO_ID, local_dir=model_dir,
                              ignore_patterns=["*.bin"])
            logger.info(f"[VieNeu] snapshot_download OK -> {model_dir}")
        except Exception as e:
            logger.error(f"[VieNeu] CRITICAL: Cannot download model. Error: {e}\n"
                         f"Manual fix: git clone {HF_REPO_URL} {model_dir}")

    return model_dir


# ---------------------------------------------------------------------------
# Punctuation sanitizer — chi giu lai dau , va . an toan cho TTS
# ---------------------------------------------------------------------------
def _sanitize_punctuation(text: str) -> str:
    r"""
    Chuan hoa dau cau truoc khi feed vao TTS:
      - Chuoi dau: ... / … / -- / — / –  -> ,
      - Dau ket cau: ? ! ‼ ⁇ ⁈ ⁉       -> .
      - Dau ngat giua cau: ; : ’ '      -> ,
      - Dau ngoac / ky hieu tap: " ' ( ) [ ] { } * # @ ~ ^ = + | \ / < >
                                  -> bo (space)
      - Nhieu dau phay/cham lien tiep -> rut gon
    """
    import re

    # 1. Chuoi dau elipsis -> ,
    text = re.sub(r'[.…]{2,}', ',', text)      # ... hoac …… -> ,
    text = re.sub(r'[-—–]{2,}', ',', text)   # -- — – -> ,

    # 2. Dau ket cau -> .
    text = re.sub(r'[?!‼⁇⁈⁉]+', '.', text)

    # 3. Dau ngat giua cau -> ,
    text = re.sub(r'[;:’‘“”"]+', ',', text)

    # 4. Dau gach don giua cac tu -> ,   (x - y -> x, y)
    text = re.sub(r'(?<=\w)\s*[-—–]\s*(?=\w)', ', ', text)

    # 5. Bo ky hieu du thua
    text = re.sub(r'[()\[\]{}*#@~^=+|\\/<>\u00b0\u2122\u00ae\u00a9]', ' ', text)
    text = re.sub(r"[`']", '', text)   # bo backtick va apostrophe don

    # 6. Don dep: nhieu dau phay/cham lien tiep -> 1 cai
    text = re.sub(r',\s*,+', ',', text)
    text = re.sub(r'\.\s*\.+', '.', text)
    text = re.sub(r',\s*\.', '.', text)  # ",. " -> "."
    text = re.sub(r'\.\s*,', '.', text)  # "., " -> "."

    # 7. Xoa khoang trang thua
    text = re.sub(r'[ \t]+', ' ', text)
    text = text.strip()
    return text


def _split_text_fallback(text: str, max_chars: int = 256) -> list:
    """Split text thanh chunks <=max_chars tai sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks = []
    # Split tai dau cham cau truoc
    hard_seps = re.compile(r'(?<=[.!?])\s+')
    sentences = hard_seps.split(text)

    current = ""
    for sent in sentences:
        if not sent.strip():
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = (current + " " + sent).strip() if current else sent
        else:
            if current:
                chunks.append(current)
            # Neu ban than sentence con qua dai -> split tiep tai dau phay
            if len(sent) > max_chars:
                soft_seps = re.compile(r'(?<=[,;:-])\s+')
                parts = soft_seps.split(sent)
                sub = ""
                for p in parts:
                    if len(sub) + len(p) + 1 <= max_chars:
                        sub = (sub + " " + p).strip() if sub else p
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = p
                if sub:
                    chunks.append(sub)
                current = ""
            else:
                current = sent

    if current:
        chunks.append(current)

    return [c for c in chunks if c.strip()]


def _match_chunk_loudness(wav: np.ndarray, target_rms: float = None) -> tuple:
    """Normalize chunk RMS nhe de giam cam giac moi chunk doi giong/am luong."""
    if wav is None or len(wav) == 0:
        return wav, target_rms
    wav = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(wav))) + 1e-8)
    if target_rms is None:
        return wav, rms
    if rms < 0.001:
        return wav, target_rms
    gain = np.clip(target_rms / rms, 0.75, 1.35)
    return np.clip(wav * gain, -1.0, 1.0).astype(np.float32), target_rms


def _join_audio_chunks(wavs: list, sr: int = 24000, silence_p: float = 0.08) -> np.ndarray:
    """Noi cac audio chunk voi silence ngan hon de tranh mat mach doc."""
    if not wavs:
        return np.array([], dtype=np.float32)
    if len(wavs) == 1:
        return wavs[0]
    silence = np.zeros(int(sr * silence_p), dtype=np.float32)
    result = []
    for i, w in enumerate(wavs):
        result.append(w.astype(np.float32))
        if i < len(wavs) - 1:
            result.append(silence)
    return np.concatenate(result)


# ---------------------------------------------------------------------------
# Main TTS Engine
# ---------------------------------------------------------------------------
class MinimalVieNeuTTS:
    """
    VieNeu-TTS-v2 inference engine — server edition.
    Dual backend: GGUF (uu tien, nhanh 3-5x) -> PyTorch bf16 (fallback).
    """

    def __init__(self, repo_id: str = None, device: str = "cuda:0"):
        self.device   = device
        self._is_gguf = False

        # --- Auto-detect / download model dir ---
        if repo_id is None or not os.path.isdir(str(repo_id)):
            # Neu repo_id la HF ID (chua co local) -> download ben canh script
            base_dir = os.path.dirname(os.path.abspath(__file__))
            if repo_id and os.sep not in str(repo_id) and not os.path.isabs(str(repo_id)):
                # Truyen vao la HF ID nhu "pnnbao-ump/VieNeu-TTS-v2"
                # -> download vao ben canh vntts_core.py
                repo_id = _ensure_model_dir(base_dir)
            else:
                repo_id = _ensure_model_dir(base_dir)

        self.repo_id = repo_id
        logger.info(f"[VieNeu] repo_id = {repo_id}")

        # --- Load tokenizer + G2P ---
        logger.info("[VieNeu] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.normalizer = Normalizer()
        self.g2p        = G2P(lang="vi")

        # --- Try vieneu_utils cho chunking chinh xac hon ---
        try:
            from vieneu_utils.phonemize_text import phonemize_with_dict, phonemize_batch
            from vieneu_utils.core_utils import split_text_into_chunks, join_audio_chunks
            self._phonemize_batch       = phonemize_batch
            self._split_text            = lambda t, mc: split_text_into_chunks(t, max_chars=mc)
            self._join_audio            = lambda ws, sr: join_audio_chunks(ws, sr, silence_p=0.15, crossfade_p=0.0)
            logger.info("[VieNeu] vieneu_utils loaded — chinh xac nhat.")
        except ImportError:
            logger.warning("[VieNeu] vieneu_utils khong co — dung fallback chunker.")
            self._phonemize_batch = lambda chunks, **kw: [
                self.g2p.phonemize_batch([c])[0] for c in chunks]
            self._split_text = lambda t, mc: _split_text_fallback(t, mc)
            self._join_audio = lambda ws, sr: _join_audio_chunks(ws, sr, 0.15)

        # --- GGUF (uu tien) ---
        gguf_path = None
        gguf_files = glob.glob(os.path.join(repo_id, "*.gguf"))
        if gguf_files:
            gguf_path = gguf_files[0]

        if gguf_path:
            try:
                from llama_cpp import Llama
                logger.info(f"[VieNeu] Loading GGUF: {os.path.basename(gguf_path)}")
                self.model = Llama(
                    model_path=gguf_path,
                    n_gpu_layers=-1,        # Toan bo layer len GPU
                    n_ctx=4096,             # ↑ tang len 4096 de tranh cat ref_codes
                    verbose=False,
                    flash_attn=True if "cuda" in device else False,
                )
                self._is_gguf = True
                logger.info("[VieNeu] GGUF backend ready (GPU accelerated).")
            except (ImportError, Exception) as e:
                logger.warning(f"[VieNeu] GGUF load failed ({e}), fallback PyTorch.")
                gguf_path = None

        # --- PyTorch fallback ---
        if not gguf_path:
            logger.info(f"[VieNeu] Loading PyTorch model (bf16) on {device}...")
            _kwargs = {"dtype": torch.bfloat16}
            try:
                import flash_attn  # noqa: F401
                _kwargs["attn_implementation"] = "flash_attention_2"
                logger.info("[VieNeu] Flash Attention 2 enabled.")
            except ImportError:
                logger.warning("[VieNeu] flash-attn chua cai — standard attention.")
            self.model = AutoModelForCausalLM.from_pretrained(repo_id, **_kwargs).to(device)
            self.model.eval()
            # torch.compile tren Linux
            import sys
            if sys.platform != "win32":
                try:
                    self.model = torch.compile(self.model, mode="max-autotune")
                    logger.info("[torch.compile] max-autotune enabled.")
                except Exception as e:
                    logger.warning(f"[torch.compile] Skipped: {e}")

        # --- DistillNeuCodec ---
        logger.info(f"[VieNeu] Loading DistillNeuCodec on {device}...")
        self.codec = DistillNeuCodec.from_pretrained("neuphonic/distill-neucodec").to(device)
        self.codec.eval()
        import sys
        if not self._is_gguf and sys.platform != "win32":
            try:
                self.codec = torch.compile(self.codec, mode="max-autotune")
            except Exception:
                pass

        # --- Prefetch special token IDs ---
        self.text_start_id   = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        self.text_end_id     = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")
        self.speech_start_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        self.speech_end_id   = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")

        # --- Voice cache / preset voices ---
        self.cached_ref_codes    = []
        self.cached_ref_phonemes = ""
        self.cached_ref_text     = ""
        self._preset_voices      = {}
        self._default_voice      = None
        self._active_voice_id    = None
        self._load_preset_voices()

        # --- Thread lock ---
        self.infer_lock = threading.Lock()

        logger.info(f"[VieNeu] Ready. backend={'GGUF' if self._is_gguf else 'PyTorch'} | device={device}")

    # -------------------------------------------------------------------------
    def _load_preset_voices(self):
        """Load model/local voices.json presets into memory."""
        candidates = [
            os.path.join(str(self.repo_id), "voices.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", "voices.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices.local.json"),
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
                    logger.info(f"[VieNeu] Loaded {len(presets)} preset voice(s) from {path}")
                default_voice = data.get("default_voice")
                if default_voice and not self._default_voice:
                    self._default_voice = default_voice
            except Exception as e:
                logger.warning(f"[VieNeu] Cannot load voices file {path}: {e}")

        if self._default_voice is None and self._preset_voices:
            self._default_voice = next(iter(self._preset_voices))
        if self._default_voice:
            try:
                self.set_preset_voice(self._default_voice)
            except Exception as e:
                logger.warning(f"[VieNeu] Cannot activate default preset voice {self._default_voice}: {e}")

    def list_preset_voices(self) -> list:
        """Return available preset voices as API-friendly dicts."""
        voices = []
        for voice_id, data in self._preset_voices.items():
            voices.append({
                "id": voice_id,
                "description": data.get("description", voice_id) if isinstance(data, dict) else voice_id,
                "is_default": voice_id == self._default_voice,
                "is_active": voice_id == self._active_voice_id,
                "codes_count": len(data.get("codes", [])) if isinstance(data, dict) else 0,
            })
        return voices

    def get_preset_voice(self, voice_id: str = None) -> dict:
        """Get preset voice payload by id or default."""
        vid = (voice_id or self._default_voice or "").strip()
        if not vid:
            raise ValueError("No voice_id specified and no default voice available.")
        if vid not in self._preset_voices:
            raise ValueError(f"Voice '{vid}' not found. Available: {list(self._preset_voices.keys())}")
        voice = self._preset_voices[vid]
        if not isinstance(voice, dict) or "codes" not in voice or "text" not in voice:
            raise ValueError(f"Voice '{vid}' is invalid; expected codes + text.")
        return voice

    def set_preset_voice(self, voice_id: str = None) -> dict:
        """Activate a preset voice by copying its codes/text into runtime cache."""
        vid = (voice_id or self._default_voice or "").strip()
        voice = self.get_preset_voice(vid)
        self.cached_ref_codes = [int(x) for x in voice.get("codes", [])]
        self.cached_ref_text = voice.get("text", "") or ""
        self.cached_ref_phonemes = ""
        if self.cached_ref_text:
            norm_text = self.normalizer.normalize(self.cached_ref_text)
            try:
                self.cached_ref_phonemes = self._phonemize_batch([norm_text], skip_normalize=True)[0]
            except TypeError:
                self.cached_ref_phonemes = self._phonemize_batch([norm_text])[0]
            except Exception:
                self.cached_ref_phonemes = self.g2p.phonemize_batch([norm_text])[0]
        self._active_voice_id = vid
        logger.info(f"[VieNeu] Preset voice active: {vid} | codes={len(self.cached_ref_codes)} | ref_text_len={len(self.cached_ref_text)}")
        return {"id": vid, "description": voice.get("description", vid), "codes_count": len(self.cached_ref_codes)}

    # -------------------------------------------------------------------------
    def set_reference_voice(self, ref_audio_path: str = None, ref_text: str = None):
        """Encode WAV ref -> cached_ref_codes + cached_ref_phonemes."""
        self.cached_ref_codes    = []
        self.cached_ref_phonemes = ""
        self.cached_ref_text     = ""
        self._active_voice_id    = None
        if not ref_audio_path:
            logger.info("[VieNeu] set_reference_voice: cleared (no path).")
            return
        try:
            import librosa
            wav, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
            wav_t  = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                codes = self.codec.encode_code(audio_or_path=wav_t).squeeze(0).squeeze(0)
            self.cached_ref_codes = codes.cpu().tolist()
            self.cached_ref_text = ref_text or ""

            if ref_text:
                norm_text = self.normalizer.normalize(ref_text)
                try:
                    self.cached_ref_phonemes = self._phonemize_batch([norm_text])[0]
                except Exception:
                    self.cached_ref_phonemes = self.g2p.phonemize_batch([norm_text])[0]

            logger.info(f"[VieNeu] Voice cached: {ref_audio_path} "
                        f"| codes={len(self.cached_ref_codes)} "
                        f"| ref_text_len={len(ref_text or '')}")
        except Exception as e:
            logger.error(f"[VieNeu] set_reference_voice error: {e}")

    # -------------------------------------------------------------------------
    def _infer_chunk(self, phonemes: str, temperature: float = 0.55, top_k: int = 15) -> np.ndarray:
        """
        Infer mot chunk phonemes <= 256 chars.
        Dung prompt format v2: <|TEXT_PROMPT_START|><|emotion_0|>{ph}<|TEXT_PROMPT_END|>...
        """
        emotion_tag = "<|emotion_0|>"
        full_ph     = (f"{self.cached_ref_phonemes} {phonemes}"
                       if self.cached_ref_phonemes else phonemes)
        codes_str   = "".join([f"<|speech_{i}|>" for i in self.cached_ref_codes])

        if self._is_gguf:
            prompt = (
                f"<|TEXT_PROMPT_START|>{emotion_tag}{full_ph}"
                f"<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>{codes_str}"
            )
            # Kiem tra prompt length vs n_ctx de canh bao kip thoi
            approx_tokens = len(prompt) // 4  # uoc tinh ~4 chars/token
            if approx_tokens > 3500:
                logger.warning(f"[VieNeu] Prompt qua dai (~{approx_tokens} tokens) "
                               f"— ref_codes co the bi cat! codes={len(self.cached_ref_codes)}")
            with self.infer_lock:
                output = self.model(
                    prompt,
                    max_tokens=2048,
                    temperature=temperature,
                    top_k=top_k,
                    stop=["<|SPEECH_GENERATION_END|>"],
                )
            output_str = output["choices"][0]["text"]
        else:
            emotion_ids = self.tokenizer.encode(emotion_tag, add_special_tokens=False)
            input_ids   = self.tokenizer.encode(full_ph,     add_special_tokens=False)
            codes_toks  = self.tokenizer.encode(codes_str, add_special_tokens=False) if codes_str else []
            ids = ([self.text_start_id]
                   + emotion_ids + input_ids
                   + [self.text_end_id, self.speech_start_id]
                   + list(codes_toks))
            prompt_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)
            prompt_len = prompt_t.shape[-1]
            if prompt_len > 2500:
                logger.warning(f"[VieNeu] Prompt tensor qua dai ({prompt_len} tokens) "
                               f"— ref_codes co the bi cat! codes={len(self.cached_ref_codes)}")
            with self.infer_lock, torch.inference_mode():
                out_t = self.model.generate(
                    prompt_t,
                    max_new_tokens=2048,    # FIX: dung max_new_tokens thay vi max_length
                    min_new_tokens=50,
                    eos_token_id=self.speech_end_id,
                    do_sample=True,
                    temperature=temperature,
                    top_k=top_k,
                    use_cache=True,
                )
            output_str = self.tokenizer.decode(
                out_t[0, prompt_t.shape[-1]:].cpu().tolist(),
                add_special_tokens=False,
            )

        speech_ids = [int(m) for m in RE_SPEECH_TOKEN.findall(output_str)]
        if not speech_ids:
            logger.warning("[VieNeu] _infer_chunk: no speech tokens.")
            return np.array([], dtype=np.float32)

        with torch.no_grad():
            codes_t = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(self.device)
            recon   = self.codec.decode_code(codes_t).cpu().numpy()
        wav = recon[0, 0, :]
        # Fade rat nhe tung chunk de tranh click khi noi long-form.
        fade = min(240, len(wav) // 20)  # 10ms @24kHz
        if fade > 0 and len(wav) > fade * 2:
            wav = wav.astype(np.float32)
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        logger.info(f"[VieNeu] chunk done: tokens={len(speech_ids)} | audio={len(wav)/24000:.2f}s")
        return wav.astype(np.float32)

    # -------------------------------------------------------------------------
    def infer(self, text: str, max_chars: int = 256, voice: str = None) -> np.ndarray:
        """Full pipeline: sanitize -> normalize -> split chunks -> phonemize -> infer -> join."""
        if not text.strip():
            return np.array([], dtype=np.float32)
        try:
            if voice and voice not in ("default", "alloy", "echo", "fable", "onyx", "nova", "shimmer"):
                self.set_preset_voice(voice)
            text       = _sanitize_punctuation(text)
            normalized = self.normalizer.normalize(text)
            chunks     = self._split_text(normalized, max_chars)
            if not chunks:
                return np.array([], dtype=np.float32)

            logger.info(f"[VieNeu] infer: {len(text)}chars -> {len(chunks)} chunk(s)")

            try:
                chunk_phonemes = self._phonemize_batch(chunks, skip_normalize=True)
            except TypeError:
                chunk_phonemes = self._phonemize_batch(chunks)

            all_wavs = []
            target_rms = None
            for i, ph in enumerate(chunk_phonemes):
                logger.info(f"[VieNeu] chunk {i+1}/{len(chunks)}: '{chunks[i][:50]}'")
                # Long-form: sampling thap hon giup giu voice/prosody on dinh hon giua cac chunk.
                wav = self._infer_chunk(ph, temperature=0.55, top_k=15)
                if len(wav) < 2400 and len(chunks[i]) > 20:
                    logger.warning(f"[VieNeu] chunk {i+1} qua ngan/empty, retry voi sampling bao thu hon")
                    wav = self._infer_chunk(ph, temperature=0.45, top_k=10)
                if len(wav) > 0:
                    wav, target_rms = _match_chunk_loudness(wav, target_rms)
                    all_wavs.append(wav)
                else:
                    logger.warning(f"[VieNeu] chunk {i+1} bi bo qua do khong sinh duoc audio")

            if not all_wavs:
                return np.array([], dtype=np.float32)

            final = self._join_audio(all_wavs, 24000)
            logger.info(f"[VieNeu] infer done: {len(final)/24000:.2f}s total")
            return final
        except Exception as e:
            logger.error(f"[VieNeu] infer error: {e}")
            import traceback; logger.error(traceback.format_exc())
            return np.array([], dtype=np.float32)

    # -------------------------------------------------------------------------
    def stream_infer(self, text: str, chunk_tokens: int = 50):
        """
        Generator: yield audio chunks ngay khi sinh speech tokens.
        Time-to-first-audio ~200ms.
        LUU Y: GGUF backend khong ho tro streaming that su,
               se infer toan bo roi yield tat ca 1 lan.
        """
        if not text.strip():
            return

        if self._is_gguf:
            # GGUF: infer blocking, yield 1 lan duy nhat
            wav = self.infer(text)
            if len(wav) > 0:
                yield wav
            return

        # PyTorch streaming
        try:
            from transformers import TextIteratorStreamer

            normalized = self.normalizer.normalize(text)
            chunks     = self._split_text(normalized, 256)
            if not chunks:
                return

            try:
                chunk_phonemes = self._phonemize_batch(chunks, skip_normalize=True)
            except TypeError:
                chunk_phonemes = self._phonemize_batch(chunks)

            for i, ph in enumerate(chunk_phonemes):
                emotion_tag = "<|emotion_0|>"
                full_ph     = (f"{self.cached_ref_phonemes} {ph}"
                               if self.cached_ref_phonemes else ph)
                codes_str   = "".join([f"<|speech_{c}|>" for c in self.cached_ref_codes])

                emotion_ids = self.tokenizer.encode(emotion_tag, add_special_tokens=False)
                input_ids   = self.tokenizer.encode(full_ph, add_special_tokens=False)
                codes_toks  = self.tokenizer.encode(codes_str, add_special_tokens=False) if codes_str else []
                ids = ([self.text_start_id]
                       + emotion_ids + input_ids
                       + [self.text_end_id, self.speech_start_id]
                       + list(codes_toks))
                prompt_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)

                streamer = TextIteratorStreamer(
                    self.tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=30.0
                )
                gen_kwargs = dict(
                    input_ids=prompt_t, streamer=streamer,
                    max_new_tokens=2048,
                    eos_token_id=self.speech_end_id,
                    do_sample=True, temperature=0.7, top_k=20,
                    use_cache=True,
                )

                with self.infer_lock:
                    gen_t = threading.Thread(
                        target=lambda kw=gen_kwargs: self.model.generate(**kw), daemon=True
                    )
                    gen_t.start()

                    buf = []
                    threshold = max(20, chunk_tokens // 2)
                    first = True
                    for tok_chunk in streamer:
                        buf.extend([int(m) for m in RE_SPEECH_TOKEN.findall(tok_chunk)])
                        if len(buf) >= threshold:
                            codes_t = torch.tensor(buf, dtype=torch.long)[None, None, :].to(self.device)
                            with torch.no_grad():
                                wav = self.codec.decode_code(codes_t).cpu().numpy()[0, 0, :]
                            yield wav
                            buf = []
                            if first:
                                threshold = chunk_tokens
                                first = False
                    gen_t.join(timeout=10)
                    if buf:
                        codes_t = torch.tensor(buf, dtype=torch.long)[None, None, :].to(self.device)
                        with torch.no_grad():
                            wav = self.codec.decode_code(codes_t).cpu().numpy()[0, 0, :]
                        yield wav

        except Exception as e:
            logger.error(f"[VieNeu] stream_infer error: {e}")
