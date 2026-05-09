import os
import re
import shutil
import subprocess
import torch
import numpy as np
import logging
import threading
from transformers import AutoTokenizer, AutoModelForCausalLM
from neucodec import DistillNeuCodec
from sea_g2p import G2P, Normalizer

# ---------------------------------------------------------------------------
# Model auto-download helpers
# ---------------------------------------------------------------------------
HF_REPO_URL = "https://huggingface.co/pnnbao-ump/VieNeu-TTS-v2"
HF_REPO_ID  = "pnnbao-ump/VieNeu-TTS-v2"
_MODEL_REQUIRED_FILES = ["config.json", "voices.json", "tokenizer.json"]


def _model_dir_valid(model_dir: str) -> bool:
    """True neu thu muc model ton tai va co du file toi thieu."""
    if not os.path.isdir(model_dir):
        return False
    return all(
        os.path.isfile(os.path.join(model_dir, f))
        for f in _MODEL_REQUIRED_FILES
    )


def _ensure_model_dir(script_dir: str) -> str:
    """Dam bao thu muc VieNeu-TTS-v2-New/VieNeu-TTS-v2 ton tai va hop le.

    Thu tu uu tien:
    1. ./VieNeu-TTS-v2-New/VieNeu-TTS-v2/ da co du file -> dung ngay
    2. git clone --depth=1 https://huggingface.co/pnnbao-ump/VieNeu-TTS-v2
    3. hf_hub snapshot_download (fallback neu git loi hoac khong co git)

    Returns:
        str: duong dan tuyet doi den thu muc model
    """
    model_dir  = os.path.join(script_dir, "VieNeu-TTS-v2-New", "VieNeu-TTS-v2")
    parent_dir = os.path.join(script_dir, "VieNeu-TTS-v2-New")

    # --- Buoc 1: Kiem tra da co chua ---
    if _model_dir_valid(model_dir):
        logging.info(f"[VieneuNew] Model found at: {model_dir}")
        return model_dir

    logging.info(f"[VieneuNew] Model not found. Attempting git clone...")
    os.makedirs(parent_dir, exist_ok=True)

    # --- Buoc 2: git clone ---
    git_ok = False
    if shutil.which("git"):
        try:
            result = subprocess.run(
                ["git", "clone", "--depth=1", HF_REPO_URL, model_dir],
                capture_output=True, text=True, timeout=600,
            )
            if result.returncode == 0 and _model_dir_valid(model_dir):
                logging.info("[VieneuNew] git clone successful.")
                git_ok = True
            else:
                logging.warning(
                    f"[VieneuNew] git clone failed (code={result.returncode}): "
                    f"{result.stderr.strip()[:300]}"
                )
        except subprocess.TimeoutExpired:
            logging.warning("[VieneuNew] git clone timed out after 600s.")
        except Exception as e:
            logging.warning(f"[VieneuNew] git clone error: {e}")
    else:
        logging.warning("[VieneuNew] git not found in PATH, skipping git clone.")

    # --- Buoc 3: fallback hf_hub snapshot_download ---
    if not git_ok:
        try:
            from huggingface_hub import snapshot_download
            logging.info(f"[VieneuNew] Fallback: snapshot_download {HF_REPO_ID} ...")
            snapshot_download(
                repo_id=HF_REPO_ID,
                local_dir=model_dir,
                ignore_patterns=["*.bin"],
            )
            logging.info(f"[VieneuNew] snapshot_download OK -> {model_dir}")
        except Exception as e:
            logging.error(
                f"[VieneuNew] CRITICAL: Cannot download model. Error: {e}\n"
                f"Manual fix: git clone {HF_REPO_URL} {model_dir}"
            )

    return model_dir

logger = logging.getLogger("VNTTS_Core")
RE_SPEECH_TOKEN = re.compile(r"<\|speech_(\d+)\|>")


# ---------------------------------------------------------------------------
# Punctuation sanitizer
# ---------------------------------------------------------------------------
def _sanitize_punctuation(text: str) -> str:
    """Chi giu lai dau , va . an toan cho TTS. Cac dau khac -> , hoac . hoac bo."""
    import re as _re
    text = _re.sub(r'[.…]{2,}', ',', text)           # ... …… -> ,
    text = _re.sub(r'[-—–]{2,}', ',', text)        # -- — – -> ,
    text = _re.sub(r'[?!‼⁇⁈⁉]+', '.', text)       # ? ! -> .
    text = _re.sub(r'[;:’‘“”"]+', ',', text)  # ; : “ ” -> ,
    text = _re.sub(r'(?<=\w)\s*[-—–]\s*(?=\w)', ', ', text)  # x - y -> x, y
    text = _re.sub(r'[()\[\]{}*#@~^=+|\\/<>°™®©]', ' ', text)
    text = _re.sub(r"[`']", '', text)
    text = _re.sub(r',\s*,+', ',', text)
    text = _re.sub(r'\.\s*\.+', '.', text)
    text = _re.sub(r',\s*\.', '.', text)
    text = _re.sub(r'\.\s*,', '.', text)
    text = _re.sub(r'[ \t]+', ' ', text).strip()
    return text


    def __init__(self, repo_id=None, device="cuda:0"):
        # Neu khong truyen repo_id -> tu dong tim/tai model local
        if repo_id is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            repo_id = _ensure_model_dir(script_dir)
        """
        Minimal independent wrapper for VieNeu-TTS models.
        Supports both PyTorch (bf16) and GGUF (quantized, faster) backends.
        """
        self.device = device
        self.repo_id = repo_id
        self._is_gguf = False
        
        logger.info(f"Loading TTS Tokenizer and Normalizer for {repo_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.normalizer = Normalizer()
        self.g2p = G2P(lang="vi")

        # Tim GGUF file — uu tien GGUF vi nhanh hon 3-5x
        gguf_path = None
        import glob
        gguf_files = glob.glob(os.path.join(repo_id, "*.gguf"))
        if gguf_files:
            gguf_path = gguf_files[0]

        if gguf_path:
            try:
                from llama_cpp import Llama
                logger.info(f"Loading GGUF model (faster): {os.path.basename(gguf_path)}")
                self.model = Llama(
                    model_path=gguf_path,
                    n_gpu_layers=-1,
                    n_ctx=4096,             # tang len de tranh cat ref_codes
                    verbose=False,
                    flash_attn=True if "cuda" in device else False,
                )
                self._is_gguf = True
                logger.info("[TTS] GGUF backend loaded — ~3-5x faster than PyTorch.")
            except (ImportError, Exception) as e:
                logger.warning(f"[TTS] GGUF load failed ({e}), falling back to PyTorch.")
                gguf_path = None

        if not gguf_path:
            logger.info(f"Loading TTS Model weights for {repo_id} onto {device}...")
            _load_kwargs = {"dtype": torch.bfloat16}
            try:
                import flash_attn  # noqa: F401
                _load_kwargs["attn_implementation"] = "flash_attention_2"
                logger.info("[TTS] Flash Attention 2 enabled.")
            except ImportError:
                logger.warning("[TTS] flash-attn chua cai — dung standard attention.")

            self.model = AutoModelForCausalLM.from_pretrained(repo_id, **_load_kwargs).to(device)
            self.model.eval()
            logger.info(f"[TTS] Model dtype: {next(self.model.parameters()).dtype}")

        logger.info(f"Loading DistillNeuCodec onto {device}...")
        self.codec = DistillNeuCodec.from_pretrained("neuphonic/distill-neucodec").to(device)
        self.codec.eval()
        
        # Prefetch common token IDs
        self.text_start_id = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        self.text_end_id = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")
        self.speech_start_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        self.speech_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")

        # Initialize cached reference voice components
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""
        
        # Explicit lock to prevent CUDA kernel thrashing during parallel TTS calls
        self.infer_lock = threading.Lock()

        # torch.compile: chi hieu qua tren Linux/Mac co Triton
        import sys
        if not self._is_gguf and sys.platform != "win32":
            try:
                self.model = torch.compile(self.model, mode="max-autotune")
                self.codec = torch.compile(self.codec, mode="max-autotune")
                logger.info("[torch.compile] mode=max-autotune enabled.")
            except Exception as e:
                logger.warning(f"[torch.compile] Skipped: {e}")
        elif sys.platform == "win32" and not self._is_gguf:
            logger.info("[torch.compile] Skipped on Windows (no Triton) — using eager mode.")

        logger.info(f"MinimalVieNeuTTS initialization completed. Backend={'GGUF' if self._is_gguf else 'PyTorch'}")


    def set_reference_voice(self, ref_audio_path: str = None, ref_text: str = None):
        """Pre-compute the voice encodings to avoid disk I/O and repetitive processing."""
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""
        if ref_audio_path and ref_text:
            import librosa
            import logging
            try:
                wav, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
                wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    ref_codes_tensor = self.codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)
                self.cached_ref_codes = ref_codes_tensor.cpu().tolist()

                norm_ref_text = self.normalizer.normalize(ref_text)
                try:
                    from vieneu_utils.phonemize_text import phonemize_with_dict
                    self.cached_ref_phonemes = phonemize_with_dict(norm_ref_text)
                except ImportError:
                    self.cached_ref_phonemes = self.g2p.phonemize_batch([norm_ref_text])[0]
                logging.getLogger("VNTTS_Core").info(f"Successfully cached voice profile from {ref_audio_path}")
            except Exception as e:
                logging.getLogger("VNTTS_Core").error(f"Failed to cache reference voice: {e}")

    def _infer_chunk(self, phonemes: str) -> np.ndarray:
        """Infer a single phoneme chunk (should be <= ~256 chars)."""
        full_phonemes = f"{self.cached_ref_phonemes} {phonemes}" if self.cached_ref_phonemes else phonemes
        emotion_tag = "<|emotion_0|>"
        codes_str = "".join([f"<|speech_{i}|>" for i in self.cached_ref_codes]) if self.cached_ref_codes else ""

        if self._is_gguf:
            prompt = (
                f"<|TEXT_PROMPT_START|>{emotion_tag}{full_phonemes}"
                f"<|TEXT_PROMPT_END|><|SPEECH_GENERATION_START|>{codes_str}"
            )
            logger.info(f"[chunk] GGUF | phonemes='{phonemes[:50]}'")
            with self.infer_lock:
                output = self.model(
                    prompt,
                    max_tokens=2048,
                    temperature=0.7,
                    top_k=20,
                    stop=["<|SPEECH_GENERATION_END|>"],
                )
            output_str = output["choices"][0]["text"]
        else:
            emotion_ids = self.tokenizer.encode(emotion_tag, add_special_tokens=False)
            input_ids = self.tokenizer.encode(full_phonemes, add_special_tokens=False)
            codes_toks = self.tokenizer.encode(codes_str, add_special_tokens=False) if codes_str else []
            ids = [self.text_start_id] + emotion_ids + input_ids + [self.text_end_id, self.speech_start_id] + list(codes_toks)
            prompt_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)
            logger.info(f"[chunk] PyTorch prompt={prompt_tensor.shape[-1]} | phonemes='{phonemes[:50]}'")
            with self.infer_lock, torch.inference_mode():
                output_tokens = self.model.generate(
                    prompt_tensor,
                    max_new_tokens=2048,
                    min_new_tokens=50,
                    eos_token_id=self.speech_end_id,
                    do_sample=True,
                    temperature=0.7,
                    top_k=20,
                    use_cache=True
                )
            input_length = prompt_tensor.shape[-1]
            output_str = self.tokenizer.decode(
                output_tokens[0, input_length:].cpu().numpy().tolist(),
                add_special_tokens=False
            )

        speech_ids = [int(m) for m in RE_SPEECH_TOKEN.findall(output_str)]
        if not speech_ids:
            logger.warning("[chunk] No speech tokens.")
            return np.array([], dtype=np.float32)

        with torch.no_grad():
            codes_tensor = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(self.device)
            recon = self.codec.decode_code(codes_tensor).cpu().numpy()

        wav = recon[0, 0, :]
        logger.info(f"[chunk] tokens={len(speech_ids)} | audio={len(wav)/24000:.2f}s")
        return wav

    def infer(self, text: str, max_chars: int = 256) -> np.ndarray:
        """Infer TTS — sanitize -> normalize -> split -> phonemize -> infer -> join."""
        if not text.strip():
            return np.array([], dtype=np.float32)

        try:
            # 0. Sanitize punctuation truoc khi normalize
            text = _sanitize_punctuation(text)

            # 1. Normalize text
            normalized_text = self.normalizer.normalize(text)

            # 2. Split into chunks (SDK pattern)
            try:
                from vieneu_utils.core_utils import split_text_into_chunks, join_audio_chunks
            except ImportError:
                # Fallback: don't split
                split_text_into_chunks = lambda t, **kw: [t]
                join_audio_chunks = lambda wavs, sr, sp, cp: np.concatenate(wavs) if wavs else np.array([], dtype=np.float32)

            chunks = split_text_into_chunks(normalized_text, max_chars=max_chars)
            if not chunks:
                return np.array([], dtype=np.float32)

            logger.info(f"[infer] text={len(text)} chars -> {len(chunks)} chunk(s)")

            # 3. Phonemize each chunk
            try:
                from vieneu_utils.phonemize_text import phonemize_with_dict, phonemize_batch
                chunk_phonemes = phonemize_batch(chunks, skip_normalize=True)
            except ImportError:
                chunk_phonemes = [self.g2p.phonemize_batch([c])[0] for c in chunks]

            # 4. Infer each chunk
            all_wavs = []
            for i, ph in enumerate(chunk_phonemes):
                logger.info(f"[infer] chunk {i+1}/{len(chunk_phonemes)}: '{chunks[i][:40]}...'")
                wav = self._infer_chunk(ph)
                if len(wav) > 0:
                    all_wavs.append(wav)

            if not all_wavs:
                return np.array([], dtype=np.float32)

            # 5. Join chunks with silence between sentences
            if len(all_wavs) == 1:
                final = all_wavs[0]
            else:
                final = join_audio_chunks(all_wavs, 24000, silence_p=0.15, crossfade_p=0.0)

            logger.info(f"[infer] final wav={len(final)/24000:.2f}s | {len(chunks)} chunks | peak={float(np.max(np.abs(final))):.4f}")
            return final

        except Exception as e:
            logger.error(f"Error during MinimalVieNeuTTS inference: {e}")
            import traceback; logger.error(traceback.format_exc())
            return np.array([], dtype=np.float32)




    def _build_prompt(self, text: str):
        """Build prompt tensor (shared logic between infer and stream_infer)."""
        normalized_text = self.normalizer.normalize(text)
        phonemes = self.g2p.phonemize_batch([normalized_text])[0]
        full_phonemes = f"{self.cached_ref_phonemes} {phonemes}" if self.cached_ref_phonemes else f" {phonemes}"
        input_ids = self.tokenizer.encode(full_phonemes, add_special_tokens=False)
        chat = "user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>"
        ids = self.tokenizer.encode(chat)
        text_replace_idx = ids.index(self.text_replace_id)
        ids = ids[:text_replace_idx] + [self.text_start_id] + input_ids + [self.text_end_id] + ids[text_replace_idx + 1:]
        speech_replace_idx = ids.index(self.speech_replace_id)
        if self.cached_ref_codes:
            codes_str = "".join([f"<|speech_{i}|>" for i in self.cached_ref_codes])
            codes_toks = self.tokenizer.encode(codes_str, add_special_tokens=False)
            ids = ids[:speech_replace_idx] + [self.speech_start_id] + list(codes_toks)
        else:
            ids = ids[:speech_replace_idx] + [self.speech_start_id]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)

    def stream_infer(self, text: str, chunk_tokens: int = 50):
        """
        Generator: yield audio numpy chunks ngay khi model sinh speech tokens.
        Time-to-first-audio ~200ms thay vi ~1-3s cua infer().
        chunk_tokens: so speech tokens tich luy truoc khi decode va yield.
        """
        if not text.strip():
            return
        try:
            from transformers import TextIteratorStreamer
            # Preprocess NGOAI lock (G2P, tokenize) - chay song song khi GPU dang xu ly cau truoc
            prompt_tensor = self._build_prompt(text)

            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=30.0
            )
            gen_kwargs = dict(
                input_ids=prompt_tensor,
                streamer=streamer,
                max_new_tokens=min(max(len(text.split()), 1) * 35 + 100, 1500),
                eos_token_id=self.speech_end_id,
                do_sample=True,
                temperature=0.7,
                repetition_penalty=1.1,
                use_cache=True,
            )

            with self.infer_lock:
                gen_thread = threading.Thread(
                    target=lambda: self.model.generate(**gen_kwargs), daemon=True
                )
                gen_thread.start()

                speech_buffer = []
                is_first_chunk = True
                # Chunk dau tien nho hon (20 tokens ~0.2s) de client nhan am thanh som hon
                # Cac chunk tiep theo lon hon (chunk_tokens) de decode hieu qua hon
                current_threshold = max(20, chunk_tokens // 2)

                for text_chunk in streamer:
                    matches = RE_SPEECH_TOKEN.findall(text_chunk)
                    speech_buffer.extend([int(m) for m in matches])

                    if len(speech_buffer) >= current_threshold:
                        codes = torch.tensor(speech_buffer, dtype=torch.long)[None, None, :].to(self.device)
                        with torch.no_grad():
                            wav = self.codec.decode_code(codes).cpu().numpy()[0, 0, :]
                        yield wav
                        speech_buffer = []
                        if is_first_chunk:
                            # Sau chunk dau, dung chunk_tokens day du
                            current_threshold = chunk_tokens
                            is_first_chunk = False

                gen_thread.join(timeout=10)

                if speech_buffer:
                    codes = torch.tensor(speech_buffer, dtype=torch.long)[None, None, :].to(self.device)
                    with torch.no_grad():
                        wav = self.codec.decode_code(codes).cpu().numpy()[0, 0, :]
                    yield wav

        except Exception as e:
            logger.error(f"stream_infer error: {e}")
