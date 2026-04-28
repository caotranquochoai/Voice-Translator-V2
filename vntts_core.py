import re
import torch
import numpy as np
import logging
import threading
from transformers import AutoTokenizer, AutoModelForCausalLM
from neucodec import DistillNeuCodec
from sea_g2p import G2P, Normalizer

logger = logging.getLogger("VNTTS_Core")
RE_SPEECH_TOKEN = re.compile(r"<\|speech_(\d+)\|>")

class MinimalVieNeuTTS:
    def __init__(self, repo_id="pnnbao-ump/VieNeu-TTS-0.3B", device="cuda:0"):
        """
        Minimal independent wrapper for VieNeu-TTS models.
        """
        self.device = device
        self.repo_id = repo_id
        
        logger.info(f"Loading TTS Tokenizer and Normalizer for {repo_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self.normalizer = Normalizer()
        self.g2p = G2P(lang="vi")

        logger.info(f"Loading TTS Model weights for {repo_id} onto {device}...")
        # Thu dung Flash Attention 2 + BF16 de toi uu toc do
        _load_kwargs = {"torch_dtype": torch.bfloat16}
        try:
            import flash_attn  # noqa: F401 — kiem tra flash-attn da cai chua
            _load_kwargs["attn_implementation"] = "flash_attention_2"
            logger.info("[TTS] Flash Attention 2 enabled.")
        except ImportError:
            logger.warning("[TTS] flash-attn chua cai — dung standard attention (cai: pip install flash-attn).")

        self.model = AutoModelForCausalLM.from_pretrained(repo_id, **_load_kwargs).to(device)
        self.model.eval()
        logger.info(f"[TTS] Model dtype: {next(self.model.parameters()).dtype}")

        logger.info(f"Loading DistillNeuCodec onto {device}...")
        self.codec = DistillNeuCodec.from_pretrained("neuphonic/distill-neucodec").to(device)
        self.codec.eval()
        
        # Prefetch common token IDs
        self.text_replace_id = self.tokenizer.convert_tokens_to_ids("<|TEXT_REPLACE|>")
        self.text_start_id = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        self.text_end_id = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")
        self.speech_replace_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_REPLACE|>")
        self.speech_start_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        self.speech_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")

        # Initialize cached reference voice components
        self.cached_ref_codes = []
        self.cached_ref_phonemes = ""
        
        # Explicit lock to prevent CUDA kernel thrashing during parallel TTS calls
        self.infer_lock = threading.Lock()

        # torch.compile: max-autotune cho hieu nang cao nhat (warm-up chay mot lan dau)
        try:
            self.model = torch.compile(self.model, mode="max-autotune")
            self.codec = torch.compile(self.codec, mode="max-autotune")
            logger.info("[torch.compile] mode=max-autotune — warm-up o cau dau tien.")
        except Exception as e:
            logger.warning(f"[torch.compile] Skipped: {e}")

        logger.info("MinimalVieNeuTTS initialization completed.")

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
                self.cached_ref_phonemes = self.g2p.phonemize_batch([norm_ref_text])[0]
                logging.getLogger("VNTTS_Core").info(f"Successfully cached voice profile from {ref_audio_path}")
            except Exception as e:
                logging.getLogger("VNTTS_Core").error(f"Failed to cache reference voice: {e}")

    def infer(self, text: str) -> np.ndarray:
        if not text.strip():
            return np.array([], dtype=np.float32)

        try:
            # 1. Normalize and Phonemize Target Text
            normalized_text = self.normalizer.normalize(text)
            phonemes = self.g2p.phonemize_batch([normalized_text])[0]
            
            # 2. Build Chat Prompt Template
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
            prompt_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)
            
            # 3. Model Generation (Max Performance & Thread-Safe)
            _dtype = next(self.model.parameters()).dtype
            _is_fp32 = (_dtype == torch.float32)
            _ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if _is_fp32 else torch.inference_mode()
            with self.infer_lock, torch.inference_mode(), _ctx:
                output_tokens = self.model.generate(
                    prompt_tensor,
                    max_length=2048,
                    eos_token_id=self.speech_end_id,
                    do_sample=True,
                    temperature=1.0,
                    use_cache=True
                )
                
            input_length = prompt_tensor.shape[-1]
            output_str = self.tokenizer.decode(output_tokens[0, input_length:].cpu().numpy().tolist(), add_special_tokens=False)
            
            import re
            RE_SPEECH_TOKEN = re.compile(r"<\|speech_(\d+)\|>")
            speech_tokens_str_list = RE_SPEECH_TOKEN.findall(output_str)
            speech_ids = [int(num) for num in speech_tokens_str_list]
            
            if not speech_ids:
                logger.warning("No speech tokens generated.")
                return np.array([], dtype=np.float32)
                
            # 5. Decode Speech Tokens to Audio Waveform
            with torch.no_grad():
                codes_tensor = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(self.device)
                recon_waveform = self.codec.decode_code(codes_tensor).cpu().numpy()
                
            return recon_waveform[0, 0, :]
            
        except Exception as e:
            logger.error(f"Error during MinimalVieNeuTTS inference: {e}")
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
                max_length=2048,
                eos_token_id=self.speech_end_id,
                do_sample=True,
                temperature=1.0,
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
