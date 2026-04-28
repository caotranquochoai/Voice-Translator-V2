import logging
import queue
import re
from PyQt5.QtCore import QThread, pyqtSignal
import translators as ts

# =====================================================================================
# Default LLM system prompt
# =====================================================================================
DEFAULT_LLM_SYSTEM_PROMPT = (
    "You are an expert real-time interpreter. "
    "Render the speaker's words from {source_lang} into natural, fluent {target_lang} — "
    "exactly as a native speaker would say it, not word-for-word. "
    "Preserve the speaker's tone, rhythm, emphasis, and intent. "
    "IMPORTANT — sentence fragments: the input may be a mid-sentence fragment. "
    "Translate it faithfully as-is — do NOT complete, extend, or paraphrase it. "
    "If the fragment is a direct continuation of your previous output "
    "(e.g., it starts with a preposition, article, conjunction, or continuation word), "
    "make your translation flow naturally as a seamless continuation — "
    "as if the two outputs will be read aloud back-to-back. "
    "Output ONLY the translation — no explanations, no quotation marks, no prefixes."
)


class TranslateBaseThread(QThread):
    """
    Base class for translation processing threads.
    """
    translation_updated = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, stt_queue, translate_queue, parent=None):
        super().__init__(parent)
        self.stt_queue = stt_queue
        self.translate_queue = translate_queue
        self._is_running = False
        self._is_paused = False

    def run(self):
        raise NotImplementedError

    def stop(self):
        logging.info("Stopping translation thread.")
        self._is_running = False
        self.wait()

    def pause(self):
        logging.info("Pausing translation thread.")
        self._is_paused = True

    def resume(self):
        logging.info("Resuming translation thread.")
        self._is_paused = False

    def reset_context(self):
        """Override in subclasses that maintain context."""
        pass


class TranslatorsThread(TranslateBaseThread):
    """
    Translation thread using the 'translators' library (Google backend).
    """
    def __init__(self, stt_queue, translate_queue, from_lang="en", to_lang="vi", parent=None):
        super().__init__(stt_queue, translate_queue, parent)
        self.from_lang = from_lang
        self.to_lang = to_lang

    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(f"Translators thread started: {self.from_lang} -> {self.to_lang} (Google)")

        while self._is_running:
            if self._is_paused:
                self.msleep(100)
                continue
            try:
                text_to_translate = self.stt_queue.get(timeout=1)
                translated_text = ts.translate_text(
                    text_to_translate,
                    translator='google',
                    from_language=self.from_lang,
                    to_language=self.to_lang
                )
                if translated_text:
                    logging.info(f"[Google] Translated: {translated_text}")
                    self.translation_updated.emit(translated_text)
                    backlog = self.translate_queue.qsize()
                    if backlog > 2:
                        logging.warning(f"[Translate] TTS backlog = {backlog} câu, chưa xử lý kịp")
                    self.translate_queue.put(translated_text)
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Translation error: {e}")
                self.error.emit(str(e))

        logging.info("Translators thread finished.")


# =====================================================================================
# LLM Translation Thread — OpenAI-compatible, context-aware
# =====================================================================================
class LLMTranslateThread(TranslateBaseThread):
    """
    Translation thread using any OpenAI-compatible LLM endpoint.
    Maintains a sliding context window of the last N sentence pairs to preserve
    pronouns, names, and discourse coherence across sentences.

    Fallback: if LLM call exceeds `timeout` seconds, automatically uses Google Translate.
    """

    def __init__(self, stt_queue, translate_queue,
                 api_key="", base_url="https://api.openai.com/v1",
                 model="gpt-4o-mini", context_size=5,
                 system_prompt="", timeout=8,
                 from_lang="en", to_lang="vi",
                 parent=None):
        super().__init__(stt_queue, translate_queue, parent)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.context_size = max(1, int(context_size))
        self.timeout = max(3, int(timeout))
        self.from_lang = from_lang
        self.to_lang = to_lang

        # Build system prompt — use default if user left blank
        lang_names = {
            "en": "English", "vi": "Vietnamese", "ja": "Japanese",
            "ko": "Korean", "zh": "Chinese", "fr": "French",
            "de": "German", "es": "Spanish",
        }
        src_name = lang_names.get(from_lang, from_lang)
        tgt_name = lang_names.get(to_lang, to_lang)
        if system_prompt.strip():
            self.system_prompt = system_prompt.strip()
        else:
            self.system_prompt = DEFAULT_LLM_SYSTEM_PROMPT.format(
                source_lang=src_name, target_lang=tgt_name
            )

        # Sliding context: list of {"role": "user"|"assistant", "content": "..."}
        self._history: list = []
        self._client = None
        # TTS Short Filter: giu fragment ngan de gop vao cau tiep theo
        self._pending_tts_fragment: str = ""

    # ------------------------------------------------------------------
    def _get_client(self):
        """Lazy-init OpenAI client. Yêu cầu openai >= 1.0.0 (class-based API)."""
        if self._client is None:
            try:
                from openai import OpenAI  # chỉ có từ openai >= 1.0.0
                self._client = OpenAI(api_key=self.api_key or "nokey", base_url=self.base_url)
            except ImportError as e:
                # Có thể là version cũ (< 1.0.0) hoặc chưa cài
                try:
                    import openai as _oa
                    ver = getattr(_oa, "__version__", "unknown")
                    raise RuntimeError(
                        f"openai {ver} quá cũ — cần >= 1.0.0. Chạy: pip install 'openai>=1.0.0'"
                    ) from e
                except ImportError:
                    raise RuntimeError(
                        "Chưa cài thư viện openai. Chạy: pip install 'openai>=1.0.0'"
                    ) from e
        return self._client

    # ------------------------------------------------------------------
    def _build_messages(self, text: str) -> list:
        """Build full messages list: system + history (trimmed) + new user turn."""
        messages = [{"role": "system", "content": self.system_prompt}]
        # Keep only last context_size pairs (each pair = 2 messages: user + assistant)
        max_hist = self.context_size * 2
        messages.extend(self._history[-max_hist:])
        messages.append({"role": "user", "content": text})
        return messages

    # ------------------------------------------------------------------
    @staticmethod
    def _clean_output(text: str) -> str:
        """Strip common LLM padding: quotes, prefixes like 'Translation:', etc."""
        text = text.strip()
        # Remove surrounding quotes
        if (text.startswith('"') and text.endswith('"')) or \
           (text.startswith("'") and text.endswith("'")):
            text = text[1:-1].strip()
        # Remove common prefixes
        text = re.sub(
            r'^(Translation|Dịch|Translated|Output|Result)\s*:\s*',
            '', text, flags=re.IGNORECASE
        ).strip()
        return text

    # ------------------------------------------------------------------
    def _call_llm(self, text: str) -> str:
        """Call LLM and return cleaned translation. Raises on timeout/error."""
        import signal

        messages = self._build_messages(text)
        client = self._get_client()

        logging.info(f"[LLM] Sending to {self.model} | context={len(self._history)//2} pairs")

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=512,
            timeout=self.timeout,
        )
        result = response.choices[0].message.content or ""
        return self._clean_output(result)

    # ------------------------------------------------------------------
    def _fallback_google(self, text: str) -> str:
        """Google Translate fallback."""
        logging.warning("[LLM] Timeout/error — falling back to Google Translate")
        return ts.translate_text(
            text,
            translator='google',
            from_language=self.from_lang,
            to_language=self.to_lang
        )

    # ------------------------------------------------------------------
    def reset_context(self):
        """Clear conversation history. Call when stopping or on user request."""
        self._history.clear()
        logging.info("[LLM] Context window reset.")

    # ------------------------------------------------------------------
    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(
            f"[LLM] Translate thread started: {self.from_lang} -> {self.to_lang} | "
            f"model={self.model} | base_url={self.base_url} | "
            f"context_size={self.context_size} | timeout={self.timeout}s"
        )

        while self._is_running:
            if self._is_paused:
                self.msleep(100)
                continue

            try:
                text = self.stt_queue.get(timeout=1)
            except queue.Empty:
                continue

            # --- Translate ---
            translated = None
            used_fallback = False
            try:
                translated = self._call_llm(text)
            except Exception as e:
                err_str = str(e).lower()
                is_timeout = any(k in err_str for k in ("timeout", "timed out", "time out", "read timeout"))
                if is_timeout:
                    logging.warning(f"[LLM] Timeout ({self.timeout}s) — using Google fallback")
                else:
                    logging.error(f"[LLM] Error: {e} — using Google fallback")
                    self.error.emit(f"[LLM] {e} — dùng Google dịch")
                try:
                    translated = self._fallback_google(text)
                    used_fallback = True
                except Exception as fe:
                    logging.error(f"[LLM] Fallback cũng lỗi: {fe}")
                    self.error.emit(str(fe))
                    continue

            if not translated:
                continue

            # --- Update history (only when LLM succeeded, not fallback) ---
            if not used_fallback:
                self._history.append({"role": "user", "content": text})
                self._history.append({"role": "assistant", "content": translated})
                # Trim history
                max_hist = self.context_size * 2
                if len(self._history) > max_hist:
                    self._history = self._history[-max_hist:]

            # --- TTS Short Filter: gop ban dich ngan vao cau tiep theo ---
            # Ly do: ban dich < 3 tu (vi du "Va", "con nguoi") gui rieng vao TTS
            # khien model GGUF confused -> sinh 30-40s audio cho 1-2 tu.
            # Giai phap: tich luy chunk ngan, gop vao cau tiep theo.
            MIN_TTS_WORDS = 6  # Theo tac gia model: can >= 6 tu de tranh keo dai am
            word_count = len([w for w in translated.split() if w.strip('.,!?;:\'"…—-')])

            if word_count < MIN_TTS_WORDS and self._pending_tts_fragment:
                # Gop voi fragment cu
                self._pending_tts_fragment = self._pending_tts_fragment + " " + translated
                logging.info(f"[LLM→TTS] Fragment gop: '{self._pending_tts_fragment[:60]}'")
                translated_to_send = None
            elif word_count < MIN_TTS_WORDS:
                # Luu tam, cho cau tiep theo
                self._pending_tts_fragment = translated
                logging.info(f"[LLM→TTS] Fragment giu: '{translated}' ({word_count} tu)")
                translated_to_send = None
            elif self._pending_tts_fragment:
                # Co fragment cu, gop vao truoc
                translated_to_send = self._pending_tts_fragment + " " + translated
                logging.info(f"[LLM→TTS] Fragment xa: '{translated_to_send[:60]}'")
                self._pending_tts_fragment = ""
            else:
                translated_to_send = translated

            if translated_to_send:
                self.translation_updated.emit(translated_to_send)
                backlog = self.translate_queue.qsize()
                if backlog > 2:
                    logging.warning(f"[Translate] TTS backlog = {backlog} câu")
                self.translate_queue.put(translated_to_send)

        # Flush fragment con lai khi stop
        if self._pending_tts_fragment:
            self.translate_queue.put(self._pending_tts_fragment)

        logging.info("[LLM] Translate thread finished.")


# =====================================================================================
def get_available_languages():
    return {}

