"""
utils/i18n.py — I18n Manager (Singleton)
Quản lý đa ngôn ngữ UI: load JSON, cung cấp tr() function.

Supported languages: vi (Tiếng Việt), en (English), zh (中文)
JSON files: i18n/vi.json, i18n/en.json, i18n/zh.json
"""
from __future__ import annotations

import json
import os
import logging
from typing import Dict, Optional

# Đường dẫn tới thư mục i18n (relative từ project root)
_I18N_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "i18n")

# Ngôn ngữ được hỗ trợ
SUPPORTED_LANGS = ("vi", "en", "zh")
DEFAULT_LANG = "vi"


class I18nManager:
    """
    Singleton quản lý bản dịch UI.

    Usage:
        from utils.i18n import tr, I18nManager
        I18nManager.instance().set_lang("en")
        label.setText(tr("btn.start"))
    """

    _instance: Optional["I18nManager"] = None

    def __init__(self) -> None:
        self._lang: str = DEFAULT_LANG
        self._strings: Dict[str, Dict[str, str]] = {}
        self._load_all()

    # ------------------------------------------------------------------ #
    #  Singleton accessor                                                  #
    # ------------------------------------------------------------------ #
    @classmethod
    def instance(cls) -> "I18nManager":
        if cls._instance is None:
            cls._instance = I18nManager()
        return cls._instance

    # ------------------------------------------------------------------ #
    #  Load JSON files                                                     #
    # ------------------------------------------------------------------ #
    def _load_all(self) -> None:
        for lang in SUPPORTED_LANGS:
            path = os.path.join(_I18N_DIR, f"{lang}.json")
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        self._strings[lang] = json.load(f)
                    logging.debug(f"[i18n] Loaded {lang}.json ({len(self._strings[lang])} keys)")
                except Exception as e:
                    logging.warning(f"[i18n] Failed to load {lang}.json: {e}")
                    self._strings[lang] = {}
            else:
                logging.warning(f"[i18n] Missing: {path}")
                self._strings[lang] = {}

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #
    @property
    def lang(self) -> str:
        return self._lang

    def set_lang(self, lang: str) -> None:
        """Đổi ngôn ngữ hiện tại. lang: 'vi' | 'en' | 'zh'"""
        if lang not in SUPPORTED_LANGS:
            logging.warning(f"[i18n] Unsupported lang: {lang!r}, keeping {self._lang!r}")
            return
        self._lang = lang
        logging.info(f"[i18n] Language set to: {lang}")

    def tr(self, key: str, fallback: Optional[str] = None) -> str:
        """
        Translate key → string theo ngôn ngữ hiện tại.
        Fallback chain: current_lang → vi → key itself
        """
        # 1. Thử ngôn ngữ hiện tại
        result = self._strings.get(self._lang, {}).get(key)
        if result is not None:
            return result

        # 2. Fallback sang tiếng Việt
        result = self._strings.get("vi", {}).get(key)
        if result is not None:
            logging.debug(f"[i18n] Key '{key}' missing in '{self._lang}', using 'vi' fallback")
            return result

        # 3. Fallback sang explicit fallback hoặc key itself
        if fallback is not None:
            return fallback
        logging.debug(f"[i18n] Key '{key}' not found in any language")
        return key

    def get_lang_display_name(self, lang: str) -> str:
        """Trả về tên hiển thị của ngôn ngữ."""
        return self._strings.get(self._lang, {}).get(f"lang.{lang}", lang)

    def reload(self) -> None:
        """Reload tất cả file JSON (hữu ích khi debug)."""
        self._strings.clear()
        self._load_all()


# ------------------------------------------------------------------ #
#  Module-level convenience function                                  #
# ------------------------------------------------------------------ #
def tr(key: str, fallback: Optional[str] = None) -> str:
    """
    Shortcut function — dùng thay cho I18nManager.instance().tr(key).

    Example:
        from utils.i18n import tr
        button.setText(tr("btn.start"))
    """
    return I18nManager.instance().tr(key, fallback)
