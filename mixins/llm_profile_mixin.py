# mixins/llm_profile_mixin.py
# LLM Profile CRUD: new / save / load / delete / dirty-tracking
import logging
from PyQt5.QtCore import pyqtSlot
from PyQt5.QtWidgets import QInputDialog, QMessageBox


class LlmProfileMixin:
    """Mixin quản lý LLM Profiles (CRUD + dirty-tracking)."""

    def _populate_profile_combo(self):
        """Cap nhat dropdown tu self._llm_profiles (block signals de tranh loop)."""
        self.llm_profile_combo.blockSignals(True)
        self.llm_profile_combo.clear()
        for name in self._llm_profiles:
            self.llm_profile_combo.addItem(name)
        self.llm_profile_combo.blockSignals(False)

    def _load_profile_into_fields(self, profile_name: str):
        """Dien tat ca fields tu profile da luu. Block dirty signal trong khi dien."""
        p = self._llm_profiles.get(profile_name)
        if not p:
            return
        for w in [self.llm_base_url_input, self.llm_api_key_input,
                  self.llm_model_input, self.llm_system_prompt_input,
                  self.llm_context_spinbox, self.llm_timeout_spinbox]:
            w.blockSignals(True)
        self.llm_base_url_input.setText(p.get("base_url", ""))
        self.llm_api_key_input.setText(p.get("api_key", ""))
        self.llm_model_input.setText(p.get("model", ""))
        self.llm_context_spinbox.setValue(p.get("context_size", 5))
        self.llm_timeout_spinbox.setValue(p.get("timeout", 8))
        self.llm_system_prompt_input.setPlainText(p.get("system_prompt", ""))
        for w in [self.llm_base_url_input, self.llm_api_key_input,
                  self.llm_model_input, self.llm_system_prompt_input,
                  self.llm_context_spinbox, self.llm_timeout_spinbox]:
            w.blockSignals(False)
        self._llm_active_profile = profile_name
        self._llm_profile_dirty  = False

    @pyqtSlot(int)
    def _on_profile_selected(self, index: int):
        """Khi chon profile tu dropdown → dien fields."""
        if index < 0:
            return
        name       = self.llm_profile_combo.itemText(index)
        clean_name = name.lstrip("* ").strip()
        if clean_name in self._llm_profiles:
            self._load_profile_into_fields(clean_name)
            self.llm_profile_combo.blockSignals(True)
            self.llm_profile_combo.setItemText(index, clean_name)
            self.llm_profile_combo.blockSignals(False)

    @pyqtSlot()
    def _mark_profile_dirty(self):
        """Goi khi bat ky field nao thay doi — them * vao ten profile tren dropdown."""
        if self._llm_profile_dirty:
            return
        self._llm_profile_dirty = True
        idx = self.llm_profile_combo.currentIndex()
        if idx >= 0:
            current_text = self.llm_profile_combo.itemText(idx)
            if not current_text.startswith("*"):
                self.llm_profile_combo.blockSignals(True)
                self.llm_profile_combo.setItemText(idx, f"* {current_text}")
                self.llm_profile_combo.blockSignals(False)

    @pyqtSlot()
    def _new_profile(self):
        """Tao profile moi voi cac truong rong."""
        name, ok = QInputDialog.getText(
            self, "Them Profile LLM Moi", "Ten profile moi:"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self._llm_profiles:
            idx = self.llm_profile_combo.findText(name)
            if idx >= 0:
                self.llm_profile_combo.setCurrentIndex(idx)
            return
        self._llm_profiles[name] = {
            "base_url": "", "api_key": "", "model": "",
            "context_size": 5, "timeout": 8, "system_prompt": "",
        }
        self._populate_profile_combo()
        idx = self.llm_profile_combo.findText(name)
        if idx >= 0:
            self.llm_profile_combo.blockSignals(True)
            self.llm_profile_combo.setCurrentIndex(idx)
            self.llm_profile_combo.blockSignals(False)
        self._load_profile_into_fields(name)
        self.llm_base_url_input.setFocus()
        self.llm_base_url_input.selectAll()
        logging.info(f"[LLMProfile] New profile created: '{name}'")

    @pyqtSlot()
    def _save_current_as_profile(self):
        """Hoi ten → luu profile (rename neu ten khac ten cu)."""
        idx      = self.llm_profile_combo.currentIndex()
        old_name = ""
        if idx >= 0:
            old_name = self.llm_profile_combo.itemText(idx).lstrip("* ").strip()
        name, ok = QInputDialog.getText(
            self, "Luu Profile LLM",
            "Ten profile (co the doi ten de rename):",
            text=old_name,
        )
        if not ok or not name.strip():
            return
        name = name.strip()

        data = {
            "base_url":      self.llm_base_url_input.text(),
            "api_key":       self.llm_api_key_input.text(),
            "model":         self.llm_model_input.text(),
            "context_size":  int(self.llm_context_spinbox.value()),
            "timeout":       int(self.llm_timeout_spinbox.value()),
            "system_prompt": self.llm_system_prompt_input.toPlainText(),
        }

        if name != old_name and old_name in self._llm_profiles:
            new_profiles = {}
            for k, v in self._llm_profiles.items():
                if k == old_name:
                    new_profiles[name] = data
                else:
                    new_profiles[k] = v
            self._llm_profiles = new_profiles
            logging.info(f"[LLMProfile] Renamed: '{old_name}' → '{name}'")
        else:
            self._llm_profiles[name] = data

        self._llm_active_profile = name
        self._llm_profile_dirty  = False
        self._populate_profile_combo()
        new_idx = self.llm_profile_combo.findText(name)
        if new_idx >= 0:
            self.llm_profile_combo.blockSignals(True)
            self.llm_profile_combo.setCurrentIndex(new_idx)
            self.llm_profile_combo.blockSignals(False)
        self.save_settings()
        logging.info(f"[LLMProfile] Saved: '{name}'")

    @pyqtSlot()
    def _delete_current_profile(self):
        """Xoa profile dang chon (bao ve profile cuoi cung)."""
        if len(self._llm_profiles) <= 1:
            logging.warning("[LLMProfile] Cannot delete the last profile.")
            return
        idx = self.llm_profile_combo.currentIndex()
        if idx < 0:
            return
        name  = self.llm_profile_combo.itemText(idx).lstrip("* ").strip()
        reply = QMessageBox.question(
            self, "Xoa Profile", f"Xoa profile '{name}'?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self._llm_profiles.pop(name, None)
        self._populate_profile_combo()
        if self.llm_profile_combo.count() > 0:
            self.llm_profile_combo.setCurrentIndex(0)
            self._on_profile_selected(0)
        self.save_settings()
        logging.info(f"[LLMProfile] Deleted: '{name}'")

    @pyqtSlot()
    def reset_translate_context(self):
        """Xoa context window cua LLM translate thread."""
        if self.translate_thread and hasattr(self.translate_thread, 'reset_context'):
            self.translate_thread.reset_context()
            logging.info("[UI] LLM context da duoc reset.")
        else:
            logging.info("[UI] Khong co LLM thread dang chay de reset.")
