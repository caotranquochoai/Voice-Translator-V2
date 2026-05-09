# mixins/tts_mixin.py
# TTS exclusive toggle handlers + OmniVoice SaaS Gateway handlers
import os
import logging
from PyQt5.QtCore import pyqtSlot
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

class TtsMixin:
    """Mixin xử lý TTS exclusive toggles và SaaS Gateway voice management."""

    # ── Exclusive TTS toggles ────────────────────────────────────────────

    def _set_tts_checkbox_silent(self, checkbox, checked: bool):
        """Set checkbox without recursively firing toggle handlers."""
        checkbox.blockSignals(True)
        checkbox.setChecked(checked)
        checkbox.blockSignals(False)

    def _disable_other_tts_engines(self, active_checkbox):
        """Ensure only one explicit TTS engine checkbox is selected at a time."""
        for cb in [
            self.use_gtts_for_vi_checkbox,
            self.omnivoice_checkbox,
            self.gemini_tts_checkbox,
            self.vieneu_turbo_checkbox,
            self.remote_tts_checkbox,
            self.openai_tts_checkbox,
            self.saas_checkbox,
        ]:
            if cb is not active_checkbox:
                self._set_tts_checkbox_silent(cb, False)

    def _refresh_tts_option_states(self):
        """Enable/disable engine-specific option widgets after exclusive changes."""
        omni_on = self.omnivoice_checkbox.isChecked()
        self.omnivoice_url_input.setEnabled(omni_on)
        self.omnivoice_lang_input.setEnabled(omni_on)
        self.omnivoice_test_btn.setEnabled(omni_on)
        self.omnivoice_api_key_input.setEnabled(omni_on)

        turbo_on = self.vieneu_turbo_checkbox.isChecked()
        self.vieneu_turbo_voice_combo.setEnabled(turbo_on)
        self.vieneu_turbo_device_combo.setEnabled(turbo_on)
        self.turbo_clone_path_input.setEnabled(turbo_on)
        self.turbo_clone_browse_btn.setEnabled(turbo_on)
        self.turbo_clone_clear_btn.setEnabled(turbo_on)

        openai_on = self.openai_tts_checkbox.isChecked()
        for widget in [
            self.openai_tts_base_url_input,
            self.openai_tts_api_key_input,
            self.openai_tts_model_input,
            self.openai_tts_voice_input,
            self.openai_tts_format_combo,
            self.openai_tts_timeout_spinbox,
            self.openai_tts_test_btn,
        ]:
            widget.setEnabled(openai_on)

    @pyqtSlot(bool)
    def _on_gtts_toggled(self, checked: bool):
        """Exclusive: bật gTTS → tắt OmniVoice, Gemini, VieneuTurbo, Remote TTS, OpenAI TTS, SaaS."""
        if checked:
            self._disable_other_tts_engines(self.use_gtts_for_vi_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_openai_tts_toggled(self, checked: bool):
        """Exclusive: bật OpenAI-compatible TTS → tắt các TTS engine explicit khác."""
        if checked:
            self._disable_other_tts_engines(self.openai_tts_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_omnivoice_toggled(self, checked: bool):
        """Exclusive: bật OmniVoice → tắt gTTS, Gemini, VieneuTurbo, Remote TTS, SaaS."""
        if checked:
            self._disable_other_tts_engines(self.omnivoice_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_gemini_tts_toggled(self, checked: bool):
        """Exclusive: bật Gemini → tắt gTTS, OmniVoice, VieneuTurbo, Remote TTS, SaaS."""
        if checked:
            self._disable_other_tts_engines(self.gemini_tts_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_remote_tts_toggled(self, checked: bool):
        """Exclusive: bật Remote TTS → tắt gTTS, OmniVoice, Gemini, VieneuTurbo, SaaS."""
        if checked:
            self._disable_other_tts_engines(self.remote_tts_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_turbo_toggled(self, checked: bool):
        """Exclusive: bật VieneuTurbo → tắt gTTS, OmniVoice, Gemini, Remote TTS, SaaS."""
        if checked:
            self._disable_other_tts_engines(self.vieneu_turbo_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot(bool)
    def _on_saas_toggled(self, checked: bool):
        """Exclusive: bật SaaS Gateway → tắt gTTS, OmniVoice, Gemini, VieneuTurbo, Remote TTS."""
        if checked:
            self._disable_other_tts_engines(self.saas_checkbox)
        self._refresh_tts_option_states()

    @pyqtSlot()
    def test_openai_tts_connection(self):
        """Test endpoint OpenAI-compatible qua GET /v1/models."""
        from tts_module import OpenAITtsThread
        url = self.openai_tts_base_url_input.text().strip() or OpenAITtsThread.DEFAULT_BASE_URL
        key = self.openai_tts_api_key_input.text().strip()
        self.openai_tts_status_label.setText("⏳ Đang test...")
        QApplication.processEvents()
        ok = OpenAITtsThread.health_check(url, key)
        self.openai_tts_status_label.setText("✅ OK" if ok else "❌ Không kết nối được")

    # ── OmniVoice local server ───────────────────────────────────────────

    @pyqtSlot()
    def test_omnivoice_connection(self):
        """Test kết nối OmniVoice server qua GET /api/v1/health."""
        from tts_module import OmniVoiceTtsThread, SaasGatewayTtsThread
        url = self.omnivoice_url_input.text().strip() or OmniVoiceTtsThread.DEFAULT_URL
        self.omnivoice_status_label.setText("⏳ Đang test...")
        QApplication.processEvents()
        health = OmniVoiceTtsThread.health_check(url)
        if health:
            gpu    = health.get("gpu_name", "CPU")
            steps  = health.get("num_step", "?")
            sr     = health.get("sample_rate", 24000)
            cached = health.get("prompts_cached", 0)
            self.omnivoice_status_label.setText(
                f"✅ {gpu} | steps={steps} | sr={sr} | cached={cached}"
            )
        else:
            self.omnivoice_status_label.setText("❌ Không kết nối được — hãy start server trước")

    # ── Turbo Voice Cloning ──────────────────────────────────────────────

    @pyqtSlot()
    def _on_turbo_clone_browse(self):
        """Mo file browser chon audio cho voice cloning."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Chon file audio mau cho Voice Cloning",
            "", "Audio Files (*.wav *.mp3 *.flac *.ogg)"
        )
        if path:
            self.turbo_clone_path_input.setText(path)
            if self.tts_thread and hasattr(self.tts_thread, 'set_custom_voice'):
                self.tts_thread.set_custom_voice(path)
                logging.info(f"[UI] Custom voice updated: {path}")

    @pyqtSlot()
    def _on_turbo_clone_clear(self):
        """Xoa custom voice, quay lai preset."""
        self.turbo_clone_path_input.clear()
        if self.tts_thread and hasattr(self.tts_thread, 'clear_custom_voice'):
            self.tts_thread.clear_custom_voice()
            logging.info("[UI] Custom voice cleared.")

    # ── SaaS Gateway handlers ────────────────────────────────────────────

    @pyqtSlot()
    def test_saas_connection(self):
        """Test kết nối Gateway — GET /api/v1/health."""
        from tts_module import SaasGatewayTtsThread, OmniVoiceTtsThread  # noqa: lazy
        url = self.saas_url_input.text().strip()
        if not url:
            self.saas_status_label.setText("⚠ Nhập Gateway URL trước")
            return
        self.saas_status_label.setText("⏳ Đang kết nối...")
        result = SaasGatewayTtsThread.health_check(url)
        if result:
            avail = result.get("available", "?")
            total = result.get("total_servers", "?")
            self.saas_status_label.setText(f"✅ {avail}/{total} servers available")
        else:
            self.saas_status_label.setText("❌ Không kết nối được")

    @pyqtSlot()
    def refresh_saas_voices(self):
        """Tải danh sách Voice Library từ Gateway."""
        from tts_module import SaasGatewayTtsThread
        url    = self.saas_url_input.text().strip()
        key    = self.saas_api_key_input.text().strip()
        self.saas_voice_status_label.setText("⏳ Đang tải...")
        voices = SaasGatewayTtsThread.list_voices(url, key)
        self._saas_voices_data = voices
        self.saas_voice_combo.clear()
        if voices:
            for v in voices:
                self.saas_voice_combo.addItem(f"{v['name']} (id={v['id']})")
            self.saas_voice_status_label.setText(f"✅ {len(voices)} giọng")
        else:
            self.saas_voice_combo.addItem("(Không có giọng nào)")
            self.saas_voice_status_label.setText("⚠ Không có giọng")

    @pyqtSlot()
    def activate_saas_voice(self):
        """Kích hoạt giọng từ Voice Library → lấy prompt_id cho phiên này."""
        from tts_module import SaasGatewayTtsThread
        idx = self.saas_voice_combo.currentIndex()
        if not self._saas_voices_data or idx < 0 or idx >= len(self._saas_voices_data):
            self.saas_voice_status_label.setText("⚠ Chọn giọng trước")
            return
        url      = self.saas_url_input.text().strip()
        key      = self.saas_api_key_input.text().strip()
        voice_id = self._saas_voices_data[idx]["id"]
        self.saas_voice_status_label.setText("⏳ Kích hoạt...")
        prompt_id = SaasGatewayTtsThread.activate_voice(url, key, voice_id)
        if prompt_id:
            self._saas_activated_prompt_id = prompt_id
            self._saas_session_ref_audio   = ""
            self.saas_voice_status_label.setText(f"✅ Đã kích hoạt: {prompt_id[:12]}…")
            logging.info(f"[SaasGateway] Activated voice id={voice_id} → prompt_id={prompt_id}")
        else:
            self.saas_voice_status_label.setText("❌ Kích hoạt thất bại")

    @pyqtSlot()
    def delete_saas_voice(self):
        """Xóa giọng khỏi Voice Library (có xác nhận)."""
        from tts_module import SaasGatewayTtsThread
        idx = self.saas_voice_combo.currentIndex()
        if not self._saas_voices_data or idx < 0 or idx >= len(self._saas_voices_data):
            self.saas_voice_status_label.setText("⚠ Chọn giọng trước")
            return
        voice = self._saas_voices_data[idx]
        reply = QMessageBox.question(
            self, "Xác nhận xóa",
            f"Xóa giọng '{voice['name']}' (id={voice['id']}) khỏi thư viện?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        url = self.saas_url_input.text().strip()
        key = self.saas_api_key_input.text().strip()
        ok  = SaasGatewayTtsThread.delete_voice_from_library(url, key, voice["id"])
        if ok:
            self.saas_voice_status_label.setText("✅ Đã xóa")
            self.refresh_saas_voices()
        else:
            self.saas_voice_status_label.setText("❌ Xóa thất bại")

    @pyqtSlot()
    def _on_saas_upload_browse(self):
        """Chọn file audio tham chiếu để upload."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file audio", "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg);;All Files (*)"
        )
        if path:
            self.saas_upload_path_input.setText(path)
            if not self.saas_upload_name_input.text().strip():
                self.saas_upload_name_input.setText(
                    os.path.splitext(os.path.basename(path))[0]
                )

    @pyqtSlot()
    def upload_saas_voice_library(self):
        """Lưu giọng mới vào Voice Library."""
        from tts_module import SaasGatewayTtsThread
        path     = self.saas_upload_path_input.text().strip()
        name     = self.saas_upload_name_input.text().strip()
        ref_text = self.saas_upload_ref_text_input.text().strip()
        if not path or not os.path.exists(path):
            self.saas_voice_status_label.setText("⚠ Chọn file audio hợp lệ")
            return
        if not name:
            self.saas_voice_status_label.setText("⚠ Nhập tên giọng")
            return
        url = self.saas_url_input.text().strip()
        key = self.saas_api_key_input.text().strip()
        self.saas_voice_status_label.setText("⏳ Đang lưu...")
        voice_id = SaasGatewayTtsThread.save_voice_to_library(url, key, path, name, ref_text=ref_text)
        if voice_id is not None:
            self.saas_voice_status_label.setText(f"✅ Đã lưu (id={voice_id})")
            self.refresh_saas_voices()
        else:
            self.saas_voice_status_label.setText("❌ Lưu thất bại")

    @pyqtSlot()
    def upload_saas_voice_session(self):
        """Dùng file audio đã chọn làm ref cho phiên pipeline này (không upload Library)."""
        path = self.saas_upload_path_input.text().strip()
        if not path or not os.path.exists(path):
            self.saas_voice_status_label.setText("⚠ Chọn file audio hợp lệ")
            return
        self._saas_session_ref_audio   = path
        self._saas_activated_prompt_id = None
        self.saas_voice_status_label.setText(f"✅ Sẽ dùng: {os.path.basename(path)}")
        logging.info(f"[SaasGateway] Session ref audio = {path}")
