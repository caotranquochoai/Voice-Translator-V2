# mixins/remote_mixin.py
# Remote server + Voice Cloning Remote handlers
import logging
from PyQt5.QtCore import pyqtSlot
from PyQt5.QtWidgets import QApplication, QFileDialog

class RemoteMixin:
    """Mixin xử lý Remote GPU Server và Voice Cloning Remote."""

    @pyqtSlot()
    def browse_remote_voice(self):
        """Chon file WAV mau cho Remote Voice Cloning."""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Chon File Audio Mau", "",
            "Audio Files (*.wav *.mp3 *.ogg);;All Files (*)",
        )
        if file_name:
            self.remote_voice_input.setText(file_name)

    @pyqtSlot()
    def upload_remote_voice(self):
        """Upload WAV mau len Remote Server."""
        from tts_module import RemoteVieneuThread
        if not hasattr(self, 'tts_thread') or not isinstance(self.tts_thread, RemoteVieneuThread):
            self.remote_voice_status_label.setText(" Hay bat Remote TTS truoc")
            return
        wav_path = self.remote_voice_input.text().strip()
        ref_text = self.remote_voice_ref_text.text().strip()
        if not wav_path:
            self.remote_voice_status_label.setText(" Chua chon file WAV")
            return
        self.remote_voice_status_label.setText(" Dang upload...")
        QApplication.processEvents()
        result = self.tts_thread.upload_reference_voice(wav_path, ref_text)
        if "error" in result:
            self.remote_voice_status_label.setText(f" {result['error'][:60]}")
        else:
            self.remote_voice_status_label.setText(f" Da set: {result.get('voice_file', 'OK')}")

    @pyqtSlot()
    def clear_remote_voice(self):
        """Xoa giong custom, dung lai giong mac dinh."""
        from tts_module import RemoteVieneuThread
        if not hasattr(self, 'tts_thread') or not isinstance(self.tts_thread, RemoteVieneuThread):
            self.remote_voice_status_label.setText(" Hay bat Remote TTS truoc")
            return
        self.remote_voice_status_label.setText(" Dang xoa...")
        QApplication.processEvents()
        result = self.tts_thread.clear_reference_voice()
        if "error" in result:
            self.remote_voice_status_label.setText(f" {result['error'][:60]}")
        else:
            self.remote_voice_status_label.setText(" Da xoa - dung giong mac dinh")

    @pyqtSlot()
    def test_remote_connection(self):
        """Kiem tra ket noi toi Remote GPU Server."""
        import requests
        url = self.remote_url_input.text().strip().rstrip("/")
        if not url:
            self.remote_status_label.setText(" URL trong!")
            return
        self.remote_status_label.setText(" Dang kiem tra...")
        QApplication.processEvents()
        try:
            resp = requests.get(f"{url}/health", timeout=5)
            if resp.status_code == 200:
                data    = resp.json()
                stt_ok  = "STT" if data.get("stt_loaded") else "(STT chua load)"
                tts_ok  = "TTS" if data.get("tts_loaded") else "(TTS chua load)"
                self.remote_status_label.setText(f" OK — {stt_ok} | {tts_ok}")
            else:
                self.remote_status_label.setText(f" HTTP {resp.status_code}")
        except Exception as e:
            self.remote_status_label.setText(f" Loi: {e}")
