import os
import sys
import queue
import multiprocessing as mp
import io
import logging

# ── Pre-initialize PyTorch/CUDA trong main thread ─────────────────────────────
# PHẢI chạy TRƯỚC khi sounddevice (PortAudio) hoặc PyQt5 load DLL của chúng.
# Nếu không, CUDA DLL (c10.dll) sẽ fail khi thread worker cố import torch
# vì DLL namespace đã bị chiếm bởi PortAudio/Qt trên Windows + CUDA 13.x.
try:
    import torch as _torch
    _torch.cuda.is_available()  # Buộc CUDA context khởi tạo ngay
    logging.getLogger(__name__).debug(
        f"[Startup] PyTorch {_torch.__version__} pre-init OK, "
        f"CUDA={_torch.cuda.is_available()}"
    )
except Exception:
    pass  # Không có torch hoặc CUDA — sẽ fallback về CPU sau
# ──────────────────────────────────────────────────────────────────────────────

import numpy as np
import sounddevice as sd
import webbrowser
from gtts import gTTS
from pydub import AudioSegment
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QFileDialog
from PyQt5.QtCore import QThread, pyqtSlot, pyqtSignal

from utils.i18n import tr, I18nManager
from utils.logger import setup_logger
from audio_capture import get_audio_devices, AudioCaptureThread

# ── Mixins ──────────────────────────────────────────────────────────────────
from mixins.ui_builder      import UiBuilderMixin
from mixins.i18n_mixin      import I18nMixin
from mixins.pipeline_mixin  import PipelineMixin
from mixins.tts_mixin       import TtsMixin
from mixins.llm_profile_mixin import LlmProfileMixin
from mixins.settings_mixin  import SettingsMixin
from mixins.remote_mixin    import RemoteMixin


# =====================================================================================
# Test Speaker Thread
# =====================================================================================
class TestSpeakerThread(QThread):
    """A simple thread to play a test sound without blocking the GUI."""
    error = pyqtSignal(str)

    def __init__(self, device_id, text="Testing", lang="en", parent=None):
        super().__init__(parent)
        self.device_id = device_id
        self.text      = text
        self.lang      = lang

    def run(self):
        try:
            logging.info(f"Generating test sound for device ID: {self.device_id}")
            mp3_fp = io.BytesIO()
            tts    = gTTS(self.text, lang=self.lang)
            tts.write_to_fp(mp3_fp)
            mp3_fp.seek(0)
            audio      = AudioSegment.from_file(mp3_fp, format="mp3")
            audio      = audio.set_channels(1).set_frame_rate(24000)
            audio_data = np.array(audio.get_array_of_samples(), dtype=np.float32) / (2**15)
            sd.play(audio_data, samplerate=24000, device=self.device_id, blocking=True)
            logging.info("Test sound played successfully.")
        except Exception as e:
            logging.error(f"Failed to play test sound: {e}")
            self.error.emit(f"Failed to play test sound: {e}")


# =====================================================================================
# Main Application Window — Orchestrator
# Kế thừa tất cả Mixin theo thứ tự MRO an toàn
# =====================================================================================
class RealTimeTranslatorApp(
    UiBuilderMixin,
    I18nMixin,
    PipelineMixin,
    TtsMixin,
    LlmProfileMixin,
    SettingsMixin,
    RemoteMixin,
    QMainWindow,
):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎙 Real-Time Voice Translator — VivuCloud Lab")
        self.setGeometry(100, 100, 980, 760)
        self.setMinimumSize(860, 620)

        self.qt_log_handler = setup_logger()
        self.is_running  = False
        self.is_paused   = False
        self.audio_thread    = None
        self.monitor_thread  = None
        self.stt_thread      = None
        self.translate_thread = None
        self.tts_thread      = None
        self.test_thread     = None

        self.audio_queue_stt     = queue.Queue()
        self.audio_queue_monitor = queue.Queue()
        self.stt_queue           = queue.Queue()
        self.translate_queue     = queue.Queue()

        self.init_ui()
        self.config_file = "config.json"
        self.populate_devices()
        self.populate_models()
        self.populate_languages()
        self.load_settings()

    # ── UI init ─────────────────────────────────────────────────────────

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(10, 10, 10, 10)

        self._apply_dark_theme()
        self._init_all_widgets()
        self._build_header(main_layout)
        self._build_tabs(main_layout)
        self._build_text_display(main_layout)
        self._build_status_bar(main_layout)

    # ── Populate combos ──────────────────────────────────────────────────

    def populate_devices(self):
        try:
            input_devices, output_devices = get_audio_devices()
            for device in input_devices:
                self.input_device_combo.addItem(device['name'], device['id'])
            for device in output_devices:
                self.output_device_combo.addItem(device['name'], device['id'])
        except Exception as e:
            logging.error(f"Could not populate audio devices: {e}")

    def populate_models(self):
        for model in ["tiny", "base", "small", "medium", "large", "distil-large-v3"]:
            self.model_combo.addItem(model)
        self.model_combo.setCurrentText("base")

        for model in ["pnnbao-ump/VieNeu-TTS-0.3B", "pnnbao-ump/VieNeu-TTS"]:
            self.vntts_model_combo.addItem(model)
        self.vntts_model_combo.setCurrentText("pnnbao-ump/VieNeu-TTS-0.3B")

    def populate_languages(self):
        languages = {
            "en": "English", "vi": "Vietnamese", "zh": "Chinese (中文)",
            "es": "Spanish", "fr": "French", "de": "German",
            "ja": "Japanese", "ko": "Korean",
        }
        for code, name in languages.items():
            self.source_lang_combo.addItem(name, code)
            self.target_lang_combo.addItem(name, code)
        self.source_lang_combo.setCurrentText("English")
        self.target_lang_combo.setCurrentText("Vietnamese")

    # ── Misc slots ───────────────────────────────────────────────────────

    def open_contact_link(self):
        webbrowser.open("https://www.facebook.com/VivuCloud")

    @pyqtSlot()
    def clear_text_boxes(self):
        self.stt_text_edit.clear()
        self.translation_text_edit.clear()
        self.log_text_edit.clear()
        logging.info("Text boxes cleared.")

    @pyqtSlot()
    def browse_ref_audio(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Chọn File Audio Mẫu", "",
            "Audio Files (*.wav *.mp3 *.ogg);;All Files (*)",
        )
        if file_name:
            self.ref_audio_input.setText(file_name)

    @pyqtSlot()
    def test_output_device(self):
        output_device_id = self.output_device_combo.currentData()
        if output_device_id is None:
            logging.error("No output device selected to test.")
            return
        self.test_thread = TestSpeakerThread(output_device_id)
        self.test_thread.error.connect(self.on_thread_error)
        self.test_thread.start()

    # ── Save Audio Output handlers ───────────────────────────────────────

    @pyqtSlot()
    def _on_save_audio_browse(self):
        if self.save_audio_single_radio.isChecked():
            path, _ = QFileDialog.getSaveFileName(
                self, "Luu am thanh ra file", "output.wav", "WAV Files (*.wav)")
        else:
            path = QFileDialog.getExistingDirectory(self, "Chon thu muc luu am thanh")
        if path:
            self.save_audio_path_input.setText(path)

    def _on_save_audio_toggled(self, checked: bool):
        self.save_audio_single_radio.setEnabled(checked)
        self.save_audio_multi_radio.setEnabled(checked)
        self.save_audio_path_input.setEnabled(checked)
        self.save_audio_browse_btn.setEnabled(checked)

    @pyqtSlot(bool)
    def _on_save_input_toggled(self, checked: bool):
        self.save_input_single_radio.setEnabled(checked)
        self.save_input_rolling_radio.setEnabled(checked)
        self.save_input_roll_spinbox.setEnabled(
            checked and self.save_input_rolling_radio.isChecked()
        )
        self.save_input_path_input.setEnabled(checked)
        self.save_input_browse_btn.setEnabled(checked)

    @pyqtSlot()
    def _on_save_input_browse(self):
        path = QFileDialog.getExistingDirectory(self, "Chon thu muc luu audio dau vao")
        if path:
            self.save_input_path_input.setText(path)

    def _update_save_path_placeholder(self, single_checked: bool):
        if single_checked:
            self.save_audio_path_input.setPlaceholderText(
                "Duong dan file WAV (vi du: C:/output.wav)")
        else:
            self.save_audio_path_input.setPlaceholderText(
                "Duong dan thu muc (vi du: C:/recordings/)")
        self.save_audio_path_input.clear()

    # ── App lifecycle ────────────────────────────────────────────────────

    def closeEvent(self, event):
        self.save_settings()
        if self.is_running:
            self.stop_translation()
        event.accept()


# =====================================================================================
if __name__ == "__main__":
    mp.freeze_support()
    app     = QApplication(sys.argv)
    main_win = RealTimeTranslatorApp()
    main_win.show()
    sys.exit(app.exec_())
