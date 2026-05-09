# mixins/ui_builder.py
# UI construction: dark theme, widget factory, header, 5 tabs, text display, status bar
import webbrowser
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPushButton, QComboBox, QTextEdit, QLabel,
    QGroupBox, QCheckBox, QDoubleSpinBox, QLineEdit,
    QTabWidget, QFrame, QScrollArea,
    QRadioButton, QButtonGroup, QSpinBox, QFileDialog,
)
from PyQt5.QtCore import pyqtSlot, Qt

from utils.i18n import tr, I18nManager


class UiBuilderMixin:
    """Mixin xây dựng toàn bộ giao diện: theme, widget factory, header, 5 tabs."""

    # ------------------------------------------------------------------ #
    #  Dark Theme                                                          #
    # ------------------------------------------------------------------ #
    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #f0f0f0;
                color: #333333;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #a3d9a3;
                border-radius: 6px;
                margin-top: 10px;
                padding: 8px 6px 6px 6px;
                font-weight: bold;
                color: #28a745;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QTabWidget::pane {
                border: 1px solid #a3d9a3;
                border-radius: 0 6px 6px 6px;
                background: #ffffff;
            }
            QTabBar::tab {
                background: #e0e0e0;
                color: #555555;
                padding: 8px 20px;
                border: 1px solid #a3d9a3;
                border-bottom: none;
                border-radius: 4px 4px 0 0;
                min-width: 100px;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                color: #28a745;
                font-weight: bold;
            }
            QTabBar::tab:hover { color: #1e7e34; }
            QPushButton {
                background-color: #e0ffe0;
                color: #28a745;
                border: 1px solid #a3d9a3;
                border-radius: 5px;
                padding: 6px 14px;
            }
            QPushButton:hover { background-color: #d4edda; color: #1e7e34; }
            QPushButton:disabled { background-color: #f8f8f8; color: #aaaaaa; }
            QPushButton#startBtn {
                background-color: #28a745;
                color: #ffffff;
                border: 1px solid #218838;
                font-weight: bold;
                font-size: 14px;
                padding: 10px 22px;
                border-radius: 6px;
            }
            QPushButton#startBtn:hover { background-color: #218838; }
            QPushButton#startBtn:disabled { background-color: #99e699; color: #ffffff; }
            QPushButton#stopBtn {
                background-color: #dc3545;
                color: #ffffff;
                border: 1px solid #c82333;
                font-weight: bold;
                font-size: 14px;
                padding: 10px 22px;
                border-radius: 6px;
            }
            QPushButton#stopBtn:hover { background-color: #c82333; }
            QPushButton#stopBtn:disabled { background-color: #f5b7bc; color: #ffffff; }
            QPushButton#pauseBtn {
                background-color: #ffc107;
                color: #333333;
                border: 1px solid #e0a800;
                font-weight: bold;
                font-size: 14px;
                padding: 10px 22px;
                border-radius: 6px;
            }
            QPushButton#pauseBtn:hover { background-color: #e0a800; }
            QPushButton#pauseBtn:disabled { background-color: #ffeeba; color: #aaaaaa; }
            QComboBox {
                background-color: #ffffff;
                border: 1px solid #a3d9a3;
                border-radius: 4px;
                padding: 4px 8px;
                color: #333333;
                selection-background-color: #d4edda;
            }
            QComboBox::drop-down { border: none; width: 20px; }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                selection-background-color: #d4edda;
                color: #333333;
                border: 1px solid #a3d9a3;
            }
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #a3d9a3;
                border-radius: 4px;
                padding: 5px 8px;
                color: #333333;
            }
            QLineEdit:focus { border-color: #28a745; }
            QDoubleSpinBox {
                background-color: #ffffff;
                border: 1px solid #a3d9a3;
                border-radius: 4px;
                padding: 4px;
                color: #333333;
            }
            QCheckBox { color: #333333; spacing: 6px; }
            QCheckBox::indicator {
                width: 15px; height: 15px;
                border: 1px solid #a3d9a3;
                border-radius: 3px;
                background: #ffffff;
            }
            QCheckBox::indicator:checked {
                background: #28a745;
                border-color: #218838;
            }
            QTextEdit {
                background-color: #ffffff;
                border: 1px solid #a3d9a3;
                border-radius: 6px;
                color: #333333;
                font-size: 13px;
            }
            QLabel { color: #555555; }
            QScrollArea { border: none; background: transparent; }
            QScrollArea > QWidget > QWidget { background: transparent; }
        """)

    # ------------------------------------------------------------------ #
    #  Widget Factory                                                       #
    # ------------------------------------------------------------------ #
    def _init_all_widgets(self):
        """Tạo tất cả widgets (giữ nguyên tên biến để save/load settings hoạt động)."""
        # --- Audio ---
        self.input_device_combo  = QComboBox()
        self.output_device_combo = QComboBox()
        self.test_speaker_button = QPushButton("🔊 Test")
        self.test_speaker_button.clicked.connect(self.test_output_device)

        # --- STT ---
        self.stt_engine_combo = QComboBox()
        self.stt_engine_combo.addItems([
            tr("stt.faster_whisper"),
            tr("stt.hf_whisper"),
            tr("stt.groq"),
            tr("stt.qwen3"),
        ])
        self.stt_cpu_checkbox = QCheckBox(tr("chk.stt_cpu"))
        self.groq_key_input   = QLineEdit()
        self.groq_key_input.setPlaceholderText(tr("ph.groq_key"))
        self.groq_key_input.setEchoMode(QLineEdit.Password)
        self.qwen3_model_path_input = QLineEdit()
        self.qwen3_model_path_input.setText("./Qwen3-ASR-1.7B")
        self.qwen3_model_path_input.setPlaceholderText(tr("ph.qwen3_path"))
        self.qwen3_model_path_input.setVisible(False)
        self.stt_engine_combo.currentIndexChanged.connect(self._on_stt_engine_changed)
        self.model_combo = QComboBox()

        # --- Language ---
        self.source_lang_combo = QComboBox()
        self.target_lang_combo = QComboBox()

        # --- TTS ---
        self.vntts_model_combo = QComboBox()
        self.use_gtts_for_vi_checkbox = QCheckBox(tr("chk.gtts"))
        self.tts_speed_spinbox = QDoubleSpinBox()
        self.tts_speed_spinbox.setRange(0.5, 2.0)
        self.tts_speed_spinbox.setSingleStep(0.1)
        self.tts_speed_spinbox.setValue(1.0)
        self.use_gtts_for_vi_checkbox.toggled.connect(self._on_gtts_toggled)
        self.parallel_tts_checkbox = QCheckBox(tr("chk.parallel_tts"))
        self.tts_workers_spinbox = QDoubleSpinBox()
        self.tts_workers_spinbox.setDecimals(0)
        self.tts_workers_spinbox.setRange(1, 4)
        self.tts_workers_spinbox.setSingleStep(1)
        self.tts_workers_spinbox.setValue(2)

        # --- Voice Cloning Local ---
        self.clone_voice_checkbox = QCheckBox(tr("chk.clone_voice"))
        self.ref_audio_input = QLineEdit()
        self.ref_audio_input.setPlaceholderText(tr("ph.ref_audio"))
        self.ref_audio_btn = QPushButton(tr("btn.browse_file"))
        self.ref_audio_btn.clicked.connect(self.browse_ref_audio)
        self.ref_audio_layout = QHBoxLayout()
        self.ref_audio_layout.setContentsMargins(0, 0, 0, 0)
        self.ref_audio_layout.addWidget(self.ref_audio_input)
        self.ref_audio_layout.addWidget(self.ref_audio_btn)
        self.ref_text_input = QLineEdit()
        self.ref_text_input.setPlaceholderText(tr("ph.ref_text"))

        # --- HF Token ---
        self.hf_token_input = QLineEdit()
        self.hf_token_input.setPlaceholderText(tr("ph.hf_token"))

        # --- LLM Translation ---
        self.translate_engine_combo = QComboBox()
        self.translate_engine_combo.addItems([tr("tts.google"), tr("tts.llm")])
        self.translate_engine_combo.currentIndexChanged.connect(self.on_translate_engine_changed)

        # ── LLM Profiles state ──
        self._llm_profiles:       dict = {}
        self._llm_active_profile: str  = ""
        self._llm_profile_dirty:  bool = False

        self._llm_default_profiles = {
            "OpenAI": {
                "base_url": "https://api.openai.com/v1",
                "api_key": "", "model": "gpt-4o-mini",
                "context_size": 5, "timeout": 8, "system_prompt": "",
            },
            "Groq": {
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": "", "model": "llama-3.3-70b-versatile",
                "context_size": 5, "timeout": 5, "system_prompt": "",
            },
            "Gemini": {
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "api_key": "", "model": "gemini-2.0-flash",
                "context_size": 5, "timeout": 10, "system_prompt": "",
            },
            "Ollama (Local)": {
                "base_url": "http://localhost:11434/v1",
                "api_key": "", "model": "qwen2.5:7b",
                "context_size": 8, "timeout": 30, "system_prompt": "",
            },
        }

        # ── Profile bar widgets ──
        self.llm_profile_combo = QComboBox()
        self.llm_profile_combo.setMinimumWidth(180)
        self.llm_profile_combo.setToolTip("Chọn profile LLM đã lưu")
        self.llm_profile_combo.currentIndexChanged.connect(self._on_profile_selected)

        self.llm_profile_save_btn = QPushButton(tr("btn.save"))
        self.llm_profile_save_btn.setFixedWidth(70)
        self.llm_profile_save_btn.setToolTip(tr("tip.llm_profile_save"))
        self.llm_profile_save_btn.clicked.connect(self._save_current_as_profile)

        self.llm_profile_new_btn = QPushButton(tr("btn.add"))
        self.llm_profile_new_btn.setFixedWidth(70)
        self.llm_profile_new_btn.setToolTip(tr("tip.llm_profile_new"))
        self.llm_profile_new_btn.clicked.connect(self._new_profile)

        self.llm_profile_delete_btn = QPushButton(tr("btn.delete"))
        self.llm_profile_delete_btn.setFixedWidth(70)
        self.llm_profile_delete_btn.setToolTip(tr("tip.llm_profile_delete"))
        self.llm_profile_delete_btn.clicked.connect(self._delete_current_profile)

        # ── LLM config fields ──
        self.llm_base_url_input = QLineEdit()
        self.llm_base_url_input.setPlaceholderText(tr("ph.llm_base_url"))
        self.llm_base_url_input.textChanged.connect(self._mark_profile_dirty)

        self.llm_api_key_input = QLineEdit()
        self.llm_api_key_input.setPlaceholderText(tr("ph.llm_api_key"))
        self.llm_api_key_input.setEchoMode(QLineEdit.Password)
        self.llm_api_key_input.textChanged.connect(self._mark_profile_dirty)

        self.llm_model_input = QLineEdit()
        self.llm_model_input.setPlaceholderText(tr("ph.llm_model"))
        self.llm_model_input.setText("gpt-4o-mini")
        self.llm_model_input.textChanged.connect(self._mark_profile_dirty)

        self.llm_context_spinbox = QDoubleSpinBox()
        self.llm_context_spinbox.setDecimals(0)
        self.llm_context_spinbox.setRange(1, 20)
        self.llm_context_spinbox.setSingleStep(1)
        self.llm_context_spinbox.setValue(5)
        self.llm_context_spinbox.setToolTip("Số cặp câu gốc/dịch giữ lại làm ngữ cảnh")
        self.llm_context_spinbox.valueChanged.connect(self._mark_profile_dirty)

        self.llm_timeout_spinbox = QDoubleSpinBox()
        self.llm_timeout_spinbox.setDecimals(0)
        self.llm_timeout_spinbox.setRange(3, 60)
        self.llm_timeout_spinbox.setSingleStep(1)
        self.llm_timeout_spinbox.setValue(8)
        self.llm_timeout_spinbox.setToolTip("Giây chờ tối đa trước khi fallback về Google")
        self.llm_timeout_spinbox.valueChanged.connect(self._mark_profile_dirty)

        self.llm_system_prompt_input = QTextEdit()
        self.llm_system_prompt_input.setPlaceholderText(tr("ph.llm_system_prompt"))
        self.llm_system_prompt_input.setMaximumHeight(70)
        self.llm_system_prompt_input.textChanged.connect(self._mark_profile_dirty)

        self.llm_reset_ctx_button = QPushButton(tr("btn.reset_ctx"))
        self.llm_reset_ctx_button.setToolTip(tr("tip.reset_ctx"))
        self.llm_reset_ctx_button.clicked.connect(self.reset_translate_context)

        # --- Audio Filters ---
        self.noise_reduce_checkbox = QCheckBox(tr("chk.noise_reduce"))
        self.noise_reduce_checkbox.setChecked(True)
        self.monitor_audio_checkbox = QCheckBox(tr("chk.monitor_audio"))
        self.monitor_audio_checkbox.setChecked(True)
        self.silence_duration_spinbox = QDoubleSpinBox()
        self.silence_duration_spinbox.setRange(0.5, 5.0)
        self.silence_duration_spinbox.setSingleStep(0.1)
        self.silence_duration_spinbox.setValue(0.5)
        self.energy_threshold_spinbox = QDoubleSpinBox()
        self.energy_threshold_spinbox.setRange(50, 1000)
        self.energy_threshold_spinbox.setSingleStep(10)
        self.energy_threshold_spinbox.setValue(300)
        self.max_length_spinbox = QDoubleSpinBox()
        self.max_length_spinbox.setRange(2.0, 60.0)
        self.max_length_spinbox.setSingleStep(1.0)
        self.max_length_spinbox.setValue(20.0)

        # --- Silero VAD ---
        self.use_silero_vad_checkbox = QCheckBox(tr("chk.silero_vad"))
        self.use_silero_vad_checkbox.setChecked(True)
        self.use_silero_vad_checkbox.toggled.connect(self.on_silero_vad_toggled)

        self.vad_threshold_spinbox = QDoubleSpinBox()
        self.vad_threshold_spinbox.setRange(0.1, 0.9)
        self.vad_threshold_spinbox.setSingleStep(0.05)
        self.vad_threshold_spinbox.setValue(0.5)
        self.vad_threshold_spinbox.setDecimals(2)
        self.vad_threshold_spinbox.setToolTip(tr("tip.vad_threshold"))

        self.vad_device_combo = QComboBox()
        self.vad_device_combo.addItems([tr("vad.cpu"), tr("vad.gpu")])
        self.vad_device_combo.setToolTip(tr("tip.vad_device"))

        self.min_silence_spinbox = QDoubleSpinBox()
        self.min_silence_spinbox.setDecimals(0)
        self.min_silence_spinbox.setRange(100, 2000)
        self.min_silence_spinbox.setSingleStep(50)
        self.min_silence_spinbox.setValue(300)
        self.min_silence_spinbox.setToolTip("Thời gian im lặng tối thiểu (ms) trước khi cắt")

        self.min_segment_words_spinbox = QDoubleSpinBox()
        self.min_segment_words_spinbox.setDecimals(0)
        self.min_segment_words_spinbox.setRange(1, 30)
        self.min_segment_words_spinbox.setSingleStep(1)
        self.min_segment_words_spinbox.setValue(5)
        self.min_segment_words_spinbox.setToolTip(
            "Tích lũy đủ N từ mới gửi sang dịch (mặc định 5 — lọc các câu lẻ quá ngắn)")

        self.fragment_timeout_spinbox = QDoubleSpinBox()
        self.fragment_timeout_spinbox.setDecimals(1)
        self.fragment_timeout_spinbox.setRange(0.5, 10.0)
        self.fragment_timeout_spinbox.setSingleStep(0.5)
        self.fragment_timeout_spinbox.setValue(3.0)
        self.fragment_timeout_spinbox.setToolTip(
            "Giây chờ tối đa trước khi flush mảnh ngắn dù chưa đủ từ")

        # --- Remote Server ---
        self.remote_url_input = QLineEdit()
        self.remote_url_input.setPlaceholderText(tr("ph.remote_url"))
        self.remote_api_key_input = QLineEdit()
        self.remote_api_key_input.setPlaceholderText(tr("ph.remote_api_key"))
        self.remote_api_key_input.setEchoMode(QLineEdit.Password)
        self.remote_stt_checkbox   = QCheckBox(tr("chk.remote_stt"))
        self.remote_tts_checkbox   = QCheckBox(tr("chk.remote_tts"))
        self.test_remote_button    = QPushButton(tr("btn.test_conn"))
        self.test_remote_button.clicked.connect(self.test_remote_connection)
        self.remote_status_label   = QLabel("")

        # --- VieNeu Turbo v2 ---
        from tts_module import VieneuTurboThread, GeminiLiveTtsThread
        self.vieneu_turbo_checkbox = QCheckBox(tr("chk.turbo"))
        self.vieneu_turbo_voice_combo = QComboBox()
        self.vieneu_turbo_voice_combo.addItems(VieneuTurboThread.PRESET_VOICES)
        self.vieneu_turbo_device_combo = QComboBox()
        self.vieneu_turbo_device_combo.addItems([tr("turbo.cpu"), tr("turbo.gpu")])
        self.vieneu_turbo_device_combo.setToolTip(tr("tip.turbo_device"))
        self.turbo_clone_path_input = QLineEdit()
        self.turbo_clone_path_input.setPlaceholderText(tr("ph.turbo_clone"))
        self.turbo_clone_path_input.setReadOnly(True)
        self.turbo_clone_browse_btn = QPushButton(tr("btn.browse"))
        self.turbo_clone_browse_btn.clicked.connect(self._on_turbo_clone_browse)
        self.turbo_clone_clear_btn = QPushButton("✖")
        self.turbo_clone_clear_btn.setFixedWidth(28)
        self.turbo_clone_clear_btn.setToolTip(tr("tip.turbo_clone_clear"))
        self.turbo_clone_clear_btn.clicked.connect(self._on_turbo_clone_clear)
        self.vieneu_turbo_checkbox.toggled.connect(self._on_turbo_toggled)

        # --- Gemini Live TTS ---
        self.gemini_tts_checkbox = QCheckBox(tr("chk.gemini"))
        self.gemini_api_key_input = QLineEdit()
        self.gemini_api_key_input.setPlaceholderText(tr("ph.gemini_api_key"))
        self.gemini_api_key_input.setEchoMode(QLineEdit.Password)
        self.gemini_voice_combo = QComboBox()
        self.gemini_voice_combo.addItems(GeminiLiveTtsThread.AVAILABLE_VOICES)
        self.gemini_voice_combo.setCurrentText("Zephyr")
        self.gemini_workers_spinbox = QSpinBox()
        self.gemini_workers_spinbox.setRange(1, 8)
        self.gemini_workers_spinbox.setValue(3)
        self.gemini_workers_spinbox.setToolTip("Số Gemini sessions song song (mặc định 3)")

        # --- OpenAI-compatible TTS ---
        self.openai_tts_checkbox = QCheckBox(tr("chk.openai_tts"))
        self.openai_tts_base_url_input = QLineEdit()
        self.openai_tts_base_url_input.setText("https://api.openai.com/v1")
        self.openai_tts_base_url_input.setPlaceholderText(tr("ph.openai_tts_base_url"))
        self.openai_tts_api_key_input = QLineEdit()
        self.openai_tts_api_key_input.setPlaceholderText(tr("ph.openai_tts_api_key"))
        self.openai_tts_api_key_input.setEchoMode(QLineEdit.Password)
        self.openai_tts_model_input = QLineEdit()
        self.openai_tts_model_input.setText("tts-1")
        self.openai_tts_model_input.setPlaceholderText(tr("ph.openai_tts_model"))
        self.openai_tts_voice_input = QLineEdit()
        self.openai_tts_voice_input.setText("alloy")
        self.openai_tts_voice_input.setPlaceholderText(tr("ph.openai_tts_voice"))
        self.openai_tts_format_combo = QComboBox()
        self.openai_tts_format_combo.addItems(["wav", "flac", "pcm", "mp3", "opus", "aac"])
        self.openai_tts_timeout_spinbox = QSpinBox()
        self.openai_tts_timeout_spinbox.setRange(5, 300)
        self.openai_tts_timeout_spinbox.setValue(60)
        self.openai_tts_test_btn = QPushButton(tr("btn.test_conn"))
        self.openai_tts_test_btn.setFixedWidth(100)
        self.openai_tts_test_btn.clicked.connect(self.test_openai_tts_connection)
        self.openai_tts_status_label = QLabel("")
        self.openai_tts_status_label.setStyleSheet("color: #555575; font-size: 11px;")
        self.openai_tts_checkbox.toggled.connect(self._on_openai_tts_toggled)

        # --- OmniVoice TTS ---
        self.omnivoice_checkbox = QCheckBox(tr("chk.omnivoice"))
        self.omnivoice_url_input = QLineEdit()
        self.omnivoice_url_input.setText("http://localhost:8000")
        self.omnivoice_url_input.setPlaceholderText(tr("ph.omni_url"))
        self.omnivoice_lang_input = QLineEdit()
        self.omnivoice_lang_input.setText("vi")
        self.omnivoice_lang_input.setPlaceholderText(tr("ph.omni_lang"))
        self.omnivoice_lang_input.setMaximumWidth(80)
        self.omnivoice_test_btn = QPushButton(tr("btn.test_omni"))
        self.omnivoice_test_btn.setFixedWidth(70)
        self.omnivoice_test_btn.clicked.connect(self.test_omnivoice_connection)
        self.omnivoice_status_label = QLabel("")
        self.omnivoice_status_label.setStyleSheet("color: #555575; font-size: 11px;")
        self.omnivoice_api_key_input = QLineEdit()
        self.omnivoice_api_key_input.setPlaceholderText(tr("ph.omni_api_key"))
        self.omnivoice_api_key_input.setEchoMode(QLineEdit.Password)
        self.omnivoice_checkbox.toggled.connect(self._on_omnivoice_toggled)
        self.gemini_tts_checkbox.toggled.connect(self._on_gemini_tts_toggled)
        self.vieneu_turbo_checkbox.toggled.connect(self._on_turbo_toggled)
        self.remote_tts_checkbox.toggled.connect(self._on_remote_tts_toggled)

        # --- OmniVoice SaaS Gateway TTS (v1.8) ---
        self._saas_activated_prompt_id: str = None
        self._saas_voices_data: list        = []
        self._saas_session_ref_audio: str   = ""

        self.saas_checkbox = QCheckBox(tr("chk.saas"))
        self.saas_url_input = QLineEdit()
        self.saas_url_input.setPlaceholderText(tr("ph.saas_url"))
        self.saas_api_key_input = QLineEdit()
        self.saas_api_key_input.setPlaceholderText(tr("ph.saas_api_key"))
        self.saas_api_key_input.setEchoMode(QLineEdit.Password)
        self.saas_lang_input = QLineEdit()
        self.saas_lang_input.setText("vi")
        self.saas_lang_input.setPlaceholderText(tr("ph.saas_lang"))
        self.saas_lang_input.setMaximumWidth(60)
        self.saas_num_step_spinbox = QSpinBox()
        self.saas_num_step_spinbox.setRange(8, 50)
        self.saas_num_step_spinbox.setValue(12)
        self.saas_num_step_spinbox.setSingleStep(1)
        self.saas_num_step_spinbox.setToolTip(tr("tip.num_step"))
        self.saas_test_btn = QPushButton(tr("btn.test_saas"))
        self.saas_test_btn.setFixedWidth(70)
        self.saas_test_btn.clicked.connect(self.test_saas_connection)
        self.saas_status_label = QLabel("")
        self.saas_status_label.setStyleSheet("color: #555575; font-size: 11px;")

        self.saas_voice_combo = QComboBox()
        self.saas_voice_combo.addItem("(Chưa tải — bấm Refresh)")
        self.saas_voice_refresh_btn = QPushButton(tr("btn.refresh"))
        self.saas_voice_refresh_btn.setFixedWidth(90)
        self.saas_voice_refresh_btn.clicked.connect(self.refresh_saas_voices)
        self.saas_voice_activate_btn = QPushButton(tr("btn.activate"))
        self.saas_voice_activate_btn.clicked.connect(self.activate_saas_voice)
        self.saas_voice_delete_btn = QPushButton(tr("btn.delete"))
        self.saas_voice_delete_btn.clicked.connect(self.delete_saas_voice)
        self.saas_voice_status_label = QLabel("")
        self.saas_voice_status_label.setStyleSheet("color: #555575; font-size: 11px;")

        self.saas_upload_path_input = QLineEdit()
        self.saas_upload_path_input.setPlaceholderText(tr("ph.saas_upload_path"))
        self.saas_upload_path_input.setReadOnly(True)
        self.saas_upload_browse_btn = QPushButton(tr("btn.browse"))
        self.saas_upload_browse_btn.clicked.connect(self._on_saas_upload_browse)
        self.saas_upload_name_input = QLineEdit()
        self.saas_upload_name_input.setPlaceholderText(tr("ph.saas_upload_name"))
        self.saas_upload_ref_text_input = QLineEdit()
        self.saas_upload_ref_text_input.setPlaceholderText(tr("ph.saas_ref_text"))
        self.saas_upload_lib_btn = QPushButton(tr("btn.save_lib"))
        self.saas_upload_lib_btn.clicked.connect(self.upload_saas_voice_library)
        self.saas_upload_session_btn = QPushButton(tr("btn.use_session"))
        self.saas_upload_session_btn.clicked.connect(self.upload_saas_voice_session)
        self.saas_checkbox.toggled.connect(self._on_saas_toggled)

        # --- Save Audio Output ---
        self.save_audio_checkbox       = QCheckBox(tr("chk.save_output"))
        self.save_audio_single_radio   = QRadioButton(tr("radio.single_file"))
        self.save_audio_multi_radio    = QRadioButton(tr("radio.multi_file"))
        self.save_audio_single_radio.setChecked(True)
        self._save_mode_group = QButtonGroup()
        self._save_mode_group.addButton(self.save_audio_single_radio)
        self._save_mode_group.addButton(self.save_audio_multi_radio)
        self.save_audio_path_input     = QLineEdit()
        self.save_audio_path_input.setPlaceholderText(tr("ph.save_output_path"))
        self.save_audio_browse_btn     = QPushButton(tr("btn.browse"))
        self.save_audio_browse_btn.clicked.connect(self._on_save_audio_browse)
        self.save_audio_checkbox.toggled.connect(self._on_save_audio_toggled)
        self.save_audio_single_radio.toggled.connect(self._update_save_path_placeholder)
        self._on_save_audio_toggled(False)

        # --- Save Input Audio ---
        self.save_input_checkbox        = QCheckBox(tr("chk.save_input"))
        self.save_input_single_radio    = QRadioButton(tr("radio.single_session"))
        self.save_input_rolling_radio   = QRadioButton(tr("radio.rolling"))
        self.save_input_single_radio.setChecked(True)
        self._save_input_mode_group = QButtonGroup()
        self._save_input_mode_group.addButton(self.save_input_single_radio)
        self._save_input_mode_group.addButton(self.save_input_rolling_radio)
        self.save_input_roll_spinbox = QSpinBox()
        self.save_input_roll_spinbox.setRange(1, 60)
        self.save_input_roll_spinbox.setValue(5)
        self.save_input_roll_spinbox.setSuffix(tr("spin.roll_suffix"))
        self.save_input_roll_spinbox.setEnabled(False)
        self.save_input_path_input      = QLineEdit()
        self.save_input_path_input.setPlaceholderText(tr("ph.save_input_path"))
        self.save_input_browse_btn      = QPushButton(tr("btn.browse"))
        self.save_input_browse_btn.clicked.connect(self._on_save_input_browse)
        self.save_input_checkbox.toggled.connect(self._on_save_input_toggled)
        self.save_input_rolling_radio.toggled.connect(
            lambda checked: self.save_input_roll_spinbox.setEnabled(checked)
        )
        self._on_save_input_toggled(False)

        # --- Remote Voice Cloning ---
        self.remote_voice_input = QLineEdit()
        self.remote_voice_input.setPlaceholderText(tr("ph.remote_voice"))
        self.remote_voice_browse_btn = QPushButton(tr("btn.browse"))
        self.remote_voice_browse_btn.clicked.connect(self.browse_remote_voice)
        self.remote_voice_ref_text = QLineEdit()
        self.remote_voice_ref_text.setPlaceholderText(tr("ph.remote_ref_text"))
        self.upload_voice_button = QPushButton(tr("btn.upload_voice"))
        self.upload_voice_button.clicked.connect(self.upload_remote_voice)
        self.clear_voice_button = QPushButton(tr("btn.clear_voice"))
        self.clear_voice_button.clicked.connect(self.clear_remote_voice)
        self.remote_voice_status_label = QLabel("")

    # ------------------------------------------------------------------ #
    #  Header                                                              #
    # ------------------------------------------------------------------ #
    def _build_header(self, layout):
        header = QFrame()
        header.setObjectName("headerFrame")
        header.setStyleSheet("""
            QFrame#headerFrame {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #1e1b4b, stop:0.5 #1a1a2e, stop:1 #0f172a);
                border: 1px solid #4d4d8b;
                border-radius: 8px;
                padding: 4px;
            }
        """)
        h = QHBoxLayout(header)
        h.setContentsMargins(16, 8, 16, 8)
        h.setSpacing(10)

        self._header_title = QLabel(tr("app.title_short"))
        self._header_title.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #a78bfa;"
            " background: transparent; border: none;"
        )
        h.addWidget(self._header_title)
        h.addStretch()

        self.start_button = QPushButton(tr("btn.start"))
        self.start_button.setObjectName("startBtn")
        self.start_button.clicked.connect(self.start_translation)

        self.stop_button = QPushButton(tr("btn.stop"))
        self.stop_button.setObjectName("stopBtn")
        self.stop_button.clicked.connect(self.stop_translation)
        self.stop_button.setEnabled(False)

        self.pause_resume_button = QPushButton(tr("btn.pause"))
        self.pause_resume_button.setObjectName("pauseBtn")
        self.pause_resume_button.clicked.connect(self.toggle_pause_resume)
        self.pause_resume_button.setEnabled(False)

        self.clear_button = QPushButton(tr("btn.clear"))
        self.clear_button.clicked.connect(self.clear_text_boxes)

        for btn in [self.start_button, self.stop_button,
                    self.pause_resume_button, self.clear_button]:
            h.addWidget(btn)

        # ── Language Switcher ──
        self.lang_switcher = QComboBox()
        self.lang_switcher.setFixedWidth(140)
        self.lang_switcher.setStyleSheet(
            "QComboBox { background: #2d2b55; color: #a78bfa; border: 1px solid #4d4d8b;"
            " border-radius: 4px; padding: 4px 8px; font-size: 12px; }"
            "QComboBox::drop-down { border: none; width: 16px; }"
            "QComboBox QAbstractItemView { background: #1e1b4b; color: #a78bfa;"
            " selection-background-color: #4d4d8b; border: 1px solid #4d4d8b; }"
        )
        self.lang_switcher.addItem(tr("lang.vi"), "vi")
        self.lang_switcher.addItem(tr("lang.en"), "en")
        self.lang_switcher.addItem(tr("lang.zh"), "zh")
        self.lang_switcher.currentIndexChanged.connect(self._on_lang_changed)
        h.addWidget(self.lang_switcher)

        layout.addWidget(header)

    # ------------------------------------------------------------------ #
    #  Tabs  (5 tabs)                                                      #
    # ------------------------------------------------------------------ #
    def _build_tabs(self, layout):
        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(True)
        self.tab_widget.setMaximumHeight(310)

        # ════════════════════════════════════════════════════════════════
        # TAB 1 — Cơ Bản
        # ════════════════════════════════════════════════════════════════
        tab1_scroll = QScrollArea(); tab1_scroll.setWidgetResizable(True)
        tab1_inner  = QWidget()
        t1 = QVBoxLayout(tab1_inner); t1.setSpacing(8); t1.setContentsMargins(8, 8, 8, 8)

        self._grp_audio = QGroupBox(tr("grp.audio_device"))
        af = QFormLayout(self._grp_audio); af.setSpacing(6)
        af.addRow(tr("lbl.input_device"), self.input_device_combo)
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_device_combo)
        out_row.addWidget(self.test_speaker_button)
        af.addRow(tr("lbl.output_device"), out_row)
        t1.addWidget(self._grp_audio)

        self._grp_stt = QGroupBox(tr("grp.stt"))
        sf = QFormLayout(self._grp_stt); sf.setSpacing(6)
        eng_col = QVBoxLayout()
        eng_col.addWidget(self.stt_engine_combo)
        eng_col.addWidget(self.stt_cpu_checkbox)
        sf.addRow(tr("lbl.stt_engine"), eng_col)
        sf.addRow(tr("lbl.whisper_model"), self.model_combo)
        sf.addRow(tr("lbl.groq_api_key"), self.groq_key_input)
        sf.addRow(tr("lbl.qwen3_path"), self.qwen3_model_path_input)
        t1.addWidget(self._grp_stt)

        self._grp_translate = QGroupBox(tr("grp.translate"))
        lf = QFormLayout(self._grp_translate); lf.setSpacing(6)
        lf.addRow(tr("lbl.source_lang"), self.source_lang_combo)
        lf.addRow(tr("lbl.target_lang"), self.target_lang_combo)
        lf.addRow(tr("lbl.translate_engine"), self.translate_engine_combo)
        t1.addWidget(self._grp_translate)

        self._grp_vad = QGroupBox(tr("grp.filter_vad"))
        ff = QFormLayout(self._grp_vad); ff.setSpacing(6)
        ff.addRow(self.noise_reduce_checkbox)
        ff.addRow(self.monitor_audio_checkbox)
        ff.addRow(tr("lbl.silence_threshold"), self.silence_duration_spinbox)
        ff.addRow(tr("lbl.silero_vad"), self.use_silero_vad_checkbox)
        self.silero_panel = QWidget()
        sil_f = QFormLayout(self.silero_panel)
        sil_f.setContentsMargins(0, 0, 0, 0); sil_f.setSpacing(4)
        sil_f.addRow(tr("lbl.vad_threshold"), self.vad_threshold_spinbox)
        sil_f.addRow(tr("lbl.vad_device"), self.vad_device_combo)
        sil_f.addRow(tr("lbl.min_silence"), self.min_silence_spinbox)
        sil_f.addRow(tr("lbl.min_words"), self.min_segment_words_spinbox)
        sil_f.addRow(tr("lbl.fragment_timeout"), self.fragment_timeout_spinbox)
        ff.addRow(self.silero_panel)
        self.energy_panel = QWidget()
        en_f = QFormLayout(self.energy_panel)
        en_f.setContentsMargins(0, 0, 0, 0); en_f.setSpacing(4)
        en_f.addRow(tr("lbl.vad_threshold"), self.energy_threshold_spinbox)
        ff.addRow(self.energy_panel)
        self.energy_panel.setVisible(False)
        ff.addRow(tr("lbl.max_length"), self.max_length_spinbox)
        t1.addWidget(self._grp_vad)
        t1.addStretch()
        tab1_scroll.setWidget(tab1_inner)

        # ════════════════════════════════════════════════════════════════
        # TAB 2 — LLM
        # ════════════════════════════════════════════════════════════════
        tab2_scroll = QScrollArea(); tab2_scroll.setWidgetResizable(True)
        tab2_inner  = QWidget()
        t2 = QVBoxLayout(tab2_inner); t2.setSpacing(8); t2.setContentsMargins(8, 8, 8, 8)

        self.llm_panel = QGroupBox(tr("grp.llm_config"))
        self.llm_panel.setStyleSheet("QGroupBox { color: #0d6636; border: 1px dashed #86efac; }")
        llm_f = QFormLayout(self.llm_panel); llm_f.setSpacing(6)
        profile_row = QHBoxLayout()
        profile_row.addWidget(self.llm_profile_combo, stretch=1)
        profile_row.addWidget(self.llm_profile_new_btn)
        profile_row.addWidget(self.llm_profile_save_btn)
        profile_row.addWidget(self.llm_profile_delete_btn)
        llm_f.addRow(tr("lbl.profile"), profile_row)
        llm_f.addRow(tr("lbl.base_url"), self.llm_base_url_input)
        llm_f.addRow(tr("lbl.api_key"), self.llm_api_key_input)
        llm_f.addRow(tr("lbl.model"), self.llm_model_input)
        ctx_row = QHBoxLayout()
        ctx_row.addWidget(self.llm_context_spinbox)
        self._lbl_ctx_timeout = QLabel(tr("lbl.context_pair"))
        ctx_row.addWidget(self._lbl_ctx_timeout)
        ctx_row.addWidget(self.llm_timeout_spinbox)
        self._lbl_seconds = QLabel(tr("lbl.seconds"))
        ctx_row.addWidget(self._lbl_seconds)
        ctx_row.addStretch()
        llm_f.addRow(tr("lbl.context"), ctx_row)
        llm_f.addRow(tr("lbl.system_prompt"), self.llm_system_prompt_input)
        llm_f.addRow(self.llm_reset_ctx_button)
        t2.addWidget(self.llm_panel)
        t2.addStretch()
        tab2_scroll.setWidget(tab2_inner)

        # ════════════════════════════════════════════════════════════════
        # TAB 3 — Giọng Đọc
        # ════════════════════════════════════════════════════════════════
        tab3_scroll = QScrollArea(); tab3_scroll.setWidgetResizable(True)
        tab3_inner  = QWidget()
        t3 = QVBoxLayout(tab3_inner); t3.setSpacing(8); t3.setContentsMargins(8, 8, 8, 8)

        # Google TTS
        self._grp_gtts = QGroupBox(tr("grp.engine_gtts"))
        gf0 = QFormLayout(self._grp_gtts); gf0.setSpacing(6)
        gf0.addRow(self.use_gtts_for_vi_checkbox)
        gf0.addRow(tr("lbl.tts_speed"), self.tts_speed_spinbox)
        t3.addWidget(self._grp_gtts)

        # VieNeu Legacy
        self._grp_vieneu = QGroupBox(tr("grp.engine_vieneu"))
        vf = QFormLayout(self._grp_vieneu); vf.setSpacing(6)
        vn_col = QVBoxLayout()
        vn_col.addWidget(self.vntts_model_combo)
        vf.addRow(tr("lbl.vieneu_model"), vn_col)
        par_row = QHBoxLayout()
        par_row.addWidget(self.parallel_tts_checkbox)
        self._lbl_workers_vn = QLabel(tr("lbl.workers"))
        par_row.addWidget(self._lbl_workers_vn)
        par_row.addWidget(self.tts_workers_spinbox)
        par_row.addStretch()
        vf.addRow(par_row)
        t3.addWidget(self._grp_vieneu)

        # VieNeu Turbo v2
        self._grp_turbo = QGroupBox(tr("grp.engine_turbo"))
        self._grp_turbo.setStyleSheet("QGroupBox { color: #d97706; border: 1px solid #fbbf24; }")
        tf = QFormLayout(self._grp_turbo); tf.setSpacing(6)
        tf.addRow(self.vieneu_turbo_checkbox)
        tf.addRow(tr("lbl.voice"), self.vieneu_turbo_voice_combo)
        tf.addRow(tr("lbl.device"), self.vieneu_turbo_device_combo)
        clone_row = QHBoxLayout()
        clone_row.addWidget(self.turbo_clone_path_input)
        clone_row.addWidget(self.turbo_clone_browse_btn)
        clone_row.addWidget(self.turbo_clone_clear_btn)
        tf.addRow(tr("lbl.clone_voice"), clone_row)
        self.turbo_panel = QWidget()
        turbo_inner_f = QFormLayout(self.turbo_panel)
        turbo_inner_f.setContentsMargins(0, 0, 0, 0)
        tf.addRow(self.turbo_panel)
        t3.addWidget(self._grp_turbo)

        # OmniVoice TTS Local
        self._grp_omni = QGroupBox(tr("grp.engine_omni"))
        self._grp_omni.setStyleSheet("QGroupBox { color: #7c3aed; border: 1px solid #a78bfa; }")
        omni_f = QFormLayout(self._grp_omni); omni_f.setSpacing(6)
        omni_f.addRow(self.omnivoice_checkbox)
        omni_url_row = QHBoxLayout()
        omni_url_row.addWidget(self.omnivoice_url_input)
        omni_url_row.addWidget(self.omnivoice_test_btn)
        omni_f.addRow(tr("lbl.server_url"), omni_url_row)
        omni_lang_row = QHBoxLayout()
        omni_lang_row.addWidget(self.omnivoice_lang_input)
        omni_lang_row.addWidget(self.omnivoice_status_label)
        omni_lang_row.addStretch()
        omni_f.addRow(tr("lbl.tts_lang"), omni_lang_row)
        omni_f.addRow(tr("lbl.api_key"), self.omnivoice_api_key_input)
        self._lbl_omni_clone = QLabel(tr("note.omni_clone"))
        self._lbl_omni_key   = QLabel(tr("note.omni_key"))
        omni_f.addRow(self._lbl_omni_clone)
        omni_f.addRow(self._lbl_omni_key)
        t3.addWidget(self._grp_omni)

        # Voice Cloning Local
        self._grp_clone = QGroupBox(tr("grp.voice_clone"))
        cf = QFormLayout(self._grp_clone); cf.setSpacing(6)
        cf.addRow(self.clone_voice_checkbox)
        cf.addRow(tr("lbl.ref_audio"), self.ref_audio_layout)
        cf.addRow(tr("lbl.ref_text"), self.ref_text_input)
        t3.addWidget(self._grp_clone)

        # OpenAI-compatible TTS
        self._grp_openai_tts = QGroupBox(tr("grp.engine_openai_tts"))
        self._grp_openai_tts.setStyleSheet("QGroupBox { color: #0ea5e9; border: 1px solid #38bdf8; }")
        oai_f = QFormLayout(self._grp_openai_tts); oai_f.setSpacing(6)
        oai_f.addRow(self.openai_tts_checkbox)
        oai_url_row = QHBoxLayout()
        oai_url_row.addWidget(self.openai_tts_base_url_input)
        oai_url_row.addWidget(self.openai_tts_test_btn)
        oai_f.addRow(tr("lbl.base_url"), oai_url_row)
        oai_f.addRow(tr("lbl.api_key"), self.openai_tts_api_key_input)
        oai_f.addRow(tr("lbl.model"), self.openai_tts_model_input)
        oai_f.addRow(tr("lbl.voice"), self.openai_tts_voice_input)
        oai_opts_row = QHBoxLayout()
        oai_opts_row.addWidget(self.openai_tts_format_combo)
        oai_opts_row.addWidget(QLabel(tr("lbl.timeout")))
        oai_opts_row.addWidget(self.openai_tts_timeout_spinbox)
        oai_opts_row.addWidget(QLabel(tr("lbl.seconds")))
        oai_opts_row.addWidget(self.openai_tts_status_label)
        oai_opts_row.addStretch()
        oai_f.addRow(tr("lbl.response_format"), oai_opts_row)
        t3.addWidget(self._grp_openai_tts)

        # OmniVoice SaaS Gateway
        self._grp_saas = QGroupBox(tr("grp.engine_saas"))
        self._grp_saas.setStyleSheet("QGroupBox { color: #7c3aed; border: 1px solid #a78bfa; }")
        saas_f = QFormLayout(self._grp_saas); saas_f.setSpacing(6)
        saas_f.addRow(self.saas_checkbox)
        saas_url_row = QHBoxLayout()
        saas_url_row.addWidget(self.saas_url_input)
        saas_url_row.addWidget(self.saas_test_btn)
        saas_f.addRow(tr("lbl.gateway_url"), saas_url_row)
        saas_f.addRow(tr("lbl.api_key"), self.saas_api_key_input)
        saas_lang_row = QHBoxLayout()
        saas_lang_row.addWidget(self.saas_lang_input)
        self._lbl_num_step = QLabel(tr("lbl.num_step"))
        saas_lang_row.addWidget(self._lbl_num_step)
        saas_lang_row.addWidget(self.saas_num_step_spinbox)
        saas_lang_row.addStretch()
        saas_f.addRow(tr("lbl.tts_lang"), saas_lang_row)
        saas_f.addRow(self.saas_status_label)
        # Sub: Voice Library
        self._grp_saas_lib = QGroupBox(tr("grp.voice_library"))
        self._grp_saas_lib.setStyleSheet("QGroupBox { font-size: 11px; }")
        saas_lib_f = QFormLayout(self._grp_saas_lib); saas_lib_f.setSpacing(4)
        saas_combo_row = QHBoxLayout()
        saas_combo_row.addWidget(self.saas_voice_combo, stretch=1)
        saas_combo_row.addWidget(self.saas_voice_refresh_btn)
        saas_lib_f.addRow(tr("lbl.voice_saved"), saas_combo_row)
        saas_act_row = QHBoxLayout()
        saas_act_row.addWidget(self.saas_voice_activate_btn)
        saas_act_row.addWidget(self.saas_voice_delete_btn)
        saas_act_row.addWidget(self.saas_voice_status_label)
        saas_act_row.addStretch()
        saas_lib_f.addRow(saas_act_row)
        saas_f.addRow(self._grp_saas_lib)
        # Sub: Upload
        self._grp_saas_up = QGroupBox(tr("grp.upload_voice"))
        self._grp_saas_up.setStyleSheet("QGroupBox { font-size: 11px; }")
        saas_up_f = QFormLayout(self._grp_saas_up); saas_up_f.setSpacing(4)
        saas_path_row = QHBoxLayout()
        saas_path_row.addWidget(self.saas_upload_path_input, stretch=1)
        saas_path_row.addWidget(self.saas_upload_browse_btn)
        saas_up_f.addRow(tr("lbl.file_audio"), saas_path_row)
        saas_up_f.addRow(tr("lbl.voice_name"), self.saas_upload_name_input)
        saas_up_f.addRow(tr("lbl.ref_text_short"), self.saas_upload_ref_text_input)
        saas_btn_row = QHBoxLayout()
        saas_btn_row.addWidget(self.saas_upload_session_btn)
        saas_btn_row.addWidget(self.saas_upload_lib_btn)
        saas_btn_row.addStretch()
        saas_up_f.addRow(saas_btn_row)
        saas_f.addRow(self._grp_saas_up)
        t3.addWidget(self._grp_saas)

        # Gemini Live TTS
        self._grp_gemini = QGroupBox(tr("grp.engine_gemini"))
        gf = QFormLayout(self._grp_gemini); gf.setSpacing(6)
        gf.addRow(self.gemini_tts_checkbox)
        gf.addRow(tr("lbl.api_key"), self.gemini_api_key_input)
        gf.addRow(tr("lbl.voice"), self.gemini_voice_combo)
        workers_row = QHBoxLayout()
        workers_row.addWidget(self.gemini_workers_spinbox)
        workers_row.addStretch()
        gf.addRow(tr("lbl.parallel_workers"), workers_row)
        t3.addWidget(self._grp_gemini)

        t3.addStretch()
        tab3_scroll.setWidget(tab3_inner)

        # Lưu mapping group → checkbox cho exclusive dimming
        self._tts_exclusive_groups = {
            "gtts":   (self._grp_gtts,   self.use_gtts_for_vi_checkbox),
            "vieneu": (self._grp_vieneu,  None),
            "turbo":  (self._grp_turbo,   self.vieneu_turbo_checkbox),
            "omni":   (self._grp_omni,    self.omnivoice_checkbox),
            "openai": (self._grp_openai_tts, self.openai_tts_checkbox),
            "saas":   (self._grp_saas,    self.saas_checkbox),
            "gemini": (self._grp_gemini,  self.gemini_tts_checkbox),
        }

        # ════════════════════════════════════════════════════════════════
        # TAB 4 — Remote Server
        # ════════════════════════════════════════════════════════════════
        tab4_scroll = QScrollArea(); tab4_scroll.setWidgetResizable(True)
        tab4_inner  = QWidget()
        t4 = QVBoxLayout(tab4_inner); t4.setSpacing(8); t4.setContentsMargins(8, 8, 8, 8)

        self._grp_remote_conn = QGroupBox(tr("grp.remote_conn"))
        conff = QFormLayout(self._grp_remote_conn); conff.setSpacing(6)
        conff.addRow(tr("lbl.server_url"), self.remote_url_input)
        conff.addRow(tr("lbl.api_key"), self.remote_api_key_input)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_remote_button)
        test_row.addWidget(self.remote_status_label)
        test_row.addStretch()
        conff.addRow(test_row)
        conff.addRow(self.remote_stt_checkbox)
        conff.addRow(self.remote_tts_checkbox)
        t4.addWidget(self._grp_remote_conn)

        self._grp_hf = QGroupBox(tr("grp.hf"))
        hff = QFormLayout(self._grp_hf)
        hff.addRow(tr("lbl.hf_token"), self.hf_token_input)
        t4.addWidget(self._grp_hf)

        self._grp_remote_clone = QGroupBox(tr("grp.remote_clone"))
        rcf = QFormLayout(self._grp_remote_clone); rcf.setSpacing(6)
        rv_row = QHBoxLayout()
        rv_row.addWidget(self.remote_voice_input)
        rv_row.addWidget(self.remote_voice_browse_btn)
        rcf.addRow(tr("lbl.audio_sample"), rv_row)
        rcf.addRow(tr("lbl.text_sample"), self.remote_voice_ref_text)
        rv_btn = QHBoxLayout()
        rv_btn.addWidget(self.upload_voice_button)
        rv_btn.addWidget(self.clear_voice_button)
        rv_btn.addWidget(self.remote_voice_status_label)
        rv_btn.addStretch()
        rcf.addRow(rv_btn)
        t4.addWidget(self._grp_remote_clone)
        t4.addStretch()
        tab4_scroll.setWidget(tab4_inner)

        # ════════════════════════════════════════════════════════════════
        # TAB 5 — Xử Lý Audio
        # ════════════════════════════════════════════════════════════════
        tab5_scroll = QScrollArea(); tab5_scroll.setWidgetResizable(True)
        tab5_inner  = QWidget()
        t5 = QVBoxLayout(tab5_inner); t5.setSpacing(8); t5.setContentsMargins(8, 8, 8, 8)

        self._grp_save_out = QGroupBox(tr("grp.save_output"))
        sf5 = QFormLayout(self._grp_save_out); sf5.setSpacing(6)
        sf5.addRow(self.save_audio_checkbox)
        path_row = QHBoxLayout()
        path_row.addWidget(self.save_audio_path_input)
        path_row.addWidget(self.save_audio_browse_btn)
        sf5.addRow(tr("lbl.save_folder"), path_row)
        t5.addWidget(self._grp_save_out)

        self._grp_save_in = QGroupBox(tr("grp.save_input"))
        sin_f = QFormLayout(self._grp_save_in); sin_f.setSpacing(6)
        sin_f.addRow(self.save_input_checkbox)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.save_input_single_radio)
        mode_row.addWidget(self.save_input_rolling_radio)
        mode_row.addWidget(self.save_input_roll_spinbox)
        mode_row.addStretch()
        sin_f.addRow(tr("lbl.save_mode"), mode_row)
        sinp_row = QHBoxLayout()
        sinp_row.addWidget(self.save_input_path_input)
        sinp_row.addWidget(self.save_input_browse_btn)
        sin_f.addRow(tr("lbl.save_folder"), sinp_row)
        self._lbl_save_input_note = QLabel(tr("note.save_input_fmt"))
        sin_f.addRow(self._lbl_save_input_note)
        t5.addWidget(self._grp_save_in)
        t5.addStretch()
        tab5_scroll.setWidget(tab5_inner)

        # ── Gắn 5 tabs ──
        self.tab_widget.addTab(tab1_scroll, tr("tab.basic"))
        self.tab_widget.addTab(tab2_scroll, tr("tab.llm"))
        self.tab_widget.addTab(tab3_scroll, tr("tab.voice"))
        self.tab_widget.addTab(tab4_scroll, tr("tab.remote"))
        self.tab_widget.addTab(tab5_scroll, tr("tab.audio"))
        layout.addWidget(self.tab_widget)

    # ------------------------------------------------------------------ #
    #  Text Display                                                        #
    # ------------------------------------------------------------------ #
    def _build_text_display(self, layout):
        row = QHBoxLayout()
        row.setSpacing(8)

        self._grp_stt_output = QGroupBox(tr("grp.stt_output"))
        sv = QVBoxLayout(self._grp_stt_output)
        self.stt_text_edit = QTextEdit()
        self.stt_text_edit.setReadOnly(True)
        self.stt_text_edit.setPlaceholderText(tr("txt.stt_placeholder"))
        sv.addWidget(self.stt_text_edit)

        self._grp_trans_output = QGroupBox(tr("grp.trans_output"))
        tv = QVBoxLayout(self._grp_trans_output)
        self.translation_text_edit = QTextEdit()
        self.translation_text_edit.setReadOnly(True)
        self.translation_text_edit.setPlaceholderText(tr("txt.trans_placeholder"))
        tv.addWidget(self.translation_text_edit)

        row.addWidget(self._grp_stt_output)
        row.addWidget(self._grp_trans_output)
        layout.addLayout(row, stretch=1)

    # ------------------------------------------------------------------ #
    #  Status Bar + Log                                                    #
    # ------------------------------------------------------------------ #
    def _build_status_bar(self, layout):
        self.log_panel = QGroupBox(tr("grp.log"))
        lv = QVBoxLayout(self.log_panel)
        lv.setContentsMargins(4, 4, 4, 4)
        self.log_text_edit = QTextEdit()
        self.log_text_edit.setReadOnly(True)
        self.log_text_edit.setMaximumHeight(110)
        lv.addWidget(self.log_text_edit)
        layout.addWidget(self.log_panel)

        footer = QHBoxLayout()
        self._footer_author = QLabel(tr("footer.author"))
        self._footer_author.setStyleSheet("color: #555575; font-size: 11px; border: none;")

        self.log_toggle_btn = QPushButton(tr("btn.hide_log"))
        self.log_toggle_btn.setFixedWidth(100)
        self.log_toggle_btn.clicked.connect(self.toggle_log_panel)

        self.contact_button = QPushButton(tr("btn.facebook"))
        self.contact_button.clicked.connect(self.open_contact_link)
        self.contact_button.setFixedWidth(110)

        footer.addWidget(self._footer_author)
        footer.addStretch()
        footer.addWidget(self.log_toggle_btn)
        footer.addWidget(self.contact_button)
        layout.addLayout(footer)

        self.qt_log_handler.log_received.connect(self.log_text_edit.append)

    @pyqtSlot()
    def toggle_log_panel(self):
        visible = self.log_panel.isVisible()
        self.log_panel.setVisible(not visible)
        self.log_toggle_btn.setText(tr("btn.hide_log") if visible else tr("btn.show_log"))
