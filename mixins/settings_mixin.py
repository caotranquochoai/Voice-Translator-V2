# mixins/settings_mixin.py
# save_settings() + load_settings() — persist/restore config.json
import json
import logging


class SettingsMixin:
    """Mixin lưu/tải cấu hình từ config.json."""

    def save_settings(self):
        settings = {
            "input_device":          self.input_device_combo.currentText(),
            "output_device":         self.output_device_combo.currentText(),
            "stt_engine":            self.stt_engine_combo.currentText(),
            "model":                 self.model_combo.currentText(),
            "vntts_model":           self.vntts_model_combo.currentText(),
            "use_gtts_for_vi":       self.use_gtts_for_vi_checkbox.isChecked(),
            "clone_voice":           self.clone_voice_checkbox.isChecked(),
            "ref_audio":             self.ref_audio_input.text(),
            "ref_text":              self.ref_text_input.text(),
            "parallel_tts":          self.parallel_tts_checkbox.isChecked(),
            "tts_workers":           self.tts_workers_spinbox.value(),
            "stt_use_cpu":           self.stt_cpu_checkbox.isChecked(),
            "groq_key":              self.groq_key_input.text(),
            "hf_token":              self.hf_token_input.text(),
            "source_lang":           self.source_lang_combo.currentText(),
            "target_lang":           self.target_lang_combo.currentText(),
            "monitor_audio":         self.monitor_audio_checkbox.isChecked(),
            "noise_reduction":       self.noise_reduce_checkbox.isChecked(),
            "silence_duration":      self.silence_duration_spinbox.value(),
            "energy_threshold":      self.energy_threshold_spinbox.value(),
            "max_processing_length": self.max_length_spinbox.value(),
            "tts_speed":             self.tts_speed_spinbox.value(),
            "remote_url":            self.remote_url_input.text(),
            "remote_api_key":        self.remote_api_key_input.text(),
            "remote_stt":            self.remote_stt_checkbox.isChecked(),
            "remote_tts":            self.remote_tts_checkbox.isChecked(),
            # Gemini Live TTS
            "gemini_tts":            self.gemini_tts_checkbox.isChecked(),
            "gemini_api_key":        self.gemini_api_key_input.text(),
            "gemini_voice":          self.gemini_voice_combo.currentText(),
            # OpenAI-compatible TTS
            "openai_tts":            self.openai_tts_checkbox.isChecked(),
            "openai_tts_base_url":   self.openai_tts_base_url_input.text(),
            "openai_tts_api_key":    self.openai_tts_api_key_input.text(),
            "openai_tts_model":      self.openai_tts_model_input.text(),
            "openai_tts_voice":      self.openai_tts_voice_input.text(),
            "openai_tts_format":     self.openai_tts_format_combo.currentText(),
            "openai_tts_timeout":    int(self.openai_tts_timeout_spinbox.value()),
            # LLM Translation
            "translate_engine":      self.translate_engine_combo.currentText(),
            "llm_base_url":          self.llm_base_url_input.text(),
            "llm_api_key":           self.llm_api_key_input.text(),
            "llm_model":             self.llm_model_input.text(),
            "llm_context_size":      self.llm_context_spinbox.value(),
            "llm_timeout":           self.llm_timeout_spinbox.value(),
            "llm_system_prompt":     self.llm_system_prompt_input.toPlainText(),
            # LLM Profiles
            "llm_active_profile":    self._llm_active_profile,
            "llm_profiles":          self._llm_profiles,
            # Silero VAD
            "use_silero_vad":        self.use_silero_vad_checkbox.isChecked(),
            "vad_threshold":         self.vad_threshold_spinbox.value(),
            "vad_device":            self.vad_device_combo.currentText(),
            "min_silence_ms":        self.min_silence_spinbox.value(),
            # Short Segment Filter
            "min_segment_words":     self.min_segment_words_spinbox.value(),
            "fragment_timeout":      self.fragment_timeout_spinbox.value(),
            # VieNeu Turbo v2
            "vieneu_turbo":          self.vieneu_turbo_checkbox.isChecked(),
            "vieneu_turbo_voice":    self.vieneu_turbo_voice_combo.currentText(),
            "vieneu_turbo_device":   self.vieneu_turbo_device_combo.currentText(),
            # Qwen3-ASR
            "qwen3_model_path":      self.qwen3_model_path_input.text(),
            # OmniVoice TTS
            "omnivoice_tts":         self.omnivoice_checkbox.isChecked(),
            "omnivoice_url":         self.omnivoice_url_input.text(),
            "omnivoice_lang":        self.omnivoice_lang_input.text(),
            "omnivoice_api_key":     self.omnivoice_api_key_input.text(),
            # Save Input Audio
            "save_input_audio":      self.save_input_checkbox.isChecked(),
            "save_input_mode":       "rolling" if self.save_input_rolling_radio.isChecked() else "single",
            "save_input_path":       self.save_input_path_input.text(),
            "save_input_roll_minutes": self.save_input_roll_spinbox.value(),
            # SaaS Gateway TTS (v1.8)
            "saas_tts":              self.saas_checkbox.isChecked(),
            "saas_url":              self.saas_url_input.text(),
            "saas_api_key":          self.saas_api_key_input.text(),
            "saas_lang":             self.saas_lang_input.text(),
            "saas_num_step":         int(self.saas_num_step_spinbox.value()),
            "saas_upload_path":      self.saas_upload_path_input.text(),
            "saas_upload_name":      self.saas_upload_name_input.text(),
            "saas_ref_text":         self.saas_upload_ref_text_input.text(),
            # NOTE: _saas_activated_prompt_id KHÔNG lưu — prompt_id chỉ tồn tại trong RAM server
        }
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(settings, f, indent=4)
            logging.info(f"Settings saved to {self.config_file}")
        except Exception as e:
            logging.error(f"Failed to save settings: {e}")

    def load_settings(self):
        try:
            import os
            if not os.path.exists(self.config_file):
                # Lan dau dung app: khoi tao profiles mac dinh
                self._llm_profiles = dict(self._llm_default_profiles)
                self._populate_profile_combo()
                if self.llm_profile_combo.count() > 0:
                    self.llm_profile_combo.setCurrentIndex(0)
                    self._on_profile_selected(0)
                return
            with open(self.config_file, 'r', encoding='utf-8') as f:
                settings = json.load(f)

            self.hf_token_input.setText(settings.get("hf_token", ""))
            input_idx = self.input_device_combo.findText(settings.get("input_device", ""))
            if input_idx != -1: self.input_device_combo.setCurrentIndex(input_idx)
            output_idx = self.output_device_combo.findText(settings.get("output_device", ""))
            if output_idx != -1: self.output_device_combo.setCurrentIndex(output_idx)
            model_idx = self.model_combo.findText(settings.get("model", "base"))
            if model_idx != -1: self.model_combo.setCurrentIndex(model_idx)

            vntts_idx = self.vntts_model_combo.findText(
                settings.get("vntts_model", "pnnbao-ump/VieNeu-TTS-0.3B"))
            if vntts_idx != -1: self.vntts_model_combo.setCurrentIndex(vntts_idx)

            self.use_gtts_for_vi_checkbox.setChecked(settings.get("use_gtts_for_vi", True))

            source_idx = self.source_lang_combo.findText(settings.get("source_lang", ""))
            if source_idx != -1: self.source_lang_combo.setCurrentIndex(source_idx)
            target_idx = self.target_lang_combo.findText(settings.get("target_lang", ""))
            if target_idx != -1: self.target_lang_combo.setCurrentIndex(target_idx)

            self.clone_voice_checkbox.setChecked(settings.get("clone_voice", False))
            self.ref_audio_input.setText(settings.get("ref_audio", ""))
            self.ref_text_input.setText(settings.get("ref_text", ""))
            self.parallel_tts_checkbox.setChecked(settings.get("parallel_tts", False))
            self.tts_workers_spinbox.setValue(settings.get("tts_workers", 2))

            self.stt_cpu_checkbox.setChecked(settings.get("stt_use_cpu", False))
            self.groq_key_input.setText(settings.get("groq_key", ""))
            stt_eng_idx = self.stt_engine_combo.findText(settings.get("stt_engine", ""))
            if stt_eng_idx != -1:
                self.stt_engine_combo.setCurrentIndex(stt_eng_idx)

            self.monitor_audio_checkbox.setChecked(settings.get("monitor_audio", True))
            self.noise_reduce_checkbox.setChecked(settings.get("noise_reduction", True))
            self.silence_duration_spinbox.setValue(settings.get("silence_duration", 0.5))
            self.energy_threshold_spinbox.setValue(settings.get("energy_threshold", 300))
            self.max_length_spinbox.setValue(settings.get("max_processing_length", 5.0))
            self.tts_speed_spinbox.setValue(settings.get("tts_speed", 1.0))
            self.remote_url_input.setText(settings.get("remote_url", ""))
            self.remote_api_key_input.setText(settings.get("remote_api_key", ""))
            self.remote_stt_checkbox.setChecked(settings.get("remote_stt", False))
            self.remote_tts_checkbox.setChecked(settings.get("remote_tts", False))

            # LLM Translation + Profiles
            engine_text = settings.get("translate_engine", "")
            engine_idx  = self.translate_engine_combo.findText(engine_text)
            if engine_idx != -1:
                self.translate_engine_combo.setCurrentIndex(engine_idx)

            saved_profiles = settings.get("llm_profiles", {})
            self._llm_profiles = saved_profiles if saved_profiles else dict(self._llm_default_profiles)
            self._populate_profile_combo()

            active = settings.get("llm_active_profile", "")
            if active and active in self._llm_profiles:
                idx = self.llm_profile_combo.findText(active)
                if idx >= 0:
                    self.llm_profile_combo.setCurrentIndex(idx)
                    self._load_profile_into_fields(active)
            elif self.llm_profile_combo.count() > 0:
                self.llm_profile_combo.setCurrentIndex(0)
                self._on_profile_selected(0)

            # Backward compat: flat keys nếu profiles chưa có
            if not saved_profiles:
                self.llm_base_url_input.setText(settings.get("llm_base_url", ""))
                self.llm_api_key_input.setText(settings.get("llm_api_key", ""))
                self.llm_model_input.setText(settings.get("llm_model", "gpt-4o-mini"))
                self.llm_context_spinbox.setValue(settings.get("llm_context_size", 5))
                self.llm_timeout_spinbox.setValue(settings.get("llm_timeout", 8))
                self.llm_system_prompt_input.setPlainText(settings.get("llm_system_prompt", ""))

            # Silero VAD
            self.use_silero_vad_checkbox.setChecked(settings.get("use_silero_vad", True))
            self.vad_threshold_spinbox.setValue(settings.get("vad_threshold", 0.5))
            vad_dev_text = settings.get("vad_device", "CPU (Không nên GPU)")
            vad_dev_idx  = self.vad_device_combo.findText(vad_dev_text)
            if vad_dev_idx != -1:
                self.vad_device_combo.setCurrentIndex(vad_dev_idx)
            self.min_silence_spinbox.setValue(settings.get("min_silence_ms", 600))

            # Short Segment Filter
            self.min_segment_words_spinbox.setValue(settings.get("min_segment_words", 5))
            self.fragment_timeout_spinbox.setValue(settings.get("fragment_timeout", 3.0))

            # TTS engine checkboxes are mutually exclusive. Load them silently,
            # then enable only the highest-priority saved engine to prevent
            # multiple voices from being checked/started at the same time.
            tts_flags = {
                "saas": bool(settings.get("saas_tts", False)),
                "openai": bool(settings.get("openai_tts", False)),
                "omnivoice": bool(settings.get("omnivoice_tts", False)),
                "vieneu_turbo": bool(settings.get("vieneu_turbo", False)),
                "gemini": bool(settings.get("gemini_tts", False)),
                "remote": bool(settings.get("remote_tts", False)),
                "gtts": bool(settings.get("use_gtts_for_vi", True)),
            }
            active_tts = next((name for name, enabled in tts_flags.items() if enabled), None)
            for cb in [
                self.saas_checkbox,
                self.openai_tts_checkbox,
                self.omnivoice_checkbox,
                self.vieneu_turbo_checkbox,
                self.gemini_tts_checkbox,
                self.remote_tts_checkbox,
                self.use_gtts_for_vi_checkbox,
            ]:
                self._set_tts_checkbox_silent(cb, False)
            if active_tts == "saas":
                self._set_tts_checkbox_silent(self.saas_checkbox, True)
            elif active_tts == "openai":
                self._set_tts_checkbox_silent(self.openai_tts_checkbox, True)
            elif active_tts == "omnivoice":
                self._set_tts_checkbox_silent(self.omnivoice_checkbox, True)
            elif active_tts == "vieneu_turbo":
                self._set_tts_checkbox_silent(self.vieneu_turbo_checkbox, True)
            elif active_tts == "gemini":
                self._set_tts_checkbox_silent(self.gemini_tts_checkbox, True)
            elif active_tts == "remote":
                self._set_tts_checkbox_silent(self.remote_tts_checkbox, True)
            elif active_tts == "gtts":
                self._set_tts_checkbox_silent(self.use_gtts_for_vi_checkbox, True)

            # Gemini Live TTS
            self.gemini_api_key_input.setText(settings.get("gemini_api_key", ""))
            v_name = settings.get("gemini_voice", "Zephyr")
            v_idx  = self.gemini_voice_combo.findText(v_name)
            if v_idx != -1:
                self.gemini_voice_combo.setCurrentIndex(v_idx)

            # OpenAI-compatible TTS
            self.openai_tts_base_url_input.setText(settings.get("openai_tts_base_url", "https://api.openai.com/v1"))
            self.openai_tts_api_key_input.setText(settings.get("openai_tts_api_key", ""))
            self.openai_tts_model_input.setText(settings.get("openai_tts_model", "tts-1"))
            self.openai_tts_voice_input.setText(settings.get("openai_tts_voice", "alloy"))
            fmt_idx = self.openai_tts_format_combo.findText(settings.get("openai_tts_format", "wav"))
            if fmt_idx != -1:
                self.openai_tts_format_combo.setCurrentIndex(fmt_idx)
            self.openai_tts_timeout_spinbox.setValue(int(settings.get("openai_tts_timeout", 60)))

            # VieNeu Turbo v2 / New
            from tts_module import VieneuTurboThread, OmniVoiceTtsThread
            # Pre-populate voice combo neu chua co item (PRESET_VOICES lazy-loaded)
            if self.vieneu_turbo_voice_combo.count() == 0:
                if VieneuTurboThread.PRESET_VOICES_MAP is None:
                    VieneuTurboThread.PRESET_VOICES_MAP = VieneuTurboThread._build_preset_map()
                    VieneuTurboThread.PRESET_VOICES = list(VieneuTurboThread.PRESET_VOICES_MAP.keys())
                for v in VieneuTurboThread.PRESET_VOICES:
                    self.vieneu_turbo_voice_combo.addItem(v)
            _default_voice = (
                VieneuTurboThread.PRESET_VOICES[0]
                if VieneuTurboThread.PRESET_VOICES
                else "Binh"
            )
            t_voice = settings.get("vieneu_turbo_voice", _default_voice)
            t_idx   = self.vieneu_turbo_voice_combo.findText(t_voice)
            if t_idx != -1:
                self.vieneu_turbo_voice_combo.setCurrentIndex(t_idx)
            t_dev     = settings.get("vieneu_turbo_device", "CPU (Mac dinh)")
            t_dev_idx = self.vieneu_turbo_device_combo.findText(t_dev)
            if t_dev_idx != -1:
                self.vieneu_turbo_device_combo.setCurrentIndex(t_dev_idx)

            # Qwen3-ASR
            self.qwen3_model_path_input.setText(
                settings.get("qwen3_model_path", "./Qwen3-ASR-1.7B")
            )

            # OmniVoice TTS
            self.omnivoice_url_input.setText(
                settings.get("omnivoice_url", OmniVoiceTtsThread.DEFAULT_URL)
            )
            self.omnivoice_lang_input.setText(settings.get("omnivoice_lang", "vi"))
            self.omnivoice_api_key_input.setText(settings.get("omnivoice_api_key", ""))

            # Save Input Audio
            self.save_input_checkbox.setChecked(settings.get("save_input_audio", False))
            inp_mode = settings.get("save_input_mode", "single")
            if inp_mode == "rolling":
                self.save_input_rolling_radio.setChecked(True)
            else:
                self.save_input_single_radio.setChecked(True)
            self.save_input_path_input.setText(settings.get("save_input_path", ""))
            self.save_input_roll_spinbox.setValue(
                int(settings.get("save_input_roll_minutes", 5))
            )

            # SaaS Gateway TTS (v1.8)
            self.saas_url_input.setText(settings.get("saas_url", ""))
            self.saas_api_key_input.setText(settings.get("saas_api_key", ""))
            self.saas_lang_input.setText(settings.get("saas_lang", "vi"))
            self.saas_num_step_spinbox.setValue(int(settings.get("saas_num_step", 12)))
            self.saas_upload_path_input.setText(settings.get("saas_upload_path", ""))
            self.saas_upload_name_input.setText(settings.get("saas_upload_name", ""))
            self.saas_upload_ref_text_input.setText(settings.get("saas_ref_text", ""))
            self._refresh_tts_option_states()

            logging.info(f"Settings loaded from {self.config_file}")
        except Exception as e:
            logging.error(f"Failed to load settings: {e}")
