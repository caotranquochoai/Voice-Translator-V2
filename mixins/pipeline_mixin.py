# mixins/pipeline_mixin.py
# Translation pipeline: start / stop / pause / resume
import logging
import queue
from PyQt5.QtCore import pyqtSlot


class PipelineMixin:
    """Mixin quản lý vòng đời pipeline: start → stop → pause/resume."""

    @pyqtSlot()
    def start_translation(self):
        logging.info("Starting translation pipeline...")

        # Lazy imports để tránh load torch/CUDA khi khởi động UI
        from audio_capture import AudioCaptureThread
        from audio_monitor import AudioMonitorThread
        from stt_module import WhisperLocalThread
        from translate_module import TranslatorsThread, LLMTranslateThread
        from tts_module import (
            GttsSoundDeviceThread, VieneuSoundDeviceThread, RemoteVieneuThread,
            GeminiLiveTtsThread, VieneuTurboThread, OmniVoiceTtsThread, SaasGatewayTtsThread,
            OpenAITtsThread,
        )

        input_device_id  = self.input_device_combo.currentData()
        output_device_id = self.output_device_combo.currentData()
        source_lang      = self.source_lang_combo.currentData()
        target_lang      = self.target_lang_combo.currentData()
        model_name       = self.model_combo.currentText()

        stt_engine_text = self.stt_engine_combo.currentText()
        if "Faster Whisper" in stt_engine_text:
            stt_engine = "faster_whisper"
        elif "Groq Cloud API" in stt_engine_text:
            stt_engine = "groq_api"
        elif "Qwen3" in stt_engine_text:
            stt_engine = "qwen3_asr"
        else:
            stt_engine = "hf_whisper"
        qwen3_model_path = self.qwen3_model_path_input.text().strip() or "./Qwen3-ASR-1.7B"

        vntts_model_name       = self.vntts_model_combo.currentText()
        hf_token               = self.hf_token_input.text()
        enable_monitor         = self.monitor_audio_checkbox.isChecked()
        enable_noise_reduction = self.noise_reduce_checkbox.isChecked()
        silence_duration       = self.silence_duration_spinbox.value()
        energy_threshold       = self.energy_threshold_spinbox.value()
        max_processing_length  = self.max_length_spinbox.value()
        tts_speed              = self.tts_speed_spinbox.value()

        enable_clone   = self.clone_voice_checkbox.isChecked()
        ref_audio_path = self.ref_audio_input.text() if enable_clone else None
        ref_text       = self.ref_text_input.text()  if enable_clone else None

        enable_parallel = self.parallel_tts_checkbox.isChecked()
        tts_workers     = int(self.tts_workers_spinbox.value())

        stt_use_cpu    = self.stt_cpu_checkbox.isChecked()
        groq_key       = self.groq_key_input.text()
        remote_url     = self.remote_url_input.text().strip()
        remote_api_key = self.remote_api_key_input.text().strip()
        use_remote_stt = self.remote_stt_checkbox.isChecked()
        use_remote_tts = self.remote_tts_checkbox.isChecked()

        actual_stt_engine = "remote_api" if use_remote_stt else stt_engine

        if input_device_id is None or output_device_id is None:
            logging.error("No input or output device selected.")
            return

        for q in [self.audio_queue_stt, self.audio_queue_monitor,
                  self.stt_queue, self.translate_queue]:
            while not q.empty():
                q.get()

        self.audio_thread = AudioCaptureThread(
            [self.audio_queue_stt] + ([self.audio_queue_monitor] if enable_monitor else []),
            input_device_id,
        )
        self.audio_thread.error.connect(self.on_thread_error)

        if enable_monitor:
            self.monitor_thread = AudioMonitorThread(self.audio_queue_monitor, output_device_id)
            self.monitor_thread.error.connect(self.on_thread_error)

        # Silero VAD params
        use_silero    = self.use_silero_vad_checkbox.isChecked()
        vad_threshold = self.vad_threshold_spinbox.value()
        vad_device    = "cuda" if self.vad_device_combo.currentIndex() == 1 else "cpu"
        min_silence_ms = int(self.min_silence_spinbox.value())

        self.stt_thread = WhisperLocalThread(
            self.audio_queue_stt, self.stt_queue,
            model_name=model_name, language=source_lang,
            silence_duration=silence_duration, energy_threshold=energy_threshold,
            max_processing_length=max_processing_length,
            enable_noise_reduction=enable_noise_reduction,
            hf_token=hf_token, stt_engine=actual_stt_engine,
            use_cpu=stt_use_cpu, groq_key=groq_key,
            remote_url=remote_url, remote_api_key=remote_api_key,
            use_silero_vad=use_silero, vad_threshold=vad_threshold,
            vad_device=vad_device, min_silence_ms=min_silence_ms,
            min_segment_words=int(self.min_segment_words_spinbox.value()),
            fragment_timeout=self.fragment_timeout_spinbox.value(),
            qwen3_model_path=qwen3_model_path,
        )
        self.stt_thread.transcription_updated.connect(self.stt_text_edit.append)
        self.stt_thread.error.connect(self.on_thread_error)

        # --- Translate thread: Google or LLM ---
        use_llm = "LLM" in self.translate_engine_combo.currentText()
        if use_llm:
            self.translate_thread = LLMTranslateThread(
                self.stt_queue, self.translate_queue,
                api_key=self.llm_api_key_input.text().strip(),
                base_url=self.llm_base_url_input.text().strip() or "https://api.openai.com/v1",
                model=self.llm_model_input.text().strip() or "gpt-4o-mini",
                context_size=int(self.llm_context_spinbox.value()),
                system_prompt=self.llm_system_prompt_input.toPlainText().strip(),
                timeout=int(self.llm_timeout_spinbox.value()),
                from_lang=source_lang, to_lang=target_lang,
            )
        else:
            self.translate_thread = TranslatorsThread(
                self.stt_queue, self.translate_queue,
                from_lang=source_lang, to_lang=target_lang,
            )
        self.translate_thread.translation_updated.connect(self.translation_text_edit.append)
        self.translate_thread.error.connect(self.on_thread_error)

        # --- TTS thread selection ---
        use_gtts_for_vi  = self.use_gtts_for_vi_checkbox.isChecked()
        use_gemini_tts   = self.gemini_tts_checkbox.isChecked()
        use_vieneu_turbo = self.vieneu_turbo_checkbox.isChecked()
        use_omnivoice    = self.omnivoice_checkbox.isChecked()
        use_openai_tts   = self.openai_tts_checkbox.isChecked()
        use_saas         = self.saas_checkbox.isChecked()
        gemini_api_key   = self.gemini_api_key_input.text().strip()
        gemini_voice     = self.gemini_voice_combo.currentText()
        turbo_voice      = self.vieneu_turbo_voice_combo.currentText()
        turbo_device     = "cuda" if self.vieneu_turbo_device_combo.currentIndex() == 1 else "cpu"
        omnivoice_url     = self.omnivoice_url_input.text().strip() or OmniVoiceTtsThread.DEFAULT_URL
        omnivoice_lang    = self.omnivoice_lang_input.text().strip() or "vi"
        omnivoice_api_key = self.omnivoice_api_key_input.text().strip()

        if use_saas:
            if self._saas_activated_prompt_id:
                saas_ref_audio = None
                saas_ref_text  = None
                saas_prompt_id = self._saas_activated_prompt_id
            elif self._saas_session_ref_audio:
                saas_ref_audio = self._saas_session_ref_audio
                saas_ref_text  = self.saas_upload_ref_text_input.text().strip() or None
                saas_prompt_id = None
            else:
                saas_ref_audio = self.ref_audio_input.text().strip() if self.clone_voice_checkbox.isChecked() else None
                saas_ref_text  = self.ref_text_input.text().strip()  if self.clone_voice_checkbox.isChecked() else None
                saas_prompt_id = None
            self.tts_thread = SaasGatewayTtsThread(
                self.translate_queue, output_device_id,
                gateway_url             = self.saas_url_input.text().strip(),
                api_key                 = self.saas_api_key_input.text().strip(),
                ref_audio_path          = saas_ref_audio,
                ref_text                = saas_ref_text,
                language                = self.saas_lang_input.text().strip() or "vi",
                speed                   = tts_speed,
                num_step                = int(self.saas_num_step_spinbox.value()),
                pre_activated_prompt_id = saas_prompt_id,
            )
        elif use_omnivoice:
            ov_ref_audio = self.ref_audio_input.text().strip() if self.clone_voice_checkbox.isChecked() else None
            ov_ref_text  = self.ref_text_input.text().strip()  if self.clone_voice_checkbox.isChecked() else None
            self.tts_thread = OmniVoiceTtsThread(
                self.translate_queue, output_device_id,
                server_url     = omnivoice_url,
                ref_audio_path = ov_ref_audio,
                ref_text       = ov_ref_text,
                language       = omnivoice_lang,
                speed          = tts_speed,
                api_key        = omnivoice_api_key,
            )
        elif use_openai_tts:
            self.tts_thread = OpenAITtsThread(
                self.translate_queue, output_device_id,
                base_url        = self.openai_tts_base_url_input.text().strip(),
                api_key         = self.openai_tts_api_key_input.text().strip(),
                model           = self.openai_tts_model_input.text().strip() or "tts-1",
                voice           = self.openai_tts_voice_input.text().strip() or "alloy",
                response_format = self.openai_tts_format_combo.currentText() or "wav",
                speed           = tts_speed,
                timeout         = int(self.openai_tts_timeout_spinbox.value()),
            )
        elif use_vieneu_turbo:
            custom_voice_path = self.turbo_clone_path_input.text().strip() or None
            self.tts_thread = VieneuTurboThread(
                self.translate_queue, output_device_id,
                voice_name=turbo_voice,
                speed=tts_speed,
                tts_device=turbo_device,
                custom_voice_path=custom_voice_path,
            )
        elif use_gemini_tts:
            self.tts_thread = GeminiLiveTtsThread(
                self.translate_queue, output_device_id,
                api_key=gemini_api_key, voice=gemini_voice, speed=tts_speed,
                num_workers=int(self.gemini_workers_spinbox.value()),
            )
        elif use_remote_tts:
            self.tts_thread = RemoteVieneuThread(
                self.translate_queue, output_device_id,
                remote_url=remote_url, remote_api_key=remote_api_key,
                speed=tts_speed,
            )
        elif target_lang == "vi" and not use_gtts_for_vi:
            self.tts_thread = VieneuSoundDeviceThread(
                self.translate_queue, output_device_id,
                repo_id=vntts_model_name, speed=tts_speed,
                ref_audio_path=ref_audio_path, ref_text=ref_text,
                parallel_tts=enable_parallel, max_workers=tts_workers,
            )
        else:
            self.tts_thread = GttsSoundDeviceThread(
                self.translate_queue, output_device_id,
                lang=target_lang, speed=tts_speed,
            )
        self.tts_thread.error.connect(self.on_thread_error)

        # Apply save audio config
        if self.save_audio_checkbox.isChecked():
            save_path = self.save_audio_path_input.text().strip()
            if save_path:
                self.tts_thread.save_audio = True
                self.tts_thread.save_mode  = "multi"
                self.tts_thread.save_path  = save_path
                logging.info(f"[TTS] Save audio enabled: multi, path={save_path}")
            else:
                logging.warning("[TTS] Save audio bat nhung chua chon thu muc, bo qua.")

        # Save input audio
        if self.save_input_checkbox.isChecked():
            inp_dir = self.save_input_path_input.text().strip()
            if inp_dir:
                mode     = "rolling" if self.save_input_rolling_radio.isChecked() else "single"
                roll_min = int(self.save_input_roll_spinbox.value())
                self.audio_thread.enable_input_save(inp_dir, mode, roll_min)
                logging.info(f"[InputSave] mode={mode}, dir={inp_dir}, roll={roll_min}min")
            else:
                logging.warning("[InputSave] Bat nhung chua chon thu muc, bo qua.")

        self.audio_thread.start()
        if self.monitor_thread:
            self.monitor_thread.start()
        self.stt_thread.start()
        self.translate_thread.start()
        self.tts_thread.start()

        self.is_running = True
        self.update_button_states()
        logging.info("All threads started.")

    @pyqtSlot()
    def stop_translation(self):
        logging.info("Stopping translation pipeline...")

        if self.tts_thread:       self.tts_thread.stop()
        if self.translate_thread: self.translate_thread.stop()
        if self.stt_thread:       self.stt_thread.stop()
        if self.monitor_thread:   self.monitor_thread.stop()
        if self.audio_thread:     self.audio_thread.stop()

        self.monitor_thread = None
        self.is_running  = False
        self.is_paused   = False
        self.update_button_states()
        logging.info("All threads stopped.")

    @pyqtSlot()
    def toggle_pause_resume(self):
        self.is_paused = not self.is_paused
        state_func = 'pause' if self.is_paused else 'resume'
        logging.info(f"{state_func.capitalize()}ing all threads.")
        for thread in [self.audio_thread, self.monitor_thread,
                       self.stt_thread, self.translate_thread, self.tts_thread]:
            if thread:
                getattr(thread, state_func)()
        self.update_button_states()

    def update_button_states(self):
        self.start_button.setEnabled(not self.is_running)
        self.stop_button.setEnabled(self.is_running)
        self.pause_resume_button.setEnabled(self.is_running)
        if self.is_running:
            if self.is_paused:
                self.pause_resume_button.setText("▶  Tiếp tục")
            else:
                self.pause_resume_button.setText("⏸  Tạm dừng")

    @pyqtSlot(str)
    def on_thread_error(self, error_message):
        logging.error(f"An error occurred in a worker thread: {error_message}")

    @pyqtSlot(int)
    def on_translate_engine_changed(self, index):
        """LLM panel nằm ở Tab LLM riêng — không cần ẩn/hiện theo engine dịch nữa."""
        pass  # llm_panel luôn hiển thị ở Tab 2 (LLM)

    @pyqtSlot(int)
    def _on_stt_engine_changed(self, idx):
        """Ẩn/hiện Qwen3 model path field khi chọn engine Qwen3-ASR."""
        is_qwen3 = "Qwen3" in self.stt_engine_combo.currentText()
        self.qwen3_model_path_input.setVisible(is_qwen3)

    @pyqtSlot(bool)
    def on_silero_vad_toggled(self, checked: bool):
        """Ẩn/hiện Silero VAD controls và Energy VAD controls."""
        self.silero_panel.setVisible(checked)
        self.energy_panel.setVisible(not checked)
