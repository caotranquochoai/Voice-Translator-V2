# mixins/i18n_mixin.py
# Language switcher + full UI retranslation
from PyQt5.QtCore import pyqtSlot
from utils.i18n import tr, I18nManager


class I18nMixin:
    """Mixin xử lý đổi ngôn ngữ UI động."""

    @pyqtSlot(int)
    def _on_lang_changed(self, index: int):
        """Đổi ngôn ngữ UI và cập nhật tất cả text."""
        lang = self.lang_switcher.itemData(index)
        if lang:
            I18nManager.instance().set_lang(lang)
            self._retranslate_ui()

    def _retranslate_ui(self):
        """Cập nhật toàn bộ text UI theo ngôn ngữ hiện tại."""
        # Window title
        self.setWindowTitle(tr("app.title"))

        # Header
        self._header_title.setText(tr("app.title_short"))
        if not self.is_running:
            self.start_button.setText(tr("btn.start"))
        self.stop_button.setText(tr("btn.stop"))
        if not self.is_paused:
            self.pause_resume_button.setText(tr("btn.pause"))
        else:
            self.pause_resume_button.setText(tr("btn.resume"))
        self.clear_button.setText(tr("btn.clear"))

        # Lang switcher items (cập nhật text mà không trigger signal)
        self.lang_switcher.blockSignals(True)
        cur = self.lang_switcher.currentIndex()
        langs = [("vi", "lang.vi"), ("en", "lang.en"), ("zh", "lang.zh")]
        for i, (code, key) in enumerate(langs):
            self.lang_switcher.setItemText(i, tr(key))
        self.lang_switcher.setCurrentIndex(cur)
        self.lang_switcher.blockSignals(False)

        # Tab titles
        self.tab_widget.setTabText(0, tr("tab.basic"))
        self.tab_widget.setTabText(1, tr("tab.llm"))
        self.tab_widget.setTabText(2, tr("tab.voice"))
        self.tab_widget.setTabText(3, tr("tab.remote"))
        self.tab_widget.setTabText(4, tr("tab.audio"))

        # Tab 1 — groups
        self._grp_audio.setTitle(tr("grp.audio_device"))
        self._grp_stt.setTitle(tr("grp.stt"))
        self._grp_translate.setTitle(tr("grp.translate"))
        self._grp_vad.setTitle(tr("grp.filter_vad"))

        # Tab 2 — LLM
        self.llm_panel.setTitle(tr("grp.llm_config"))
        self.llm_reset_ctx_button.setText(tr("btn.reset_ctx"))
        self._lbl_ctx_timeout.setText(tr("lbl.context_pair"))
        self._lbl_seconds.setText(tr("lbl.seconds"))
        self.llm_profile_save_btn.setText(tr("btn.save"))
        self.llm_profile_new_btn.setText(tr("btn.add"))
        self.llm_profile_delete_btn.setText(tr("btn.delete"))
        self.llm_base_url_input.setPlaceholderText(tr("ph.llm_base_url"))
        self.llm_api_key_input.setPlaceholderText(tr("ph.llm_api_key"))
        self.llm_model_input.setPlaceholderText(tr("ph.llm_model"))
        self.llm_system_prompt_input.setPlaceholderText(tr("ph.llm_system_prompt"))

        # Tab 3 — TTS engine groups
        self._grp_gtts.setTitle(tr("grp.engine_gtts"))
        self._grp_vieneu.setTitle(tr("grp.engine_vieneu"))
        self._grp_turbo.setTitle(tr("grp.engine_turbo"))
        self._grp_omni.setTitle(tr("grp.engine_omni"))
        self._grp_clone.setTitle(tr("grp.voice_clone"))
        self._grp_openai_tts.setTitle(tr("grp.engine_openai_tts"))
        self._grp_saas.setTitle(tr("grp.engine_saas"))
        self._grp_saas_lib.setTitle(tr("grp.voice_library"))
        self._grp_saas_up.setTitle(tr("grp.upload_voice"))
        self._grp_gemini.setTitle(tr("grp.engine_gemini"))
        self._lbl_omni_clone.setText(tr("note.omni_clone"))
        self._lbl_omni_key.setText(tr("note.omni_key"))
        self._lbl_num_step.setText(tr("lbl.num_step"))
        self._lbl_workers_vn.setText(tr("lbl.workers"))
        # checkboxes
        self.use_gtts_for_vi_checkbox.setText(tr("chk.gtts"))
        self.parallel_tts_checkbox.setText(tr("chk.parallel_tts"))
        self.vieneu_turbo_checkbox.setText(tr("chk.turbo"))
        self.omnivoice_checkbox.setText(tr("chk.omnivoice"))
        self.openai_tts_checkbox.setText(tr("chk.openai_tts"))
        self.clone_voice_checkbox.setText(tr("chk.clone_voice"))
        self.saas_checkbox.setText(tr("chk.saas"))
        self.gemini_tts_checkbox.setText(tr("chk.gemini"))
        # placeholders
        self.ref_audio_input.setPlaceholderText(tr("ph.ref_audio"))
        self.ref_text_input.setPlaceholderText(tr("ph.ref_text"))
        self.turbo_clone_path_input.setPlaceholderText(tr("ph.turbo_clone"))
        self.omnivoice_url_input.setPlaceholderText(tr("ph.omni_url"))
        self.omnivoice_lang_input.setPlaceholderText(tr("ph.omni_lang"))
        self.omnivoice_api_key_input.setPlaceholderText(tr("ph.omni_api_key"))
        self.openai_tts_base_url_input.setPlaceholderText(tr("ph.openai_tts_base_url"))
        self.openai_tts_api_key_input.setPlaceholderText(tr("ph.openai_tts_api_key"))
        self.openai_tts_model_input.setPlaceholderText(tr("ph.openai_tts_model"))
        self.openai_tts_voice_input.setPlaceholderText(tr("ph.openai_tts_voice"))
        self.gemini_api_key_input.setPlaceholderText(tr("ph.gemini_api_key"))
        self.saas_url_input.setPlaceholderText(tr("ph.saas_url"))
        self.saas_api_key_input.setPlaceholderText(tr("ph.saas_api_key"))
        self.saas_lang_input.setPlaceholderText(tr("ph.saas_lang"))
        self.saas_upload_path_input.setPlaceholderText(tr("ph.saas_upload_path"))
        self.saas_upload_name_input.setPlaceholderText(tr("ph.saas_upload_name"))
        self.saas_upload_ref_text_input.setPlaceholderText(tr("ph.saas_ref_text"))
        # buttons
        self.omnivoice_test_btn.setText(tr("btn.test_omni"))
        self.openai_tts_test_btn.setText(tr("btn.test_conn"))
        self.saas_test_btn.setText(tr("btn.test_saas"))
        self.saas_voice_refresh_btn.setText(tr("btn.refresh"))
        self.saas_voice_activate_btn.setText(tr("btn.activate"))
        self.saas_voice_delete_btn.setText(tr("btn.delete"))
        self.saas_upload_lib_btn.setText(tr("btn.save_lib"))
        self.saas_upload_session_btn.setText(tr("btn.use_session"))
        self.saas_upload_browse_btn.setText(tr("btn.browse"))
        self.ref_audio_btn.setText(tr("btn.browse_file"))
        self.turbo_clone_browse_btn.setText(tr("btn.browse"))

        # Tab 1 — checkboxes / placeholders
        self.stt_cpu_checkbox.setText(tr("chk.stt_cpu"))
        self.noise_reduce_checkbox.setText(tr("chk.noise_reduce"))
        self.monitor_audio_checkbox.setText(tr("chk.monitor_audio"))
        self.use_silero_vad_checkbox.setText(tr("chk.silero_vad"))
        self.groq_key_input.setPlaceholderText(tr("ph.groq_key"))
        self.qwen3_model_path_input.setPlaceholderText(tr("ph.qwen3_path"))
        self.test_speaker_button.setText(tr("btn.test_speaker"))

        # Tab 4 — Remote Server
        self._grp_remote_conn.setTitle(tr("grp.remote_conn"))
        self._grp_hf.setTitle(tr("grp.hf"))
        self._grp_remote_clone.setTitle(tr("grp.remote_clone"))
        self.remote_stt_checkbox.setText(tr("chk.remote_stt"))
        self.remote_tts_checkbox.setText(tr("chk.remote_tts"))
        self.test_remote_button.setText(tr("btn.test_conn"))
        self.remote_url_input.setPlaceholderText(tr("ph.remote_url"))
        self.remote_api_key_input.setPlaceholderText(tr("ph.remote_api_key"))
        self.hf_token_input.setPlaceholderText(tr("ph.hf_token"))
        self.remote_voice_input.setPlaceholderText(tr("ph.remote_voice"))
        self.remote_voice_ref_text.setPlaceholderText(tr("ph.remote_ref_text"))
        self.upload_voice_button.setText(tr("btn.upload_voice"))
        self.clear_voice_button.setText(tr("btn.clear_voice"))
        self.remote_voice_browse_btn.setText(tr("btn.browse"))

        # Tab 5 — Audio
        self._grp_save_out.setTitle(tr("grp.save_output"))
        self._grp_save_in.setTitle(tr("grp.save_input"))
        self._lbl_save_input_note.setText(tr("note.save_input_fmt"))
        self.save_audio_checkbox.setText(tr("chk.save_output"))
        self.save_input_checkbox.setText(tr("chk.save_input"))
        self.save_audio_path_input.setPlaceholderText(tr("ph.save_output_path"))
        self.save_input_path_input.setPlaceholderText(tr("ph.save_input_path"))
        self.save_audio_browse_btn.setText(tr("btn.browse"))
        self.save_input_browse_btn.setText(tr("btn.browse"))
        self.save_audio_single_radio.setText(tr("radio.single_file"))
        self.save_audio_multi_radio.setText(tr("radio.multi_file"))
        self.save_input_single_radio.setText(tr("radio.single_session"))
        self.save_input_rolling_radio.setText(tr("radio.rolling"))
        self.save_input_roll_spinbox.setSuffix(tr("spin.roll_suffix"))

        # STT engine items
        self.stt_engine_combo.blockSignals(True)
        cur_stt = self.stt_engine_combo.currentIndex()
        self.stt_engine_combo.clear()
        self.stt_engine_combo.addItems([
            tr("stt.faster_whisper"),
            tr("stt.hf_whisper"),
            tr("stt.groq"),
            tr("stt.qwen3"),
        ])
        self.stt_engine_combo.setCurrentIndex(cur_stt)
        self.stt_engine_combo.blockSignals(False)

        # Translate engine items
        self.translate_engine_combo.blockSignals(True)
        cur_tr = self.translate_engine_combo.currentIndex()
        self.translate_engine_combo.clear()
        self.translate_engine_combo.addItems([tr("tts.google"), tr("tts.llm")])
        self.translate_engine_combo.setCurrentIndex(cur_tr)
        self.translate_engine_combo.blockSignals(False)

        # VAD device items
        self.vad_device_combo.blockSignals(True)
        cur_vad = self.vad_device_combo.currentIndex()
        self.vad_device_combo.clear()
        self.vad_device_combo.addItems([tr("vad.cpu"), tr("vad.gpu")])
        self.vad_device_combo.setCurrentIndex(cur_vad)
        self.vad_device_combo.blockSignals(False)

        # Turbo device items
        self.vieneu_turbo_device_combo.blockSignals(True)
        cur_td = self.vieneu_turbo_device_combo.currentIndex()
        self.vieneu_turbo_device_combo.clear()
        self.vieneu_turbo_device_combo.addItems([tr("turbo.cpu"), tr("turbo.gpu")])
        self.vieneu_turbo_device_combo.setCurrentIndex(cur_td)
        self.vieneu_turbo_device_combo.blockSignals(False)

        # Text display groups + areas
        self._grp_stt_output.setTitle(tr("grp.stt_output"))
        self._grp_trans_output.setTitle(tr("grp.trans_output"))
        self.stt_text_edit.setPlaceholderText(tr("txt.stt_placeholder"))
        self.translation_text_edit.setPlaceholderText(tr("txt.trans_placeholder"))

        # Log panel & footer
        self.log_panel.setTitle(tr("grp.log"))
        self._footer_author.setText(tr("footer.author"))
        visible = self.log_panel.isVisible()
        self.log_toggle_btn.setText(tr("btn.hide_log") if visible else tr("btn.show_log"))
        self.contact_button.setText(tr("btn.facebook"))
