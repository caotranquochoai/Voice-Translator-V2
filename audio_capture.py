import logging
import os
import queue
import threading
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt5.QtCore import QThread, pyqtSignal


class AudioCaptureThread(QThread):
    """
    A QThread that captures audio from a specified device and puts it into one or more queues.
    Optionally saves the raw input audio to WAV file(s) for debug / comparison.
    """
    error = pyqtSignal(str)

    # Rolling segment size: configurable, default 5 minutes
    _DEFAULT_ROLL_MINUTES = 5

    def __init__(self, output_queues, device_index, sample_rate=16000, chunk_size=1024, parent=None):
        super().__init__(parent)
        if not isinstance(output_queues, list):
            raise TypeError("output_queues must be a list of queues.")
        self.output_queues = output_queues
        self.device_index  = device_index
        self.sample_rate   = sample_rate
        self.chunk_size    = chunk_size
        self._is_running   = False
        self._is_paused    = False
        self.stream        = None

        # ── Input save state ────────────────────────────────────────────────────
        self.save_input        = False       # master flag
        self._save_dir         = ""          # target directory
        self._save_mode        = "single"    # "single" | "rolling"
        self._roll_minutes     = self._DEFAULT_ROLL_MINUTES
        self._roll_frames_max  = 0           # computed in enable_input_save()
        self._writer           = None        # soundfile.SoundFile handle
        self._writer_lock      = threading.Lock()
        self._roll_seg         = 0           # current rolling segment index
        self._roll_frames      = 0           # frames written in current segment
        self._session_ts       = ""          # timestamp string for filename prefix

    # ── Public API ────────────────────────────────────────────────────────────

    def enable_input_save(self, save_dir: str, mode: str = "single",
                          roll_minutes: int = _DEFAULT_ROLL_MINUTES):
        """
        Bật ghi raw input audio.
        Gọi TRƯỚC khi start().
        
        Args:
            save_dir:     Thư mục lưu file WAV.
            mode:         "single"  — 1 file cho toàn phiên
                          "rolling" — tự tạo file mới sau mỗi `roll_minutes` phút.
            roll_minutes: Chỉ có hiệu lực khi mode="rolling". Mặc định 5 phút.
        """
        self._save_dir        = save_dir.strip()
        self._save_mode       = mode
        self._roll_minutes    = max(1, int(roll_minutes))
        self._roll_frames_max = int(self._roll_minutes * 60 * self.sample_rate)
        self._session_ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_input       = True
        logging.info(
            f"[InputSave] Enabled: mode={mode}, dir={save_dir}, "
            f"roll_minutes={roll_minutes}"
        )

    # ── Internal writer helpers ───────────────────────────────────────────────

    def _make_filename(self) -> str:
        """Tạo đường dẫn file WAV dựa theo mode và segment index."""
        os.makedirs(self._save_dir, exist_ok=True)
        if self._save_mode == "rolling":
            fname = f"input_{self._session_ts}_{self._roll_seg:03d}.wav"
        else:
            fname = f"input_{self._session_ts}.wav"
        return os.path.join(self._save_dir, fname)

    def _open_input_writer(self):
        """Mở soundfile.SoundFile ở chế độ write streaming."""
        try:
            path = self._make_filename()
            self._writer = sf.SoundFile(
                path, mode="w",
                samplerate=self.sample_rate,
                channels=1,
                subtype="PCM_16",
            )
            logging.info(f"[InputSave] Recording → {path}")
        except Exception as e:
            logging.error(f"[InputSave] Cannot open writer: {e}")
            self._writer = None

    def _close_input_writer(self):
        """Flush và đóng file WAV đang ghi."""
        with self._writer_lock:
            if self._writer:
                try:
                    self._writer.flush()
                    self._writer.close()
                    logging.info("[InputSave] Writer closed.")
                except Exception as e:
                    logging.warning(f"[InputSave] Error closing writer: {e}")
                finally:
                    self._writer = None

    # ── QThread lifecycle ─────────────────────────────────────────────────────

    def run(self):
        """Starts the audio capture stream using a callback."""
        self._is_running   = True
        self._is_paused    = False
        self._roll_seg     = 0
        self._roll_frames  = 0
        logging.info(f"Audio capture thread started for device {self.device_index}.")

        if self.save_input and self._save_dir:
            self._open_input_writer()

        try:
            self.stream = sd.InputStream(
                samplerate = self.sample_rate,
                blocksize  = 512,   # 512 samples @ 16kHz = ~32ms, stable on Windows
                device     = self.device_index,
                channels   = 1,
                dtype      = "float32",
                callback   = self._audio_callback,
            )
            self.stream.start()
            while self._is_running:
                self.msleep(100)
        except Exception as e:
            logging.error(f"Error in audio capture stream: {e}")
            self.error.emit(f"Failed to start audio stream: {e}")
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            self._close_input_writer()
            logging.info("Audio capture thread finished.")

    def _audio_callback(self, indata, frames, time, status):
        """
        Called (from a separate C thread) for each audio block.
        Distributes audio to all queues AND writes to WAV if enabled.
        """
        if status:
            logging.warning(f"Audio callback status: {status}")

        if not self._is_paused and self._is_running:
            # ── Distribute to STT / monitor queues ───────────────────────────
            audio_data = indata.copy()
            for q in self.output_queues:
                q.put(audio_data)

            # ── Write to WAV ─────────────────────────────────────────────────
            if self.save_input and self._writer:
                with self._writer_lock:
                    if self._writer:
                        try:
                            self._writer.write(indata)
                        except Exception as e:
                            logging.warning(f"[InputSave] Write error: {e}")

                # Rolling mode: rotate file after configured interval
                if self._save_mode == "rolling":
                    self._roll_frames += frames
                    if self._roll_frames >= self._roll_frames_max:
                        self._close_input_writer()
                        self._roll_seg   += 1
                        self._roll_frames = 0
                        self._open_input_writer()

    # ── Pause / Resume / Stop ─────────────────────────────────────────────────

    def stop(self):
        """Stops the audio capture."""
        logging.info("Stopping audio capture thread.")
        self._is_running = False
        self.wait()

    def pause(self):
        """Pauses the audio capture (no data forwarded, no WAV written)."""
        logging.info("Pausing audio capture.")
        self._is_paused = True

    def resume(self):
        """Resumes the audio capture."""
        logging.info("Resuming audio capture.")
        self._is_paused = False


def get_audio_devices():
    """
    Retrieves available audio input and output devices, filtering out duplicates by name.
    Identifies potential loopback devices based on their names.
    """
    input_devices  = []
    output_devices = []
    seen_input_names  = set()
    seen_output_names = set()

    try:
        devices = sd.query_devices()
    except Exception as e:
        logging.error(f"Could not query audio devices: {e}")
        return [], []

    for i, device in enumerate(devices):
        device_name = device['name']

        if device['max_input_channels'] > 0 and device_name not in seen_input_names:
            is_loopback = ("loopback" in device_name.lower()
                           or "stereo mix" in device_name.lower())
            prefix = "[Loopback] " if is_loopback else ""
            input_devices.append({
                'id': i,
                'name': f"{prefix}{device_name}",
                'is_loopback': is_loopback,
            })
            seen_input_names.add(device_name)

        if device['max_output_channels'] > 0 and device_name not in seen_output_names:
            output_devices.append({'id': i, 'name': device_name})
            seen_output_names.add(device_name)

    return input_devices, output_devices
