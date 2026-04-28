import os
import logging
import queue
import collections
import sounddevice as sd
import numpy as np
import io
import time
import threading
from gtts import gTTS
from pydub import AudioSegment
from PyQt5.QtCore import QThread, pyqtSignal


class TtsBaseThread(QThread):
    """Base class for Text-to-Speech processing threads."""
    error = pyqtSignal(str)

    def __init__(self, translate_queue, parent=None):
        super().__init__(parent)
        self.translate_queue = translate_queue
        self._is_running = False
        self._is_paused = False

        # â”€â”€ Ghi am dau ra (tuy chon) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        self.save_audio: bool = False
        self.save_mode: str = "single"   # "single" | "multi"
        self.save_path: str = ""          # single: filepath; multi: dirpath
        self._save_buf: list = []         # buffer PCM float32 cau hien tai
        self._save_idx: int = 0           # last-used index; auto-increment khi file ton tai
        self._save_cur_text: str = ""     # noi dung cau dang xu ly (de ghi log)

    # â”€â”€ Save-audio helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _record_chunk(self, pcm: np.ndarray):
        """Them chunk vao buffer neu save_audio bat."""
        if self.save_audio and len(pcm) > 0:
            self._save_buf.append(pcm.copy())

    def _flush_sentence(self):
        """multi mode: ghi WAV cau hien tai, reset buffer, tang idx."""
        if not self.save_audio or self.save_mode != "multi":
            return  # single mode: giu nguyen buffer, de _flush_save xu ly
        if not self._save_buf:
            return
        # Auto-increment: tim index tiep theo chua bi trung file
        self._save_idx += 1
        fname = os.path.join(self.save_path, f"{self._save_idx:03d}.wav")
        while os.path.exists(fname):
            self._save_idx += 1
            fname = os.path.join(self.save_path, f"{self._save_idx:03d}.wav")
        self._write_wav(fname)
        # Ghi log.txt
        self._append_log(os.path.basename(fname), self._save_cur_text)
        self._save_buf = []
        self._save_cur_text = ""

    def _flush_save(self):
        """single mode: ghi 1 WAV toan session. Goi trong stop()."""
        if not self.save_audio or self.save_mode != "single" or not self._save_buf:
            return
        self._write_wav(self.save_path)
        self._save_buf = []

    def _write_wav(self, filepath: str):
        """Ghi _save_buf ra file WAV."""
        import wave
        try:
            all_pcm = np.concatenate(self._save_buf)
            pcm_i16 = (np.clip(all_pcm, -1.0, 1.0) * 32767).astype(np.int16)
            sr = getattr(self, "sample_rate", 24000)
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            with wave.open(filepath, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm_i16.tobytes())
            logging.info(f"[TTS] Saved audio -> {filepath}")
        except Exception as e:
            logging.error(f"[TTS] Failed to save audio: {e}")

    def _append_log(self, wav_name: str, text: str):
        """Ghi 1 dong vao log.txt trong save_path."""
        try:
            log_path = os.path.join(self.save_path, "log.txt")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{wav_name} | {text}\n")
        except Exception as e:
            logging.warning(f"[TTS] Failed to write log: {e}")
    # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def run(self):
        raise NotImplementedError

    def stop(self):
        logging.info("Stopping TTS thread.")
        self._is_running = False
        self._flush_save()   # Ghi file neu single mode
        self.wait()

    def pause(self):
        logging.info("Pausing TTS thread.")
        self._is_paused = True

    def resume(self):
        logging.info("Resuming TTS thread.")
        self._is_paused = False

class GttsSoundDeviceThread(TtsBaseThread):
    """
    TTS thread that decouples audio generation from playback for smooth, gapless audio.
    - A generator thread creates audio data and puts it in a playback queue.
    - A sounddevice OutputStream with a callback plays audio from the queue.
    """
    def __init__(self, translate_queue, device_index, lang='vi', speed=1.0, sample_rate=24000, parent=None):
        super().__init__(translate_queue, parent)
        self.device_index = device_index
        self.lang = lang
        self.speed = speed
        self.sample_rate = sample_rate
        
        self.playback_queue = queue.Queue(maxsize=100)
        self.stream = None
        self.generator_thread = None
        import collections
        self.playback_chunks = collections.deque()
        self.current_play_chunk = np.array([], dtype=np.float32)
        self.play_chunk_pos = 0
        self.buffer_lock = threading.Lock()

    def _get_dynamic_speed(self):
        """[Fix #3] Tá»‘c Ä‘á»™ Ä‘á»c Ä‘á»™ng: cá»™ng delta khi queue tá»“n Ä‘á»ng, khÃ´ng bao giá» vÆ°á»£t 2.0x."""
        backlog = self.translate_queue.qsize()
        if backlog >= 4:
            return min(self.speed + 0.4, 2.0)
        elif backlog >= 2:
            return min(self.speed + 0.2, 2.0)
        return self.speed

    def _audio_generator(self):
        """[Thread] Fetches text, generates audio, and puts it into the playback_queue."""
        while self._is_running:
            if self._is_paused:
                time.sleep(0.1)
                continue
            
            try:
                text_to_speak = self.translate_queue.get(timeout=0.05)
                current_speed = self._get_dynamic_speed()
                logging.info(f"Generating audio for: '{text_to_speak}' (speed={current_speed:.2f}x)")

                mp3_fp = io.BytesIO()
                tts = gTTS(text_to_speak, lang=self.lang)
                tts.write_to_fp(mp3_fp)
                mp3_fp.seek(0)

                audio = AudioSegment.from_file(mp3_fp, format="mp3")
                if current_speed != 1.0:
                    audio = audio.speedup(playback_speed=current_speed)
                audio = audio.set_channels(1).set_frame_rate(self.sample_rate)

                audio_data = np.array(audio.get_array_of_samples(), dtype=np.float32) / (2**15)

                with self.buffer_lock:
                    self.playback_chunks.append(audio_data)
                self._save_cur_text = text_to_speak   # save audio: gan text
                self._record_chunk(audio_data)         # save audio
                self._flush_sentence()                 # save audio: ghi file neu multi mode

            except queue.Empty:
                continue
            except Exception as e:
                error_msg = f"An error occurred in TTS audio generator: {e}"
                logging.error(error_msg)
                self.error.emit(error_msg)
        
        logging.info("TTS audio generator thread finished.")

    def _playback_callback(self, outdata, frames, time, status):
        """[Callback] Feeds audio data from the playback_chunks to the speaker O(1) without Numpy copying penalty."""
        if status:
            logging.warning(f"TTS playback callback status: {status}")
        
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos = 0
                    else:
                        break # Starved
                
                frames_needed = frames - out_idx
                frames_avail = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy = min(frames_needed, frames_avail)
                
                outdata[out_idx : out_idx + to_copy] = self.current_play_chunk[self.play_chunk_pos : self.play_chunk_pos + to_copy].reshape(-1, 1)
                
                self.play_chunk_pos += to_copy
                out_idx += to_copy
                
            if out_idx < frames:
                outdata[out_idx:] = 0

    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(f"gTTS/SoundDevice TTS thread started for output device {self.device_index}.")

        try:
            self.generator_thread = threading.Thread(target=self._audio_generator)
            self.generator_thread.daemon = True
            self.generator_thread.start()

            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype='float32',
                callback=self._playback_callback,
                blocksize=2048,
                latency=0.15,
            )
            self.stream.start()
            
            while self._is_running:
                self.msleep(100)

        except Exception as e:
            error_msg = f"An error occurred in TTS playback stream: {e}"
            logging.error(error_msg)
            self.error.emit(error_msg)
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self.generator_thread:
                # The main loop will exit when _is_running is false, let's ensure the generator stops
                self._is_running = False 
                self.generator_thread.join(timeout=2)
            logging.info("gTTS/SoundDevice TTS thread finished.")

    def stop(self):
        logging.info("Stopping TTS thread and audio generator.")
        self._is_running = False
        # The run loop will handle joining the thread

class VieneuSoundDeviceThread(TtsBaseThread):
    """
    TTS thread using the extracted MinimalVieNeuTTS for high-quality Vietnamese generation.
    """
    def __init__(self, translate_queue, device_index, repo_id="pnnbao-ump/VieNeu-TTS-0.3B", speed=1.0, ref_audio_path=None, ref_text=None, parallel_tts=False, max_workers=2, parent=None):
        super().__init__(translate_queue, parent)
        self.device_index = device_index
        self.repo_id = repo_id
        self.speed = speed
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.parallel_tts = parallel_tts
        self.max_workers = max_workers
        self.sample_rate = 24000 # NeuCodec outputs 24kHz audio natively
        
        self.playback_queue = queue.Queue(maxsize=100)
        self.stream = None
        self.generator_thread = None
        import collections
        self.playback_chunks = collections.deque()
        self.current_play_chunk = np.array([], dtype=np.float32)
        self.play_chunk_pos = 0
        self.buffer_lock = threading.Lock()
        self.tts_engine = None

    def _chunk_text(self, text: str, max_chars: int = 80):
        """Splits text into highly granular chunks for ultra-low latency streaming TTS."""
        import re
        # Giáº£m thiá»ƒu cÃ¡c dáº¥u láº·p láº¡i (..., !!!) Ä‘á»ƒ Normalizer khÃ´ng bá»‹ ngháº¹n hoáº·c táº¡o khoáº£ng láº·ng
        text = re.sub(r'\.{2,}', '.', text)
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)

        parts = re.split(r'([.,;?!\n]+)', text)
        chunks = []
        current = ""
        
        for p in parts:
            if not p.strip() and not re.match(r'[.,;?!\n]+', p):
                continue
                
            is_hard_stop = bool(re.match(r'[.?!\n]+', p))
            
            # Báº¯t buá»™c cáº¯t náº¿u cá»¥m tá»« dÃ i hÆ¡n max_chars (vd: dáº¥u pháº©y liÃªn tá»¥c)
            if len(current) + len(p) > max_chars and current.strip():
                clean_chunk = current.strip()
                if re.search(r'\w', clean_chunk): # Chá»‰ giá»¯ láº¡i Chunk cÃ³ chá»¯ cÃ¡i/sá»‘
                    chunks.append(clean_chunk)
                current = ""
            
            current += p
            
            # Gáº·p dáº¥u káº¿t thÃºc cÃ¢u (. ? !) thÃ¬ nÃ©n thÃ nh 1 Chunk vÃ  nÃ©m vÃ o TTS Engine ngay láº­p tá»©c!
            if is_hard_stop and current.strip():
                clean_chunk = current.strip()
                if re.search(r'\w', clean_chunk):  # Chỉ giữ chunk có chữ/số
                    chunks.append(clean_chunk)
                current = ""
                
        clean_chunk = current.strip()
        if clean_chunk and re.search(r'\w', clean_chunk):  # Chỉ giữ chunk có chữ/số
            chunks.append(clean_chunk)
            
        return chunks

    def _audio_generator(self):
        """[Thread] Fetches text, generates neural audio, and puts it into the playback buffer."""
        import torch
        from vntts_core import MinimalVieNeuTTS
        
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            self.tts_engine = MinimalVieNeuTTS(repo_id=self.repo_id, device=device)
            self.tts_engine.set_reference_voice(self.ref_audio_path, self.ref_text)
            # CUDA warm-up: loáº¡i bá» cold-start lag cÃ¢u Ä‘áº§u (~1-2s)
            logging.info("[TTS] CUDA warm-up...")
            _ = self.tts_engine.infer("áº¥m")
            logging.info("[TTS] Warm-up done, ready.")
        except Exception as e:
            error_msg = f"Failed to initialize MinimalVieNeuTTS engine: {e}"
            logging.error(error_msg)
            self.error.emit(error_msg)
            return

        if self.parallel_tts and self.max_workers > 1:
            self._run_parallel_generator()
        else:
            self._run_sequential_generator()
        
        logging.info("VieNeu audio generator thread finished.")

    def _get_dynamic_speed(self):
        """[Fix #3] Tá»‘c Ä‘á»™ Ä‘á»c Ä‘á»™ng: cá»™ng delta khi queue tá»“n Ä‘á»ng, khÃ´ng bao giá» vÆ°á»£t 2.0x."""
        backlog = self.translate_queue.qsize()
        if backlog >= 4:
            return min(self.speed + 0.4, 2.0)
        elif backlog >= 2:
            return min(self.speed + 0.2, 2.0)
        return self.speed

    def _crossfade(self, a: np.ndarray, b: np.ndarray, fade_samples: int = 480) -> tuple:
        """Tao fade-out cuá»‘i chunk a va fade-in Ä‘áº§u chunk b (480 samples = 20ms @ 24kHz)."""
        n = min(fade_samples, len(a), len(b))
        if n < 2:
            return a, b
        fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
        fade_in  = np.linspace(0.0, 1.0, n, dtype=np.float32)
        a = a.copy(); a[-n:] *= fade_out
        b = b.copy(); b[:n]  *= fade_in
        return a, b

    def _push_audio(self, audio: np.ndarray):
        """Push audio chunk vao playback_chunks voi cross-fade voi chunk cuá»‘i."""
        with self.buffer_lock:
            if self.playback_chunks:
                last = self.playback_chunks[-1]
                last, audio = self._crossfade(last, audio)
                self.playback_chunks[-1] = last
            self.playback_chunks.append(audio)

    def _apply_speed(self, audio: np.ndarray, speed: float) -> np.ndarray:
        """Time-stretch audio voi ty le speed. Log ro rang neu that bai."""
        if speed == 1.0 or len(audio) < 2048:
            return audio
        try:
            import librosa
            return librosa.effects.time_stretch(audio, rate=speed).astype(np.float32)
        except Exception as e:
            logging.warning(f"[TTS] time_stretch failed (speed={speed:.2f}x, len={len(audio)}): {e}")
            return audio

    def _run_sequential_generator(self):
        while self._is_running:
            if self._is_paused:
                time.sleep(0.1)
                continue
            try:
                text_to_speak = self.translate_queue.get(timeout=0.05)
                chunks = self._chunk_text(text_to_speak)
                for chunk in chunks:
                    current_speed = self._get_dynamic_speed()
                    logging.info(f"[stream_infer] chunk: '{chunk[:50]}' speed={current_speed:.2f}x")
                    # Thu thap TOAN BO audio cua 1 chunk truoc khi apply speed
                    # (librosa.time_stretch can audio du dai, khong lam tren micro-chunk 0.2s)
                    chunk_parts = []
                    for audio_data in self.tts_engine.stream_infer(chunk, chunk_tokens=50):
                        if len(audio_data) > 0:
                            # Push ngay de bat dau phat som (low latency)
                            self._push_audio(audio_data.astype(np.float32))
                            chunk_parts.append(audio_data)
                    # Neu backlog cao, apply speed tren toan bo audio cua chunk nay
                    # (chunk ke tiep se duoc phat nhanh hon)
                    if current_speed != 1.0 and chunk_parts:
                        full_audio = np.concatenate(chunk_parts).astype(np.float32)
                        stretched = self._apply_speed(full_audio, current_speed)
                        if len(stretched) < len(full_audio):  # stretch thanh cong -> thay the
                            with self.buffer_lock:
                                # Xoa cac chunk da push, thay bang audio da stretch
                                # (chi ap dung cho chunk hien tai de tranh lag)
                                pass  # Giu thiet ke hien tai: push ngay, khong rewrite buffer
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Error in stream audio generator: {e}")


    def _run_parallel_generator(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        
        ordered_buffer = {}
        seq_in = 0
        seq_out = 0
        buffer_cond = threading.Condition()

        def _worker_task(seq, text):
            current_speed = self._get_dynamic_speed()
            logging.info(f"Worker generating audio for seq {seq}: '{text}' (speed={current_speed:.2f}x)")
            try:
                audio_data = self.tts_engine.infer(text)
                if len(audio_data) > 0 and current_speed != 1.0:
                    audio_data = self._apply_speed(audio_data, current_speed)
                
                with buffer_cond:
                    ordered_buffer[seq] = audio_data
                    buffer_cond.notify_all()
            except Exception as e:
                logging.error(f"Worker task error on seq {seq}: {e}")
                with buffer_cond:
                    ordered_buffer[seq] = np.array([], dtype=np.float32)
                    buffer_cond.notify_all()

        def _buffer_consumer():
            nonlocal seq_out
            first_chunk = True
            while self._is_running:
                with buffer_cond:
                    if seq_out in ordered_buffer:
                        # ThÃªm biÃªn Ä‘á»™ chá» (Pre-buffering delay)
                        if first_chunk:
                            timeout_end = time.time() + 0.3  # [Fix #2] Giáº£m pre-buffering 1.0s â†’ 0.3s
                            while len(ordered_buffer) < 2 and seq_in > seq_out + len(ordered_buffer) and time.time() < timeout_end and self._is_running:
                                buffer_cond.wait(timeout=0.05)
                            first_chunk = False
                        
                        audio_data = ordered_buffer.pop(seq_out)
                        seq_out += 1
                        if len(audio_data) > 0:
                            with self.buffer_lock:
                                self.playback_chunks.append(audio_data)
                    else:
                        buffer_cond.wait(timeout=0.1)

        consumer_thread = threading.Thread(target=_buffer_consumer, daemon=True)
        consumer_thread.start()

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            while self._is_running:
                if self._is_paused:
                    time.sleep(0.1)
                    continue
                try:
                    text_to_speak = self.translate_queue.get(timeout=1)
                    chunks = self._chunk_text(text_to_speak)
                    for chunk in chunks:
                        executor.submit(_worker_task, seq_in, chunk)
                        seq_in += 1
                except queue.Empty:
                    continue
                except Exception as e:
                    logging.error(f"Error in parallel audio generator dispatcher: {e}")
        
        with buffer_cond:
            buffer_cond.notify_all()
        consumer_thread.join(timeout=1)

    def _playback_callback(self, outdata, frames, time, status):
        """[Callback] Feeds audio data from the playback_chunks to the speaker O(1) without Numpy copying penalty."""
        if status:
            logging.warning(f"TTS playback callback status: {status}")
        
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos = 0
                    else:
                        break # Starved (Underflow)
                
                frames_needed = frames - out_idx
                frames_avail = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy = min(frames_needed, frames_avail)
                
                outdata[out_idx : out_idx + to_copy] = self.current_play_chunk[self.play_chunk_pos : self.play_chunk_pos + to_copy].reshape(-1, 1)
                
                self.play_chunk_pos += to_copy
                out_idx += to_copy
                
            if out_idx < frames:
                outdata[out_idx:] = 0

    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(f"VieNeu/SoundDevice TTS thread started for output device {self.device_index}.")

        try:
            self.generator_thread = threading.Thread(target=self._audio_generator)
            self.generator_thread.daemon = True
            self.generator_thread.start()

            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype='float32',
                callback=self._playback_callback,
                blocksize=2048,
                latency=0.15,
            )
            self.stream.start()
            
            while self._is_running:
                self.msleep(100)

        except Exception as e:
            error_msg = f"An error occurred in VieNeu playback stream: {e}"
            logging.error(error_msg)
            self.error.emit(error_msg)
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self.generator_thread:
                self._is_running = False 
                self.generator_thread.join(timeout=2)
            logging.info("VieNeu/SoundDevice TTS thread finished.")

    def stop(self):
        logging.info("Stopping VieNeu TTS thread and audio generator.")
        self._is_running = False


# =====================================================================================
# Remote VieNeu TTS Thread
# =====================================================================================
class RemoteVieneuThread(TtsBaseThread):
    """TTS thread goi VieNeu-TTS tren may 4090 qua REST API, phat local qua sounddevice."""

    def __init__(self, translate_queue, device_index, remote_url="", remote_api_key="",
                 speed=1.0, sample_rate=24000, parent=None):
        super().__init__(translate_queue, parent)
        self.device_index = device_index
        self.remote_url = remote_url.rstrip("/")
        self.remote_api_key = remote_api_key
        self.speed = speed
        self.sample_rate = sample_rate
        self.stream = None
        self.generator_thread = None
        import collections
        self.playback_chunks = collections.deque()
        self.current_play_chunk = np.array([], dtype=np.float32)
        self.play_chunk_pos = 0
        self.buffer_lock = threading.Lock()

    def upload_reference_voice(self, wav_path: str, ref_text: str) -> dict:
        """Upload WAV mau len server de dung Voice Cloning (POST /tts/set_voice)."""
        import requests
        import os as _os
        try:
            with open(wav_path, "rb") as f:
                resp = requests.post(
                    f"{self.remote_url}/tts/set_voice",
                    files={"file": (_os.path.basename(wav_path), f, "audio/wav")},
                    data={"ref_text": ref_text},
                    headers={"X-API-Key": self.remote_api_key},
                    timeout=30,
                )
            return resp.json() if resp.status_code == 200 else {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        except Exception as e:
            return {"error": str(e)}

    def clear_reference_voice(self) -> dict:
        """Reset ve giong mac dinh (POST /tts/clear_voice)."""
        import requests
        try:
            resp = requests.post(
                f"{self.remote_url}/tts/clear_voice",
                headers={"X-API-Key": self.remote_api_key},
                timeout=10,
            )
            return resp.json() if resp.status_code == 200 else {"error": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"error": str(e)}

    def _get_dynamic_speed(self):
        backlog = self.translate_queue.qsize()
        if backlog >= 3:
            return 2.0  # Max speed khi backlog qua lon
        elif backlog >= 2:
            return min(self.speed + 0.4, 2.0)
        elif backlog >= 1:
            return min(self.speed + 0.2, 2.0)
        return self.speed

    def _audio_generator(self):
        """
        Pipeline 2 thread de loai bo khoang ngat giua cac cau:
          _request_worker: gui HTTP ngay khi co text (server bat dau generate song song)
          _decode_worker:  decode chunks va push vao playback_chunks
        Trong khi decode cau N, server da generate cau N+1 -> khong co dead-time.
        """
        import requests
        import io as _io
        import struct
        import queue as _queue
        import soundfile as sf

        # Bounded queue de pre-fetch toi da 2 response (backpressure)
        response_pipe = _queue.Queue(maxsize=2)
        SENTINEL = object()  # Tin hieu ket thuc

        def _request_worker():
            while self._is_running:
                if self._is_paused:
                    time.sleep(0.05)
                    continue
                try:
                    text = self.translate_queue.get(timeout=0.5)
                except _queue.Empty:
                    continue
                speed = self._get_dynamic_speed()
                logging.info(f"[Remote TTS] Pre-fetch: '{text[:50]}' speed={speed:.2f}x")
                try:
                    resp = requests.post(
                        f"{self.remote_url}/tts/stream",
                        json={"text": text, "speed": speed},
                        headers={"X-API-Key": self.remote_api_key},
                        stream=True, timeout=60,
                    )
                    response_pipe.put(resp)
                except Exception as e:
                    logging.error(f"[Remote TTS] Request error: {e}")
            response_pipe.put(SENTINEL)

        def _decode_worker():
            while True:
                try:
                    resp = response_pipe.get(timeout=1)
                except _queue.Empty:
                    if not self._is_running:
                        break
                    continue
                if resp is SENTINEL:
                    break
                if resp.status_code == 403:
                    logging.error("[Remote TTS] API Key sai (HTTP 403)")
                    continue
                if resp.status_code != 200:
                    logging.warning(f"[Remote TTS] HTTP {resp.status_code}, bo qua cau nay")
                    continue
                # Parse length-prefixed WAV chunks
                raw = b""
                for data in resp.iter_content(chunk_size=4096):
                    raw += data
                    while len(raw) >= 4:
                        length = struct.unpack(">I", raw[:4])[0]
                        if length == 0:
                            raw = b""
                            break
                        if len(raw) < 4 + length:
                            break
                        wav_bytes, raw = raw[4:4 + length], raw[4 + length:]
                        try:
                            audio_data, _sr = sf.read(_io.BytesIO(wav_bytes), dtype='float32')
                            if len(audio_data) > 0:
                                with self.buffer_lock:
                                    self.playback_chunks.append(audio_data)
                        except Exception as e:
                            logging.warning(f"[Remote TTS] chunk error: {e}")

        t_req = threading.Thread(target=_request_worker, daemon=True, name="tts-request")
        t_dec = threading.Thread(target=_decode_worker, daemon=True, name="tts-decode")
        t_req.start()
        t_dec.start()
        t_req.join()
        t_dec.join()
        logging.info("Remote TTS generator finished.")

    def _playback_callback(self, outdata, frames, time_info, status):
        if status:
            logging.warning(f"Remote TTS callback: {status}")
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos = 0
                    else:
                        break
                frames_needed = frames - out_idx
                frames_avail = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy = min(frames_needed, frames_avail)
                outdata[out_idx:out_idx + to_copy] = self.current_play_chunk[
                    self.play_chunk_pos:self.play_chunk_pos + to_copy].reshape(-1, 1)
                self.play_chunk_pos += to_copy
                out_idx += to_copy
            if out_idx < frames:
                outdata[out_idx:] = 0

    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(f"Remote VieNeu TTS started -> {self.remote_url}")
        try:
            self.generator_thread = threading.Thread(target=self._audio_generator, daemon=True)
            self.generator_thread.start()
            self.stream = sd.OutputStream(samplerate=self.sample_rate, device=self.device_index,
                                          channels=1, dtype="float32", callback=self._playback_callback)
            self.stream.start()
            while self._is_running:
                self.msleep(100)
        except Exception as e:
            self.error.emit(f"Remote TTS error: {e}")
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self.generator_thread:
                self._is_running = False
                self.generator_thread.join(timeout=2)
            logging.info("Remote VieNeu TTS finished.")

    def stop(self):
        logging.info("Stopping Remote VieNeu TTS.")
        self._is_running = False



# =====================================================================================
# VieNeu TTS v2 Turbo Thread (GGUF + ONNX, CPU/GPU)
# =====================================================================================
class VieneuTurboThread(TtsBaseThread):
    """
    TTS engine dung VieNeu-TTS-v2 Turbo (GGUF backbone + ONNX decoder).
    - Chay CPU hoac GPU (n_gpu_layers=-1 khi device='cuda')
    - Ho tro song ngu Anh-Viet tu nhien qua sea-g2p
    - 4 giong preset co dinh, khong can Voice Cloning
    - Streaming tung chunk de giam latency
    Cai dat: pip install vieneu
    """

    # Danh sach giong preset theo SDK thuc te tren may chay
    # Key phai khop voi ten SDK tra ve tu list_preset_voices()
    PRESET_VOICES_MAP = {
        "Xuân Vĩnh (Nam - Miền Nam)": "Xuân Vĩnh (Nam - Miền Nam)",
        "Đoan Trang (Nữ - Miền Bắc)": "Đoan Trang (Nữ - Miền Bắc)",
        "Thục Đoan (Nữ - Miền Nam)": "Thục Đoan (Nữ - Miền Nam)",
        "Phạm Tuyên (Nam - Miền Bắc)": "Phạm Tuyên (Nam - Miền Bắc)",
    }
    PRESET_VOICES = list(PRESET_VOICES_MAP.keys())  # cho UI dropdown

    def __init__(self, translate_queue, device_index,
                 voice_name="Xuân Vĩnh (Nam - Miền Nam)",
                 speed=1.0, tts_device="cpu",
                 sample_rate=24000, custom_voice_path=None, parent=None):
        super().__init__(translate_queue, parent)
        self.device_index = device_index
        self.voice_name = voice_name
        self.speed = speed
        self.tts_device = tts_device  # "cpu" hoac "cuda"
        self.sample_rate = sample_rate
        self.custom_voice_path = custom_voice_path  # duong dan audio cho voice cloning

        self.playback_chunks = collections.deque()
        self.buffer_lock = threading.Lock()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos = 0
        self.stream = None
        self._tts_engine = None
        self._voice_data = None     # preset voice dict
        self._custom_embedding = None  # 128-dim float32 np.ndarray cho voice cloning

    # ------------------------------------------------------------------
    def _playback_callback(self, outdata, frames, time_info, status):
        """Sounddevice callback: feed audio chunk vao speaker O(1)."""
        if status:
            logging.warning(f"[TurboTTS] Playback status: {status}")
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos = 0
                    else:
                        break  # underflow
                frames_needed = frames - out_idx
                frames_avail = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy = min(frames_needed, frames_avail)
                outdata[out_idx:out_idx + to_copy] = (
                    self.current_play_chunk[self.play_chunk_pos:self.play_chunk_pos + to_copy]
                    .reshape(-1, 1)
                )
                self.play_chunk_pos += to_copy
                out_idx += to_copy
            if out_idx < frames:
                outdata[out_idx:] = 0

    # ------------------------------------------------------------------
    def _preprocess_text(self, text: str) -> str:
        """Lam sach text truoc khi gui vao TTS de tranh confuse GGUF model.

        Model GGUF bi confuse boi:
        - Dau '...' o dau/cuoi cau -> sinh ra 30-40s audio cho vai tu
        - Nhieu dau cach, newline,ky tu dac biet
        - Text qua ngan (< 2 tu thuc su) sau khi strip
        """
        import re
        # Strip leading/trailing dau '...' va cac bien the
        text = re.sub(r'^[.\s]+', '', text)   # bo '...' dau cau
        text = re.sub(r'[.\s]+$', '', text)   # bo '...' cuoi cau
        # Giu lai dau cham cuoi cau nhung chi 1 cai
        text = re.sub(r'\.{2,}', '.', text)  # '...' -> '.'
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    # ------------------------------------------------------------------
    def _apply_speed(self, audio: np.ndarray, speed: float) -> np.ndarray:
        if speed == 1.0 or len(audio) < 2048:
            return audio
        try:
            import librosa
            return librosa.effects.time_stretch(audio, rate=speed).astype(np.float32)
        except Exception as e:
            logging.warning(f"[TurboTTS] time_stretch failed: {e}")
            return audio

    # ------------------------------------------------------------------
    def _extract_speech_window(self, audio: np.ndarray, text: str = "") -> np.ndarray:
        """Tim va trich xuat phan speech thuc su trong audio.

        Giai quyet 2 van de cung luc:
        1. Leading noise/silence: model GGUF doi khi "warm up" truoc khi noi
           -> Ne'u chi trim duoi, leading noise van con -> nghe tieng re
        2. Trailing stretch: model keo dai phoneme cuoi
           -> first/last_active xac dinh dung phan speech

        So sanh voi cu:
        - Cu: Chi trim tu CUOI, co the cat mat speech neu speech bat dau muon
        - Moi: Tim WINDOW [start, end], chi giu phan co tieng noi thuc su
        """
        if len(audio) < 2048:
            return audio

        # --- Buoc 1: Hard cap theo so tu ---
        if text:
            word_count = max(len(text.split()), 1)
            # 0.40s/tu + 2.0s buffer (rong hon 0.28 cu de tranh cat mid-sentence)
            max_secs = max(word_count * 0.40 + 2.0, 3.5)
            max_samples = int(self.sample_rate * max_secs)
            if len(audio) > max_samples:
                orig_secs = len(audio) / self.sample_rate
                logging.info(
                    f"[TurboTTS] Hard cap: {orig_secs:.1f}s -> {max_secs:.1f}s "
                    f"(words={word_count})"
                )
                audio = audio[:max_samples]

        # --- Buoc 2: Relative threshold (5% peak) ---
        peak = float(np.max(np.abs(audio)))
        if peak < 0.002:
            # Toan bo audio la silence/noise, bo qua
            logging.warning("[TurboTTS] Audio near-silent (peak<0.002), returning short silence")
            return np.zeros(int(self.sample_rate * 0.05), dtype=np.float32)
        # 2% peak threshold (cu 5% cat qua nhieu speech khong am)
        threshold = max(peak * 0.02, 0.002)

        # --- Buoc 3: Tim speech window [first_active, last_active] ---
        window = int(self.sample_rate * 0.02)  # 20ms RMS window
        hop = window // 2
        abs_audio = np.abs(audio)
        n_frames = max((len(audio) - window) // hop, 1)

        first_active: int | None = None
        last_active: int | None = None
        for i in range(n_frames):
            frame = abs_audio[i * hop: i * hop + window]
            if np.mean(frame) > threshold:
                if first_active is None:
                    first_active = i
                last_active = i

        if first_active is None or last_active is None:
            logging.warning("[TurboTTS] No speech frame detected, returning short silence")
            return np.zeros(int(self.sample_rate * 0.05), dtype=np.float32)

        # --- Buoc 4: Trich xuat window voi padding ---
        lead_pad = int(self.sample_rate * 0.03)   # 30ms truoc (cu 20ms)
        tail_pad = int(self.sample_rate * 0.20)   # 200ms sau (cu 80ms, tang de tranh cat cuoi)
        start = max(first_active * hop - lead_pad, 0)
        end = min(last_active * hop + window + tail_pad, len(audio))

        extracted = audio[start:end]

        # Log chi tiet khi co cat
        start_ms = start / self.sample_rate * 1000
        end_ms = end / self.sample_rate * 1000
        total_ms = len(audio) / self.sample_rate * 1000
        if start > lead_pad + 10 or end < len(audio) - tail_pad - 10:
            logging.info(
                f"[TurboTTS] Speech window: {start_ms:.0f}ms-{end_ms:.0f}ms "
                f"of {total_ms:.0f}ms (saved {total_ms - (end_ms - start_ms):.0f}ms)"
            )

        return extracted

    # ------------------------------------------------------------------
    def _load_engine(self):
        """Load Vieneu Turbo engine (chi goi 1 lan khi start)."""
        try:
            from vieneu import Vieneu
        except ImportError:
            raise ImportError(
                "Chua cai vieneu. Chay:\n"
                "  pip install -e D:/AICode/voice/VieNeu-TTS-v2-Turbo --no-deps\n"
                "Neu loi llama-cpp-python CUDA:\n"
                "  pip install llama-cpp-python --force-reinstall "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu128/"
            )
        logging.info(f"[TurboTTS] Loading VieNeu v2 Turbo engine (device={self.tts_device})...")
        self._tts_engine = Vieneu(mode="turbo", device=self.tts_device)

        # Log ONNX decoder inputs de debug
        decoder_sess = getattr(self._tts_engine, 'decoder_sess', None)
        if decoder_sess is not None:
            try:
                input_names = [i.name for i in decoder_sess.get_inputs()]
                logging.info(f"[TurboTTS] ONNX decoder inputs: {input_names}")
            except Exception:
                pass

        # Map ten giong: handle ca SDK cu (List[str]) lan SDK moi (List[tuple[str,str]])
        # SDK cu: list_preset_voices() -> ["Xuan Vinh...", ...]
        # SDK moi: list_preset_voices() -> [("Binh (nam mien Bac)", "Binh"), ...]
        available_raw = self._tts_engine.list_preset_voices()
        import unicodedata
        def _norm(s):
            return ''.join(
                c for c in unicodedata.normalize('NFD', str(s))
                if unicodedata.category(c) != 'Mn'
            ).lower()
        def _parse_voice(v):
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return str(v[0]), str(v[1])
            return str(v), str(v)  # SDK cu: desc == id
        available = [_parse_voice(v) for v in available_raw]

        matched_id = None
        for desc, vid in available:
            if _norm(desc) == _norm(self.voice_name) or _norm(vid) == _norm(self.voice_name):
                matched_id = vid
                break
        if matched_id is None:
            matched_id = available[0][1] if available else None
            logging.warning(
                f"[TurboTTS] Voice '{self.voice_name}' not found. "
                f"Falling back to '{matched_id}'. Available: {[d for d,_ in available]}"
            )
        self._voice_data = self._tts_engine.get_preset_voice(matched_id) if matched_id else None

        # --- Trich xuat voice embedding tu codes (cho new ONNX) ---
        # ONNX decoder nay co fixed input (1, 128) - dung zeros lam default.
        # Voice cloning se override bang embedding tu encoder ONNX.
        self._current_voice_emb = self._build_voice_emb(self._voice_data)
        logging.info(
            f"[TurboTTS] Voice emb shape: {self._current_voice_emb.shape}"
            f" | dtype={self._current_voice_emb.dtype}"
        )

        # --- Verify GPU thuc su duoc dung cho GGUF backbone ---
        try:
            from llama_cpp import llama_print_system_info
            llama_print_system_info()
        except Exception:
            pass
        backbone = getattr(self._tts_engine, 'backbone', None)
        if backbone is not None:
            n_layers_on_gpu = getattr(backbone, 'n_gpu_layers', 'unknown')
            logging.info(f"[TurboTTS] GGUF n_gpu_layers={n_layers_on_gpu} (device={self.tts_device})")
            if self.tts_device == "cuda" and str(n_layers_on_gpu) == "0":
                logging.warning(
                    "[TurboTTS] CANH BAO: n_gpu_layers=0 du chon CUDA. "
                    "llama-cpp-python co the chua build voi CUDA."
                )
        logging.info(f"[TurboTTS] Engine ready. Voice: '{matched_id}' | Device: {self.tts_device}")

        # --- Patch ONNX key mismatch: SDK cu gui voice_id+evoice_embedding ---
        # --- nhung ONNX model moi chi nhan voice_embedding (khong co voice_id) ---
        self._patch_decoder_if_needed()

        # --- Load encoder ONNX de tinh voice embedding dung ---
        self._encoder_sess = None
        self._load_encoder_onnx()

        # --- Encode preset voice WAV neu co trong local SDK ---
        self._update_voice_emb_from_sample(matched_id or "")

        # --- Custom voice: encode sau khi encoder da san sang ---
        if self.custom_voice_path:
            self._load_custom_voice(self.custom_voice_path)

    # ------------------------------------------------------------------
    @staticmethod
    def _ensure_codec_dir(script_dir: str) -> str:
        """Dam bao thu muc codec/ ton tai voi day du ONNX files.

        Thu tu uu tien:
        1. ./codec/ da co file -> dung luon
        2. git clone https://huggingface.co/pnnbao-ump/VieNeu-Codec -> codec/
        3. hf_hub_download tung file mot (fallback neu khong co git)
        """
        codec_dir = os.path.join(script_dir, 'codec')
        encoder_path = os.path.join(codec_dir, 'vieneu_encoder.onnx')
        decoder_path = os.path.join(codec_dir, 'vieneu_decoder.onnx')

        if os.path.isfile(encoder_path) and os.path.isfile(decoder_path):
            return codec_dir  # Da co du file

        # Thu git clone
        import subprocess
        HF_REPO = "https://huggingface.co/pnnbao-ump/VieNeu-Codec"
        if not os.path.isdir(codec_dir):
            logging.info(f"[TurboTTS] codec/ not found. Cloning {HF_REPO} ...")
            try:
                result = subprocess.run(
                    ["git", "clone", "--depth=1", HF_REPO, codec_dir],
                    capture_output=True, text=True, timeout=300
                )
                if result.returncode == 0:
                    logging.info("[TurboTTS] VieNeu-Codec cloned successfully.")
                    return codec_dir
                else:
                    logging.warning(f"[TurboTTS] git clone failed: {result.stderr.strip()}")
            except Exception as e:
                logging.warning(f"[TurboTTS] git clone error: {e}")

        # Fallback: hf_hub_download
        try:
            from huggingface_hub import hf_hub_download
            os.makedirs(codec_dir, exist_ok=True)
            for fname in ["vieneu_encoder.onnx", "vieneu_decoder.onnx", "vieneu_decoder_int8.onnx"]:
                dest = os.path.join(codec_dir, fname)
                if not os.path.isfile(dest):
                    logging.info(f"[TurboTTS] Downloading {fname} from HF hub...")
                    src = hf_hub_download(repo_id="pnnbao-ump/VieNeu-Codec", filename=fname)
                    import shutil
                    shutil.copy(src, dest)
        except Exception as e:
            logging.warning(f"[TurboTTS] HF download fallback failed: {e}")

        return codec_dir

    def _load_encoder_onnx(self):
        """Load vieneu_encoder.onnx tu ./codec/ (tu dong clone neu chua co)."""
        try:
            import onnxruntime as ort
            script_dir = os.path.dirname(os.path.abspath(__file__))
            codec_dir = self._ensure_codec_dir(script_dir)
            encoder_path = os.path.join(codec_dir, 'vieneu_encoder.onnx')
            if not os.path.isfile(encoder_path):
                raise FileNotFoundError(f"vieneu_encoder.onnx not found in {codec_dir}")
            self._encoder_sess = ort.InferenceSession(
                encoder_path, providers=["CPUExecutionProvider"]
            )
            logging.info(f"[TurboTTS] Encoder ONNX loaded from {encoder_path}")
        except Exception as e:
            logging.warning(f"[TurboTTS] Could not load encoder ONNX: {e}. Will use zeros embedding.")
            self._encoder_sess = None

    def _encode_wav_to_emb(self, wav_path: str):
        """Encode audio file (WAV/MP3) -> 128-dim voice embedding qua encoder ONNX."""
        if self._encoder_sess is None:
            return None
        try:
            wav = None
            # Thu librosa truoc (ho tro WAV, va MP3 neu co ffmpeg)
            try:
                import librosa
                wav, _ = librosa.load(wav_path, sr=24000, mono=True)
            except Exception as e_lib:
                logging.debug(f"[TurboTTS] librosa.load failed ({e_lib}), trying pydub...")
                # Fallback: pydub -> numpy
                try:
                    from pydub import AudioSegment
                    import io, numpy as _np
                    seg = AudioSegment.from_file(wav_path)
                    seg = seg.set_frame_rate(24000).set_channels(1)
                    samples = _np.array(seg.get_array_of_samples(), dtype=_np.float32)
                    # pydub tra ve int16 range, can chia theo bit_width
                    max_val = float(2 ** (seg.sample_width * 8 - 1))
                    wav = samples / max_val
                except Exception as e_pydub:
                    logging.warning(f"[TurboTTS] pydub load also failed: {e_pydub}")
                    return None

            if wav is None:
                return None
            if wav.ndim == 1:
                wav = wav[None, :]
            inputs = {"waveform": wav.astype(np.float32)}
            emb = self._encoder_sess.run(None, inputs)[0]
            if emb.ndim == 1:
                emb = emb[None, :]
            logging.info(f"[TurboTTS] Encoded audio -> emb shape={emb.shape}")
            return emb.astype(np.float32)
        except Exception as e:
            logging.warning(f"[TurboTTS] Encode audio failed: {e}")
            return None

    def _update_voice_emb_from_sample(self, matched_id: str):
        """Encode preset voice WAV tu voice_samples/ folder -> embedding 128-dim."""
        if self._encoder_sess is None:
            return
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Tim trong voice_samples/ o project root truoc, roi fallback vao VieNeu-TTS-v2-Turbo/sample/
        sample_dir = os.path.join(script_dir, 'voice_samples')
        if not os.path.isdir(sample_dir):
            sample_dir = os.path.join(script_dir, 'VieNeu-TTS-v2-Turbo', 'sample')
        if not os.path.isdir(sample_dir):
            logging.warning("[TurboTTS] sample/ dir not found, keeping zeros embedding.")
            return

        import unicodedata
        def _norm(s):
            return ''.join(
                c for c in unicodedata.normalize('NFD', str(s))
                if unicodedata.category(c) != 'Mn'
            ).lower()

        wav_files = [f for f in os.listdir(sample_dir) if f.lower().endswith('.wav')]
        best_match, best_score = None, 0
        norm_voice = _norm(matched_id)
        for wf in wav_files:
            norm_wf = _norm(os.path.splitext(wf)[0])
            score = len(set(norm_voice.split()) & set(norm_wf.split()))
            if score > best_score:
                best_score, best_match = score, wf

        if best_match and best_score > 0:
            emb = self._encode_wav_to_emb(os.path.join(sample_dir, best_match))
            if emb is not None and emb.shape == (1, 128):
                self._current_voice_emb = emb
                logging.info(
                    f"[TurboTTS] Preset emb from '{best_match}' | shape={emb.shape}"
                )
        else:
            logging.warning(
                f"[TurboTTS] No sample WAV for '{matched_id}'. Available: {wav_files}"
            )

    def _load_custom_voice(self, audio_path: str):
        """Encode custom voice WAV -> 128-dim embedding."""
        logging.info(f"[TurboTTS] Encoding custom voice: {audio_path}")
        try:
            # Uu tien encoder ONNX cua chung ta (chinh xac)
            if getattr(self, '_encoder_sess', None) is not None:
                emb = self._encode_wav_to_emb(audio_path)
                if emb is not None and emb.shape == (1, 128):
                    self._custom_embedding = emb
                    logging.info(f"[TurboTTS] Custom voice via ONNX encoder | shape={emb.shape}")
                    return
            # Fallback: SDK encode_reference
            embedding = self._tts_engine.encode_reference(audio_path)
            if hasattr(embedding, 'numpy'):
                embedding = embedding.numpy()
            embedding = np.array(embedding, dtype=np.float32)
            if embedding.ndim == 1:
                embedding = embedding[None, :]
            if embedding.shape == (1, 128):
                self._custom_embedding = embedding
                logging.info(f"[TurboTTS] Custom voice via SDK | shape={embedding.shape}")
        except Exception as e:
            logging.error(f"[TurboTTS] Failed to encode custom voice: {e}")

    # ------------------------------------------------------------------
    @staticmethod
    def _load_voice_emb_from_local_sdk(script_dir: str) -> 'np.ndarray | None':
        """Doc integer codes tu local VieNeu-TTS-v2-Turbo/voices.json.

        Local voices.json dung format: {"presets": {"Binh": {"codes": [41733, ...]}}}
        Online version cast codes nay thanh float32 lam voice_embedding cho ONNX.
        Chung ta lam tuong tu de co audio chat luong tuong duong online.
        """
        import json
        import numpy as _np
        candidate_paths = [
            os.path.join(script_dir, 'VieNeu-TTS-v2-Turbo', 'src', 'vieneu', 'assets', 'voices.json'),
            os.path.join(script_dir, '..', 'VieNeu-TTS-v2-Turbo', 'src', 'vieneu', 'assets', 'voices.json'),
        ]
        try:
            # Thu tim qua importlib (neu local SDK duoc cai qua pip -e)
            import importlib.resources as _ir
            p = _ir.files('vieneu') / 'assets' / 'voices.json'
            candidate_paths.insert(0, str(p))
        except Exception:
            pass

        for path in candidate_paths:
            try:
                if not os.path.isfile(path):
                    continue
                with open(path, encoding='utf-8') as f:
                    data = json.load(f)
                presets = data.get('presets', {})
                default_voice = data.get('default_voice', '')
                # Chon giong mac dinh hoac giong dau tien
                voice_data = presets.get(default_voice) or next(iter(presets.values()), None)
                if voice_data is None:
                    continue
                codes = voice_data.get('codes', [])
                if not codes:
                    continue
                emb = _np.array(codes, dtype=_np.float32)[None, :]  # shape (1, N)
                logging.info(
                    f"[TurboTTS] Loaded voice emb from local SDK: {path}"
                    f" | voice='{default_voice}' | shape={emb.shape}"
                )
                return emb
            except Exception as e:
                logging.debug(f"[TurboTTS] Could not load local voices.json at {path}: {e}")
        return None

    # ------------------------------------------------------------------
    @staticmethod
    def _build_voice_emb(voice_data) -> 'np.ndarray':
        """Tao voice_embedding dung tu voice codes cho new ONNX decoder.

        New ONNX decoder nhan 'voice_embedding' = float-cast cua token codes,
        khong phai 128-dim speaker embedding. SDK moi lam:
            emb = np.array(codes, dtype=float32)[None, :]
        Chung ta phai lam tuong tu, khong dung zeros().
        """
        import numpy as _np
        codes = None
        if isinstance(voice_data, dict):
            codes = voice_data.get('codes')
        elif hasattr(voice_data, 'codes'):
            codes = voice_data.codes

        if codes is not None:
            try:
                # Convert torch tensor neu can
                if hasattr(codes, 'numpy'):
                    codes = codes.numpy()
                emb = _np.array(codes, dtype=_np.float32)
                # Ensure rank == 2 bat ke codes co dang gi
                if emb.ndim == 0:
                    # Scalar (vd: voice_id integer) -> khong dung duoc lam embedding
                    pass  # fall through to zeros
                elif emb.ndim == 1:
                    return emb[None, :]  # shape (1, N)
                elif emb.ndim == 2:
                    return emb  # shape (M, N)
                else:
                    return emb.reshape(1, -1)  # flatten roi them batch dim
            except Exception:
                pass
        # Fallback: zeros cho ONNX decoder (van cho ra am thanh)
        return _np.zeros((1, 128), dtype=_np.float32)

    # ------------------------------------------------------------------
    def _patch_decoder_if_needed(self):
        """Patch SDK._decode() neu ONNX model moi (chi nhan 'voice_embedding').

        SDK pip cu gui: {content_ids, voice_id, evoice_embedding}
        ONNX model moi nhan: {content_ids, voice_embedding}
        """
        decoder_sess = getattr(self._tts_engine, 'decoder_sess', None)
        if decoder_sess is None:
            return
        try:
            input_names = [i.name for i in decoder_sess.get_inputs()]
            logging.info(f"[TurboTTS] ONNX inputs confirmed: {input_names}")

            needs_patch = (
                "voice_embedding" in input_names
                and "evoice_embedding" not in input_names
                and "voice_id" not in input_names
            )
            if not needs_patch:
                logging.info("[TurboTTS] No patch needed (ONNX inputs already compatible).")
                return

            logging.warning("[TurboTTS] Patching _decode(): SDK cu -> ONNX moi (voice_embedding only)")

            # Giu tham chieu vao TurboThread de lay _current_voice_emb
            tts_ref = self

            def patched_decode(self_sdk, codes_str, voice_id=-1, embedding=None):
                import numpy as _np
                try:
                    from vieneu.utils import extract_speech_ids
                except ImportError:
                    from vieneu_utils.core_utils import extract_speech_ids
                speech_ids = extract_speech_ids(codes_str)
                if not speech_ids:
                    return _np.array([], dtype=_np.float32)
                tokens = _np.array(speech_ids, dtype=_np.int64)[None, :]
                # Uu tien custom voice (clone) neu co, sau do moi dung preset
                custom_emb = getattr(tts_ref, '_custom_embedding', None)
                if (custom_emb is not None
                        and hasattr(custom_emb, 'ndim')
                        and custom_emb.ndim == 2):
                    actual_emb = custom_emb
                else:
                    actual_emb = getattr(tts_ref, '_current_voice_emb', None)
                # Enforce rank == 2 (ONNX bat buoc)
                if actual_emb is None or not hasattr(actual_emb, 'ndim') or actual_emb.ndim != 2:
                    actual_emb = _np.zeros((1, 128), dtype=_np.float32)
                inputs = {
                    "content_ids": tokens,
                    "voice_embedding": actual_emb.astype(_np.float32),
                }
                audio = self_sdk.decoder_sess.run(None, inputs)[0]
                if audio.ndim == 3:
                    return audio[0, 0, :]
                elif audio.ndim == 2:
                    return audio[0, :]
                return audio.flatten()

            import types
            self._tts_engine._decode = types.MethodType(patched_decode, self._tts_engine)
            logging.info("[TurboTTS] Patch applied: _decode() now uses 'voice_embedding' only.")
        except Exception as e:
            logging.warning(f"[TurboTTS] Could not apply patch: {e}")

        # Thêm patch infer() để bật repeat_penalty + min_p
        self._patch_infer_params()

    # ------------------------------------------------------------------
    def _patch_infer_params(self):
        """Patch backbone.create_completion() de inject repeat_penalty + dynamic max_tokens.

        Dynamic max_tokens = word_count * 40 + 150 (set truoc moi infer())
        Ngăn model sinh audio rac (39s cho 7 tu).
        """
        try:
            backbone = getattr(self._tts_engine, 'backbone', None)
            if backbone is None:
                return

            tts_ref = self  # Giu ref de doc _dynamic_max_tokens

            # Patch create_completion tren instance neu co
            orig_cc = getattr(backbone, 'create_completion', None)
            if orig_cc is not None:
                def patched_cc(prompt, **kwargs):
                    kwargs.setdefault('repeat_penalty', 1.25)
                    kwargs.setdefault('min_p', 0.05)
                    kwargs.setdefault('top_p', 0.95)
                    # Dynamic max_tokens dua tren do dai text
                    dyn_max = getattr(tts_ref, '_dynamic_max_tokens', None)
                    if dyn_max is not None:
                        kwargs['max_tokens'] = min(kwargs.get('max_tokens', dyn_max), dyn_max)
                    return orig_cc(prompt, **kwargs)
                backbone.create_completion = patched_cc
                logging.info("[TurboTTS] Backbone.create_completion patched: repeat_penalty=1.25, dynamic max_tokens")

            # Cung patch __call__ de phu ca 2 truong hop
            orig_call = backbone.__class__.__call__
            def patched_call(self_bb, prompt, **kwargs):
                kwargs.setdefault('repeat_penalty', 1.25)
                kwargs.setdefault('min_p', 0.05)
                kwargs.setdefault('top_p', 0.95)
                dyn_max = getattr(tts_ref, '_dynamic_max_tokens', None)
                if dyn_max is not None:
                    kwargs['max_tokens'] = min(kwargs.get('max_tokens', dyn_max), dyn_max)
                return orig_call(self_bb, prompt, **kwargs)
            import types as _types
            backbone.__call__ = _types.MethodType(patched_call, backbone)
            logging.info("[TurboTTS] Backbone.__call__ patched: repeat_penalty=1.25, min_p=0.05, dynamic max_tokens")
        except Exception as e:
            logging.warning(f"[TurboTTS] Could not patch backbone: {e}")


    def set_custom_voice(self, audio_path: str):
        """Doi sang custom voice cloning theo file audio (co the goi khi dang chay)."""
        self.custom_voice_path = audio_path
        if self._tts_engine is not None:
            self._load_custom_voice(audio_path)
        logging.info(f"[TurboTTS] Custom voice set: {audio_path}")

    def clear_custom_voice(self):
        """Quay lai dung preset voice."""
        self._custom_embedding = None
        self.custom_voice_path = None
        logging.info("[TurboTTS] Custom voice cleared, using preset.")

    # ------------------------------------------------------------------
    def _audio_generator(self):
        """Worker thread: lay text -> infer -> push audio vao deque.
        Dung infer() thay vi infer_stream() vi infer_stream co bug trong SDK.
        Them 120ms silence truoc moi chunk de tranh tieng re khi underflow.
        """
        while self._is_running:
            if self._is_paused:
                time.sleep(0.05)
                continue
            try:
                text = self.translate_queue.get(timeout=0.1)
                if not text or not text.strip():
                    continue
                # Lam sach text truoc khi infer (strip '...', ky tu dac biet)
                text = self._preprocess_text(text)
                if not text or len(text.split()) < 1:
                    logging.info("[TurboTTS] Skipped empty/too-short text after preprocessing")
                    continue
                logging.info(f"[TurboTTS] Synthesizing: {text[:60]}")
                t0 = time.time()
                # Dung custom embedding neu co (voice cloning), neu khong dung preset
                if self._custom_embedding is not None:
                    ref_codes = {"codes": self._custom_embedding, "text": ""}
                else:
                    ref_codes = self._voice_data
                # --- Dynamic max_tokens: gioi han tokens dua tren do dai text ---
                # 25 tokens/tu * 24000Hz / hop_length(480) = 50 tokens/s
                # Budget: word_count * 40 tokens + 150 buffer (toi da ~(N*0.8+3)s)
                word_count_tt = max(len(text.split()), 1)
                self._dynamic_max_tokens = word_count_tt * 40 + 150
                audio = self._tts_engine.infer(
                    text=text,
                    ref_codes=ref_codes,
                    temperature=0.4,
                    top_k=50,
                )
                elapsed = time.time() - t0
                logging.info(f"[TurboTTS] Infer done in {elapsed:.2f}s | len={len(audio) if audio is not None else 0}")
                if not self._is_running:
                    continue
                if audio is None or len(audio) == 0:
                    continue
                audio = audio.astype(np.float32)
                # --- Clamp de tranh clipping (distortion) ---
                peak = float(np.max(np.abs(audio)))
                if peak > 1.0:
                    audio = audio / peak  # normalize xuong [-1, 1]
                    logging.info(f"[TurboTTS] Audio normalized: peak={peak:.2f} -> 1.0")
                audio = np.clip(audio, -1.0, 1.0)  # hard clamp an toan
                # Trich xuat speech window (loai leading noise va trailing stretch)
                audio = self._extract_speech_window(audio, text=text)
                if self.speed != 1.0:
                    audio = self._apply_speed(audio, self.speed)
                # --- Fade-in/out ngan de tranh click artifacts o bien chunk ---
                FADE_SAMPLES = min(int(self.sample_rate * 0.01), len(audio) // 10)  # 10ms or 10%
                if FADE_SAMPLES > 0 and len(audio) > FADE_SAMPLES * 2:
                    fade_in  = np.linspace(0.0, 1.0, FADE_SAMPLES, dtype=np.float32)
                    fade_out = np.linspace(1.0, 0.0, FADE_SAMPLES, dtype=np.float32)
                    audio[:FADE_SAMPLES]  *= fade_in
                    audio[-FADE_SAMPLES:] *= fade_out
                # --- Throttle: cho phep playback tieu thu bot truoc khi push tiep ---
                MAX_DEQUE = 2  # Giam tu 3 xuong 2 (max ~6-10s buffer)
                while self._is_running:
                    with self.buffer_lock:
                        if len(self.playback_chunks) < MAX_DEQUE:
                            break
                    # Deque day, doi playback tieu thu 1 chunk (~200ms)
                    import time as _time
                    _time.sleep(0.2)

                with self.buffer_lock:
                    self.playback_chunks.append(audio)
                    logging.info(
                        f"[TurboTTS] Pushed chunk len={len(audio)} "
                        f"| deque size={len(self.playback_chunks)}"
                    )
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"[TurboTTS] Generator error: {e}")

    # ------------------------------------------------------------------
    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info("[TurboTTS] Thread started.")

        # Bao dam deque sach truoc khi bat dau (tranh phat am thanh cu)
        with self.buffer_lock:
            self.playback_chunks.clear()
            self.current_play_chunk = np.zeros(0, dtype=np.float32)
            self.play_chunk_pos = 0
        _drained = 0
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
                _drained += 1
            except Exception:
                break
        if _drained:
            logging.info(f"[TurboTTS] Pre-start: drained {_drained} stale items")

        try:
            self._load_engine()

            gen_thread = threading.Thread(target=self._audio_generator, daemon=True)
            gen_thread.start()

            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype='float32',
                callback=self._playback_callback,
                blocksize=2048,
                latency=0.15,
            )
            self.stream.start()
            logging.info(
                f"[TurboTTS] Stream started: device={self.device_index} "
                f"samplerate={self.sample_rate} blocksize=2048"
            )

            while self._is_running:
                self.msleep(100)

        except Exception as e:
            msg = f"[TurboTTS] Error: {e}"
            logging.error(msg)
            self.error.emit(msg)
        finally:
            self._is_running = False
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self._tts_engine:
                try:
                    self._tts_engine.close()
                except Exception:
                    pass
            logging.info("[TurboTTS] Thread finished.")

    # ------------------------------------------------------------------
    def stop(self):
        logging.info("[TurboTTS] Stopping.")
        self._is_running = False
        # Clear tat ca am thanh chua phat de tranh phat lai khi restart
        with self.buffer_lock:
            self.playback_chunks.clear()
            self.current_play_chunk = np.zeros(0, dtype=np.float32)
            self.play_chunk_pos = 0
        # Drain translate_queue: loai bo text cu chua duoc xu ly
        _drained = 0
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
                _drained += 1
            except Exception:
                break
        if _drained:
            logging.info(f"[TurboTTS] Drained {_drained} stale items from translate_queue")

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False


import asyncio
import collections

class GeminiLiveTtsThread(TtsBaseThread):
    """TTS via Google AI Studio Live API — Parallel Pipeline Architecture.

    N workers (Gemini sessions) chay song song, moi worker xu ly 1 cau tai 1 thoi diem.
    Playback scheduler dam bao phat dung thu tu (seq 1->2->3->...) du audio den
    khong thu tu. Gap giua cac cau gan = 0 vi cau N+1 da generate xong
    trong khi cau N dang phat.
    """

    AVAILABLE_VOICES = [
        "Zephyr", "Puck", "Charon", "Kore", "Fenrir",
        "Aoede", "Leda", "Orus", "Perseus", "Ceto",
    ]

    # Timeout (giay) cho scheduler cho 1 seq_id
    _SCHEDULER_TIMEOUT = 15.0

    def __init__(self, translate_queue: queue.Queue, device_index,
                 api_key: str, voice: str = "Zephyr",
                 speed: float = 1.0, sample_rate: int = 24000,
                 num_workers: int = 3, parent=None):
        super().__init__(translate_queue, parent)
        self.device_index = device_index
        self.api_key = api_key
        self.voice = voice if voice in self.AVAILABLE_VOICES else "Zephyr"
        self.speed = speed
        self.sample_rate = sample_rate
        self.num_workers = max(1, min(num_workers, 8))

        # ── Playback buffer (sounddevice callback) ──────────────────────────
        self.playback_chunks: collections.deque = collections.deque()
        self.buffer_lock = threading.Lock()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos = 0
        self.stream = None

        # ── Parallel pipeline state ─────────────────────────────────────────
        # Input queue: (seq_id, text) phan phoi den workers
        self._input_queue: queue.Queue = queue.Queue()
        # Streaming pending: {seq_id: collections.deque[np.ndarray]}
        self._pending: dict = {}  # {seq_id: collections.deque[np.ndarray]}
        self._pending_done: set = set()  # seq_ids da hoan thanh generation
        self._pending_lock = threading.Lock()
        self._pending_event = threading.Event()
        self._save_lock = threading.Lock()
        # Sequence counters
        self._seq_counter: int = 0
        self._seq_counter_lock = threading.Lock()
        self._play_seq: int = 1
        self._seq_dispatched: int = 0

    # â”€â”€â”€ Playback callback â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _playback_callback(self, outdata, frames, time_info, status):
        if status:
            logging.warning(f"[GeminiTTS] callback: {status}")
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos = 0
                    else:
                        break
                needed = frames - out_idx
                avail = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy = min(needed, avail)
                outdata[out_idx:out_idx + to_copy] = \
                    self.current_play_chunk[self.play_chunk_pos:
                                            self.play_chunk_pos + to_copy].reshape(-1, 1)
                self.play_chunk_pos += to_copy
                out_idx += to_copy
            if out_idx < frames:
                outdata[out_idx:] = 0

    # â”€â”€â”€ Producer: translate_queue â†’ _input_queue with seq_id â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _pad_short_text(self, text: str) -> str:
        """Dam bao text du dai de Gemini xu ly on dinh.
        Nhung tu rat ngan (1-2 ky tu) co the khien Gemini khong send turn_complete
        hoac tra ve audio qua nho bi filter het. Them dau cham de close the turn.
        """
        stripped = text.strip()
        if len(stripped) <= 2:
            # Them dau cham: Gemini se doc xong roi gui turn_complete
            return stripped + "."
        return text

    def _producer(self):
        """Lay text tu translate_queue, gan seq_id tang dan, day vao _input_queue."""
        while self._is_running:
            try:
                text = self.translate_queue.get(timeout=0.1)
                # Bo qua text rong hoac chi co khoang trang
                if not text or not text.strip():
                    continue
                if not self._is_paused:
                    # Pad text ngan de Gemini xu ly on dinh
                    text = self._pad_short_text(text)
                    with self._seq_counter_lock:
                        self._seq_counter += 1
                        seq_id = self._seq_counter
                    self._input_queue.put((seq_id, text))
                    # Notify scheduler biet seq nay da duoc dispatch
                    self._seq_dispatched = seq_id
                    self._pending_event.set()
                    logging.info(f"[GeminiTTS] Queued seq={seq_id}: {text[:50]}")
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"[GeminiTTS] producer error: {e}")

    # --- Worker: 1 Gemini session, xu ly 1 cau tai 1 thoi diem --------------
    async def _worker(self, worker_id: int):
        """Ket noi Gemini, lay cau tu _input_queue, streaming push chunks den scheduler."""
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            logging.error("[GeminiTTS] Thieu google-genai. pip install google-genai")
            self.error.emit("google-genai chua cai. Chay: pip install google-genai")
            return

        gemini_config = self._make_gemini_config(genai, types)
        loop = asyncio.get_event_loop()

        logging.info(f"[GeminiTTS] Worker {worker_id}: connecting...")
        try:
            client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta"},
            )
            async with client.aio.live.connect(
                model="models/gemini-3.1-flash-live-preview",
                config=gemini_config,
            ) as session:
                logging.info(f"[GeminiTTS] Worker {worker_id}: connected.")

                while self._is_running:
                    # Lay cau tiep theo tu input queue
                    try:
                        seq_id, text = await loop.run_in_executor(
                            None, lambda: self._input_queue.get(timeout=0.2))
                    except queue.Empty:
                        continue

                    if self._is_paused:
                        # Tra lai queue khi pause
                        self._input_queue.put((seq_id, text))
                        await asyncio.sleep(0.1)
                        continue

                    logging.info(f"[GeminiTTS] W{worker_id} gen seq={seq_id}: {text[:50]}")

                    # Khoi tao streaming entry cho seq nay TRUOC khi send
                    with self._pending_lock:
                        self._pending[seq_id] = collections.deque()

                    # Xu ly 1 cau: dam bao luon mark done du co exception
                    sentence_chunks = []
                    try:
                        # Gui text den Gemini
                        await session.send_realtime_input(text=text)

                        # Streaming push: push tung chunk ngay khi nhan tu Gemini
                        async for response in session.receive():
                            if not self._is_running:
                                return
                            if data := response.data:
                                pcm_i16 = np.frombuffer(data, dtype=np.int16)
                                # Nguong 50 samples (~2ms @ 24kHz): chi loc noise that su,
                                # khong loc audio hop le cua tu ngan ("O", "A", "U"...)
                                if len(pcm_i16) >= 50:
                                    chunk = pcm_i16.astype(np.float32) / 32768.0
                                    sentence_chunks.append(chunk)
                                    with self._pending_lock:
                                        if seq_id in self._pending:
                                            self._pending[seq_id].append(chunk)
                                    self._pending_event.set()

                    except Exception as sentence_err:
                        # LOI CAP CAU (khong phai loi session/connection):
                        # Chi log va tiep tuc — KHONG re-raise de worker song tiep.
                        # Voi 1 worker: re-raise = pipeline chet hoan toan.
                        # finally block se mark done de scheduler khong bi block.
                        logging.error(
                            f"[GeminiTTS] W{worker_id} seq={seq_id} sentence error (skipping): {sentence_err}")
                        # Neu session that su bi loi (conn reset), lenh send_realtime_input
                        # tiep theo se throw va bi bat boi outer except -> worker restart.

                    finally:
                        # LUON mark done: scheduler can biet seq nay xong
                        # Neu co exception, done=True + empty deque -> scheduler skip nhanh
                        with self._pending_lock:
                            self._pending_done.add(seq_id)
                        self._pending_event.set()

                    total_s = sum(len(c) for c in sentence_chunks) / self.sample_rate
                    logging.info(
                        f"[GeminiTTS] W{worker_id} seq={seq_id} done "
                        f"({len(sentence_chunks)} chunks, {total_s:.2f}s)")

                    # Save audio (khong anh huong playback)
                    if self.save_audio and sentence_chunks:
                        try:
                            full_pcm = np.concatenate(sentence_chunks)
                            if self.speed != 1.0 and len(full_pcm) >= 2048:
                                full_pcm = await loop.run_in_executor(
                                    None, lambda p=full_pcm: self._apply_speed(p, self.speed))
                            with self._save_lock:
                                self._save_cur_text = text
                                self._record_chunk(full_pcm)
                                self._flush_sentence()
                        except Exception as save_err:
                            logging.warning(f"[GeminiTTS] W{worker_id} save error: {save_err}")

        except asyncio.CancelledError:
            pass
        except Exception as e:
            if self._is_running:
                logging.error(f"[GeminiTTS] Worker {worker_id} error: {e}")

    # â”€â”€â”€ Playback Scheduler â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _playback_scheduler(self):
        """Phat streaming chunks theo thu tu seq 1->2->3->..."""
        deadline = None
        while self._is_running:
            self._pending_event.wait(timeout=0.05)
            self._pending_event.clear()

            while self._is_running:
                chunk = None
                advanced = False

                with self._pending_lock:
                    entry = self._pending.get(self._play_seq)
                    if entry is None:
                        # seq nay chua duoc tao (chua dispatch)
                        pass
                    elif entry:  # deque co chunks
                        chunk = entry.popleft()
                        # Neu het chunks VA done -> advance seq
                        if not entry and self._play_seq in self._pending_done:
                            del self._pending[self._play_seq]
                            self._pending_done.discard(self._play_seq)
                            self._play_seq += 1
                            deadline = None
                    else:
                        # Deque rong - kiem tra done
                        if self._play_seq in self._pending_done:
                            del self._pending[self._play_seq]
                            self._pending_done.discard(self._play_seq)
                            self._play_seq += 1
                            deadline = None
                            advanced = True

                if chunk is not None:
                    if len(chunk) > 0:
                        with self.buffer_lock:
                            self.playback_chunks.append(chunk)
                    # Re-notify de check chunk tiep theo ngay
                    self._pending_event.set()
                    continue
                elif advanced:
                    # Da advance seq, check seq moi ngay
                    continue
                else:
                    # Khong co chunk - wait hoac timeout
                    if self._play_seq > self._seq_dispatched:
                        # Chua dispatch seq nay, khong can timeout
                        deadline = None
                        break
                    if deadline is None:
                        deadline = time.monotonic() + self._SCHEDULER_TIMEOUT
                    elif time.monotonic() > deadline:
                        logging.warning(
                            f"[GeminiTTS] Scheduler: timeout waiting seq={self._play_seq}, skipping")
                        with self._pending_lock:
                            self._pending.pop(self._play_seq, None)
                            self._pending_done.discard(self._play_seq)
                        self._play_seq += 1
                        deadline = None
                        continue
                    break

    # â”€â”€â”€ Gemini config factory â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _make_gemini_config(self, genai, types):
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            media_resolution="MEDIA_RESOLUTION_MEDIUM",
            system_instruction=(
                "You are a TTS (text-to-speech) engine. "
                "Your ONLY job is to speak aloud the EXACT text provided — nothing more, nothing less. "
                "STRICT RULES:\n"
                "- Speak ONLY the words in the input, verbatim.\n"
                "- NEVER add greetings, acknowledgements, commentary, or filler words.\n"
                "- NEVER say things like 'Sure', 'Of course', 'Here you go', 'Got it', etc.\n"
                "- NEVER translate, rephrase, summarize, or modify the text.\n"
                "- NEVER add punctuation, ellipsis, or extra words.\n"
                "- If the input is a fragment or incomplete sentence, read it exactly as-is.\n"
                "Just read the text. Start speaking immediately."
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.voice
                    )
                )
            ),
            context_window_compression=types.ContextWindowCompressionConfig(
                trigger_tokens=104857,
                sliding_window=types.SlidingWindow(target_tokens=52428),
            ),
        )

    # â”€â”€â”€ _apply_speed â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _apply_speed(self, audio: np.ndarray, speed: float) -> np.ndarray:
        if speed == 1.0 or len(audio) < 2048:
            return audio
        try:
            import librosa
            return librosa.effects.time_stretch(audio, rate=speed).astype(np.float32)
        except Exception as e:
            logging.warning(f"[GeminiTTS] time_stretch failed: {e}")
            return audio

    # â”€â”€â”€ Worker async entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _run_worker_loop(self, worker_id: int):
        """Chay asyncio loop cho 1 worker trong thread rieng."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._worker(worker_id))
        finally:
            loop.close()

    # â”€â”€â”€ QThread.run() â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def run(self):
        self._is_running = True
        self._is_paused = False
        self._play_seq = 1
        self._seq_counter = 0
        self._seq_dispatched = 0
        self._pending.clear()
        self._pending_done.clear()
        logging.info(f"[GeminiTTS] Starting parallel pipeline (workers={self.num_workers}, voice={self.voice})")

        # 1. Producer thread
        producer_thread = threading.Thread(
            target=self._producer, daemon=True, name="gemini-producer")
        producer_thread.start()

        # 2. N Worker threads (moi thread co asyncio loop rieng)
        worker_threads = []
        for i in range(self.num_workers):
            t = threading.Thread(
                target=self._run_worker_loop, args=(i + 1,),
                daemon=True, name=f"gemini-worker-{i+1}")
            t.start()
            worker_threads.append(t)

        # 3. Playback scheduler thread
        scheduler_thread = threading.Thread(
            target=self._playback_scheduler, daemon=True, name="gemini-scheduler")
        scheduler_thread.start()

        # 4. SoundDevice stream
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype="float32",
                callback=self._playback_callback,
                blocksize=2048,
                latency=0.15,
            )
            self.stream.start()
            while self._is_running:
                self.msleep(100)
        except Exception as e:
            self.error.emit(f"GeminiTTS stream error: {e}")
        finally:
            self._is_running = False
            if self.stream:
                self.stream.stop()
                self.stream.close()
            self._pending_event.set()  # wake scheduler
            logging.info("[GeminiTTS] Stopped.")

    def stop(self):
        logging.info("[GeminiTTS] Stopping...")
        self._flush_save()
        self._is_running = False
        self._pending_event.set()

    def set_speed(self, speed: float):
        self.speed = speed

    def clear_buffer(self):
        with self.buffer_lock:
            self.playback_chunks.clear()
            self.current_play_chunk = np.zeros(0, dtype=np.float32)
            self.play_chunk_pos = 0


# =====================================================================================
# OmniVoice TTS Thread — REST API streaming (k2-fsa/OmniVoice)
# =====================================================================================
class OmniVoiceTtsThread(TtsBaseThread):
    """
    TTS engine giao tiếp với OmniVoice FastAPI server qua HTTP.

    Workflow:
        1. Khi start: POST /api/v1/prompts (upload ref_audio) → lưu prompt_id vào VRAM server
        2. Mỗi câu:  POST /api/v1/stream {text, prompt_id, language}
                     → nhận chunked WAV (44-byte header + raw int16 LE PCM)
                     → convert float32 → append playback_chunks deque (O(1))
        3. Khi stop: DELETE /api/v1/prompts/{prompt_id}  (giải phóng VRAM server)

    Tương thích:
        - OmniVoice sample_rate: 24 000 Hz, 1 channel, int16
        - Dùng ref_audio / ref_text từ Voice Cloning tab (dùng chung)
        - Nếu không có ref_audio, server dùng giọng mặc định

    # ── PLACEHOLDER: Direct Integration ──────────────────────────────────────────
    # TODO (future): Nhúng OmniVoice trực tiếp (không qua HTTP):
    #   1. Import model loader từ omnivoice package
    #   2. Thêm nhánh `if self.direct_mode:` trong `_audio_generator`
    #   3. Gọi model.stream(text, prompt) thay vì requests.post(...)
    #   4. Giữ nguyên toàn bộ playback callback — không cần thay đổi
    # ─────────────────────────────────────────────────────────────────────────────
    """

    DEFAULT_URL = "http://localhost:8000"   # OmniVoice TTS server trực tiếp (local)
    API_BASE    = "/api/v1"

    def __init__(self, translate_queue, device_index,
                 server_url: str = DEFAULT_URL,
                 ref_audio_path: str = None,
                 ref_text: str = None,
                 language: str = "vi",
                 speed: float = 1.0,
                 sample_rate: int = 24000,
                 api_key: str = "",
                 parent=None):
        super().__init__(translate_queue, parent)
        self.device_index   = device_index
        self.server_url     = server_url.rstrip("/")
        self.ref_audio_path = ref_audio_path
        self.ref_text       = ref_text
        self.language       = language
        self.speed          = speed
        self.sample_rate    = sample_rate
        self.api_key        = api_key.strip()   # X-API-Key, rỗng = không auth

        # Playback state (pattern giống RemoteVieneuThread / VieneuTurboThread)
        self.playback_chunks      = collections.deque()
        self.current_play_chunk   = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos       = 0
        self.buffer_lock          = threading.Lock()
        self.stream               = None
        self.generator_thread     = None

        # OmniVoice state
        self._prompt_id: str = None   # UUID trả về từ POST /api/v1/prompts

    # ── Static helpers ────────────────────────────────────────────────────────────

    def _get_headers(self) -> dict:
        """
        Trả về dict headers cho mọi request (trừ health_check).
        Thêm X-API-Key nếu api_key được cấu hình.
        GET /api/v1/health luôn public, không cần key.
        """
        if self.api_key:
            return {"X-API-Key": self.api_key}
        return {}

    @staticmethod
    def health_check(server_url: str, timeout: float = 5.0):
        """
        GET /api/v1/health — trả về dict health hoặc None nếu lỗi.
        Endpoint này luôn public (không cần X-API-Key).
        Dùng trong UI test button mà không cần khởi tạo thread.
        """
        try:
            import requests
            resp = requests.get(
                f"{server_url.rstrip('/')}/api/v1/health",
                timeout=timeout,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logging.warning(f"[OmniVoice] health_check failed: {e}")
        return None

    # ── Prompt management ─────────────────────────────────────────────────────────

    def _ensure_prompt(self) -> bool:
        """
        Upload ref_audio lên server một lần, lưu prompt_id.
        Nếu không có ref_audio → bỏ qua (server dùng giọng mặc định).
        Trả về True nếu sẵn sàng phát, False nếu lỗi nghiêm trọng.
        """
        if not self.ref_audio_path:
            logging.info("[OmniVoice] Không có ref_audio — dùng giọng mặc định server.")
            return True

        import requests, os as _os
        if not _os.path.isfile(self.ref_audio_path):
            logging.warning(f"[OmniVoice] ref_audio không tồn tại: {self.ref_audio_path}")
            return True  # Vẫn chạy, không có voice cloning

        logging.info(f"[OmniVoice] Uploading ref_audio: {self.ref_audio_path}")
        try:
            with open(self.ref_audio_path, "rb") as f:
                files  = {"ref_audio": (_os.path.basename(self.ref_audio_path), f, "audio/wav")}
                data   = {"ref_text": self.ref_text or ""}
                resp   = requests.post(
                    f"{self.server_url}{self.API_BASE}/prompts",
                    files=files, data=data,
                    headers=self._get_headers(),
                    timeout=30,
                )
            if resp.status_code == 200:
                self._prompt_id = resp.json().get("prompt_id")
                logging.info(f"[OmniVoice] Prompt created: {self._prompt_id}")
                return True
            elif resp.status_code == 401:
                logging.error("[OmniVoice] API Key sai hoặc thiếu (HTTP 401) — kiểm tra API Key trong cài đặt.")
                return False  # Lỗi nghiêm trọng: không thể tiếp tục
            else:
                logging.error(f"[OmniVoice] Upload prompt HTTP {resp.status_code}: {resp.text[:200]}")
                return True  # Vẫn chạy không có prompt
        except Exception as e:
            logging.error(f"[OmniVoice] Upload prompt error: {e}")
            return True  # Vẫn thử chạy

    def _delete_prompt(self):
        """DELETE /api/v1/prompts/{prompt_id} — giải phóng VRAM server khi stop."""
        if not self._prompt_id:
            return
        try:
            import requests
            resp = requests.delete(
                f"{self.server_url}{self.API_BASE}/prompts/{self._prompt_id}",
                headers=self._get_headers(),
                timeout=5,
            )
            logging.info(f"[OmniVoice] Prompt deleted: {self._prompt_id} (HTTP {resp.status_code})")
        except Exception as e:
            logging.warning(f"[OmniVoice] Delete prompt error: {e}")
        finally:
            self._prompt_id = None

    # ── 2-Thread Pipeline: request_worker + decode_worker ─────────────────────────
    #
    #  Kiến trúc loại bỏ gap giữa câu (zero-gap pipelined player):
    #
    #  translate_queue
    #       ↓
    #  [_request_worker]  — gửi POST /stream NGAY khi có text
    #       ↓  response_pipe (Queue maxsize=2, lookahead=2 câu)
    #  [_decode_worker]   — iter_content chunks → int16→float32 → playback_chunks deque
    #       ↓
    #  [sounddevice callback] — popleft() O(1)
    #
    #  Khi play_thread đang phát câu N:
    #    - decode_worker đang stream chunks câu N+1 vào deque
    #    - request_worker đã gửi request câu N+2
    #  → Khi câu N kết thúc: câu N+1 đã có chunks trong deque → gap = 0ms
    # ─────────────────────────────────────────────────────────────────────────────

    def _build_payload(self, text: str) -> dict:
        """Xây dựng JSON payload cho POST /api/v1/stream."""
        payload = {
            "text": text,
            "language": self.language,
            "speed": self.speed,
            "num_step": 12,
        }
        if self._prompt_id:
            payload["prompt_id"] = self._prompt_id
        return payload

    def _decode_response(self, resp, text: str):
        """
        Đọc response stream từ một câu, parse int16 PCM → float32 → deque.
        Dùng bởi decode_worker cho mỗi response trong response_pipe.
        """
        # ── Buffer toàn bộ bytes cho đến khi tìm được "data" chunk ───────────
        # KHÔNG hardcode 44 bytes vì OmniVoice có thể trả WAV header > 44 bytes
        # (có thêm LIST/INFO chunk). Phải scan đúng offset "data".
        header_buf     = b""       # buffer tích lũy để tìm "data" chunk
        header_skipped = False
        leftover       = b""

        for raw_bytes in resp.iter_content(chunk_size=4096):
            if not self._is_running:
                break
            if not raw_bytes:
                continue

            if not header_skipped:
                header_buf += raw_bytes
                # Cần ít nhất 12 bytes để đọc RIFF/WAVE signature
                if len(header_buf) < 12:
                    continue
                # Scan tìm chunk "data"
                data_offset = self._find_wav_data_offset(header_buf)
                if data_offset < 0:
                    # Chưa có đủ bytes để scan — tiếp tục buffer
                    continue
                # Tìm thấy offset — phần còn lại là PCM
                raw_bytes      = header_buf[data_offset:]
                header_skipped = True
                if not raw_bytes:
                    continue

            # Align int16 boundary
            data   = leftover + raw_bytes
            n_samp = len(data) // 2
            if n_samp == 0:
                leftover = data
                continue
            leftover = data[n_samp * 2:]

            # int16 LE → float32 [-1.0, 1.0]
            pcm_i16 = np.frombuffer(data[:n_samp * 2], dtype="<i2")
            pcm_f32 = pcm_i16.astype(np.float32) / 32768.0

            if len(pcm_f32) > 0:
                self._record_chunk(pcm_f32)
                with self.buffer_lock:
                    self.playback_chunks.append(pcm_f32)

    @staticmethod
    def _find_wav_data_offset(buf: bytes) -> int:
        """
        Scan WAV buffer để tìm byte đầu tiên của PCM data (sau chunk 'data').
        Trả về offset >= 0 nếu tìm thấy, -1 nếu cần thêm dữ liệu.

        WAV structure: RIFF(4) + size(4) + WAVE(4) + [chunks...]
        Mỗi chunk: ID(4) + size(4) + data(size bytes)
        """
        if len(buf) < 12:
            return -1
        if buf[:4] != b'RIFF' or buf[8:12] != b'WAVE':
            # Không phải WAV hợp lệ — fallback về 44 bytes (chuẩn tối thiểu)
            return 44
        offset = 12
        while offset + 8 <= len(buf):
            chunk_id   = buf[offset:offset + 4]
            chunk_size = int.from_bytes(buf[offset + 4:offset + 8], 'little')
            if chunk_id == b'data':
                return offset + 8   # byte đầu tiên của PCM
            # Chuyển sang chunk tiếp theo (word-aligned)
            next_offset = offset + 8 + chunk_size
            if chunk_size % 2 != 0:
                next_offset += 1
            if next_offset <= offset:
                break  # tránh vòng lặp vô tận nếu chunk_size = 0
            offset = next_offset
        return -1   # chưa tìm thấy "data" chunk — cần thêm bytes

    # ── Audio generator thread (pipeline entry point) ─────────────────────────────

    def _audio_generator(self):
        """
        Pipeline 2-thread loại bỏ gap giữa câu:
          _request_worker: gửi HTTP POST /stream ngay khi có text
          _decode_worker:  decode chunks và push vào playback_chunks deque

        Trong khi decode_worker đang stream câu N → request_worker đã gửi request câu N+1
        → Khi câu N kết thúc phát: câu N+1 đã có chunks sẵn sàng → zero-gap.
        """
        import requests as _requests
        import io as _io

        # Bounded queue: lookahead tối đa 2 câu (backpressure khi decode chậm hơn input)
        response_pipe = queue.Queue(maxsize=2)
        SENTINEL      = object()

        # ── Thread 1: Request worker ──────────────────────────────────────────────
        def _request_worker():
            while self._is_running:
                if self._is_paused:
                    time.sleep(0.05)
                    continue
                try:
                    text = self.translate_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                logging.info(f"[OmniVoice] Pre-fetch: '{text[:60]}'")
                try:
                    resp = _requests.post(
                        f"{self.server_url}{self.API_BASE}/stream",
                        json=self._build_payload(text),
                        headers=self._get_headers(),
                        stream=True,
                        timeout=60,
                    )
                    if resp.status_code == 401:
                        logging.error("[OmniVoice] API Key sai (HTTP 401) — kiểm tra API Key.")
                        response_pipe.put((text, None))
                    else:
                        # put ngay vào pipe — không đợi decode xong
                        response_pipe.put((text, resp))
                except Exception as e:
                    logging.error(f"[OmniVoice] Request error: {e}")
                    # put None để decode_worker biết câu này bị lỗi, không bị block mãi
                    response_pipe.put((text, None))

            response_pipe.put(SENTINEL)   # báo kết thúc

        # ── Thread 2: Decode worker ───────────────────────────────────────────────
        def _decode_worker():
            while True:
                try:
                    item = response_pipe.get(timeout=1.0)
                except queue.Empty:
                    if not self._is_running:
                        break
                    continue

                if item is SENTINEL:
                    break

                text, resp = item
                if resp is None:
                    logging.warning(f"[OmniVoice] Bỏ qua câu lỗi: '{text[:50]}'")
                    continue

                if resp.status_code != 200:
                    logging.warning(
                        f"[OmniVoice] Stream HTTP {resp.status_code} for: '{text[:50]}'"
                    )
                    continue

                # Cập nhật save-audio metadata cho câu này
                self._save_cur_text = text

                # Stream decode trực tiếp vào deque — không buffer toàn bộ câu
                self._decode_response(resp, text)

                # save audio: ghi file trong multi-mode sau mỗi câu
                self._flush_sentence()

            logging.info("[OmniVoice] Decode worker stopped.")

        # ── Khởi chạy cả 2 sub-threads ───────────────────────────────────────────
        t_req = threading.Thread(target=_request_worker, daemon=True, name="omnivoice-req")
        t_dec = threading.Thread(target=_decode_worker,  daemon=True, name="omnivoice-dec")
        t_req.start()
        t_dec.start()
        t_req.join()
        t_dec.join()
        logging.info("[OmniVoice] Pipeline stopped.")

    # ── Sounddevice callback (O(1) deque pattern) ─────────────────────────────────

    def _playback_callback(self, outdata, frames, time_info, status):
        """Feed audio deque → speaker O(1), pattern chuẩn của project."""
        if status:
            logging.warning(f"[OmniVoice] Playback status: {status}")
        out_idx = 0
        with self.buffer_lock:
            while out_idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos     = 0
                    else:
                        break  # Starved / underflow
                frames_needed = frames - out_idx
                frames_avail  = len(self.current_play_chunk) - self.play_chunk_pos
                to_copy       = min(frames_needed, frames_avail)
                outdata[out_idx:out_idx + to_copy] = (
                    self.current_play_chunk[self.play_chunk_pos:self.play_chunk_pos + to_copy]
                    .reshape(-1, 1)
                )
                self.play_chunk_pos += to_copy
                out_idx             += to_copy
            if out_idx < frames:
                outdata[out_idx:] = 0

    # ── QThread lifecycle ─────────────────────────────────────────────────────────

    def run(self):
        self._is_running = True
        self._is_paused  = False

        # Reset playback state
        with self.buffer_lock:
            self.playback_chunks.clear()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos     = 0
        # Drain translate_queue (tránh phát lại nội dung cũ sau restart)
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
            except Exception:
                break

        logging.info(f"[OmniVoice] Starting → {self.server_url} | lang={self.language}")

        if not self._ensure_prompt():
            self.error.emit("[OmniVoice] Không thể upload voice prompt — kiểm tra URL server.")
            return

        try:
            self.generator_thread = threading.Thread(
                target=self._audio_generator, daemon=True, name="omnivoice-gen"
            )
            self.generator_thread.start()

            self.stream = sd.OutputStream(
                samplerate = self.sample_rate,
                device     = self.device_index,
                channels   = 1,
                dtype      = "float32",
                callback   = self._playback_callback,
                blocksize  = 2048,
                latency    = 0.15,
            )
            self.stream.start()

            while self._is_running:
                self.msleep(100)

        except Exception as e:
            self.error.emit(f"[OmniVoice] Lỗi khởi động: {e}")
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self.generator_thread:
                self._is_running = False
                self.generator_thread.join(timeout=3)
            self._delete_prompt()
            self._flush_save()   # save audio: single-mode
            logging.info("[OmniVoice] Thread stopped.")

    def stop(self):
        logging.info("[OmniVoice] Stop requested.")
        self._is_running = False
        # Drain translate_queue
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
            except Exception:
                break
        # Clear playback buffer
        with self.buffer_lock:
            self.playback_chunks.clear()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos     = 0


# =====================================================================================
# SaaS Gateway TTS Thread  (v1.8)  —  OmniVoice SaaS Gateway via HTTPS
# =====================================================================================
class SaasGatewayTtsThread(TtsBaseThread):
    """
    TTS engine kết nối OmniVoice SaaS Gateway qua HTTPS.

    Khác OmniVoiceTtsThread (local):
      • X-API-Key BẮT BUỘC trên mọi request
      • Upload field: 'file'  (không phải 'ref_audio')
      • Retry 503: backoff 0.5→5s, tối đa 30s → gTTS fallback
      • HTTP 402 → gTTS fallback  (KHÔNG skip câu)
      • Voice Library: list / activate / save / delete giọng vĩnh viễn

    Invariants giống OmniVoiceTtsThread:
      • _decode_response()   — WAV 44-byte header + raw int16 LE PCM
      • _playback_callback() — deque O(1)
      • 2-thread pipeline: request_worker → response_pipe → decode_worker
    """

    API_BASE = "/api/v1"

    # ─────────────────────────────── __init__ ────────────────────────────────

    def __init__(self, translate_queue, device_index,
                 gateway_url: str = "",
                 api_key: str = "",
                 ref_audio_path: str = None,
                 ref_text: str = None,
                 language: str = "vi",
                 speed: float = 1.0,
                 num_step: int = 12,
                 guidance_scale: float = 1.5,
                 sample_rate: int = 24000,
                 pre_activated_prompt_id: str = None,
                 parent=None):
        super().__init__(translate_queue, parent)
        self.device_index   = device_index
        self.gateway_url    = gateway_url.rstrip("/")
        self.api_key        = api_key.strip()
        self.ref_audio_path = ref_audio_path
        self.ref_text       = ref_text or ""
        self.language       = language
        self.speed          = speed
        self.num_step       = num_step
        self.guidance_scale = guidance_scale
        self.sample_rate    = sample_rate

        # Playback state
        self.playback_chunks    = collections.deque()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos     = 0
        self.buffer_lock        = threading.Lock()
        self.stream             = None
        self.generator_thread   = None

        # Prompt state
        self._prompt_id    = pre_activated_prompt_id
        self._prompt_owned = (pre_activated_prompt_id is None)

    # ─────────────────────────────── Auth ────────────────────────────────────

    def _get_headers(self) -> dict:
        return {"X-API-Key": self.api_key}

    # ─────────────────────────── Static helpers ───────────────────────────────
    # Dùng từ UI mà không cần khởi tạo thread.

    @staticmethod
    def health_check(gateway_url: str, api_key: str = "", timeout: float = 5.0):
        """GET /api/v1/health — public, không cần key. Trả về dict hoặc None."""
        try:
            import requests
            r = requests.get(f"{gateway_url.rstrip('/')}/api/v1/health", timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception as e:
            logging.warning(f"[SaasGW] health_check: {e}")
        return None

    @staticmethod
    def list_voices(gateway_url: str, api_key: str, timeout: float = 10.0):
        """GET /api/voices — danh sách Voice Library. Trả về list[dict] hoặc []."""
        try:
            import requests
            r = requests.get(
                f"{gateway_url.rstrip('/')}/api/voices",
                headers={"X-API-Key": api_key}, timeout=timeout,
            )
            if r.status_code == 200:
                try:
                    result = r.json()
                    # Server có thể trả bare list hoặc dict {"voices": [...]}
                    if isinstance(result, list):
                        return result
                    if isinstance(result, dict):
                        for key in ("voices", "data", "items", "results"):
                            if key in result and isinstance(result[key], list):
                                return result[key]
                    logging.warning(f"[SaasGW] list_voices: unexpected shape: {str(result)[:120]}")
                    return []
                except Exception:
                    logging.warning(f"[SaasGW] list_voices: body không phải JSON: {r.text[:80]}")
                    return []
            logging.warning(f"[SaasGW] list_voices HTTP {r.status_code}")
        except Exception as e:
            logging.error(f"[SaasGW] list_voices: {e}")
        return []

    @staticmethod
    def activate_voice(gateway_url: str, api_key: str,
                       voice_id: int, timeout: float = 30.0):
        """POST /api/voices/{id}/activate → prompt_id (str) hoặc None."""
        try:
            import requests
            r = requests.post(
                f"{gateway_url.rstrip('/')}/api/voices/{voice_id}/activate",
                headers={"X-API-Key": api_key}, timeout=timeout,
            )
            if r.status_code == 200:
                return r.json().get("prompt_id")
            logging.warning(f"[SaasGW] activate_voice HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            logging.error(f"[SaasGW] activate_voice: {e}")
        return None

    @staticmethod
    def save_voice_to_library(gateway_url: str, api_key: str,
                              audio_path: str, name: str,
                              description: str = "", timeout: float = 30.0):
        """POST /api/voices — lưu giọng mới. Trả về voice_id (int) hoặc None."""
        try:
            import requests, os as _os
            with open(audio_path, "rb") as f:
                r = requests.post(
                    f"{gateway_url.rstrip('/')}/api/voices",
                    headers={"X-API-Key": api_key},
                    files={"ref_audio": (_os.path.basename(audio_path), f, "audio/wav")},  # API_CLIENT.md: ref_audio
                    data={"name": name, "description": description},
                    timeout=timeout,
                )
            if r.status_code == 200:
                return r.json().get("id")
            logging.warning(f"[SaasGW] save_voice HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            logging.error(f"[SaasGW] save_voice: {e}")
        return None

    @staticmethod
    def delete_voice_from_library(gateway_url: str, api_key: str,
                                  voice_id: int, timeout: float = 10.0):
        """DELETE /api/voices — body {id: N} (không phải URL path, theo API_CLIENT.md)."""
        try:
            import requests
            r = requests.delete(
                f"{gateway_url.rstrip('/')}/api/voices",
                headers={"X-API-Key": api_key, "Content-Type": "application/json"},
                json={"id": voice_id},
                timeout=timeout,
            )
            return r.status_code == 200
        except Exception as e:
            logging.error(f"[SaasGW] delete_voice: {e}")
        return False

    # ──────────────────────────── Prompt management ───────────────────────────

    def _ensure_prompt(self) -> bool:
        """
        Upload ref_audio lên gateway → lưu prompt_id.
        Field: 'file' (SaaS)  ≠  'ref_audio' (local).
        ref_text optional — nếu có server bỏ qua ASR (~2-5s nhanh hơn).
        Trả về False chỉ khi 401 (không thể tiếp tục).
        """
        if self._prompt_id:
            logging.info(f"[SaasGW] Dùng prompt_id sẵn: {self._prompt_id}")
            return True
        if not self.ref_audio_path:
            logging.info("[SaasGW] Không có ref_audio — server dùng giọng mặc định.")
            return True
        import requests, os as _os
        if not _os.path.isfile(self.ref_audio_path):
            logging.warning(f"[SaasGW] ref_audio không tồn tại: {self.ref_audio_path}")
            return True
        logging.info(f"[SaasGW] Uploading ref_audio: {self.ref_audio_path}")
        try:
            with open(self.ref_audio_path, "rb") as f:
                files = {"file": (_os.path.basename(self.ref_audio_path), f, "audio/wav")}
                data  = {}
                if self.ref_text:
                    data["ref_text"] = self.ref_text
                r = requests.post(
                    f"{self.gateway_url}{self.API_BASE}/prompts",
                    files=files, data=data,
                    headers=self._get_headers(), timeout=30,
                )
            if r.status_code == 200:
                self._prompt_id    = r.json().get("prompt_id")
                self._prompt_owned = True
                logging.info(f"[SaasGW] Prompt created: {self._prompt_id}")
                return True
            elif r.status_code == 401:
                logging.error("[SaasGW] API Key sai (401).")
                return False
            elif r.status_code == 402:
                logging.error("[SaasGW] Hết credits (402) khi upload — tiếp tục không voice cloning.")
                return True
            logging.error(f"[SaasGW] Upload prompt HTTP {r.status_code}: {r.text[:200]}")
            return True
        except Exception as e:
            logging.error(f"[SaasGW] Upload prompt exception: {e}")
            return True

    def _delete_prompt(self):
        """DELETE prompt — chỉ xóa nếu ta là người upload."""
        if not self._prompt_id or not self._prompt_owned:
            return
        try:
            import requests
            r = requests.delete(
                f"{self.gateway_url}{self.API_BASE}/prompts/{self._prompt_id}",
                headers=self._get_headers(), timeout=5,
            )
            logging.info(f"[SaasGW] Prompt deleted: {self._prompt_id} (HTTP {r.status_code})")
        except Exception as e:
            logging.warning(f"[SaasGW] Delete prompt: {e}")
        finally:
            self._prompt_id = None

    # ────────────────────────────── gTTS Fallback ─────────────────────────────

    def _gtts_fallback(self, text: str) -> np.ndarray:
        """
        Fallback khi gateway 503>30s hoặc 402.
        KHÔNG BAO GIỜ return None — đảm bảo mọi câu đều được phát.
        """
        logging.warning(f"[SaasGW] gTTS fallback: '{text[:60]}'")
        try:
            mp3_fp = io.BytesIO()
            gTTS(text, lang=self.language[:2]).write_to_fp(mp3_fp)
            mp3_fp.seek(0)
            audio = AudioSegment.from_file(mp3_fp, format="mp3")
            audio = audio.set_channels(1).set_frame_rate(self.sample_rate)
            return np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
        except Exception as e:
            logging.error(f"[SaasGW] gTTS fallback failed: {e}")
            return np.zeros(0, dtype=np.float32)

    # ────────────────────────────── Retry Logic ───────────────────────────────

    def _post_with_retry(self, text: str, max_wait: float = 30.0):
        """
        POST /api/v1/stream với:
          - 202 → SSE queue polling → retry (theo API_CLIENT.md)
          - 503 → exponential backoff → gTTS fallback sau max_wait
          - 402 → gTTS fallback
          - 401 → None (stop thread)
        """
        import requests as _req
        payload = {
            "text": text,
            "language": self.language,
            "speed": self.speed,
            "num_step": self.num_step,
        }
        if self._prompt_id:
            payload["prompt_id"] = self._prompt_id

        delay, elapsed = 0.5, 0.0

        while self._is_running:
            try:
                r = _req.post(
                    f"{self.gateway_url}{self.API_BASE}/stream",
                    json=payload,
                    headers=self._get_headers(),
                    stream=True,
                    timeout=60,
                )
            except Exception as e:
                logging.error(f"[SaasGW] Request exception: {e}")
                time.sleep(delay)
                elapsed += delay
                delay = min(delay * 1.5, 5.0)
                if elapsed > max_wait:
                    return self._gtts_fallback(text)
                continue

            if r.status_code == 200:
                return r

            if r.status_code == 202:
                # Server bận → follow SSE queue, rồi gửi lại
                ticket_id = r.json().get("ticket_id", "")
                logging.info(f"[SaasGW] 202 queued, ticket={ticket_id} — chờ SSE...")
                if not ticket_id:
                    time.sleep(2.0)
                    continue  # retry ngay nếu không có ticket
                try:
                    sse_url = f"{self.gateway_url}{self.API_BASE}/queue?ticket_id={ticket_id}"
                    sse_resp = _req.get(sse_url, headers=self._get_headers(), stream=True, timeout=310)
                    import json as _json
                    for line in sse_resp.iter_lines():
                        if not self._is_running:
                            return None
                        if not line:
                            continue
                        if line.startswith(b"data:"):
                            try:
                                evt = _json.loads(line[5:].strip())
                                pos = evt.get("position", "?")
                                status = evt.get("status", "")
                                logging.info(f"[SaasGW] Queue pos={pos} status={status}")
                                if status in ("completed", "processing"):
                                    break
                                if status in ("failed", "not_found", "timeout"):
                                    logging.error(f"[SaasGW] Queue {status} → gTTS fallback")
                                    return self._gtts_fallback(text)
                            except Exception:
                                pass
                except Exception as e:
                    logging.warning(f"[SaasGW] SSE queue error: {e}")
                # Gửi lại POST /stream sau khi queue completed
                continue

            if r.status_code == 503:
                logging.warning(f"[SaasGW] 503 server bận, retry {delay:.1f}s (elapsed={elapsed:.1f}s)")
                time.sleep(delay)
                elapsed += delay
                delay = min(delay * 1.5, 5.0)
                if elapsed > max_wait:
                    logging.error(f"[SaasGW] 503 kéo dài >{max_wait}s → gTTS fallback")
                    return self._gtts_fallback(text)
                continue
            if r.status_code == 402:
                logging.error("[SaasGW] Hết credits (402) → gTTS fallback.")
                return self._gtts_fallback(text)
            if r.status_code == 401:
                logging.error("[SaasGW] API Key sai (401) — dừng pipeline.")
                return None
            logging.warning(f"[SaasGW] HTTP {r.status_code} → gTTS fallback")
            return self._gtts_fallback(text)

        return None

    # ─────────────────────────── Decode response ─────────────────────────────

    def _decode_response(self, resp, text: str):
        """Parse WAV stream: skip 44-byte header, int16 LE PCM → float32."""
        header_skipped = False
        leftover       = b""
        for raw in resp.iter_content(chunk_size=4096):
            if not self._is_running or not raw:
                break
            if not header_skipped:
                raw            = raw[44:]
                header_skipped = True
                if not raw:
                    continue
            data   = leftover + raw
            n      = len(data) // 2
            if n == 0:
                leftover = data
                continue
            leftover  = data[n * 2:]
            pcm       = np.frombuffer(data[:n * 2], dtype="<i2").astype(np.float32) / 32768.0
            if len(pcm) > 0:
                self._record_chunk(pcm)
                with self.buffer_lock:
                    self.playback_chunks.append(pcm)

    # ──────────────────────────── 2-Thread Pipeline ───────────────────────────

    def _audio_generator(self):
        pipe     = queue.Queue(maxsize=2)
        SENTINEL = object()

        def _request_worker():
            while self._is_running:
                if self._is_paused:
                    time.sleep(0.05)
                    continue
                try:
                    text = self.translate_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                logging.info(f"[SaasGW] Pre-fetch: '{text[:60]}'")
                result = self._post_with_retry(text)
                if result is None:          # 401
                    self.error.emit("[SaasGW] API Key sai (401) — dừng TTS engine.")
                    self._is_running = False
                    pipe.put(SENTINEL)
                    return
                pipe.put((text, result))
            pipe.put(SENTINEL)

        def _decode_worker():
            while True:
                try:
                    item = pipe.get(timeout=1.0)
                except queue.Empty:
                    if not self._is_running:
                        break
                    continue
                if item is SENTINEL:
                    break
                text, result = item
                self._save_cur_text = text
                if isinstance(result, np.ndarray):
                    if len(result) > 0:
                        self._record_chunk(result)
                        with self.buffer_lock:
                            self.playback_chunks.append(result)
                    self._flush_sentence()
                else:
                    if result.status_code == 200:
                        self._decode_response(result, text)
                    self._flush_sentence()
            logging.info("[SaasGW] Decode worker stopped.")

        t1 = threading.Thread(target=_request_worker, daemon=True, name="saas-req")
        t2 = threading.Thread(target=_decode_worker,  daemon=True, name="saas-dec")
        t1.start(); t2.start()
        t1.join();  t2.join()
        logging.info("[SaasGW] Pipeline stopped.")

    # ─────────────────────────── Playback callback ────────────────────────────

    def _playback_callback(self, outdata, frames, time_info, status):
        if status:
            logging.warning(f"[SaasGW] Playback status: {status}")
        idx = 0
        with self.buffer_lock:
            while idx < frames:
                if self.play_chunk_pos >= len(self.current_play_chunk):
                    if self.playback_chunks:
                        self.current_play_chunk = self.playback_chunks.popleft()
                        self.play_chunk_pos     = 0
                    else:
                        break
                n = min(frames - idx, len(self.current_play_chunk) - self.play_chunk_pos)
                outdata[idx:idx + n] = (
                    self.current_play_chunk[self.play_chunk_pos:self.play_chunk_pos + n]
                    .reshape(-1, 1)
                )
                self.play_chunk_pos += n
                idx                 += n
            if idx < frames:
                outdata[idx:] = 0

    # ───────────────────────────── QThread lifecycle ──────────────────────────

    def run(self):
        self._is_running = True
        self._is_paused  = False
        with self.buffer_lock:
            self.playback_chunks.clear()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos     = 0
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
            except Exception:
                break

        logging.info(f"[SaasGW] Starting → {self.gateway_url} | lang={self.language} | step={self.num_step}")

        if not self._ensure_prompt():
            self.error.emit("[SaasGW] Lỗi xác thực API Key (401).")
            return

        try:
            self.generator_thread = threading.Thread(
                target=self._audio_generator, daemon=True, name="saas-gen"
            )
            self.generator_thread.start()
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype="float32",
                callback=self._playback_callback,
                blocksize=2048,
                latency=0.15,
            )
            self.stream.start()
            while self._is_running:
                self.msleep(100)
        except Exception as e:
            self.error.emit(f"[SaasGW] Lỗi khởi động: {e}")
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            if self.generator_thread:
                self._is_running = False
                self.generator_thread.join(timeout=5)
            self._delete_prompt()
            self._flush_save()
            logging.info("[SaasGW] Thread stopped.")

    def stop(self):
        logging.info("[SaasGW] Stop requested.")
        self._is_running = False
        while not self.translate_queue.empty():
            try:
                self.translate_queue.get_nowait()
            except Exception:
                break
        with self.buffer_lock:
            self.playback_chunks.clear()
        self.current_play_chunk = np.zeros(0, dtype=np.float32)
        self.play_chunk_pos     = 0
