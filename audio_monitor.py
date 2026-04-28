import logging
import queue
import sounddevice as sd
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

class AudioMonitorThread(QThread):
    """
    A QThread that takes audio chunks from a queue and plays them to a specified 
    output device using a non-blocking callback approach for better compatibility.
    """
    error = pyqtSignal(str)

    def __init__(self, audio_queue, device_index, sample_rate=16000, chunk_size=1024, parent=None):
        super().__init__(parent)
        self.audio_queue = audio_queue
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size # Used for buffer size
        self._is_running = False
        self._is_paused = False
        self.stream = None

    def _callback(self, outdata, frames, time, status):
        """
        The callback function for the audio stream.
        Pulls data from the queue and fills the output buffer.
        """
        if status:
            logging.warning(f"Audio monitor callback status: {status}")
        
        if self._is_paused:
            outdata.fill(0)
            return

        try:
            # Get enough data to fill the buffer ('frames' number of samples)
            data = self.audio_queue.get_nowait()
            
            if len(data) < len(outdata):
                # If chunk is smaller than buffer, pad with silence
                outdata[:len(data)] = data
                outdata[len(data):].fill(0)
            else:
                outdata[:] = data[:len(outdata)]

        except queue.Empty:
            outdata.fill(0) # Fill with silence if no data is available

    def run(self):
        self._is_running = True
        self._is_paused = False
        logging.info(f"Audio monitor thread started for output device {self.device_index}.")

        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                device=self.device_index,
                channels=1,
                dtype='float32',
                callback=self._callback,
                blocksize=self.chunk_size 
            )
            self.stream.start()
            while self._is_running:
                self.msleep(100) # Keep the thread alive while the stream runs in the background
        except Exception as e:
            error_msg = f"Error in audio monitor stream: {e}"
            logging.error(error_msg)
            self.error.emit(error_msg)
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            logging.info("Audio monitor thread finished.")

    def stop(self):
        logging.info("Stopping audio monitor thread.")
        self._is_running = False
        self.wait()

    def pause(self):
        logging.info("Pausing audio monitor.")
        self._is_paused = True

    def resume(self):
        logging.info("Resuming audio monitor.")
        self._is_paused = False
