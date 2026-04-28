import sounddevice as sd
import numpy as np

print("Testing Audio Capture...")
print("Available devices:")
print(sd.query_devices())

def test_record():
    samplerate = 16000
    duration = 3 # seconds
    print(f"\nRecording {duration} seconds from default input device...")
    try:
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
        sd.wait()
        rms = np.sqrt(np.mean((recording * 32767)**2))
        max_amp = np.max(np.abs(recording * 32767))
        print(f"Recording finished! RMS Energy: {rms:.2f}, Max Amplitude: {max_amp:.2f}")
        if rms < 50:
            print("WARNING: Very low audio energy detected. Check your VB-CABLE routing or microphone volume!")
    except Exception as e:
        print(f"Error recording audio: {e}")

if __name__ == "__main__":
    test_record()
