# -*- coding: utf-8 -*-
"""
Test Gemini Live TTS - send_realtime_input + timeout-based exit + always save WAV.

python test_gemini_tts.py --api-key YOUR_KEY
python test_gemini_tts.py --api-key YOUR_KEY --text "Hello world"
"""

import asyncio
import argparse
import logging
import sys
import time
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

MODEL = "models/gemini-3.1-flash-live-preview"


async def test_gemini_tts(api_key: str, voice: str, text: str,
                          silence_timeout: float = 2.0):
    """
    Gui text qua send_realtime_input, nhan audio stream.
    Tu dong dung sau silence_timeout giay khong co chunk moi.
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )

    received_chunks = []
    t0 = time.time()
    last_chunk_time = [0.0]
    done_flag = asyncio.Event()

    async def sender(session):
        logging.info(f"Sending: '{text[:60]}'")
        await session.send_realtime_input(text=text)
        logging.info("  send OK, waiting for audio to finish...")
        # Doi cho den khi done_flag duoc set (boi watchdog)
        await done_flag.wait()
        raise asyncio.CancelledError("done")

    async def receiver(session):
        count = 0
        while True:
            turn = session.receive()
            async for r in turn:
                if data := r.data:
                    pcm = np.frombuffer(data, dtype=np.int16)
                    if len(pcm) < 100:
                        continue
                    received_chunks.append(pcm)
                    last_chunk_time[0] = time.time()
                    count += 1
                    if count == 1:
                        latency = last_chunk_time[0] - t0
                        logging.info(f"[OK] First audio chunk! Latency: {latency:.2f}s")
                    logging.info(f"   chunk #{count}: {len(pcm)} samples ({len(pcm)/24000:.3f}s)")
                if txt := r.text:
                    logging.info(f"   text: {txt[:80]}")

    async def watchdog():
        """Set done_flag sau khi silence_timeout giay khong co chunk moi."""
        # Cho chunk dau tien (toi da 10s)
        for _ in range(100):
            await asyncio.sleep(0.1)
            if last_chunk_time[0] > 0:
                break
        else:
            logging.warning("[TIMEOUT] No audio received in 10s!")
            done_flag.set()
            return

        # Cho den khi im lang timeout_giay lien tiep
        logging.info(f"Monitoring... will stop after {silence_timeout}s silence")
        while True:
            await asyncio.sleep(0.1)
            if last_chunk_time[0] > 0:
                elapsed_silence = time.time() - last_chunk_time[0]
                if elapsed_silence >= silence_timeout:
                    logging.info(f"[OK] Audio complete (silence {elapsed_silence:.1f}s)")
                    done_flag.set()
                    return

    logging.info(f"Connecting (voice={voice})...")
    failed = False
    try:
        async with (
            client.aio.live.connect(model=MODEL, config=config) as session,
            asyncio.TaskGroup() as tg,
        ):
            logging.info("[OK] Connected!")
            tg.create_task(receiver(session))
            tg.create_task(watchdog())
            tg.create_task(sender(session))
    except* asyncio.CancelledError:
        pass
    except* Exception as eg:
        for exc in eg.exceptions:
            logging.error(f"[ERROR] {type(exc).__name__}: {exc}")
        failed = True

    if failed and not received_chunks:
        return False

    if not received_chunks:
        logging.warning("No audio received!")
        return False

    # Save WAV (luon luon)
    all_audio = np.concatenate(received_chunks)
    total_s = len(all_audio) / 24000
    logging.info(f"\n[SUCCESS] {total_s:.2f}s audio, {len(received_chunks)} chunks")

    wav_path = "test_output.wav"
    try:
        import soundfile as sf
        sf.write(wav_path, all_audio, 24000, subtype="PCM_16")
        logging.info(f"Saved: {wav_path}")
    except ImportError:
        # Fallback: dung wave module built-in
        import wave, struct
        with wave.open(wav_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(24000)
            wf.writeframes(all_audio.tobytes())
        logging.info(f"Saved (wave): {wav_path}")

    # Thu phat qua sounddevice
    try:
        import sounddevice as sd
        logging.info("Playing...")
        sd.play(all_audio.astype(np.float32) / 32768.0, samplerate=24000)
        sd.wait()
    except Exception as e:
        logging.info(f"(sounddevice not available: {e} - check test_output.wav)")

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--voice", default="Zephyr",
                        choices=["Zephyr", "Puck", "Charon", "Kore", "Fenrir",
                                 "Aoede", "Leda", "Orus", "Perseus", "Ceto"])
    parser.add_argument("--text", default="Hello! This is a test of Gemini Live TTS.")
    parser.add_argument("--timeout", type=float, default=2.0,
                        help="Seconds of silence before stopping (default 2.0)")
    args = parser.parse_args()

    ok = asyncio.run(test_gemini_tts(args.api_key, args.voice, args.text, args.timeout))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
