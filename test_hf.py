import torch
import logging

logging.basicConfig(level=logging.INFO)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

print(f"Using device: {device}, dtype: {torch_dtype}")

try:
    print("Testing original Whisper 'base' model...")
    import whisper
    model_base = whisper.load_model("base")
    print("Whisper 'base' loaded successfully!")
except Exception as e:
    print(f"Failed to load Whisper base: {e}")

try:
    print("Testing Distil-Whisper...")
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    model_id = "distil-whisper/distil-large-v3"
    print("Loading model weights...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True)
    model.to(device)
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_id)
    print("Initializing pipeline...")
    pipe = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor, max_new_tokens=128, chunk_length_s=15, batch_size=16, return_timestamps=True, torch_dtype=torch_dtype, device=device)
    print("Distil-Whisper loaded successfully!")
except Exception as e:
    print(f"Failed to load Distil-Whisper: {e}")
