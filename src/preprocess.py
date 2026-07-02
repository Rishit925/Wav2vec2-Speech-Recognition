from datasets import load_dataset, Audio
from transformers import Wav2Vec2Processor
import soundfile as sf
import io

print("Loading dataset...")

dataset = load_dataset(
    "openslr/librispeech_asr",
    "clean",
    split="test[:20]"
)

dataset = dataset.cast_column("audio", Audio(decode=False))

print("Loading processor...")

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

print("Processor loaded!")

sample = dataset[0]

print("Transcript:")
print(sample["text"])

# Read audio from bytes instead of the path
audio_bytes = sample["audio"]["bytes"]

audio_array, sampling_rate = sf.read(io.BytesIO(audio_bytes))

inputs = processor(
    audio_array,
    sampling_rate=sampling_rate,
    return_tensors="pt"
)

print("\nInput shape:", inputs.input_values.shape)
print("\nTranscript:")
print(sample["text"])
print("\nPreprocessing successful!")