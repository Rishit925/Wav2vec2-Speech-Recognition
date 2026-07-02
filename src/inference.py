import io
import time
import soundfile as sf
import pandas as pd
import torch

from datasets import load_dataset, Audio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

print("Loading dataset...")

dataset = load_dataset(
    "openslr/librispeech_asr",
    "clean",
    split="test[:20]"
)

# Disable TorchCodec decoding
dataset = dataset.cast_column("audio", Audio(decode=False))

print("Loading processor...")

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

print("Loading model...")

model = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

model.eval()

predictions = []
latencies = []

print("\nRunning inference...\n")

for i, sample in enumerate(dataset):

    # Read audio from bytes
    audio_bytes = sample["audio"]["bytes"]
    audio_array, sampling_rate = sf.read(io.BytesIO(audio_bytes))

    inputs = processor(
        audio_array,
        sampling_rate=sampling_rate,
        return_tensors="pt"
    )

    start = time.time()

    with torch.no_grad():
        logits = model(inputs.input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)

    prediction = processor.batch_decode(predicted_ids)[0]

    latency = time.time() - start

    latencies.append(latency)

    predictions.append({
        "audio_id": sample["id"],
        "ground_truth": sample["text"],
        "prediction": prediction
    })

    print(f"{i+1}/20 completed")

df = pd.DataFrame(predictions)

df.to_csv(
    "results/predictions.csv",
    index=False
)

print("\nInference Complete!")
print(df.head())

print(f"\nAverage latency: {sum(latencies)/len(latencies):.4f} seconds")