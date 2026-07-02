import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

print("Loading model...")

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

model = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

model.eval()

print("Model loaded successfully!")
