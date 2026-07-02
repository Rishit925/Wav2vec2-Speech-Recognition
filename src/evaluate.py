import json
import pandas as pd
from jiwer import wer, cer

# Load predictions
df = pd.read_csv("results/predictions.csv")

ground_truth = df["ground_truth"].tolist()
predictions = df["prediction"].tolist()

# Compute metrics
wer_score = wer(ground_truth, predictions)
cer_score = cer(ground_truth, predictions)

metrics = {
    "num_samples": len(df),
    "word_error_rate": round(wer_score, 4),
    "character_error_rate": round(cer_score, 4)
}

# Save metrics
with open("results/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Evaluation Complete!\n")
print(metrics)