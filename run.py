import subprocess
import sys

print("=" * 50)
print("Speech Recognition Pipeline")
print("=" * 50)

print("\nStep 1: Running Inference...\n")
subprocess.run([sys.executable, "src/inference.py"], check=True)

print("\nStep 2: Evaluating Predictions...\n")
subprocess.run([sys.executable, "src/evaluate.py"], check=True)

print("\nPipeline Completed Successfully!")
print("\nGenerated files:")
print("results/predictions.csv")
print("results/metrics.json")
print("results/report.md")