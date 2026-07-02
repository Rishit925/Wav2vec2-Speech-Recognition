# Speech Recognition Pipeline

This project implements an Automatic Speech Recognition (ASR) pipeline using the pretrained facebook/wav2vec2-base-960h model from Hugging Face. The pipeline downloads the LibriSpeech dataset, performs inference on 20 speech samples, evaluates predictions using Word Error Rate (WER) and Character Error Rate (CER), and saves the results.

## Technologies Used

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Pandas
- Jiwer

## Model

facebook/wav2vec2-base-960h

## Dataset

LibriSpeech ASR

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python run.py
```

## Outputs

The pipeline generates:

- results/predictions.csv
- results/metrics.json
- results/report.md

## Evaluation Metrics

- Word Error Rate (WER)
- Character Error Rate (CER)

## Results

- Number of samples: 20
- Word Error Rate (WER): 0.0272
- Character Error Rate (CER): 0.0079

## Project Structure

```
speech_internshala_project/
│
├── run.py
├── requirements.txt
├── README.md
├── src/
├── results/
```