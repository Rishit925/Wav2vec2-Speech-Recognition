# Speech Recognition Evaluation Report

## Model

facebook/wav2vec2-base-960h

## Dataset

LibriSpeech ASR (test[:20])

## Number of Samples

20

## Evaluation Metrics

The evaluation was performed using:

- Word Error Rate (WER)
- Character Error Rate (CER)

The computed values are available in metrics.json.

## Observations

- The pretrained Wav2Vec2 model performed well on clean English speech.
- Most transcription errors occurred due to pronunciation differences or similar sounding words.
- The inference pipeline successfully processed all samples.

## Conclusion

The project successfully downloads a pretrained Hugging Face model, performs inference on a public speech dataset, evaluates predictions, and generates reproducible outputs.