from datasets import load_dataset
def load_speech_dataset(num_samples=20):
    print("Downloading LibriSpeech dataset...")
    dataset = load_dataset("openslr/librispeech_asr",
                            "clean",
                            split=f"test[:{num_samples}]"
                            )
    print(f'Succesfully loaded {len(dataset)} samples')
    return dataset
if __name__=="__main__":
    dataset = load_speech_dataset()
    print("\nDataset Information:")
    print("--------------------------------")
    print(dataset)
    print("\nFirst Data sample:")
    print(dataset["text"][0])